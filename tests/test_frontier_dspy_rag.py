"""
Test unitari offline per l'integrazione dei modelli di frontiera (Anthropic, OpenAI,
Google Gemini, OpenRouter) nel framework DSPy RAG, il tracking di token/costi,
il cap di budget con resume, l'esposizione opt-in in gs-api e il grafico trade-off fig8.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from unittest.mock import patch

import dspy
from dspy.lm15 import Message, Response, TextPart, Usage, response_to_events
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.api.models import RAGModel
from backend.config.settings import get_supported_rag_lms
from models.rag.evaluation import (
    _compute_rag_test_bucket_metrics,
    evaluate_models_on_rag_test_dataset,
    format_rag_test_evaluation_markdown,
)
from models.rag.inference import fill_mask_rag
from models.rag.lm import (
    _LM_INSTANCES,
    build_dspy_lm,
    get_fallback_dspy_lms,
    is_hf_api_unavailable,
    reset_hf_api_availability,
)
from models.rag.retriever import GreekHybridRetriever, normalize_for_retrieval
from scripts.plot_rag_evaluation import generate_all_rag_plots


def _mini_embedder(texts: list[str]) -> np.ndarray:
    dim = 32
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        norm = normalize_for_retrieval(t)
        for idx in range(max(1, len(norm) - 2)):
            chunk = norm[idx : idx + 3]
            out[i, sum(ord(c) for c in chunk) % dim] += 1.0
        n = np.linalg.norm(out[i])
        out[i] = out[i] / n if n > 0 else np.eye(1, dim, 0, dtype=np.float32)[0]
    return out


def _build_mini_retriever() -> GreekHybridRetriever:
    corpus = [
        "[Corpus: tlg | test] Πλάτων περὶ ψυχῆς καὶ ἀληθείας λέγει.",
        "[Corpus: DCLP | PHerc. 1020] τοῦτο γὰρ ἀναγκαῖον εἶναι δοκεῖ.",
    ]
    return GreekHybridRetriever(corpus=corpus, embedder=_mini_embedder, k=2)


def _clear_lm_cache() -> None:
    _LM_INSTANCES.clear()


def test_build_dspy_lm_frontier_routing_and_api_keys(monkeypatch: pytest.MonkeyPatch):
    _clear_lm_cache()
    monkeypatch.delenv("RAG_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    # 1. Fail-fast con messaggio chiaro se manca la API key
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_dspy_lm(checkpoint="openai/gpt-5.4", backend="auto")

    with pytest.raises(ValueError, match="prefisso provider"):
        build_dspy_lm(checkpoint="Qwen/Qwen2.5-72B-Instruct", backend="cloud_api")

    # 2. Routing con chiavi configurate per tutti e 4 i provider
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-google-fallback")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")

    lm_ant = build_dspy_lm(checkpoint="anthropic/claude-opus-4-6", backend="auto")
    lm_gem = build_dspy_lm(checkpoint="gemini/gemini-2.5-pro", backend="cloud_api")
    lm_or = build_dspy_lm(checkpoint="openrouter/anthropic/claude-opus-4-6", backend="auto")

    assert lm_ant.model == "anthropic/claude-opus-4-6"
    assert lm_ant.kwargs["api_key"] == "sk-ant-test"
    assert lm_gem.model == "gemini/gemini-2.5-pro"
    assert lm_gem.kwargs["api_key"] == "AIza-google-fallback"
    assert lm_or.model == "openrouter/anthropic/claude-opus-4-6"
    assert lm_or.kwargs["api_key"] == "sk-or-test"

    # GEMINI_API_KEY ha priorità su GOOGLE_API_KEY quando presente
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-gemini-primary")
    _clear_lm_cache()
    lm_gem_primary = build_dspy_lm(checkpoint="gemini/gemini-2.5-pro", backend="cloud_api")
    assert lm_gem_primary.kwargs["api_key"] == "AIza-gemini-primary"

    # 3. Retrocompatibilità: `backend='openai_compatible'` resta instradato su server locale
    lm_compat = build_dspy_lm(checkpoint="openai/local-vllm", backend="openai_compatible")
    assert lm_compat.model == "openai/local-vllm"
    assert lm_compat.kwargs.get("api_base") == "http://localhost:8001/v1"

    # I modelli di frontiera non attivano fallback verso Ollama locale
    assert get_fallback_dspy_lms(checkpoint="anthropic/claude-opus-4-6", backend="auto") == []


def test_build_dspy_lm_openai_reasoning_guardrail_and_effort(monkeypatch: pytest.MonkeyPatch):
    _clear_lm_cache()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    # Non deve sollevare il ValueError di DSPy 3.4 su temperature=0.2 o max_tokens < 16000
    lm_gpt5 = build_dspy_lm(
        checkpoint="openai/gpt-5.4",
        backend="cloud_api",
        temperature=0.2,
        reasoning_effort="medium",
    )
    lm_o3 = build_dspy_lm(
        checkpoint="openai/o3",
        backend="auto",
        temperature=0.2,
    )
    assert lm_gpt5.model == "openai/gpt-5.4"
    assert lm_gpt5.kwargs.get("temperature") is None
    assert lm_gpt5.kwargs.get("max_completion_tokens", 0) >= 16000
    assert lm_gpt5.kwargs.get("reasoning_effort") == "medium"
    assert lm_o3.kwargs.get("max_completion_tokens", 0) >= 16000

    # Cache key distinta per reasoning_effort diverso
    lm_gpt5_high = build_dspy_lm(
        checkpoint="openai/gpt-5.4",
        backend="cloud_api",
        temperature=0.2,
        reasoning_effort="high",
    )
    assert lm_gpt5_high is not lm_gpt5
    assert lm_gpt5_high.kwargs.get("reasoning_effort") == "high"

    # Modelli reasoning recenti (inclusa famiglia gpt-6.2-astra)
    lm_gpt6 = build_dspy_lm(
        checkpoint="openai/gpt-6.2-astra",
        backend="cloud_api",
        temperature=0.2,
        reasoning_effort="medium",
    )
    assert lm_gpt6.model == "openai/gpt-6.2-astra"
    assert lm_gpt6.kwargs.get("temperature") is None
    assert (
        lm_gpt6.kwargs.get("max_completion_tokens") or lm_gpt6.kwargs.get("max_tokens") or 0
    ) >= 16000
    assert lm_gpt6.kwargs.get("reasoning_effort") == "medium"

    # Anthropic mantiene 16384 anche senza reasoning_effort; gli altri provider non-reasoning usano 4096 / 16384
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-gemini-test")
    lm_claude_default = build_dspy_lm(checkpoint="anthropic/claude-opus-4-6", backend="cloud_api")
    lm_claude_think = build_dspy_lm(
        checkpoint="anthropic/claude-opus-4-6",
        backend="cloud_api",
        reasoning_effort="medium",
    )
    lm_gemini_default = build_dspy_lm(checkpoint="gemini/gemini-2.5-pro", backend="cloud_api")
    assert lm_claude_default.kwargs["max_tokens"] == 16384
    assert lm_claude_default.kwargs["temperature"] == 0.2
    assert lm_claude_think.kwargs["max_tokens"] == 16384
    assert lm_claude_think.kwargs.get("temperature") is None
    assert lm_gemini_default.kwargs["max_tokens"] == 4096


def test_cloud_auth_error_does_not_trip_hf_circuit_breaker(monkeypatch: pytest.MonkeyPatch):
    reset_hf_api_availability()
    _clear_lm_cache()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-invalid")
    retriever = _build_mini_retriever()

    class _AuthFailEngine:
        def complete(self, request):
            raise RuntimeError("401 Unauthorized: invalid x-api-key")

        def stream(self, request):
            return response_to_events(self.complete(request))

        def close(self) -> None:
            pass

    auth_fail_lm = dspy.LM(
        model="anthropic/claude-opus-4-6",
        cache=False,
        engine=_AuthFailEngine(),
    )

    with pytest.raises(Exception, match="401 Unauthorized"):
        fill_mask_rag(
            text="Πλάτων περὶ [....] λέγει",
            checkpoint="anthropic/claude-opus-4-6",
            backend="cloud_api",
            lm=auth_fail_lm,
            retriever=retriever,
            allow_local_fallback=False,
        )

    assert is_hf_api_unavailable() is False


def test_fill_mask_rag_tracks_usage_and_cost():
    retriever = _build_mini_retriever()

    class _UsageMockEngine:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, request) -> Response:
            self.calls += 1
            body = (
                "[[ ## philological_reasoning ## ]]\n"
                "Spazio di 5 lettere compatibile con ψυχῆς nei loci similes.\n\n"
                "[[ ## candidates ## ]]\n"
                '[{"supplement": "ψυχῆς", "confidence": 0.92, "rationale": "Attestato nel passo."}]\n\n'
                "[[ ## completed ## ]]\n"
            )
            return Response(
                id="mock-resp-1",
                model="anthropic/claude-opus-4-6",
                message=Message.assistant([TextPart(body)]),
                finish_reason="stop",
                usage=Usage(input_tokens=120, output_tokens=45, total_tokens=165),
            )

        def stream(self, request):
            return response_to_events(self.complete(request))

        def close(self) -> None:
            pass

    engine = _UsageMockEngine()
    lm = dspy.LM(
        model="anthropic/claude-opus-4-6",
        cache=True,
        engine=engine,
    )
    # Nonce per garantire che la prima chiamata sia sempre un cache miss anche su run ripetute
    run_nonce = f"nonce-{uuid.uuid4().hex[:8]}"

    _, details_live = fill_mask_rag(
        text="Πλάτων περὶ [.....] καὶ ἀληθείας",
        checkpoint="anthropic/claude-opus-4-6",
        backend="cloud_api",
        lm=lm,
        retriever=retriever,
        K=5,
        enable_refinement=False,
        return_details=True,
        allow_local_fallback=False,
        human_feedback=run_nonce,
    )
    usage_live = details_live["usage"]
    assert engine.calls == 1
    assert usage_live["input_tokens"] == 120
    assert usage_live["output_tokens"] == 45
    assert usage_live["total_tokens"] == 165
    assert usage_live["cost_usd"] > 0.0
    assert usage_live["lm_calls"] == 1
    assert usage_live["cache_hits"] == 0

    # Seconda chiamata identica: cache_hit=True da DSPy -> nessuna nuova chiamata engine e costo 0.0
    _, details_cached = fill_mask_rag(
        text="Πλάτων περὶ [.....] καὶ ἀληθείας",
        checkpoint="anthropic/claude-opus-4-6",
        backend="cloud_api",
        lm=lm,
        retriever=retriever,
        K=5,
        enable_refinement=False,
        return_details=True,
        allow_local_fallback=False,
        human_feedback=run_nonce,
    )
    usage_cached = details_cached["usage"]
    assert engine.calls == 1
    assert usage_cached["cache_hits"] == 1
    assert usage_cached["cost_usd"] == 0.0


def test_evaluation_limit_budget_cap_resume_and_cost_report(tmp_path: Path):
    csv_path = tmp_path / "mini_rag_test.csv"
    csv_path.write_text(
        "\n".join(
            [
                "ID,Difficoltà,Provenienza,Frammento Testuale,Supplemento Caretteri,Supplemento Parole,Integrazioni plausibili alternative,Spazio in Lacuna,Fenomeno Paleografici,Grammatica e Sintassi,Attestazione e Luoghi Paralleli,Confronto con il contesto micro e macro della fonte,Motivazione Principale per la scelta",
                'gs-1,1,PHerc. 1020 Col. 1,"Πλάτων περὶ *....* λέγει",ψυχη,ψυχῆ,,,,"sostantivo",TLG,contesto,"spazio, grammatica"',
                'gs-2,1,PHerc. 1020 Col. 2,"τοῦτο *...* ἀληθές",γαρ,γὰρ,,,,"particella",TLG,contesto,"grammatica"',
                'gs-3,2,PHerc. 1032 Col. 3,"καὶ *...* λόγον",τον,τὸν,,,,"articolo",TLG,contesto,"sintassi"',
            ]
        ),
        encoding="utf-8",
    )

    manifest_path = tmp_path / "subset.json"
    ckpt_dir = tmp_path / "checkpoints"
    retriever = _build_mini_retriever()
    calls: list[tuple[str, int]] = []

    def _fake_fill_mask_rag(**kwargs):
        calls.append((kwargs["checkpoint"], int(kwargs["top_k_passages"])))
        txt = kwargs["text"]
        if "Πλάτων" in txt:
            supp = "ψυχη"
        elif "ἀληθές" in txt:
            supp = "γαρ"
        else:
            supp = "τον"
        details = {
            "philological_reasoning": "Analisi sintetica di test.",
            "retrieved_passages": ["[tlg | test] Πλάτων περὶ ψυχῆς."] if kwargs["top_k_passages"] > 0 else [],
            "candidate_attestations": {},
            "word_prefix": "",
            "word_suffix": "",
            "effective_backend": "cloud_api",
            "effective_model": kwargs["checkpoint"],
            "fallback_triggered": False,
            "latency_ms": 120.0,
            "usage": {
                "input_tokens": 500,
                "output_tokens": 100,
                "total_tokens": 600,
                "cost_usd": 0.05,
                "lm_calls": 1,
                "cache_hits": 0,
            },
        }
        return [(supp, 0.95)], details

    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_fake_fill_mask_rag):
        # 1. Verifica `--limit=2` senza sovrascrivere il manifest da 3 casi
        limited_report = evaluate_models_on_rag_test_dataset(
            csv_path=csv_path,
            models=["anthropic/claude-opus-4-6"],
            backend="cloud_api",
            retriever=retriever,
            subset_size=3,
            subset_manifest_path=manifest_path,
            audit_md_path=tmp_path / "audit.md",
            checkpoint_dir=tmp_path / "ckpts_limit",
            include_no_rag=False,
            limit=2,
        )
        assert limited_report["subset_summary"]["actual_size"] == 2
        assert len(json.loads(manifest_path.read_text(encoding="utf-8"))["cases"]) == 3

        # 2. Verifica cap di budget: 1 solo caso eseguito (costo 0.05 >= 0.04) e stop sicuro
        capped_report = evaluate_models_on_rag_test_dataset(
            csv_path=csv_path,
            models=["anthropic/claude-opus-4-6"],
            backend="cloud_api",
            retriever=retriever,
            subset_size=3,
            subset_manifest_path=manifest_path,
            audit_md_path=tmp_path / "audit.md",
            checkpoint_dir=ckpt_dir,
            include_no_rag=False,
            max_cost_usd=0.04,
            workers=1,
        )
        assert capped_report["budget_stopped"] is True
        assert capped_report["run_spent_usd"] == pytest.approx(0.05, rel=1e-4)
        model_overall = capped_report["models"]["anthropic/claude-opus-4-6"]["modes"]["with_rag"]["overall"]
        assert model_overall["num_completed"] == 1.0
        assert model_overall["num_errors"] == 2.0

        # 3. Ripresa senza cap: esegue solo i 2 casi residui (il 1° è già in checkpoint JSONL)
        calls.clear()
        full_report = evaluate_models_on_rag_test_dataset(
            csv_path=csv_path,
            models=["anthropic/claude-opus-4-6"],
            backend="cloud_api",
            retriever=retriever,
            subset_size=3,
            subset_manifest_path=manifest_path,
            audit_md_path=tmp_path / "audit.md",
            checkpoint_dir=ckpt_dir,
            include_no_rag=False,
            resume=True,
            workers=1,
        )
        assert len(calls) == 2
        full_overall = full_report["models"]["anthropic/claude-opus-4-6"]["modes"]["with_rag"]["overall"]
        assert full_overall["num_completed"] == 3.0
        assert full_overall["total_cost_usd"] == pytest.approx(0.15, rel=1e-4)
        assert full_overall["cost_per_100_cases_usd"] == pytest.approx(5.0, rel=1e-4)
        assert full_overall["total_input_tokens"] == 1500.0
        assert full_overall["total_output_tokens"] == 300.0

    md = format_rag_test_evaluation_markdown(full_report)
    assert "## 8. Efficienza, Token e Costi API" in md
    assert "$0.1500" in md

    # Retrocompatibilità su record JSONL storici privi dei nuovi campi di costo/token
    legacy_bucket = _compute_rag_test_bucket_metrics(
        [
            {
                "case_id": "legacy-1",
                "preds": ["ψυχη"],
                "gold_targets": ["ψυχη"],
                "alternatives": [],
                "gap_length_dots": 4,
                "latency_ms": 50.0,
                "error": None,
            }
        ]
    )
    assert legacy_bucket["total_cost_usd"] == 0.0
    assert legacy_bucket["total_tokens"] == 0.0


def test_api_supported_rag_lms_opt_in_frontier_and_model_schema(monkeypatch: pytest.MonkeyPatch):
    # Senza chiavi nel .env server-side, i preset frontier restano nascosti (Thin-Client)
    for env_name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(env_name, raising=False)

    base_ids = {m["id"] for m in get_supported_rag_lms()}
    assert "anthropic/claude-opus-5-5" not in base_ids
    assert "openai/gpt-6.2-astra" not in base_ids
    assert "gemini/gemini-4-neon" not in base_ids

    # Con chiavi configurate, compaiono solo i provider attivi senza esporre chiavi o nomi env
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-test")

    client = TestClient(app)
    resp = client.get("/models/rag/supported-lms")
    assert resp.status_code == 200
    payload = resp.json()["models"]
    ids = {m["id"] for m in payload}
    assert "anthropic/claude-opus-5-5" in ids
    assert "gemini/gemini-4-neon" in ids
    assert "openai/gpt-6.2-astra" not in ids
    for item in payload:
        assert "required_env_vars" not in item

    rag_model = RAGModel(CHECKPOINT="openai/gpt-6.2-astra", BACKEND="cloud_api", TYPE="RAG")
    assert rag_model.BACKEND == "cloud_api"


def test_plot_rag_evaluation_with_frontier_upper_bound_and_fig8(tmp_path: Path):
    def _model_block(top1: float, lat_ms: float, cost_100: float) -> dict:
        def _bucket(val: float) -> dict:
            return {
                "num_cases": 10.0,
                "num_completed": 10.0,
                "top1": val,
                "top5": min(100.0, val + 15.0),
                "top10": min(100.0, val + 20.0),
                "top20": min(100.0, val + 25.0),
                "plausible_top1": min(100.0, val + 3.0),
                "plausible_top5": min(100.0, val + 18.0),
                "plausible_top10": min(100.0, val + 22.0),
                "plausible_top20": min(100.0, val + 27.0),
                "mrr": min(100.0, val + 7.0),
                "char_accuracy": min(100.0, val + 10.0),
                "mean_latency_ms": lat_ms,
                "cost_per_100_cases_usd": cost_100,
                "total_cost_usd": cost_100 / 10.0,
            }

        def _strat(val: float) -> dict:
            return {
                "overall": _bucket(val),
                "by_difficulty": {"1": _bucket(val + 15), "2": _bucket(val), "3": _bucket(max(0.0, val - 10))},
                "by_word_structure": {"single_word": _bucket(val + 8), "multi_word": _bucket(max(0.0, val - 15))},
                "by_papyrus": {"PHerc. 1032": _bucket(val)},
            }

        return {
            "modes": {
                "no_rag": _strat(top1),
                "with_rag": _strat(top1 + 18.0),
            },
            "corpus_attestation_analysis": {
                "attested": {"no_rag": _bucket(top1 + 5), "with_rag": _bucket(top1 + 25)},
                "unattested": {"no_rag": _bucket(max(0.0, top1 - 5)), "with_rag": _bucket(max(0.0, top1 - 2))},
            },
        }

    base_json = tmp_path / "base.json"
    frontier_json = tmp_path / "frontier.json"
    base_json.write_text(
        json.dumps(
            {
                "dataset": "rag-test-dataset.csv",
                "subset_summary": {"actual_size": 250},
                "models": {
                    "CNR-ILC/gs-GreBerta": _model_block(22.0, lat_ms=180.0, cost_100=0.0),
                    "Qwen/Qwen2.5-72B-Instruct": _model_block(21.0, lat_ms=2100.0, cost_100=0.0),
                },
            }
        ),
        encoding="utf-8",
    )
    frontier_json.write_text(
        json.dumps(
            {
                "dataset": "rag-test-dataset.csv",
                "subset_summary": {"actual_size": 250},
                "models": {
                    "anthropic/claude-opus-4-6": _model_block(34.0, lat_ms=3200.0, cost_100=4.5),
                    "openai/gpt-5.4": _model_block(33.0, lat_ms=2800.0, cost_100=3.1),
                },
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "plots"
    generated = generate_all_rag_plots(
        input_paths=[base_json, frontier_json],
        output_dir=out_dir,
        formats=("png", "svg"),
        dpi=100,
    )
    names = {p.name for p in generated}
    assert "fig1_overall_rag_impact.png" in names
    assert "fig8a_accuracy_vs_latency.png" in names
    assert "fig8a_accuracy_vs_latency.svg" in names
    assert "fig8b_accuracy_vs_cost.png" in names
    assert "fig8b_accuracy_vs_cost.svg" in names
    for p in generated:
        assert p.is_file() and p.stat().st_size > 0


def test_estimate_fallback_token_cost_usd_openrouter_rates():
    from models.rag.lm import estimate_fallback_token_cost_usd

    qwen_cost = estimate_fallback_token_cost_usd("huggingface/Qwen/Qwen2.5-72B-Instruct", 1_000_000, 1_000_000)
    assert qwen_cost == pytest.approx(0.76, rel=1e-6)
    llama_cost = estimate_fallback_token_cost_usd("meta-llama/Llama-3.3-70B-Instruct", 1_000_000, 1_000_000)
    assert llama_cost == pytest.approx(1.38, rel=1e-6)
    assert estimate_fallback_token_cost_usd("unknown/model", 1000, 500) == 0.0
    assert estimate_fallback_token_cost_usd("Qwen/Qwen2.5-72B-Instruct", 0, 0) == 0.0


def test_signatures_json_schema_has_no_anthropic_unsupported_min_max():
    from models.rag.signatures import CorpusAttestation, GreekCandidate

    schema_str = json.dumps(GreekCandidate.model_json_schema())
    assert '"minimum"' not in schema_str
    assert '"maximum"' not in schema_str

    assert CorpusAttestation(doc_freq=0).doc_freq == 1
    assert CorpusAttestation(doc_freq=5).doc_freq == 5
    assert GreekCandidate(supplement="αν", confidence=1.5).confidence == 1.0
    assert GreekCandidate(supplement="αν", confidence=-0.2).confidence == 0.0
    assert GreekCandidate(supplement="αν", confidence=0.72).confidence == 0.72


def test_evaluation_aborts_immediately_on_fatal_provider_error(tmp_path: Path):
    csv_path = tmp_path / "mini_fatal_test.csv"
    csv_path.write_text(
        "\n".join(
            [
                "ID,Difficoltà,Provenienza,Frammento Testuale,Supplemento Caretteri,Supplemento Parole,Integrazioni plausibili alternative,Spazio in Lacuna,Fenomeni Paleografici,Grammatica e Sintassi,Attestazione e Luoghi Paralleli,Confronto con il contesto micro e macro della fonte,Motivazione Principale per la scelta",
                'gs-1,1,PHerc. 1020 Col. 1,"Πλάτων περὶ *....* λέγει",ψυχη,ψυχῆ,,,,"sostantivo",TLG,contesto,"spazio"',
                'gs-2,1,PHerc. 1020 Col. 2,"τοῦτο *...* ἀληθές",γαρ,γὰρ,,,,"particella",TLG,contesto,"grammatica"',
                'gs-3,2,PHerc. 1032 Col. 3,"καὶ *...* λόγον",τον,τὸν,,,,"articolo",TLG,contesto,"sintassi"',
                'gs-4,2,PHerc. 1032 Col. 4,"ἐν *...* βιβλίῳ",τω,τῷ,,,,"articolo",TLG,contesto,"spazio"',
                'gs-5,2,PHerc. 1004 Col. 1,"εἰς *...* πόλιν",την,τὴν,,,,"articolo",TLG,contesto,"sintassi"',
            ]
        ),
        encoding="utf-8",
    )
    retriever = _build_mini_retriever()

    # 1. Sequential mode: LMAuthError aborts after call #1 and skips remaining cases + with_rag
    seq_calls: list[str] = []

    def _raise_auth(**kwargs):
        seq_calls.append(kwargs["text"])
        raise RuntimeError(
            'LMAuthError: [anthropic/claude-opus-5-5] model: "claude-opus-5-5" is suspended for this organization until 2026-12-08T03:25:04Z.'
        )

    seq_ckpt = tmp_path / "ckpts_seq"
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_raise_auth):
        seq_report = evaluate_models_on_rag_test_dataset(
            csv_path=csv_path,
            models=["anthropic/claude-opus-5-5"],
            backend="cloud_api",
            retriever=retriever,
            subset_size=5,
            subset_manifest_path=tmp_path / "subset_seq.json",
            audit_md_path=tmp_path / "audit_seq.md",
            checkpoint_dir=seq_ckpt,
            include_no_rag=True,
            workers=1,
        )

    assert len(seq_calls) == 1
    model_seq = seq_report["models"]["anthropic/claude-opus-5-5"]
    assert model_seq["modes"]["no_rag"]["overall"]["num_completed"] == 0.0
    assert model_seq["modes"]["no_rag"]["overall"]["num_errors"] == 5.0
    assert model_seq["modes"]["with_rag"]["overall"]["num_completed"] == 0.0
    assert model_seq["modes"]["with_rag"]["overall"]["num_errors"] == 5.0
    assert len(model_seq["case_records"]) == 5
    assert all("Skipped (provider_fatal:" in str(rec.get("error") or "") for rec in model_seq["case_records"])
    assert list(seq_ckpt.glob("*.jsonl")) == []

    # 2. Parallel mode (workers=2): LMBillingError stops after initial window without submitting cases 3..5 or with_rag
    par_calls: list[str] = []

    def _raise_billing(**kwargs):
        par_calls.append(kwargs["text"])
        raise RuntimeError("LMBillingError: [openai/gpt-6.2-astra] You have no credits remaining.")

    par_ckpt = tmp_path / "ckpts_par"
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_raise_billing):
        par_report = evaluate_models_on_rag_test_dataset(
            csv_path=csv_path,
            models=["openai/gpt-6.2-astra"],
            backend="cloud_api",
            retriever=retriever,
            subset_size=5,
            subset_manifest_path=tmp_path / "subset_par.json",
            audit_md_path=tmp_path / "audit_par.md",
            checkpoint_dir=par_ckpt,
            include_no_rag=True,
            workers=2,
        )

    assert 1 <= len(par_calls) <= 2
    model_par = par_report["models"]["openai/gpt-6.2-astra"]
    assert model_par["modes"]["no_rag"]["overall"]["num_completed"] == 0.0
    assert model_par["modes"]["no_rag"]["overall"]["num_errors"] == 5.0
    assert model_par["modes"]["with_rag"]["overall"]["num_completed"] == 0.0
    assert model_par["modes"]["with_rag"]["overall"]["num_errors"] == 5.0
    assert list(par_ckpt.glob("*.jsonl")) == []


def test_prompt_profiles_and_no_cot_triggers():
    from models.rag.icl import adapt_demos_for_prompt_profile
    from models.rag.signatures import (
        EditorialGreekCandidate,
        GreekEditorialInfillingSignature,
        GreekInfillingOnlySignature,
        InfillingOnlyCandidate,
        resolve_prompt_profile,
    )

    # 1. Verifica assenza totale di trigger CoT / reasoning nello schema e docstring editorial
    editorial_blob = " ".join(
        [
            GreekEditorialInfillingSignature.__doc__ or "",
            *GreekEditorialInfillingSignature.output_fields.keys(),
            *(f.json_schema_extra.get("desc", "") for f in GreekEditorialInfillingSignature.fields.values() if isinstance(f.json_schema_extra, dict)),
            json.dumps(EditorialGreekCandidate.model_json_schema(), ensure_ascii=False),
        ]
    ).lower()
    for forbidden in ("cot", "macro cot", "micro cot", "philological_reasoning", "ragionamento", "chain-of-thought", '"minimum"', '"maximum"'):
        assert forbidden not in editorial_blob

    # 2. Infilling-only espone il solo campo candidates
    assert list(GreekInfillingOnlySignature.output_fields.keys()) == ["candidates"]
    only_schema = json.dumps(InfillingOnlyCandidate.model_json_schema())
    assert '"minimum"' not in only_schema
    assert '"maximum"' not in only_schema

    # 3. Risoluzione parametrica prompt_profile + generate_cot (--no-cot)
    assert resolve_prompt_profile(None, None) == "default"
    assert resolve_prompt_profile("default", False) == "infilling_only"
    assert resolve_prompt_profile("infilling_only", False) == "infilling_only"
    assert resolve_prompt_profile("editorial", None) == "editorial"
    with pytest.raises(ValueError, match="incompatibili"):
        resolve_prompt_profile("editorial", False)
    with pytest.raises(ValueError, match="incompatibili"):
        resolve_prompt_profile("infilling_only", True)

    # 4. Adattamento puro (senza mutazione) dei demos ICL
    canonical_demos = [
        {
            "context_with_gap": "Πλάτων περὶ [....] λέγει",
            "text_category": "Filosofia (phil.)",
            "gap_constraints": "4 lettere",
            "retrieved_passages": [],
            "num_candidates": 2,
            "philological_reasoning": "Nota continua sulle 7 dimensioni.",
            "candidates": [
                {"supplement": "ψυχῆς", "confidence": 0.9, "rationale": "Forma attestata.", "attestations": []},
            ],
        }
    ]
    ed_demos = adapt_demos_for_prompt_profile(canonical_demos, "editorial")
    only_demos = adapt_demos_for_prompt_profile(canonical_demos, "infilling_only")
    assert "philological_reasoning" in canonical_demos[0]
    assert "philological_reasoning" not in ed_demos[0]
    assert ed_demos[0]["editorial_note"] == "Nota continua sulle 7 dimensioni."
    assert ed_demos[0]["candidates"][0]["justification"] == "Forma attestata."
    assert "rationale" not in ed_demos[0]["candidates"][0]
    assert "editorial_note" not in only_demos[0]
    assert "philological_reasoning" not in only_demos[0]
    assert set(only_demos[0]["candidates"][0].keys()) == {"supplement", "confidence"}

    # 5. End-to-end fill_mask_rag con profili `editorial` e `infilling_only`
    retriever = _build_mini_retriever()

    class _ProfileMockEngine:
        def complete(self, request) -> Response:
            prompt_blob = str(request.messages)
            if "editorial_note" in prompt_blob:
                body = (
                    "[[ ## editorial_note ## ]]\n"
                    "Spazio di 5 lettere compatibile con ψυχῆς nei loci similes.\n\n"
                    "[[ ## candidates ## ]]\n"
                    '[{"supplement": "ψυχῆς", "confidence": 0.91, "justification": "Genitivo retto da περὶ."}]\n\n'
                    "[[ ## completed ## ]]\n"
                )
            else:
                body = (
                    "[[ ## candidates ## ]]\n"
                    '[{"supplement": "ψυχῆς", "confidence": 0.93}]\n\n'
                    "[[ ## completed ## ]]\n"
                )
            return Response(
                id="mock-prof-1",
                model="anthropic/claude-opus-5-5",
                message=Message.assistant([TextPart(body)]),
                finish_reason="stop",
                usage=Usage(input_tokens=100, output_tokens=30, total_tokens=130),
            )

        def stream(self, request):
            return response_to_events(self.complete(request))

        def close(self) -> None:
            pass

    lm = dspy.LM(model="anthropic/claude-opus-5-5", cache=False, engine=_ProfileMockEngine())
    preds_ed, det_ed = fill_mask_rag(
        text="Πλάτων περὶ [.....] καὶ ἀληθείας",
        checkpoint="anthropic/claude-opus-5-5",
        backend="cloud_api",
        lm=lm,
        retriever=retriever,
        demos=canonical_demos,
        prompt_profile="editorial",
        return_details=True,
        allow_local_fallback=False,
    )
    assert preds_ed[0][0] == "ψυχησ"
    assert det_ed["prompt_profile"] == "editorial"
    assert "Spazio di 5 lettere" in det_ed["philological_reasoning"]
    assert "Genitivo retto da περὶ" in det_ed["candidate_rationales"]["ψυχησ"]

    preds_no_cot, det_no_cot = fill_mask_rag(
        text="Πλάτων περὶ [.....] καὶ ἀληθείας",
        checkpoint="anthropic/claude-opus-5-5",
        backend="cloud_api",
        lm=lm,
        retriever=retriever,
        demos=canonical_demos,
        generate_cot=False,
        return_details=True,
        allow_local_fallback=False,
    )
    assert preds_no_cot[0][0] == "ψυχησ"
    assert det_no_cot["prompt_profile"] == "infilling_only"
    assert "Spazio di 5 lettere" not in det_no_cot["philological_reasoning"]

    preds_no_cot_nr, det_no_cot_nr = fill_mask_rag(
        text="Πλάτων περὶ [.....] καὶ ἀληθείας",
        checkpoint="anthropic/claude-opus-5-5",
        backend="cloud_api",
        lm=lm,
        retriever=None,
        use_default_retriever=False,
        top_k_passages=0,
        demos=canonical_demos,
        generate_cot=False,
        return_details=True,
        allow_local_fallback=False,
    )
    assert preds_no_cot_nr[0][0] == "ψυχησ"
    assert det_no_cot_nr["philological_reasoning"] == ""


def test_safe_chat_adapter_blocks_json_fallback_on_refusal_and_truncation():
    from models.rag.lm import LMRefusalError, LMTruncatedOutputError

    retriever = _build_mini_retriever()

    class _RefusalEngine:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, request) -> Response:
            self.calls += 1
            return Response(
                id="msg_refusal_1",
                model="claude-opus-5-5",
                message=Message.assistant([TextPart("")]),
                finish_reason="content_filter",
                usage=Usage(input_tokens=8000, output_tokens=90, total_tokens=8090, reasoning_tokens=90),
                provider_data={
                    "stop_reason": "refusal",
                    "stop_details": {
                        "type": "refusal",
                        "category": "reasoning_extraction",
                        "explanation": "Blocked by policy.",
                    },
                },
            )

        def stream(self, request):
            return response_to_events(self.complete(request))

        def close(self) -> None:
            pass

    ref_engine = _RefusalEngine()
    ref_lm = dspy.LM(model="anthropic/claude-opus-5-5", cache=False, engine=ref_engine)
    with pytest.raises(LMRefusalError) as exc_info:
        fill_mask_rag(
            text="Πλάτων περὶ [.....] καὶ ἀληθείας",
            checkpoint="anthropic/claude-opus-5-5",
            backend="cloud_api",
            lm=ref_lm,
            retriever=retriever,
            allow_local_fallback=False,
        )
    assert ref_engine.calls == 1
    assert exc_info.value.category == "reasoning_extraction"
    assert exc_info.value.request_id == "msg_refusal_1"
    assert getattr(exc_info.value, "_gs_usage_summary")["input_tokens"] == 8000

    class _TruncatedEngine:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, request) -> Response:
            self.calls += 1
            return Response(
                id="msg_trunc_1",
                model="claude-opus-5-5",
                message=Message.assistant([TextPart("[[ ## philological_reasoning ## ]]\nTesto troncato")]),
                finish_reason="length",
                usage=Usage(input_tokens=4000, output_tokens=4096, total_tokens=8096),
                provider_data={"stop_reason": "max_tokens"},
            )

        def stream(self, request):
            return response_to_events(self.complete(request))

        def close(self) -> None:
            pass

    trunc_engine = _TruncatedEngine()
    trunc_lm = dspy.LM(model="anthropic/claude-opus-5-5", cache=False, max_tokens=4096, engine=trunc_engine)
    with pytest.raises(LMTruncatedOutputError) as trunc_info:
        fill_mask_rag(
            text="Πλάτων περὶ [.....] καὶ ἀληθείας",
            checkpoint="anthropic/claude-opus-5-5",
            backend="cloud_api",
            lm=trunc_lm,
            retriever=retriever,
            allow_local_fallback=False,
        )
    assert trunc_engine.calls == 1
    assert trunc_info.value.output_tokens == 4096
    assert trunc_info.value.max_tokens == 4096


def test_evaluation_refusal_circuit_breaker_and_error_cost_budget(tmp_path: Path):
    from models.rag.lm import LMRefusalError

    csv_path = tmp_path / "mini_refusal_test.csv"
    csv_path.write_text(
        "\n".join(
            [
                "ID,Difficoltà,Provenienza,Frammento Testuale,Supplemento Caretteri,Supplemento Parole,Integrazioni plausibili alternative,Spazio in Lacuna,Fenomeni Paleografici,Grammatica e Sintassi,Attestazione e Luoghi Paralleli,Confronto con il contesto micro e macro della fonte,Motivazione Principale per la scelta",
                'gs-1,1,PHerc. 1020 Col. 1,"Πλάτων περὶ *....* λέγει",ψυχη,ψυχῆ,,,,"sostantivo",TLG,contesto,"spazio"',
                'gs-2,1,PHerc. 1020 Col. 2,"τοῦτο *...* ἀληθές",γαρ,γὰρ,,,,"particella",TLG,contesto,"grammatica"',
                'gs-3,2,PHerc. 1032 Col. 3,"καὶ *...* λόγον",τον,τὸν,,,,"articolo",TLG,contesto,"sintassi"',
                'gs-4,2,PHerc. 1032 Col. 4,"ἐν *...* βιβλίῳ",τω,τῷ,,,,"articolo",TLG,contesto,"spazio"',
                'gs-5,2,PHerc. 1004 Col. 1,"εἰς *...* πόλιν",την,τὴν,,,,"articolo",TLG,contesto,"sintassi"',
            ]
        ),
        encoding="utf-8",
    )
    retriever = _build_mini_retriever()
    calls: list[str] = []

    def _raise_refusal(**kwargs):
        calls.append(kwargs["text"])
        err = LMRefusalError(
            "Provider refusal (reasoning_extraction)",
            category="reasoning_extraction",
            request_id=f"msg_{len(calls)}",
        )
        setattr(
            err,
            "_gs_usage_summary",
            {
                "input_tokens": 8000,
                "output_tokens": 100,
                "total_tokens": 8100,
                "cost_usd": 0.25,
                "lm_calls": 1,
                "cache_hits": 0,
            },
        )
        raise err

    ckpt_dir = tmp_path / "ckpts_refusal"
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_raise_refusal):
        report = evaluate_models_on_rag_test_dataset(
            csv_path=csv_path,
            models=["anthropic/claude-opus-5-5"],
            backend="cloud_api",
            retriever=retriever,
            subset_size=5,
            subset_manifest_path=tmp_path / "subset_ref.json",
            audit_md_path=tmp_path / "audit_ref.md",
            checkpoint_dir=ckpt_dir,
            include_no_rag=True,
            workers=1,
            max_cost_usd=10.0,
            max_consecutive_refusals=2,
            prompt_profile="editorial",
        )

    assert len(calls) == 2
    assert report["run_spent_usd"] == pytest.approx(0.50)
    assert report["prompt_profile"] == "editorial"
    assert list(ckpt_dir.glob("*.jsonl")) == []
    m_res = report["models"]["anthropic/claude-opus-5-5"]
    assert m_res["modes"]["no_rag"]["overall"]["num_completed"] == 0.0
    assert m_res["modes"]["with_rag"]["overall"]["num_completed"] == 0.0


def test_evaluation_does_not_persist_empty_preds_and_fixes_partial_delta(tmp_path: Path):
    csv_path = tmp_path / "mini_empty_preds.csv"
    csv_path.write_text(
        "\n".join(
            [
                "ID,Difficoltà,Provenienza,Frammento Testuale,Supplemento Caretteri,Supplemento Parole,Integrazioni plausibili alternative,Spazio in Lacuna,Fenomeni Paleografici,Grammatica e Sintassi,Attestazione e Luoghi Paralleli,Confronto con il contesto micro e macro della fonte,Motivazione Principale per la scelta",
                'gs-1,1,PHerc. 1020 Col. 1,"Πλάτων περὶ *....* λέγει",ψυχη,ψυχῆ,,,,"sostantivo",TLG,contesto,"spazio"',
                'gs-2,1,PHerc. 1020 Col. 2,"τοῦτο *...* ἀληθές",γαρ,γὰρ,,,,"particella",TLG,contesto,"grammatica"',
            ]
        ),
        encoding="utf-8",
    )
    retriever = _build_mini_retriever()

    def _empty_on_second(**kwargs):
        if "τοῦτο" in kwargs["text"]:
            return ([], {"retrieved_passages": [], "candidate_attestations": {}, "usage": {"lm_calls": 1}})
        return (
            [("ψυχης", 0.9)],
            {"retrieved_passages": [], "candidate_attestations": {}, "usage": {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60, "cost_usd": 0.01, "lm_calls": 1, "cache_hits": 0}},
        )

    ckpt_dir = tmp_path / "ckpts_empty"
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_empty_on_second):
        report = evaluate_models_on_rag_test_dataset(
            csv_path=csv_path,
            models=["anthropic/claude-opus-5-5"],
            backend="cloud_api",
            retriever=retriever,
            subset_size=2,
            subset_manifest_path=tmp_path / "subset_empty.json",
            audit_md_path=tmp_path / "audit_empty.md",
            checkpoint_dir=ckpt_dir,
            include_no_rag=True,
            workers=1,
        )

    no_rag_lines = (ckpt_dir / "anthropic_claude-opus-5-5__no_rag.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(no_rag_lines) == 1
    assert json.loads(no_rag_lines[0])["case_id"] == "gs-1"

    md = format_rag_test_evaluation_markdown(report)
    assert "| `anthropic/claude-opus-5-5` | *Delta ($\\Delta$ RAG)* | 1 |" in md


def test_lm15_wire_logger_records_anthropic_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from dspy.lm15 import ThinkingPart
    from models.rag.llm_logging import DSPyLM15WireLogger, load_llm_wire_records, reset_llm_logging_for_tests

    wire_file = tmp_path / "llm_wire_calls.jsonl"
    monkeypatch.setenv("RAG_LLM_WIRE_LOG_FILE", str(wire_file))
    monkeypatch.setenv("RAG_LLM_WIRE_LOG_ENABLED", "true")
    monkeypatch.setenv("RAG_LLM_LOG_DEST", "stdout")
    reset_llm_logging_for_tests()

    class _NativeMockEngine:
        def complete(self, request) -> Response:
            return Response(
                id="msg_011WireTest",
                model="claude-opus-5-5",
                message=Message.assistant([ThinkingPart("step"), TextPart("risposta finale")]),
                finish_reason="stop",
                usage=Usage(input_tokens=321, output_tokens=77, total_tokens=398, reasoning_tokens=42),
                provider_data={"stop_reason": "end_turn", "stop_details": None},
            )

        def stream(self, request):
            return response_to_events(self.complete(request))

        def close(self) -> None:
            pass

    lm = dspy.LM(model="anthropic/claude-opus-5-5", cache=False, max_tokens=16384, engine=_NativeMockEngine())
    wire_logger = DSPyLM15WireLogger(log_path=wire_file)
    with dspy.context(callbacks=[wire_logger]):
        out = lm("test")
    assert out == [{"text": "risposta finale", "reasoning_content": "step"}]

    recs = load_llm_wire_records(log_path=wire_file, provider="anthropic")
    assert len(recs) == 1
    rec = recs[0]
    assert rec["provider_request_id"] == "msg_011WireTest"
    assert rec["finish_reason"] == "stop"
    assert rec["stop_reason"] == "end_turn"
    assert rec["usage"]["input_tokens"] == 321
    assert rec["usage"]["output_tokens"] == 77
    assert rec["usage"]["reasoning_tokens"] == 42
    assert rec["raw_response_text"] == "risposta finale"
    reset_llm_logging_for_tests()


def test_anthropic_max_tokens_preserved_when_reasoning_none(monkeypatch: pytest.MonkeyPatch):
    from models.rag.lm import resolve_cloud_lm_kwargs

    monkeypatch.delenv("RAG_CLOUD_MAX_TOKENS", raising=False)
    monkeypatch.delenv("RAG_REASONING_EFFORT", raising=False)
    eff_temp, eff_max, extra, norm = resolve_cloud_lm_kwargs(
        "anthropic",
        "claude-opus-5-5",
        temperature=0.2,
        max_tokens=None,
        reasoning_effort="none",
    )
    assert eff_max == 16384
    # Claude 5+ depreca esplicitamente `temperature` nell'API Anthropic anche senza thinking
    assert eff_temp is None
    assert extra == {}
    assert norm == "none"

    eff_temp_4, eff_max_4, extra_4, norm_4 = resolve_cloud_lm_kwargs(
        "anthropic",
        "claude-opus-4-6",
        temperature=0.2,
        max_tokens=None,
        reasoning_effort="none",
    )
    assert eff_max_4 == 16384
    assert eff_temp_4 == 0.2
    assert extra_4 == {}
    assert norm_4 == "none"


def test_infilling_only_signature_has_7_dimensions_without_cot_triggers():
    from models.rag.signatures import GreekInfillingOnlySignature, InfillingOnlyCandidate

    doc = (GreekInfillingOnlySignature.__doc__ or "").lower()
    # Copre i 7 assi filologici per guidare il reasoning interno senza attivare classificatori CoT
    for expected_cue in (
        "spaziale",
        "paleografico-testuali",
        "grammaticale",
        "attestazioni",
        "micro-contesto",
        "integrazioni plausibili",
        "motivazione",
    ):
        assert expected_cue in doc

    blob = " ".join(
        [
            doc,
            *GreekInfillingOnlySignature.output_fields.keys(),
            *(
                f.json_schema_extra.get("desc", "")
                for f in GreekInfillingOnlySignature.fields.values()
                if isinstance(f.json_schema_extra, dict)
            ),
            json.dumps(InfillingOnlyCandidate.model_json_schema(), ensure_ascii=False),
        ]
    ).lower()
    for forbidden in (
        "cot",
        "macro cot",
        "micro cot",
        "philological_reasoning",
        "ragionamento",
        "chain-of-thought",
        '"minimum"',
        '"maximum"',
    ):
        assert forbidden not in blob
    assert list(GreekInfillingOnlySignature.output_fields.keys()) == ["candidates"]


def test_frontier_defaults_and_env_overrides_for_cot_effort_and_cache(
    monkeypatch: pytest.MonkeyPatch,
):
    from models.rag.lm import (
        is_frontier_execution,
        resolve_dspy_cache_enabled,
        resolve_frontier_reasoning_effort,
    )
    from models.rag.signatures import resolve_prompt_profile

    _clear_lm_cache()
    for env_name in (
        "RAG_API_BASE",
        "RAG_REASONING_EFFORT",
        "RAG_FRONTIER_REASONING_EFFORT",
        "RAG_FRONTIER_PROMPT_PROFILE",
        "RAG_FRONTIER_GENERATE_COT",
        "RAG_DSPY_CACHE",
    ):
        monkeypatch.delenv(env_name, raising=False)

    # 1. Rilevamento esecuzione frontier vs open/local
    assert is_frontier_execution("anthropic/claude-opus-5-5", "auto") is True
    assert is_frontier_execution("openai/gpt-6.2-astra", "cloud_api") is True
    assert is_frontier_execution("openai/local-vllm", "openai_compatible") is False
    assert is_frontier_execution("Qwen/Qwen2.5-72B-Instruct", "auto") is False
    monkeypatch.setenv("RAG_API_BASE", "http://localhost:8001/v1")
    assert is_frontier_execution("openai/local-vllm", "auto") is False
    monkeypatch.delenv("RAG_API_BASE", raising=False)

    # 2. Default frontier CoT='infilling_only', open='default', più override env ed espliciti
    assert resolve_prompt_profile(None, None, is_frontier=False) == "default"
    assert resolve_prompt_profile(None, None, is_frontier=True) == "infilling_only"
    assert resolve_prompt_profile(None, True, is_frontier=True) == "default"
    assert resolve_prompt_profile("default", None, is_frontier=True) == "default"
    assert resolve_prompt_profile("editorial", None, is_frontier=True) == "editorial"

    monkeypatch.setenv("RAG_FRONTIER_GENERATE_COT", "true")
    assert resolve_prompt_profile(None, None, is_frontier=True) == "default"
    monkeypatch.delenv("RAG_FRONTIER_GENERATE_COT", raising=False)
    monkeypatch.setenv("RAG_FRONTIER_PROMPT_PROFILE", "editorial")
    assert resolve_prompt_profile(None, None, is_frontier=True) == "editorial"
    monkeypatch.delenv("RAG_FRONTIER_PROMPT_PROFILE", raising=False)

    # 3. Default frontier reasoning_effort='medium', non-frontier=None, più override env/espliciti
    assert resolve_frontier_reasoning_effort("anthropic/claude-opus-5-5", "auto") == "medium"
    assert resolve_frontier_reasoning_effort("Qwen/Qwen2.5-72B-Instruct", "auto") is None
    assert resolve_frontier_reasoning_effort("anthropic/claude-opus-5-5", "cloud_api", "none") == "none"
    monkeypatch.setenv("RAG_FRONTIER_REASONING_EFFORT", "high")
    assert resolve_frontier_reasoning_effort("openai/gpt-6.2-astra", "cloud_api") == "high"
    monkeypatch.setenv("RAG_REASONING_EFFORT", "low")
    assert resolve_frontier_reasoning_effort("openai/gpt-6.2-astra", "cloud_api") == "low"
    monkeypatch.delenv("RAG_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("RAG_FRONTIER_REASONING_EFFORT", raising=False)

    # 4. Cache DSPy parametrica + isolamento cache key in _LM_INSTANCES
    assert resolve_dspy_cache_enabled(None, default=True) is True
    assert resolve_dspy_cache_enabled(None, default=False) is False
    assert resolve_dspy_cache_enabled(False, default=True) is False
    monkeypatch.setenv("RAG_DSPY_CACHE", "false")
    assert resolve_dspy_cache_enabled(None, default=True) is False
    monkeypatch.setenv("RAG_DSPY_CACHE", "true")
    assert resolve_dspy_cache_enabled(None, default=False) is True
    monkeypatch.delenv("RAG_DSPY_CACHE", raising=False)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    lm_cached = build_dspy_lm(
        checkpoint="anthropic/claude-opus-5-5",
        backend="cloud_api",
        cache=True,
        reasoning_effort="medium",
    )
    lm_uncached = build_dspy_lm(
        checkpoint="anthropic/claude-opus-5-5",
        backend="cloud_api",
        cache=False,
        reasoning_effort="medium",
    )
    assert lm_cached is not lm_uncached
    assert lm_cached.cache is True
    assert lm_uncached.cache is False


def test_fill_mask_rag_frontier_defaults_suppress_synthetic_cot_and_keep_medium_effort(
    monkeypatch: pytest.MonkeyPatch,
):
    for env_name in (
        "RAG_REASONING_EFFORT",
        "RAG_FRONTIER_REASONING_EFFORT",
        "RAG_FRONTIER_PROMPT_PROFILE",
        "RAG_FRONTIER_GENERATE_COT",
        "RAG_DSPY_CACHE",
    ):
        monkeypatch.delenv(env_name, raising=False)

    retriever = _build_mini_retriever()
    captured_build_kwargs: list[dict] = []

    class _FrontierMockEngine:
        def complete(self, request) -> Response:
            prompt_blob = str(request.messages)
            if "editorial_note" in prompt_blob:
                body = (
                    "[[ ## editorial_note ## ]]\n"
                    "Nota editoriale visibile.\n\n"
                    "[[ ## candidates ## ]]\n"
                    '[{"supplement": "ψυχῆς", "confidence": 0.94, "justification": "Genitivo attestato."}]\n\n'
                    "[[ ## completed ## ]]\n"
                )
            elif "philological_reasoning" in prompt_blob:
                body = (
                    "[[ ## philological_reasoning ## ]]\n"
                    "CoT visibile esplicita.\n\n"
                    "[[ ## candidates ## ]]\n"
                    '[{"supplement": "ψυχῆς", "confidence": 0.94, "rationale": "Genitivo con CoT."}]\n\n'
                    "[[ ## completed ## ]]\n"
                )
            else:
                body = (
                    "[[ ## candidates ## ]]\n"
                    '[{"supplement": "ψυχῆς", "confidence": 0.94}]\n\n'
                    "[[ ## completed ## ]]\n"
                )
            return Response(
                id="mock-frontier-def",
                model="anthropic/claude-opus-5-5",
                message=Message.assistant([TextPart(body)]),
                finish_reason="stop",
                usage=Usage(input_tokens=100, output_tokens=20, total_tokens=120),
            )

        def stream(self, request):
            return response_to_events(self.complete(request))

        def close(self) -> None:
            pass

    def _fake_build_dspy_lm(**kwargs):
        captured_build_kwargs.append(dict(kwargs))
        return dspy.LM(
            model=kwargs["checkpoint"],
            cache=bool(kwargs.get("cache", True)),
            reasoning_effort=kwargs.get("reasoning_effort"),
            engine=_FrontierMockEngine(),
        )

    with patch("models.rag.inference.build_dspy_lm", side_effect=_fake_build_dspy_lm):
        # 1. Default frontier: infilling_only + reasoning_effort="medium" + cache=True, zero testi fallback CoT
        preds_def, det_def = fill_mask_rag(
            text="Πλάτων περὶ [.....] καὶ ἀληθείας",
            checkpoint="anthropic/claude-opus-5-5",
            backend="cloud_api",
            retriever=retriever,
            K=5,
            return_details=True,
            allow_local_fallback=False,
        )
        assert preds_def[0][0] == "ψυχησ"
        assert det_def["prompt_profile"] == "infilling_only"
        assert det_def["reasoning_effort"] == "medium"
        assert det_def["philological_reasoning"] == ""
        assert det_def["candidate_rationales"] == {}
        assert det_def["retrieved_passages"]
        assert "ψυχησ" in det_def["candidate_attestations"]
        assert "ψυχησ" in det_def["tlg_attestations"]
        assert captured_build_kwargs[-1]["reasoning_effort"] == "medium"
        assert captured_build_kwargs[-1]["cache"] is True

        # 2. Override espliciti: generate_cot=True, use_cache=False, prompt_profile='editorial'
        _, det_cot = fill_mask_rag(
            text="Πλάτων περὶ [.....] καὶ ἀληθείας",
            checkpoint="anthropic/claude-opus-5-5",
            backend="cloud_api",
            retriever=retriever,
            K=5,
            generate_cot=True,
            use_cache=False,
            return_details=True,
            allow_local_fallback=False,
        )
        assert det_cot["prompt_profile"] == "default"
        assert "CoT visibile esplicita." in det_cot["philological_reasoning"]
        assert "Genitivo con CoT." in det_cot["candidate_rationales"]["ψυχησ"]
        assert captured_build_kwargs[-1]["cache"] is False

        _, det_ed = fill_mask_rag(
            text="Πλάτων περὶ [.....] καὶ ἀληθείας",
            checkpoint="anthropic/claude-opus-5-5",
            backend="cloud_api",
            retriever=retriever,
            K=5,
            prompt_profile="editorial",
            reasoning_effort="high",
            return_details=True,
            allow_local_fallback=False,
        )
        assert det_ed["prompt_profile"] == "editorial"
        assert det_ed["reasoning_effort"] == "high"
        assert "Nota editoriale visibile." in det_ed["philological_reasoning"]
        assert captured_build_kwargs[-1]["reasoning_effort"] == "high"


def test_evaluation_frontier_defaults_and_dspy_cache_disabled_without_breaking_run_sig(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    for env_name in (
        "RAG_REASONING_EFFORT",
        "RAG_FRONTIER_REASONING_EFFORT",
        "RAG_FRONTIER_PROMPT_PROFILE",
        "RAG_FRONTIER_GENERATE_COT",
        "RAG_DSPY_CACHE",
    ):
        monkeypatch.delenv(env_name, raising=False)

    csv_path = tmp_path / "mini_frontier_defaults.csv"
    csv_path.write_text(
        "\n".join(
            [
                "ID,Difficoltà,Provenienza,Frammento Testuale,Supplemento Caretteri,Supplemento Parole,Integrazioni plausibili alternative,Spazio in Lacuna,Fenomeni Paleografici,Grammatica e Sintassi,Attestazione e Luoghi Paralleli,Confronto con il contesto micro e macro della fonte,Motivazione Principale per la scelta",
                'gs-1,1,PHerc. 1020 Col. 1,"Πλάτων περὶ *....* λέγει",ψυχη,ψυχῆ,,,,"sostantivo",TLG,contesto,"spazio"',
            ]
        ),
        encoding="utf-8",
    )
    retriever = _build_mini_retriever()
    seen_calls: list[dict] = []

    def _fake_eval_fill_mask(**kwargs):
        seen_calls.append(dict(kwargs))
        return (
            [("ψυχη", 0.95)],
            {
                "philological_reasoning": "",
                "retrieved_passages": [],
                "candidate_attestations": {},
                "word_prefix": "",
                "word_suffix": "",
                "effective_backend": "cloud_api",
                "effective_model": kwargs["checkpoint"],
                "fallback_triggered": False,
                "latency_ms": 50.0,
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "cost_usd": 0.001, "lm_calls": 1, "cache_hits": 0},
            },
        )

    ckpt_dir = tmp_path / "ckpts_def"
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_fake_eval_fill_mask):
        report = evaluate_models_on_rag_test_dataset(
            csv_path=csv_path,
            models=["anthropic/claude-opus-5-5"],
            backend="cloud_api",
            retriever=retriever,
            subset_size=1,
            subset_manifest_path=tmp_path / "subset.json",
            audit_md_path=tmp_path / "audit.md",
            checkpoint_dir=ckpt_dir,
            include_no_rag=False,
            workers=1,
        )

    assert report["prompt_profile"] == "infilling_only"
    assert report["reasoning_effort"] == "medium"
    assert report["dspy_cache_enabled"] is False
    assert seen_calls[0]["prompt_profile"] == "infilling_only"
    assert seen_calls[0]["reasoning_effort"] == "medium"
    assert seen_calls[0]["use_cache"] is False

    rec = json.loads((ckpt_dir / "anthropic_claude-opus-5-5__with_rag.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["run_signature"]["prompt_profile"] == "infilling_only"
    assert rec["run_signature"]["reasoning_effort"] == "medium"
    # La cache DSPy non entra in run_signature così i checkpoint storici restano compatibili
    assert "use_cache" not in rec["run_signature"]
    assert "dspy_cache_enabled" not in rec["run_signature"]

    # Override esplicito a `default` + `use_cache=True` propagato correttamente ai frontier
    seen_calls.clear()
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_fake_eval_fill_mask):
        override_report = evaluate_models_on_rag_test_dataset(
            csv_path=csv_path,
            models=["anthropic/claude-opus-5-5"],
            backend="cloud_api",
            retriever=retriever,
            subset_size=1,
            subset_manifest_path=tmp_path / "subset.json",
            audit_md_path=tmp_path / "audit.md",
            checkpoint_dir=tmp_path / "ckpts_override",
            include_no_rag=False,
            workers=1,
            prompt_profile="default",
            use_cache=True,
        )
    assert override_report["prompt_profile"] == "default"
    assert override_report["dspy_cache_enabled"] is True
    assert seen_calls[0]["prompt_profile"] == "default"
    assert seen_calls[0]["use_cache"] is True


def test_api_predictions_cot_and_reasoning_effort_overrides():
    from bson import ObjectId
    from unittest.mock import AsyncMock, MagicMock

    from backend.api.models import ModelType
    from backend.api.routes.predictions import get_service
    from backend.api.services.suggestions_service import SuggestionsService

    rag_model = RAGModel(
        CHECKPOINT="anthropic/claude-opus-5-5",
        BACKEND="cloud_api",
        PROMPT_PROFILE="editorial",
        GENERATE_COT=True,
        REASONING_EFFORT="high",
        TYPE="RAG",
    )
    assert rag_model.PROMPT_PROFILE == "editorial"
    assert rag_model.GENERATE_COT is True
    assert rag_model.REASONING_EFFORT == "high"

    model_oid = ObjectId()
    mock_collection = MagicMock()
    mock_collection.find_one = AsyncMock(
        return_value={
            "_id": model_oid,
            "CHECKPOINT": "anthropic/claude-opus-5-5",
            "BACKEND": "cloud_api",
            "TOP_K_PASSAGES": 5,
            "PROMPT_PROFILE": "editorial",
            "REASONING_EFFORT": "high",
            "TYPE": ModelType.RAG,
        }
    )
    service = SuggestionsService(db_collection=mock_collection, gridfs=MagicMock())
    app.dependency_overrides[get_service] = lambda: service

    captured_calls: list[dict] = []

    def _fake_api_rag(**kwargs):
        captured_calls.append(dict(kwargs))
        return (
            [("με", 0.91)],
            {
                "philological_reasoning": "",
                "retrieved_passages": [],
                "all_retrieved_passages": [],
                "candidate_attestations": {},
                "candidate_rationales": {},
                "tlg_attestations": {"με": {"tlg_attested": True, "reconstructed_word": "πλημμελῶν"}},
            },
        )

    try:
        client = TestClient(app)
        with patch("models.rag.inference.fill_mask_rag", side_effect=_fake_api_rag):
            # 1. Senza query param: eredita PROMPT_PROFILE e REASONING_EFFORT dal modello
            r1 = client.get(
                "/predictions",
                params={
                    "model_id": str(model_oid),
                    "context": "εἰ μόνοϲ ὁ πλημ[..]λῶν λαλεῖν",
                    "num_predictions": 5,
                },
            )
            assert r1.status_code == 200
            assert captured_calls[-1]["prompt_profile"] == "editorial"
            assert captured_calls[-1]["reasoning_effort"] == "high"
            assert "generate_cot" not in captured_calls[-1]

            # 2. Con query param su /predictions/batch: i parametri HTTP sovrascrivono il modello
            r2 = client.get(
                "/predictions/batch",
                params={
                    "model_ids": str(model_oid),
                    "context": "εἰ μόνοϲ ὁ πλημ[..]λῶν λαλεῖν",
                    "num_predictions": 5,
                    "prompt_profile": "infilling_only",
                    "generate_cot": "false",
                    "reasoning_effort": "medium",
                },
            )
            assert r2.status_code == 200
            assert captured_calls[-1]["prompt_profile"] == "infilling_only"
            assert captured_calls[-1]["generate_cot"] is False
            assert captured_calls[-1]["reasoning_effort"] == "medium"

            # 3. Modello senza campi salvati né query param: lascia decidere ai default tier in fill_mask_rag
            mock_collection.find_one = AsyncMock(
                return_value={
                    "_id": model_oid,
                    "CHECKPOINT": "anthropic/claude-opus-5-5",
                    "BACKEND": "cloud_api",
                    "TOP_K_PASSAGES": 5,
                    "TYPE": ModelType.RAG,
                }
            )
            r3 = client.get(
                "/predictions",
                params={
                    "model_id": str(model_oid),
                    "context": "εἰ μόνοϲ ὁ πλημ[..]λῶν λαλεῖν",
                    "num_predictions": 5,
                },
            )
            assert r3.status_code == 200
            assert "prompt_profile" not in captured_calls[-1]
            assert "generate_cot" not in captured_calls[-1]
            assert "reasoning_effort" not in captured_calls[-1]
    finally:
        app.dependency_overrides.clear()


def test_evaluation_max_total_refusals_stops_non_consecutive_refusals(tmp_path: Path):
    from models.rag.lm import LMRefusalError

    csv_path = tmp_path / "mini_total_refusal_test.csv"
    csv_path.write_text(
        "\n".join(
            [
                "ID,Difficoltà,Provenienza,Frammento Testuale,Supplemento Caretteri,Supplemento Parole,Integrazioni plausibili alternative,Spazio in Lacuna,Fenomeni Paleografici,Grammatica e Sintassi,Attestazione e Luoghi Paralleli,Confronto con il contesto micro e macro della fonte,Motivazione Principale per la scelta",
                'gs-1,1,PHerc. 1020 Col. 1,"Πλάτων περὶ *....* λέγει",ψυχη,ψυχῆ,,,,"sostantivo",TLG,contesto,"spazio"',
                'gs-2,1,PHerc. 1020 Col. 2,"τοῦτο *...* ἀληθές",γαρ,γὰρ,,,,"particella",TLG,contesto,"grammatica"',
                'gs-3,2,PHerc. 1032 Col. 3,"καὶ *...* λόγον",τον,τὸν,,,,"articolo",TLG,contesto,"sintassi"',
                'gs-4,2,PHerc. 1032 Col. 4,"ἐν *...* βιβλίῳ",τω,τῷ,,,,"articolo",TLG,contesto,"spazio"',
                'gs-5,2,PHerc. 1004 Col. 1,"εἰς *...* πόλιν",την,τὴν,,,,"articolo",TLG,contesto,"sintassi"',
                'gs-6,2,PHerc. 1004 Col. 2,"πρὸς *...* θεὸν",τον,τὸν,,,,"articolo",TLG,contesto,"sintassi"',
            ]
        ),
        encoding="utf-8",
    )
    retriever = _build_mini_retriever()
    calls: list[str] = []

    def _intermittent_refusal(**kwargs):
        calls.append(kwargs["text"])
        idx = len(calls)
        # Alterna refusal e successi: 1=refusal, 2=ok, 3=refusal, 4=ok, 5=refusal (3° totale non consecutivo)
        if idx in (1, 3, 5):
            raise LMRefusalError(
                "Provider refusal (reasoning_extraction)",
                category="reasoning_extraction",
                request_id=f"msg_{idx}",
            )
        return (
            [("γαρ", 0.95)],
            {
                "philological_reasoning": "",
                "retrieved_passages": [],
                "candidate_attestations": {},
                "word_prefix": "",
                "word_suffix": "",
                "effective_backend": "cloud_api",
                "effective_model": kwargs["checkpoint"],
                "fallback_triggered": False,
                "latency_ms": 20.0,
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15, "cost_usd": 0.01, "lm_calls": 1, "cache_hits": 0},
            },
        )

    ckpt_dir = tmp_path / "ckpts_total_ref"
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_intermittent_refusal):
        report = evaluate_models_on_rag_test_dataset(
            csv_path=csv_path,
            models=["anthropic/claude-opus-5-5"],
            backend="cloud_api",
            retriever=retriever,
            subset_size=6,
            subset_manifest_path=tmp_path / "subset_tot_ref.json",
            audit_md_path=tmp_path / "audit_tot_ref.md",
            checkpoint_dir=ckpt_dir,
            include_no_rag=True,
            workers=1,
            max_consecutive_refusals=2,
            max_total_refusals=3,
        )

    # Deve fermarsi esattamente al 5° caso (3° refusal totale) senza eseguire gs-6 né with_rag
    assert len(calls) == 5
    no_rag_lines = (ckpt_dir / "anthropic_claude-opus-5-5__no_rag.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(no_rag_lines) == 2
    m_res = report["models"]["anthropic/claude-opus-5-5"]
    assert m_res["modes"]["no_rag"]["overall"]["num_completed"] == 2.0
    assert m_res["modes"]["with_rag"]["overall"]["num_completed"] == 0.0
    assert any("3 total refusals" in str(r.get("error") or "") for r in m_res["case_records"])
