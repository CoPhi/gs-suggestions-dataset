"""
Test unitari e di integrazione per la valutazione RAG su `rag-test-dataset.csv`:
- Supporto multi-parola greco in `sanitize_greek_supplement`
- Parsing anomalie, audit e quarantena in `models/rag/rag_test_dataset.py`
- Campionamento stratificato deterministico da 250 casi e manifest JSON
- Valutazione multi-modello, metriche Strict vs Plausible-Aware, stratificazioni,
  tracciamento `effective_model`/`fallback_triggered` e checkpointing/resume JSONL
"""

from __future__ import annotations

import csv
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from dspy.utils.dummies import DummyLM

from models.rag.evaluation import (
    compute_mcnemar_exact,
    compute_paired_bootstrap_ci,
    evaluate_model_on_rag_test_cases,
    evaluate_models_on_rag_test_dataset,
    format_rag_test_evaluation_markdown,
)
from models.rag.retrieval_evaluation import (
    evaluate_retriever_ablation,
    format_retrieval_evaluation_markdown,
)
from models.rag.modules import sanitize_greek_supplement
from models.rag.rag_test_dataset import (
    RagTestCase,
    format_rag_test_audit_markdown,
    load_rag_test_dataset,
    load_subset_manifest,
    sample_balanced_subset,
    save_subset_manifest,
)
from models.rag.retriever import GreekHybridRetriever, build_rag_corpus_from_data, normalize_for_retrieval


def _dummy_embedder(texts: list[str]) -> np.ndarray:
    dim = 32
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        norm = normalize_for_retrieval(t)
        for idx in range(max(1, len(norm) - 2)):
            chunk = norm[idx : idx + 3]
            bucket = sum(ord(c) * (j + 1) for j, c in enumerate(chunk)) % dim
            out[i, bucket] += 1.0
        n = np.linalg.norm(out[i])
        if n > 0:
            out[i] /= n
        else:
            out[i, 0] = 1.0
    return out


def test_sanitize_greek_supplement_preserves_multiword_greek():
    # Preserva sequenze multi-parola interamente in greco
    assert sanitize_greek_supplement("καὶ οὐ") == "καὶ οὐ"
    assert sanitize_greek_supplement("τῶι μύθωι") == "τῶι μύθωι"
    # Tronca spiegazioni dopo delimitatori o token latini
    assert sanitize_greek_supplement("καὶ οὐ - congiunzione") == "καὶ οὐ"
    assert sanitize_greek_supplement("καὶ οὐ explanation") == "καὶ οὐ"
    assert sanitize_greek_supplement("καὶ: spiegazione") == "καὶ"
    # Scarta input interamente latini/numerici
    assert sanitize_greek_supplement("hello") == ""
    assert sanitize_greek_supplement("123") == ""


def test_load_synthetic_csv_anomalies_and_quarantine(tmp_path: Path):
    csv_file = tmp_path / "synthetic_rag_test.csv"
    fieldnames = [
        "ID",
        "Difficoltà",
        "Provenienza",
        "Frammento Testuale",
        "Supplemento Caretteri",
        "Supplemento Parole",
        "Fenomeno Paleografici",
        "Spazio in Lacuna",
        "Grammatica e Sintassi",
        "Attestazione e Luoghi Paralleli",
        "Confronto con il contesto micro e macro della fonte",
        "Motivazione Principale per la scelta",
        "Integrazioni plausibili alternative",
    ]
    rows = [
        # Valido normale con alternative come parola intera
        {
            "ID": "t-01",
            "Difficoltà": "2",
            "Provenienza": "Col. 73 PHerc. 1032",
            "Frammento Testuale": "τὸ *...*μεν ἐπιχείρημά τι",
            "Supplemento Caretteri": "εχο",
            "Supplemento Parole": "ἔχομεν",
            "Spazio in Lacuna": "tre lettere e mezzo",
            "Motivazione Principale per la scelta": "spazio, grammatica, sintassi, attestazioni",
            "Integrazioni plausibili alternative": "φέρομεν, ᾔδεμεν",
        },
        # Omoglifo latino
        {
            "ID": "t-02",
            "Difficoltà": "1",
            "Provenienza": "Col. 74 PHerc.1020",
            "Frammento Testuale": "κα*.* ϲὺ μὲν",
            "Supplemento Caretteri": "i",
            "Supplemento Parole": "καὶ",
            "Spazio in Lacuna": "una lettera",
            "Motivazione Principale per la scelta": "sintassi",
        },
        # Doppia lacuna (target è la seconda)
        {
            "ID": "t-03",
            "Difficoltà": "3",
            "Provenienza": "Col. 69 PHerc. 1004",
            "Frammento Testuale": "λόγον ἡ*....*τον – οἷον οὐ*...* δίχα",
            "Supplemento Caretteri": "κ αν",
            "Supplemento Parole": "οὐκ ἂν",
            "Spazio in Lacuna": "tre lettere",
            "Motivazione Principale per la scelta": "contesto",
        },
        # Inline gold dentro asterischi + parentesi residue
        {
            "ID": "t-04",
            "Difficoltà": "3",
            "Provenienza": "Col. 34 PHerc. 1018",
            "Frammento Testuale": "ὁ Πλά[τ]ων *ἐπὶ τῶν γ*ραμμάτων",
            "Supplemento Caretteri": "επι των γ",
            "Supplemento Parole": "ἐπὶ τῶν γραμμάτων",
            "Spazio in Lacuna": "sette lettere",
        },
        # Bare dots senza asterischi
        {
            "ID": "t-05",
            "Difficoltà": "3",
            "Provenienza": "Col. 75 PHerc. 1032",
            "Frammento Testuale": "τί γάρ; ἀ.. ὅτι",
            "Supplemento Caretteri": "λλ",
            "Supplemento Parole": "ἀλλ’",
            "Spazio in Lacuna": "due lettere",
        },
        # Doppio gold con slash
        {
            "ID": "t-06",
            "Difficoltà": "3",
            "Provenienza": "Col. 74 PHerc. 1032",
            "Frammento Testuale": "οὔτε κατη*....* ἀδολεσχία",
            "Supplemento Caretteri": "γεν η/γορει",
            "Supplemento Parole": "κατῆ[γεν ἡ], κατη[γορεῖ]",
            "Spazio in Lacuna": "quattro lettere",
        },
        # ID mancante
        {
            "ID": "",
            "Difficoltà": "2",
            "Provenienza": "Col. 49 PHerc. 1004",
            "Frammento Testuale": "ὑ*....*δωϲι",
            "Supplemento Caretteri": "περι",
            "Supplemento Parole": "περιδῶσι",
            "Spazio in Lacuna": "quattro lettere",
        },
        # Quarantena: duplicazione bordo sinistro
        {
            "ID": "q-01",
            "Difficoltà": "3",
            "Provenienza": "Col. 73 PHerc. 1032",
            "Frammento Testuale": "τόδε δ’ ἐν *..........* τὸ μὲν",
            "Supplemento Caretteri": "εν τωι μυθωι",
            "Supplemento Parole": "τῶι μύθωι",
        },
        # Quarantena: mismatch lessicale
        {
            "ID": "q-02",
            "Difficoltà": "1",
            "Provenienza": "Col. 46 PHerc. 1032",
            "Frammento Testuale": "Ἡ ϲ*.*φια",
            "Supplemento Caretteri": "ι",
            "Supplemento Parole": "ϲοφία",
        },
        # Riga vuota
        {"ID": "empty-1", "Frammento Testuale": ""},
    ]
    with csv_file.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    cases, audit = load_rag_test_dataset(csv_file)
    assert audit["skipped_empty_count"] == 1
    assert audit["quarantined_count"] == 2
    assert {q["case_id"] for q in audit["quarantined"]} == {"q-01", "q-02"}
    assert len(cases) == 7

    by_id = {c.case_id: c for c in cases}
    assert by_id["t-01"].char_tolerance_hint == 1
    assert "φερο" in by_id["t-01"].alternatives
    assert by_id["t-01"].text_categories == ["phil."]
    assert by_id["t-02"].y == ["ι"]
    assert by_id["t-02"].papyrus == "PHerc. 1020"
    assert "οὐ[...]" in by_id["t-03"].x
    assert "<UNK>" in by_id["t-03"].x
    assert by_id["t-03"].is_multi_word is True
    assert by_id["t-04"].text_categories == ["phil.", "biogr."]
    assert "Πλάτων" in by_id["t-04"].x and "[.......]" in by_id["t-04"].x
    assert by_id["t-05"].x == "τί γάρ; ἀ[..] ὅτι"
    assert by_id["t-06"].y == ["γεν η", "γορει"]
    assert "gs-row-7" in by_id

    audit_md = format_rag_test_audit_markdown(audit)
    assert "q-01" in audit_md and "q-02" in audit_md


def test_real_rag_test_dataset_audit_and_subset_250(tmp_path: Path):
    real_csv = Path("rag-test-dataset.csv")
    if not real_csv.is_file():
        pytest.skip("rag-test-dataset.csv non presente nel workspace")

    cases, audit = load_rag_test_dataset(real_csv)
    assert audit["skipped_empty_count"] == 80
    assert audit["valid_count"] == 846
    assert audit["quarantined_count"] == 74
    quarantined_ids = {q["case_id"] for q in audit["quarantined"]}
    # Verifica che i principali refusi reali siano quarantenati e nessun falso positivo su casi validi noti
    for expected_q in ("gs-0081", "gs-0164", "gs-0188", "gs-0293", "gs-0329", "gs-0025", "gs-0288"):
        assert expected_q in quarantined_ids
    for expected_valid in ("gs-0027", "gs-0042", "gs-0078", "gs-0100", "gs-0196", "gs-0229", "gs-0243", "gs-0270", "gs-0313", "gs-0348"):
        assert expected_valid not in quarantined_ids

    by_id = {c.case_id: c for c in cases}
    assert len(by_id) == len(cases)
    assert "gs-0175" in by_id
    assert "οὐ[...]" in by_id["gs-0078"].x and "<UNK>" in by_id["gs-0078"].x
    assert by_id["gs-0031"].char_tolerance_hint == 1
    assert by_id["gs-0002"].char_tolerance_hint == 0

    subset, sub_sum = sample_balanced_subset(cases, target_size=250, seed=42)
    assert len(subset) == 250
    assert sub_sum["counts_by_difficulty"]["3"] == min(250 // 3, sum(1 for c in cases if c.difficulty == 3))

    subset_500, sub_sum_500 = sample_balanced_subset(cases, target_size=500, seed=42)
    assert len(subset_500) == 500
    assert sub_sum_500["counts_by_difficulty"] == {"1": 167, "2": 167, "3": 166}

    manifest_path = tmp_path / "subset_250.json"
    save_subset_manifest(manifest_path, subset, sub_sum, audit_report=audit)
    reloaded, _ = load_subset_manifest(manifest_path)
    assert [c.case_id for c in reloaded] == [c.case_id for c in subset]


def test_evaluate_rag_test_dataset_metrics_stratification_and_resume(tmp_path: Path):
    sample_blocks = [
        {
            "corpus_id": "tlg",
            "file_id": "tlg0059.xml",
            "title": "Phaedo",
            "language": "grc",
            "training_text": "ἐνταῦθα δὲ καὶ τοὺς λόγους ἔχομεν περὶ ψυχῆς",
        },
        {
            "corpus_id": "DCLP",
            "file_id": "175276",
            "title": "P. Bagnall 13",
            "language": "grc",
            "training_text": "οὐκ ἂν ἀληθῆ λέγοιεν οἱ φιλόσοφοι",
        },
    ]
    corpus = build_rag_corpus_from_data(blocks_override=sample_blocks, min_chunk_words=3)
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_embedder, k=2)

    cases = [
        RagTestCase(
            case_id="c-1",
            row_index=0,
            difficulty=1,
            papyrus="PHerc. 1032",
            location="Col. 73",
            text_categories=["phil."],
            x="ἐνταῦθα δὲ [...] τοὺς λόγους",
            y=["καὶ"],
            alternatives=[],
            gold_word="καὶ",
            gap_length_dots=3,
            gap_length_gold=3,
            char_tolerance_hint=0,
            gap_type="word",
            is_multi_word=False,
            space_note="tre lettere",
            motivation_tags=["sintassi", "attestazioni"],
            paleography_note="",
            gold_reasoning="Connettivo richiesto.",
            gold_parallels="Plat. Phd.",
            macro_context_note="",
        ),
        RagTestCase(
            case_id="c-2",
            row_index=1,
            difficulty=3,
            papyrus="PHerc. 1004",
            location="Col. 10",
            text_categories=["phil.", "rhet."],
            x="οὐ[...] ἀληθῆ λέγοιεν",
            y=["κ αν"],
            alternatives=["δεν"],
            gold_word="οὐκ ἂν",
            gap_length_dots=3,
            gap_length_gold=3,
            char_tolerance_hint=0,
            gap_type="suffix",
            is_multi_word=True,
            space_note="tre lettere",
            motivation_tags=["grammatica"],
            paleography_note="",
            gold_reasoning="Potenziale con ἂν.",
            gold_parallels="",
            macro_context_note="",
        ),
    ]

    # No-RAG risponde con l'alternativa plausibile su c-2; With-RAG risponde col gold esatto su entrambi
    dummy_lm = DummyLM(
        [
            {"philological_reasoning": "No-RAG c-1.", "candidates": [{"supplement": "γὰρ", "confidence": 0.9}]},
            {"philological_reasoning": "No-RAG c-2.", "candidates": [{"supplement": "δὲν", "confidence": 0.9}]},
            {"philological_reasoning": "With-RAG c-1.", "candidates": [{"supplement": "καὶ", "confidence": 0.95}]},
            {"philological_reasoning": "With-RAG c-2.", "candidates": [{"supplement": "κ ἂν", "confidence": 0.95}]},
        ]
    )

    ckpt_dir = tmp_path / "ckpts"
    res = evaluate_model_on_rag_test_cases(
        cases=cases,
        checkpoint="Dummy/Model",
        lm=dummy_lm,
        retriever=retriever,
        top_k_passages=2,
        checkpoint_dir=ckpt_dir,
        resume=True,
    )

    no_m = res["modes"]["no_rag"]["overall"]
    with_m = res["modes"]["with_rag"]["overall"]
    assert no_m["top1"] == 0.0
    assert no_m["plausible_top1"] == 50.0
    assert with_m["top1"] == 100.0
    assert res["delta"]["overall"]["top1"] == 100.0
    assert res["modes"]["with_rag"]["by_word_structure"]["multi_word"]["top1"] == 100.0
    assert res["modes"]["with_rag"]["by_difficulty"]["3"]["top1"] == 100.0
    assert res["case_records"][0]["effective_model"] != ""
    assert res["case_records"][0]["fallback_triggered"] is False

    # Verifica resume da checkpoint JSONL senza invocare di nuovo fill_mask_rag
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=AssertionError("Non doveva rieseguire!")):
        res_resumed = evaluate_model_on_rag_test_cases(
            cases=cases,
            checkpoint="Dummy/Model",
            lm=dummy_lm,
            retriever=retriever,
            top_k_passages=2,
            checkpoint_dir=ckpt_dir,
            resume=True,
        )
    assert res_resumed["modes"]["with_rag"]["overall"]["top1"] == 100.0

    # Verifica formattazione report Markdown
    md = format_rag_test_evaluation_markdown(
        {
            "dataset": "synthetic.csv",
            "top_k_passages": 2,
            "corpus_size": len(corpus),
            "gap_len_mode": "dots_adaptive",
            "use_tlg_categories": True,
            "subset_summary": {"actual_size": 2, "counts_by_difficulty": {"1": 1, "3": 1}},
            "models": {"Dummy/Model": res},
        }
    )
    assert "Dummy/Model" in md
    assert "multi_word" in md


def _make_synthetic_rag_cases(n: int = 6) -> list[RagTestCase]:
    return [
        RagTestCase(
            case_id=f"c-{i}",
            row_index=i - 1,
            difficulty=(i % 3) + 1,
            papyrus="PHerc. 1032",
            location=f"Col. {i}",
            text_categories=["phil."],
            x=f"λόγος {i} [...]",
            y=["καὶ"],
            alternatives=[],
            gold_word="καὶ",
            gap_length_dots=3,
            gap_length_gold=3,
            char_tolerance_hint=0,
            gap_type="word",
            is_multi_word=False,
            space_note="tre lettere",
            motivation_tags=["sintassi"],
            paleography_note="",
            gold_reasoning="",
            gold_parallels="",
            macro_context_note="",
        )
        for i in range(1, n + 1)
    ]


def test_evaluate_rag_test_cases_parallel_order_checkpoint_and_resume(tmp_path: Path):
    cases = _make_synthetic_rag_cases(6)
    seen_threads: set[int] = set()
    seen_lock = threading.Lock()

    def _fake_fill_mask_rag(**kwargs):
        with seen_lock:
            seen_threads.add(threading.get_ident())
        # Estrae l'indice dal testo per forzare completamento fuori ordine ma predizioni verificabili
        idx = int(kwargs["text"].split()[1])
        time.sleep((7 - idx) * 0.015)
        return (
            [(f"pred{idx}", 0.9)],
            {
                "effective_backend": "hf_api",
                "effective_model": "huggingface/Dummy/LLM",
                "fallback_triggered": False,
                "philological_reasoning": f"reason {idx}",
                "retrieved_passages": [],
                "candidate_attestations": {},
            },
        )

    ckpt_dir = tmp_path / "ckpts_parallel"
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_fake_fill_mask_rag):
        res = evaluate_model_on_rag_test_cases(
            cases=cases,
            checkpoint="Dummy/LLM",
            backend="hf_api",
            retriever=None,
            top_k_passages=0,
            checkpoint_dir=ckpt_dir,
            resume=True,
            workers=4,
            max_transient_retries=0,
        )

    assert len(seen_threads) > 1
    assert [r["case_id"] for r in res["case_records"]] == [f"c-{i}" for i in range(1, 7)]
    assert [r["with_rag_top1"] for r in res["case_records"]] == [f"pred{i}" for i in range(1, 7)]

    for mode in ("no_rag", "with_rag"):
        ckpt_file = ckpt_dir / f"dummy_llm__{mode}.jsonl"
        lines = ckpt_file.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 6
        parsed = [json.loads(line) for line in lines]
        assert {rec["case_id"] for rec in parsed} == {f"c-{i}" for i in range(1, 7)}

    with patch("models.rag.evaluation.fill_mask_rag", side_effect=AssertionError("Non doveva rieseguire!")):
        res_resumed = evaluate_model_on_rag_test_cases(
            cases=cases,
            checkpoint="Dummy/LLM",
            backend="hf_api",
            retriever=None,
            top_k_passages=0,
            checkpoint_dir=ckpt_dir,
            resume=True,
            workers=4,
        )
    assert [r["with_rag_top1"] for r in res_resumed["case_records"]] == [f"pred{i}" for i in range(1, 7)]


def test_evaluate_rag_test_cases_forces_single_worker_for_bert_and_local(tmp_path: Path):
    cases = _make_synthetic_rag_cases(3)
    main_tid = threading.get_ident()

    for ckpt, backend in (("CNR-ILC/gs-GreBerta", "auto"), ("Dummy/LLM", "local")):
        observed_tids: set[int] = set()

        def _fake_local(**kwargs):
            observed_tids.add(threading.get_ident())
            return ([("καὶ", 0.9)], {"retrieved_passages": [], "candidate_attestations": {}})

        with patch("models.rag.evaluation.fill_mask_rag", side_effect=_fake_local):
            evaluate_model_on_rag_test_cases(
                cases=cases,
                checkpoint=ckpt,
                backend=backend,
                retriever=None,
                top_k_passages=0,
                checkpoint_dir=tmp_path / f"ckpt_{ckpt.replace('/', '_')}_{backend}",
                resume=False,
                workers=4,
            )

        assert observed_tids == {main_tid}


def test_evaluate_models_skip_compiled_flag(tmp_path: Path):
    csv_file = tmp_path / "mini_rag_test.csv"
    fieldnames = [
        "ID",
        "Difficoltà",
        "Provenienza",
        "Frammento Testuale",
        "Supplemento Caretteri",
        "Supplemento Parole",
        "Spazio in Lacuna",
    ]
    rows = [
        {
            "ID": "s-1",
            "Difficoltà": "1",
            "Provenienza": "Col. 1 PHerc. 1032",
            "Frammento Testuale": "λόγος *...* ἔστι",
            "Supplemento Caretteri": "και",
            "Supplemento Parole": "καὶ",
            "Spazio in Lacuna": "tre lettere",
        },
        {
            "ID": "s-2",
            "Difficoltà": "2",
            "Provenienza": "Col. 2 PHerc. 1032",
            "Frammento Testuale": "τοῦ *...* λόγου",
            "Supplemento Caretteri": "μεν",
            "Supplemento Parole": "μὲν",
            "Spazio in Lacuna": "tre lettere",
        },
    ]
    with csv_file.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    compiled_json = tmp_path / "compiled.json"
    compiled_json.write_text("{}", encoding="utf-8")

    sample_blocks = [
        {
            "corpus_id": "tlg",
            "file_id": "tlg0059.xml",
            "title": "Phaedo",
            "language": "grc",
            "training_text": "ἐνταῦθα δὲ καὶ τοὺς λόγους ἔχομεν περὶ ψυχῆς",
        }
    ]
    corpus = build_rag_corpus_from_data(blocks_override=sample_blocks, min_chunk_words=3)
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_embedder, k=2)

    def _fake_fill(**kwargs):
        return ([("καὶ", 0.9)], {"retrieved_passages": [], "candidate_attestations": {}})

    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_fake_fill):
        report_skip = evaluate_models_on_rag_test_dataset(
            csv_path=csv_file,
            models=["Dummy/LLM"],
            compiled_map={"Dummy/LLM": str(compiled_json)},
            backend="hf_api",
            retriever=retriever,
            top_k_passages=1,
            subset_size=2,
            subset_manifest_path=tmp_path / "manifest_skip.json",
            audit_md_path=tmp_path / "audit_skip.md",
            checkpoint_dir=tmp_path / "ckpts_skip",
            resume=False,
            workers=2,
            skip_compiled=True,
        )
        report_with = evaluate_models_on_rag_test_dataset(
            csv_path=csv_file,
            models=["Dummy/LLM"],
            compiled_map={"Dummy/LLM": str(compiled_json)},
            backend="hf_api",
            retriever=retriever,
            top_k_passages=1,
            subset_size=2,
            subset_manifest_path=tmp_path / "manifest_with.json",
            audit_md_path=tmp_path / "audit_with.md",
            checkpoint_dir=tmp_path / "ckpts_with",
            resume=False,
            workers=2,
            skip_compiled=False,
        )

    assert report_skip["skip_compiled"] is True
    assert report_skip["workers"] == 2
    assert set(report_skip["models"]["Dummy/LLM"]["modes"].keys()) == {"no_rag", "with_rag"}
    assert report_with["skip_compiled"] is False
    assert set(report_with["models"]["Dummy/LLM"]["modes"].keys()) == {
        "no_rag",
        "with_rag",
        "with_rag_compiled",
    }


def test_evaluate_rag_test_cases_transient_retry_on_429(tmp_path: Path):
    cases = _make_synthetic_rag_cases(2)
    attempts_by_case_mode: dict[tuple[str, int], int] = {}
    lock = threading.Lock()

    def _fake_flaky(**kwargs):
        idx = int(kwargs["text"].split()[1])
        top_k = int(kwargs.get("top_k_passages", 0))
        key = (f"c-{idx}", top_k)
        with lock:
            attempts_by_case_mode[key] = attempts_by_case_mode.get(key, 0) + 1
            attempt_num = attempts_by_case_mode[key]

        if idx == 1 and top_k == 0 and attempt_num == 1:
            raise RuntimeError("429 Too Many Requests: rate limit exceeded")
        if idx == 2:
            raise RuntimeError("401 Unauthorized: invalid credentials")
        return ([("καὶ", 0.9)], {"retrieved_passages": [], "candidate_attestations": {}})

    ckpt_dir = tmp_path / "ckpts_retry"
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_fake_flaky):
        res = evaluate_model_on_rag_test_cases(
            cases=cases,
            checkpoint="Dummy/LLM",
            backend="hf_api",
            retriever=None,
            top_k_passages=2,
            checkpoint_dir=ckpt_dir,
            resume=False,
            workers=2,
            max_transient_retries=2,
            retry_base_delay=0.0,
        )

    by_id = {r["case_id"]: r for r in res["case_records"]}
    # c-1 supera il 429 al secondo tentativo in no_rag e riesce al primo in with_rag
    assert by_id["c-1"]["error"] is None
    assert by_id["c-1"]["with_rag_top1"] == "καὶ"
    assert attempts_by_case_mode[("c-1", 0)] == 2
    assert attempts_by_case_mode[("c-1", 2)] == 1
    # c-2 fallisce con 401 (non transitorio): nessun retry e non viene persistito nel checkpoint
    assert "401 Unauthorized" in str(by_id["c-2"]["error"])
    assert attempts_by_case_mode[("c-2", 0)] == 1
    assert attempts_by_case_mode[("c-2", 2)] == 1

    no_rag_lines = (ckpt_dir / "dummy_llm__no_rag.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(no_rag_lines) == 1
    assert json.loads(no_rag_lines[0])["case_id"] == "c-1"


def test_hybrid_retriever_forward_thread_safe():
    sample_blocks = [
        {
            "corpus_id": "tlg",
            "file_id": f"tlg00{i}.xml",
            "title": f"Work {i}",
            "language": "grc",
            "training_text": f"ἐνταῦθα δὲ καὶ τοὺς λόγους ἔχομεν περὶ ψυχῆς {i}",
        }
        for i in range(1, 7)
    ]
    corpus = build_rag_corpus_from_data(blocks_override=sample_blocks, min_chunk_words=3)
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_embedder, k=2)

    def _query_worker(k_val: int) -> int:
        pred = retriever(query="τοὺς λόγους [....] ψυχῆς", k=k_val)
        return len(pred.passages)

    ks = [1, 2, 3, 1, 2, 3, 2, 1]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_query_worker, ks))

    assert all(1 <= count <= k_val for count, k_val in zip(results, ks))


def test_mcnemar_exact_and_paired_bootstrap_ci():
    # Caso senza discordanti: p = 1.0, 'ns'
    eq_mc = compute_mcnemar_exact([True, False, True], [True, False, True])
    assert eq_mc["mcnemar_p"] == 1.0
    assert eq_mc["significance"] == "ns"
    assert eq_mc["net_gain"] == 0

    # Caso simmetrico (2 helped, 2 hurt): p = 1.0
    sym_mc = compute_mcnemar_exact([False, False, True, True], [True, True, False, False])
    assert sym_mc["rag_helped"] == 2
    assert sym_mc["rag_hurt"] == 2
    assert sym_mc["mcnemar_p"] == 1.0

    # Caso fortemente sbilanciato (15 helped, 0 hurt): p < 0.001 ('***')
    base = [False] * 15 + [True] * 5
    target = [True] * 15 + [True] * 5
    strong_mc = compute_mcnemar_exact(base, target)
    assert strong_mc["rag_helped"] == 15
    assert strong_mc["rag_hurt"] == 0
    assert strong_mc["net_gain"] == 15
    assert strong_mc["mcnemar_p"] < 0.001
    assert strong_mc["significance"] == "***"

    # Bootstrap CI deterministico e coerente con delta medio
    ci1 = compute_paired_bootstrap_ci(
        [0.0] * 15 + [1.0] * 5,
        [1.0] * 20,
        n_bootstrap=500,
        seed=42,
    )
    ci2 = compute_paired_bootstrap_ci(
        [0.0] * 15 + [1.0] * 5,
        [1.0] * 20,
        n_bootstrap=500,
        seed=42,
    )
    assert ci1 == ci2
    assert ci1["ci_low"] <= ci1["delta"] <= ci1["ci_high"]
    assert ci1["delta"] == 75.0


def test_generation_extended_metrics_attribution_3tier_and_recompute_only(tmp_path: Path):
    # 3 casi: c-1 in Top-5 passages, c-2 solo in indice globale, c-3 non attestato
    cases = [
        RagTestCase(
            case_id="a-1",
            row_index=0,
            difficulty=1,
            papyrus="PHerc. 1032",
            location="Col. 1",
            text_categories=["phil."],
            x="λόγος [...] ἔστι",
            y=["καὶ"],
            alternatives=[],
            gold_word="καὶ",
            gap_length_dots=3,
            gap_length_gold=3,
            char_tolerance_hint=0,
            gap_type="word",
            is_multi_word=False,
            space_note="tre lettere",
            motivation_tags=["sintassi"],
            paleography_note="",
            gold_reasoning="",
            gold_parallels="Plat. Phd.",
            macro_context_note="",
        ),
        RagTestCase(
            case_id="a-2",
            row_index=1,
            difficulty=2,
            papyrus="PHerc. 1020",
            location="Col. 2",
            text_categories=["phil."],
            x="τοῦ [...] λόγου",
            y=["μὲν"],
            alternatives=[],
            gold_word="μὲν",
            gap_length_dots=3,
            gap_length_gold=3,
            char_tolerance_hint=0,
            gap_type="word",
            is_multi_word=False,
            space_note="tre lettere",
            motivation_tags=["grammatica"],
            paleography_note="",
            gold_reasoning="",
            gold_parallels="",
            macro_context_note="",
        ),
        RagTestCase(
            case_id="a-3",
            row_index=2,
            difficulty=3,
            papyrus="PHerc. 1004",
            location="Col. 3",
            text_categories=["phil.", "rhet."],
            x="οὐ [...] ταῦτα",
            y=["δὲν"],
            alternatives=[],
            gold_word="δὲν",
            gap_length_dots=3,
            gap_length_gold=3,
            char_tolerance_hint=0,
            gap_type="word",
            is_multi_word=False,
            space_note="tre lettere",
            motivation_tags=["contesto"],
            paleography_note="",
            gold_reasoning="",
            gold_parallels="",
            macro_context_note="",
        ),
    ]

    sample_blocks = [
        {
            "corpus_id": "tlg",
            "file_id": "tlg0059.xml",
            "title": "Plato, Phaedo",
            "language": "grc",
            "training_text": "ἐνταῦθα δὲ καὶ τοὺς λόγους ἔχομεν περὶ ψυχῆς",
        },
        {
            "corpus_id": "DCLP",
            "file_id": "175276",
            "title": "P. Bagnall 13",
            "language": "grc",
            "training_text": "ταῦτα μὲν οὕτως ἔχει κατὰ φύσιν",
        },
    ]
    corpus = build_rag_corpus_from_data(blocks_override=sample_blocks, min_chunk_words=3)
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_embedder, k=1)

    def _fake_fill(**kwargs):
        txt = kwargs["text"]
        is_rag = int(kwargs.get("top_k_passages", 0)) > 0
        if not is_rag:
            return (
                [("γὰρ", 0.9)],
                {
                    "effective_backend": "hf_api",
                    "effective_model": "Dummy/LLM",
                    "fallback_triggered": False,
                    "philological_reasoning": "Scelta sintattica breve.",
                    "retrieved_passages": [],
                    "candidate_attestations": {},
                },
            )
        if "λόγος" in txt:
            # a-1: presente nei passi recuperati del retriever -> tier in_top_k_passages
            passages = [f"[Corpus: tlg | Plato, Phaedo] ἐνταῦθα δὲ καὶ τοὺς λόγους ἔχομεν"]
            cand_atts = {"καὶ": [{"corpus_id": "tlg", "source_type": "retrieved_passage"}]}
            return (
                [("καὶ", 0.95)],
                {
                    "effective_backend": "hf_api",
                    "effective_model": "Dummy/LLM",
                    "fallback_triggered": False,
                    "philological_reasoning": (
                        "Dal contesto sintattico e dai loci similes platonici risulta necessaria la congiunzione "
                        "coordinante καὶ compatibile con tre lettere in lacuna."
                    ),
                    "retrieved_passages": passages,
                    "candidate_attestations": cand_atts,
                },
            )
        if "τοῦ" in txt:
            # a-2: passaggio recuperato NON contiene μὲν, ma μὲν è nell'indice -> tier in_corpus_only
            passages = ["[Corpus: tlg | Plato, Phaedo] ἐνταῦθα δὲ καὶ τοὺς λόγους ἔχομεν"]
            cand_atts = {"μὲν": [{"corpus_id": "DCLP", "source_type": "corpus_index"}]}
            return (
                [("μὲν", 0.9)],
                {
                    "effective_backend": "hf_api",
                    "effective_model": "Dummy/LLM",
                    "fallback_triggered": False,
                    "philological_reasoning": "La particella μὲν rispetta sintassi e spazio.",
                    "retrieved_passages": passages,
                    "candidate_attestations": cand_atts,
                },
            )
        # a-3: non attestato, predizione fuori lunghezza (6 lettere su gap 3)
        return (
            [("μακρὸν", 0.8)],
            {
                "effective_backend": "hf_api",
                "effective_model": "Dummy/LLM",
                "fallback_triggered": False,
                "philological_reasoning": "",
                "retrieved_passages": ["[Corpus: tlg | Plato, Phaedo] ἐνταῦθα δὲ καὶ τοὺς λόγους"],
                "candidate_attestations": {},
            },
        )

    ckpt_dir = tmp_path / "ckpts_attr"
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_fake_fill):
        res = evaluate_model_on_rag_test_cases(
            cases=cases,
            checkpoint="Dummy/LLM",
            backend="hf_api",
            retriever=retriever,
            top_k_passages=1,
            checkpoint_dir=ckpt_dir,
            resume=False,
        )

    ov_with = res["modes"]["with_rag"]["overall"]
    assert ov_with["length_compliance_top1"] == 66.67
    assert ov_with["top1_grounded_passage_rate"] == 33.33
    assert ov_with["top1_grounded_corpus_rate"] == 66.67
    assert ov_with["mean_reasoning_score"] > 0.0

    attr = res["retrieval_attribution_analysis"]
    assert attr["in_top_k_passages_count"] == 1
    assert attr["in_corpus_only_count"] == 1
    assert attr["unattested_count"] == 1
    assert attr["in_top_k_passages"]["with_rag"]["top1"] == 100.0
    assert attr["in_corpus_only"]["with_rag"]["top1"] == 100.0
    assert attr["unattested"]["with_rag"]["top1"] == 0.0

    stat = res["statistical_analysis"]["no_rag_vs_with_rag"]
    assert stat["n_paired"] == 3
    assert stat["mcnemar"]["top1"]["rag_helped"] == 2
    assert stat["mcnemar"]["top1"]["rag_hurt"] == 0
    assert "bootstrap_ci_95" in stat and "top1" in stat["bootstrap_ci_95"]

    # Ricalcolo offline dai soli checkpoint JSONL senza mai invocare fill_mask_rag
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=AssertionError("Non doveva eseguire inferenza!")):
        res_recomp = evaluate_model_on_rag_test_cases(
            cases=cases,
            checkpoint="Dummy/LLM",
            backend="hf_api",
            retriever=None,
            top_k_passages=1,
            checkpoint_dir=ckpt_dir,
            resume=True,
            recompute_only=True,
        )
    assert res_recomp["modes"]["with_rag"]["overall"]["top1"] == ov_with["top1"]
    assert res_recomp["retrieval_attribution_analysis"]["in_top_k_passages_count"] == 1
    assert res_recomp["statistical_analysis"]["no_rag_vs_with_rag"]["mcnemar"]["top1"]["rag_helped"] == 2

    md = format_rag_test_evaluation_markdown(
        {
            "dataset": "synthetic.csv",
            "top_k_passages": 1,
            "corpus_size": len(corpus),
            "gap_len_mode": "dots_adaptive",
            "use_tlg_categories": True,
            "subset_summary": {"actual_size": 3, "counts_by_difficulty": {"1": 1, "2": 1, "3": 1}},
            "models": {"Dummy/LLM": res_recomp},
        }
    )
    assert "5. Attribuzione Retrieval" in md
    assert "6. Analisi Statistica Accoppiata" in md


def test_retrieval_ablation_ir_metrics_and_author_parallels():
    sample_blocks = [
        {
            "corpus_id": "tlg",
            "file_id": "tlg0059.xml",
            "title": "Plato, Phaedo",
            "language": "grc",
            "training_text": "ἐνταῦθα δὲ καὶ τοὺς λόγους ἔχομεν περὶ ψυχῆς ἀθανάτου καὶ τοῦ σώματος",
        },
        {
            "corpus_id": "tlg",
            "file_id": "tlg0086.xml",
            "title": "Aristoteles, Ethica Nicomachea",
            "language": "grc",
            "training_text": "δεῖ δὲ περὶ τῶν προτεθέντων ἀκριβῶς διαιρεῖν κατὰ τὴν μέθοδον",
        },
        {
            "corpus_id": "DCLP",
            "file_id": "175276",
            "title": "Philodemus, On Rhetoric",
            "language": "grc",
            "training_text": "πολλοὶ τῶν παλαιῶν οὐκ ἂν ἀληθῆ λέγοιεν περὶ ῥητορικῆς καὶ φιλοσοφίας",
        },
    ]
    corpus = build_rag_corpus_from_data(blocks_override=sample_blocks, min_chunk_words=3)
    retriever = GreekHybridRetriever(
        corpus=corpus,
        embedder=_dummy_embedder,
        k=2,
        lexical_weight=0.55,
        semantic_weight=0.45,
    )

    cases = [
        RagTestCase(
            case_id="ir-1",
            row_index=0,
            difficulty=1,
            papyrus="PHerc. 1032",
            location="Col. 1",
            text_categories=["phil."],
            x="ἡμεῖς δὲ τοὺς [...] εὑρίσκομεν περὶ φύσεως ἁπάσης",
            y=["λόγους"],
            alternatives=[],
            gold_word="λόγους",
            gap_length_dots=6,
            gap_length_gold=6,
            char_tolerance_hint=0,
            gap_type="word",
            is_multi_word=False,
            space_note="",
            motivation_tags=["attestazioni"],
            paleography_note="",
            gold_reasoning="",
            gold_parallels="Plat. Phd. 107b: περὶ ψυχῆς",
            macro_context_note="",
        ),
        RagTestCase(
            case_id="ir-2",
            row_index=1,
            difficulty=2,
            papyrus="PHerc. 1004",
            location="Col. 2",
            text_categories=["phil.", "rhet."],
            x="τάχα οὐ[...] ἀληθῆ φήσαιεν οἱ νεώτεροι σοφισταί",
            y=["κ ἂν"],
            alternatives=[],
            gold_word="οὐκ ἂν",
            gap_length_dots=3,
            gap_length_gold=3,
            char_tolerance_hint=0,
            gap_type="suffix",
            is_multi_word=True,
            space_note="",
            motivation_tags=["grammatica"],
            paleography_note="",
            gold_reasoning="",
            gold_parallels="Philod. Rhet.",
            macro_context_note="",
        ),
    ]

    report = evaluate_retriever_ablation(cases=cases, retriever=retriever, ks=(1, 3, 5))
    # Verifica ripristino dei pesi originali del retriever
    assert retriever.lexical_weight == 0.55
    assert retriever.semantic_weight == 0.45

    assert set(report["configs"].keys()) == {"bm25_only", "dense_only", "hybrid_rrf"}
    assert report["corpus_ceiling_count"] == 2
    assert report["author_parallel_evaluable_count"] == 2
    assert report["configs"]["hybrid_rrf"]["overall"]["hit@5"] == 100.0
    assert report["configs"]["hybrid_rrf"]["author_parallel"]["author_parallel_hit@5"] == 100.0
    assert "hybrid_rrf_vs_bm25_only_hit5" in report["mcnemar_comparisons"]

    md = format_retrieval_evaluation_markdown(report)
    assert "Ablation Study" in md
    assert "Hybrid RRF" in md
