"""
Test unitari e di integrazione per Ithaca + RAG (motore neuro-lessicale, PLL JAX mockata,
backend API `ModelService`/`SuggestionsService`, valutazione e famiglia nei grafici).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from bson import ObjectId

from backend.api.models import ModelType, PredictionCount
from backend.api.services.model_service import ModelService
from backend.api.services.suggestions_service import SuggestionsService
from backend.config.settings import (
    RAG_CHECKPOINTS,
    RAG_DEFAULT_ITHACA,
    get_supported_rag_lms,
)
from models.ithaca.inference.predict import score_candidates_ithaca_pll
from models.rag.evaluation import evaluate_model_on_rag_test_cases
from models.rag.inference import (
    fill_mask_rag,
    is_ithaca_checkpoint,
    is_local_neuro_lexical_checkpoint,
)
from models.rag.rag_test_dataset import RagTestCase
from models.rag.retriever import GreekHybridRetriever, normalize_for_retrieval
from scripts.plot_rag_evaluation import _model_family


def _dummy_greek_embedder(texts: list[str]) -> np.ndarray:
    """Embedder deterministico offline su trigrammi di caratteri greci."""
    dim = 64
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        norm = normalize_for_retrieval(t)
        for idx in range(max(1, len(norm) - 2)):
            chunk = norm[idx : idx + 3]
            bucket = sum(ord(c) * (j + 1) for j, c in enumerate(chunk)) % dim
            out[i, bucket] += 1.0
        n_val = np.linalg.norm(out[i])
        if n_val > 0:
            out[i] /= n_val
        else:
            out[i, 0] = 1.0
    return out


def test_checkpoint_detection_ithaca_and_local_neuro_lexical():
    assert is_ithaca_checkpoint("CNR-ILC/gs-ithaca-tlg") is True
    assert is_ithaca_checkpoint("huggingface/CNR-ILC/gs-ithaca-tlg") is True
    assert is_ithaca_checkpoint("/models/ithaca/checkpoint_tlg.pkl") is True
    assert is_ithaca_checkpoint("openai/gpt-4o-ithaca") is False
    assert is_ithaca_checkpoint("CNR-ILC/gs-GreBerta") is False

    assert is_local_neuro_lexical_checkpoint("CNR-ILC/gs-ithaca-tlg") is True
    assert is_local_neuro_lexical_checkpoint("CNR-ILC/gs-GreBerta") is True
    assert is_local_neuro_lexical_checkpoint("Qwen/Qwen2.5-7B-Instruct") is False


def test_score_candidates_ithaca_pll_prefers_contextually_coherent_candidate():
    chars = [" ", "^", "<", ">", "-", "α", "β", "γ", "δ", "ε", "η", "ι", "κ", "λ", "ν", "ο", "ρ", "ς", "σ", "τ", "υ", "φ"]
    char2idx = {c: i for i, c in enumerate(chars)}
    alphabet = SimpleNamespace(
        unk="^",
        missing="-",
        sos="<",
        pad=" ",
        idx2char=chars,
        char2idx=char2idx,
        idx2word=[" ", "^"],
        word2idx={" ": 0, "^": 1},
    )
    config = {"max_len": 64}
    vocab_size = len(chars)
    nu_id = char2idx["ν"]
    upsilon_id = char2idx["υ"]

    def _mock_forward(_params, char_mat: np.ndarray, _word_mat: np.ndarray) -> np.ndarray:
        bsz, seqlen = char_mat.shape
        # Log-probabilità fittizie: premia fortemente 'ν' (ον τε) e penalizza 'υ' (ου τε)
        logs = np.full((bsz, seqlen, vocab_size), -5.0, dtype=np.float32)
        logs[:, :, nu_id] = -0.1
        logs[:, :, upsilon_id] = -6.0
        return logs

    scores = score_candidates_ithaca_pll(
        context_with_gap="οταν το φυϲικ[....]λοϲ τηρη",
        candidates=["ον τε", "ου τε"],
        params_override={},
        alphabet_override=alphabet,
        config_override=config,
        forward_fn_override=_mock_forward,
    )
    assert "ον τε" in scores and "ου τε" in scores
    assert 0.0 <= scores["ου τε"] < scores["ον τε"] <= 1.0

    # Senza lacuna riconoscibile restituisce mappa vuota
    assert score_candidates_ithaca_pll(
        context_with_gap="οταν το τελοσ",
        candidates=["ον τε"],
        params_override={},
        alphabet_override=alphabet,
        config_override=config,
        forward_fn_override=_mock_forward,
    ) == {}


def test_fill_mask_rag_ithaca_neuro_lexical_and_hitl():
    corpus = [
        "[Corpus: tlg | Epicurus] ὅταν τὸ φυσικὸν τέλος τηρῆται",
        "[Corpus: tlg | Alius] ὅταν τὸ φυσικοῦ τέλος τηρῆται",
    ]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_greek_embedder, k=2)

    with (
        patch("models.ithaca.inference.predict.fill_mask_ithaca", return_value=[("οντε", -2.5)]) as mock_ithaca,
        patch(
            "models.ithaca.inference.predict.score_candidates_ithaca_pll",
            return_value={"ον τε": 0.95, "ου τε": 0.25},
        ) as mock_pll,
        patch(
            "models.rag.inference.get_normalized_vocab",
            return_value={"φυσικον", "φυσικου", "τελοσ"},
        ),
    ):
        preds, details = fill_mask_rag(
            text="ὅταν τὸ φυϲικ[....]λοϲ τηρῆται",
            checkpoint="CNR-ILC/gs-ithaca-tlg",
            retriever=retriever,
            top_k_passages=2,
            K=5,
            return_details=True,
        )

        mock_ithaca.assert_called_once()
        mock_pll.assert_called_once()

        supps = [tok for tok, _sc in preds]
        assert "ον τε" in supps
        assert "οντε" not in supps
        assert "Ithaca HCB" in details["philological_reasoning"]
        assert details["tlg_attestations"]["ον τε"]["tlg_attested"] is True
        assert details["candidate_attestations"]["ον τε"][0]["source_type"] == "retrieved_passage"

        # HITL: rifiutare 'ον τε' esclude sia 'ον τε' sia la variante fusa 'οντε'
        preds_rej = fill_mask_rag(
            text="ὅταν τὸ φυϲικ[....]λοϲ τηρῆται",
            checkpoint="CNR-ILC/gs-ithaca-tlg",
            retriever=retriever,
            top_k_passages=2,
            K=5,
            rejected_candidates=["ον τε"],
            return_details=False,
        )
        assert all(tok not in {"ον τε", "οντε"} for tok, _sc in preds_rej)


@pytest.mark.asyncio
async def test_backend_settings_init_models_and_suggestions_service_ithaca_rag():
    assert RAG_DEFAULT_ITHACA == "CNR-ILC/gs-ithaca-tlg"
    assert RAG_DEFAULT_ITHACA in RAG_CHECKPOINTS
    supported = {entry["id"]: entry for entry in get_supported_rag_lms()}
    assert RAG_DEFAULT_ITHACA in supported
    assert supported[RAG_DEFAULT_ITHACA]["category"] == "Ithaca + RAG"

    # Verifica seeding di ModelService.init_models con BACKEND="neuro_lexical"
    inserted_docs: list[dict] = []
    mock_collection = MagicMock()
    mock_collection.find_one = AsyncMock(return_value=None)
    mock_collection.insert_one = AsyncMock(side_effect=lambda doc: inserted_docs.append(doc) or MagicMock(inserted_id=ObjectId()))
    model_service = ModelService(db_collection=mock_collection, gridfs=MagicMock())
    await model_service.init_models()

    rag_ithaca_docs = [
        d for d in inserted_docs if d.get("TYPE") == ModelType.RAG and d.get("CHECKPOINT") == RAG_DEFAULT_ITHACA
    ]
    assert len(rag_ithaca_docs) == 1
    assert rag_ithaca_docs[0]["BACKEND"] == "neuro_lexical"
    assert rag_ithaca_docs[0]["COMPILED_PROGRAM_PATH"] is None

    # Verifica SuggestionsService: ModelType.ITHACA con use_rag=True e get_batch_predictions
    ithaca_id = ObjectId()
    rag_ithaca_id = ObjectId()
    models_db = {
        ithaca_id: {"_id": ithaca_id, "CHECKPOINT": RAG_DEFAULT_ITHACA, "TYPE": ModelType.ITHACA},
        rag_ithaca_id: {
            "_id": rag_ithaca_id,
            "CHECKPOINT": RAG_DEFAULT_ITHACA,
            "BACKEND": "neuro_lexical",
            "TOP_K_PASSAGES": 5,
            "TYPE": ModelType.RAG,
        },
    }
    sugg_collection = MagicMock()
    sugg_collection.find_one = AsyncMock(side_effect=lambda q: models_db.get(q.get("_id")))
    sugg_service = SuggestionsService(db_collection=sugg_collection, gridfs=MagicMock(), feedback_db=MagicMock())

    mock_return = (
        [("ον τε", 0.91)],
        {
            "philological_reasoning": "Sintesi filologica eseguita in modalità neuro-lessicale locale (Retrieval Ibrido BM25+gs-GreBerta + Ithaca HCB Beam Search)",
            "retrieved_passages": ["[Corpus: tlg | Epicurus] ὅταν τὸ φυσικὸν τέλος"],
            "all_retrieved_passages": ["[Corpus: tlg | Epicurus] ὅταν τὸ φυσικὸν τέλος"],
            "candidate_attestations": {},
            "candidate_rationales": {"ον τε": "Completa 'φυσικον τελοσ'."},
            "tlg_attestations": {"ον τε": {"tlg_attested": True, "reconstructed_word": "φυσικον τελοσ"}},
        },
    )

    with patch("models.rag.inference.fill_mask_rag", return_value=mock_return) as mock_rag:
        preds = await sugg_service.get_predictions(
            model_id=str(ithaca_id),
            context="ὅταν τὸ φυϲικ[....]λοϲ τηρῆται",
            num_tokens=4,
            num_predictions=PredictionCount.FIVE,
            use_rag=True,
        )
        mock_rag.assert_called_once()
        assert mock_rag.call_args.kwargs["checkpoint"] == RAG_DEFAULT_ITHACA
        assert mock_rag.call_args.kwargs["backend"] == "neuro_lexical"
        assert preds[0]["token_str"] == "ον τε"
        assert "Ithaca HCB" in preds[0]["philological_reasoning"]

        batch_res = await sugg_service.get_batch_predictions(
            model_ids=[str(rag_ithaca_id), str(ithaca_id)],
            context="ὅταν τὸ φυϲικ[....]λοϲ τηρῆται",
            num_tokens=4,
            num_predictions=PredictionCount.FIVE,
            use_rag=True,
        )
        assert len(batch_res) == 2
        assert batch_res[0]["model_type"] == "Ithaca + RAG"
        assert batch_res[0]["model_label"] == "gs-ithaca-tlg + RAG"
        assert batch_res[1]["model_type"] == "Ithaca + RAG"
        assert batch_res[1]["use_rag"] is True


def test_evaluation_skips_compiled_and_forces_single_worker_for_ithaca(tmp_path):
    case = RagTestCase(
        case_id="1",
        row_index=0,
        difficulty=2,
        papyrus="PHerc. 1032",
        location="col. 1",
        text_categories=["phil."],
        x="οταν το φυϲικ[....]λοϲ τηρη",
        y=["ον τε"],
        alternatives=[],
        gold_word="φυσικὸν τέλος",
        gap_length_dots=4,
        gap_length_gold=4,
        char_tolerance_hint=0,
        gap_type="multi_word",
        is_multi_word=True,
        space_note="4 lettere",
        motivation_tags=["spazio"],
        paleography_note="",
        gold_reasoning="",
        gold_parallels="",
        macro_context_note="",
    )
    corpus = ["[Corpus: tlg | Epicurus] ὅταν τὸ φυσικὸν τέλος τηρῆ"]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_greek_embedder, k=2)

    seen_calls: list[tuple[bool, str]] = []

    def _fake_rag(*args, **kwargs):
        ckpt = kwargs.get("checkpoint") or (args[1] if len(args) > 1 else "")
        has_rag = int(kwargs.get("top_k_passages", 0) or 0) > 0
        seen_calls.append((has_rag, ckpt))
        preds = [("ον τε", 0.9)] if has_rag else [("οντε", 0.7)]
        return preds, {
            "philological_reasoning": "ok",
            "retrieved_passages": corpus if has_rag else [],
            "all_retrieved_passages": corpus if has_rag else [],
            "candidate_attestations": {},
            "candidate_rationales": {},
            "tlg_attestations": {},
        }

    dummy_compiled = tmp_path / "dummy_compiled.json"
    dummy_compiled.write_text("{}", encoding="utf-8")

    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_fake_rag):
        report = evaluate_model_on_rag_test_cases(
            cases=[case],
            checkpoint="CNR-ILC/gs-ithaca-tlg",
            retriever=retriever,
            compiled_program_path=dummy_compiled,
            workers=4,
            checkpoint_dir=tmp_path / "ckpts",
            resume=False,
        )

    modes = report["modes"]
    assert set(modes.keys()) == {"no_rag", "with_rag"}
    assert "with_rag_compiled" not in modes
    assert seen_calls == [(False, "CNR-ILC/gs-ithaca-tlg"), (True, "CNR-ILC/gs-ithaca-tlg")]
    assert _model_family("CNR-ILC/gs-ithaca-tlg") == "Local Ithaca + RAG"


def test_ithaca_rag_bounds_beam_width_and_buckets_sequence_length():
    from models.ithaca.inference.predict import _select_ithaca_seq_len

    # Verifica bucketing dinamico a 512 per testi brevi su BigBird-768 e preservazione di max_len ridotti
    assert _select_ithaca_seq_len(120, 768) == 512
    assert _select_ithaca_seq_len(512, 768) == 512
    assert _select_ithaca_seq_len(600, 768) == 768
    assert _select_ithaca_seq_len(40, 64) == 64

    corpus = ["[Corpus: tlg | Epicurus] ὅταν τὸ φυσικὸν τέλος τηρῆται"]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_greek_embedder, k=2)
    with (
        patch("models.ithaca.inference.predict.fill_mask_ithaca", return_value=[("οντε", -2.5)]) as mock_ithaca,
        patch("models.ithaca.inference.predict.score_candidates_ithaca_pll", return_value={"ον τε": 0.9}),
        patch("models.rag.inference.get_normalized_vocab", return_value={"φυσικον", "τελοσ"}),
    ):
        fill_mask_rag(
            text="ὅταν τὸ φυϲικ[....]λοϲ τηρῆται",
            checkpoint="CNR-ILC/gs-ithaca-tlg",
            retriever=retriever,
            top_k_passages=2,
            K=20,
            return_details=True,
        )
        mock_ithaca.assert_called_once()
        kw = mock_ithaca.call_args.kwargs
        assert kw["K"] <= 20
        assert kw["beam_size"] is not None and kw["beam_size"] <= 20
