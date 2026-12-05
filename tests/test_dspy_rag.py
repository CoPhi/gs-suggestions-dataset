"""
Test unitari e di integrazione per il sistema di Text-Infilling DSPy RAG (`models/rag/`).
"""

from __future__ import annotations

import math
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import dspy
import numpy as np
import pytest
from bson import ObjectId
from dspy.utils.dummies import DummyLM

from backend.api.models import ModelType, PredictionCount, RAGModel
from backend.api.services.model_service import ModelService
from backend.api.services.suggestions_service import SuggestionsService
from models.bert.dataset.dev_set import DevCase
from models.rag.evaluation import (
    evaluate_rag_compiled_vs_baseline,
    evaluate_rag_impact_on_test_abs,
    evaluate_rag_on_cases,
    format_rag_compiled_comparison_markdown,
    format_rag_evaluation_markdown,
    format_rag_impact_markdown,
    load_cases_from_test_abs_csv,
)
from models.rag.inference import (
    RAG_SOFTMAX_TEMPERATURE,
    calibrate_candidate_attestation_score,
    fill_mask_rag,
    is_bert_checkpoint,
)
from models.rag.lm import (
    _is_compact_hf_model,
    build_dspy_lm,
    is_hf_api_unavailable,
    is_hf_permission_or_auth_error,
    reset_hf_api_availability,
)
from models.rag.modules import (
    GreekRAGInfiller,
    extract_lacuna_metadata,
    extract_parallel_attestations,
    sanitize_greek_supplement,
)
from models.rag.optimizer import (
    compile_greek_rag_infiller,
    compute_cer,
    dev_cases_to_dspy_examples,
    greek_infilling_dspy_metric,
)
from models.rag.retriever import (
    GreekHybridRetriever,
    build_rag_corpus_from_data,
    normalize_for_retrieval,
    parse_passage_metadata,
    resolve_candidate_attestations,
)
from models.rag.signatures import format_gap_constraints


def _dummy_greek_embedder(texts: list[str]) -> np.ndarray:
    """
    Embedder deterministico leggero basato su conteggio di trigrammi di caratteri greci,
    usato nei test unitari per testare `dspy.Embedder` e `dspy.Embeddings` senza scaricare pesi da HF.
    """
    dim = 64
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        norm = normalize_for_retrieval(t)
        for idx in range(max(1, len(norm) - 2)):
            chunk = norm[idx : idx + 3]
            bucket = sum(ord(c) * (j + 1) for j, c in enumerate(chunk)) % dim
            out[i, bucket] += 1.0
        norm_val = np.linalg.norm(out[i])
        if norm_val > 0:
            out[i] /= norm_val
        else:
            out[i, 0] = 1.0
    return out


# ==============================================================================
# 1. TEST VINCOLI PAPIROLOGICI E PREFISSO E/O SUFFISSO
# ==============================================================================


def test_extract_lacuna_metadata_inter_and_intra_word():
    # 1. Lacuna inter-parola
    meta_inter = extract_lacuna_metadata("ἐνταῦθα δὲ [...] τοὺς λόγους")
    assert meta_inter["min_chars"] == 3
    assert meta_inter["max_chars"] == 3
    assert meta_inter["word_prefix"] == ""
    assert meta_inter["word_suffix"] == ""
    assert meta_inter["is_partial_word"] is False

    # 2. Lacuna intra-parola finale (solo prefisso)
    meta_prefix = extract_lacuna_metadata("Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]")
    assert meta_prefix["min_chars"] == 4
    assert meta_prefix["max_chars"] == 4
    assert meta_prefix["word_prefix"] == "τειχεσιβ"
    assert meta_prefix["word_suffix"] == ""
    assert meta_prefix["is_partial_word"] is True

    # 3. Lacuna intra-parola iniziale (solo suffisso)
    meta_suffix = extract_lacuna_metadata("[....]νε τειχεσιβλῆτα")
    assert meta_suffix["min_chars"] == 4
    assert meta_suffix["word_prefix"] == ""
    assert meta_suffix["word_suffix"] == "νε"
    assert meta_suffix["is_partial_word"] is True

    # 4. Lacuna intra-parola centrale (coesistenza di prefisso E suffisso)
    meta_both = extract_lacuna_metadata("βροτολοιγὲ μιαιφόνε τει[....]βλῆτα")
    assert meta_both["min_chars"] == 4
    assert meta_both["max_chars"] == 4
    assert meta_both["word_prefix"] == "τει"
    assert meta_both["word_suffix"] == "βλῆτα"
    assert meta_both["is_partial_word"] is True

    constraints_str = format_gap_constraints(
        min_chars=meta_both["min_chars"],
        max_chars=meta_both["max_chars"],
        word_prefix=meta_both["word_prefix"],
        word_suffix=meta_both["word_suffix"],
    )
    assert "τει<supplemento>βλῆτα" in constraints_str


def test_extract_lacuna_metadata_multiple_lacunae():
    text = "ἐνταῦθα δὲ [...] τοὺς λόγους [....] καὶ τὰς πράξεις ...."
    meta = extract_lacuna_metadata(text)
    # Solo la prima lacuna deve rimanere [...], le altre diventano <UNK>
    assert meta["context_with_gap"].count("[...]") == 1
    assert "[....]" not in meta["context_with_gap"]
    assert "<UNK>" in meta["context_with_gap"]


def test_sanitize_greek_supplement_strips_redundant_affixes():
    # Rifiuta caratteri latini e numeri
    assert sanitize_greek_supplement("hello") == ""
    assert sanitize_greek_supplement("123") == ""

    # Rimuove automaticamente prefisso ripetuto dall'LLM
    assert (
        sanitize_greek_supplement(
            "τειχεσιβλῆτα",
            word_prefix="τειχεσιβ",
            word_suffix="",
            min_chars=4,
            max_chars=4,
        )
        == "λητα"
    )

    # Rimuove sia prefisso sia suffisso ripetuti dall'LLM
    assert (
        sanitize_greek_supplement(
            "τειχεσιβλῆτα",
            word_prefix="τει",
            word_suffix="βλῆτα",
            min_chars=4,
            max_chars=4,
        )
        == "χεσι"
    )


# ==============================================================================
# 2. TEST RETRIEVER IBRIDO (BM25 + DSPy Embeddings) E ANTI-LEAKAGE
# ==============================================================================


def test_hybrid_retriever_and_persistence(tmp_path: Path):
    sample_blocks = [
        {
            "corpus_id": "DCLP",
            "file_id": "175276",
            "title": "P. Bagnall. 13",
            "language": "grc",
            "training_text": "Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα",
        },
        {
            "corpus_id": "tlg",
            "file_id": "tlg0007081.xml",
            "title": "Apophthegmata",
            "language": "grc",
            "training_text": "Ἀρτοξέρξης ὁ Περσῶν βασιλεύς οὐχ ἧττον οἰόμενος βασιλικὸν καὶ φιλάνθρωπον εἶναι",
        },
        {
            "corpus_id": "tlg",
            "file_id": "tlg0007082.xml",
            "title": "Moralia",
            "language": "grc",
            "training_text": "ἐνταῦθα δὲ καὶ τοὺς λόγους αὐτοὺς καθ' αὑτοὺς ὥσπερ δείγματα τῶν βίων",
        },
    ]

    corpus = build_rag_corpus_from_data(blocks_override=sample_blocks, min_chunk_words=3)
    assert len(corpus) == 3

    retriever = GreekHybridRetriever(
        corpus=corpus,
        embedder=_dummy_greek_embedder,
        k=2,
    )

    pred = retriever(
        query="Ἆρες βροτολοιγὲ τειχεσιβ[....]",
        word_prefix="τειχεσιβ",
        k=2,
    )
    assert len(pred.passages) == 2
    assert "τειχεσιβλῆτα" in pred.passages[0]

    # Verifica salvataggio e caricamento da disco
    save_dir = tmp_path / "rag_idx"
    retriever.save(save_dir)
    loaded = GreekHybridRetriever.from_saved(save_dir, embedder=_dummy_greek_embedder)
    pred_loaded = loaded("Ἀρτοξέρξης ὁ Περσῶν [...]", k=1)
    assert len(pred_loaded.passages) == 1
    assert "Ἀρτοξέρξης" in pred_loaded.passages[0]

    # Verifica filtro anti-data-leakage quando la query coincide quasi interamente col passaggio
    leak_pred = loaded(
        "Ἀρτοξέρξης ὁ Περσῶν βασιλεύς οὐχ ἧττον οἰόμενος [...] καὶ φιλάνθρωπον εἶναι",
        k=2,
        exclude_query_overlap=True,
    )
    for passage in leak_pred.passages:
        assert "Ἀρτοξέρξης" not in passage


# ==============================================================================
# 3. TEST MODULO DSPY, SELF-REFINEMENT E FILL_MASK_RAG
# ==============================================================================


def test_greek_rag_infiller_and_fill_mask_rag_with_dummylm():
    corpus = [
        "[Corpus: DCLP | P. Bagnall. 13] Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα",
        "[Corpus: tlg | Apophthegmata] ἐνταῦθα δὲ καὶ τοὺς λόγους αὐτοὺς καθ' αὑτοὺς",
    ]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_greek_embedder, k=2)

    dummy_lm = DummyLM(
        [
            {
                "philological_reasoning": "Il verso omerico attesta l'epiteto di Ares τειχεσιβλῆτα (4 lettere mancanti: λητα).",
                "candidates": [
                    {"supplement": "λῆτα", "confidence": 0.95},
                    {"supplement": "πλῆτα", "confidence": 0.60},
                ],
            }
        ]
    )

    preds, details = fill_mask_rag(
        text="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
        lm=dummy_lm,
        retriever=retriever,
        K=5,
        normalize_probs=True,
        return_details=True,
    )

    assert len(preds) >= 1
    assert preds[0][0] == "λητα"
    assert math.isclose(sum(score for _, score in preds), 1.0, rel_tol=1e-5)
    assert details["word_prefix"] == "τειχεσιβ"
    assert len(details["retrieved_passages"]) == 2


def test_constraint_refinement_triggered_when_initial_length_invalid():
    """
    Verifica che se la prima generazione Chain-of-Thought restituisce solo candidati
    che violano la lunghezza della lacuna (es. 6 lettere invece di 3), il modulo
    attiva automaticamente `refine_infill` (`ConstraintRefinementSignature`).
    """
    dummy_lm = DummyLM(
        [
            # 1a chiamata (generate_infill): restituisce candidato troppo lungo (6 lettere invece di 3)
            {
                "philological_reasoning": "Tentativo iniziale troppo lungo.",
                "candidates": [{"supplement": "λόγους", "confidence": 0.8}],
            },
            # 2a chiamata (refine_infill): corregge a 3 lettere ('καὶ')
            {
                "candidates": [{"supplement": "καὶ", "confidence": 0.92}],
            },
        ]
    )

    infiller = GreekRAGInfiller(retriever=None, enable_refinement=True)
    with dspy.context(lm=dummy_lm):
        pred = infiller(
            context_with_gap="ἐνταῦθα δὲ [...] τοὺς λόγους",
            min_chars=3,
            max_chars=3,
            num_candidates=5,
        )

    valid_supps = [c.supplement for c in pred.candidates]
    assert "καὶ" in valid_supps


# ==============================================================================
# 4. TEST COMPILAZIONE DSPY (BOOTSTRAPFEWSHOT) E VALUTAZIONE
# ==============================================================================


def test_dspy_optimizer_bootstrap_and_evaluation(tmp_path: Path):
    dev_cases = [
        DevCase(
            x="ἐνταῦθα δὲ [...] τοὺς λόγους",
            y=["καὶ"],
            gap_length=3,
            corpus_id="tlg",
            file_id="tlg0007081.xml",
            gap_type="word",
        ),
        DevCase(
            x="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
            y=["λητα"],
            gap_length=4,
            corpus_id="DCLP",
            file_id="175276",
            gap_type="suffix",
        ),
    ]

    examples = dev_cases_to_dspy_examples(dev_cases)
    assert len(examples) == 2

    # DummyLM con risposte valide per il bootstrap e per la successiva valutazione
    scripted_answers = [
        {
            "philological_reasoning": "Connettivo καί di 3 lettere.",
            "candidates": [{"supplement": "καὶ", "confidence": 0.95}],
        },
        {
            "philological_reasoning": "Epiteto omerico τειχεσιβλῆτα.",
            "candidates": [{"supplement": "λῆτα", "confidence": 0.95}],
        },
        {
            "philological_reasoning": "Connettivo καί di 3 lettere.",
            "candidates": [{"supplement": "καὶ", "confidence": 0.95}],
        },
        {
            "philological_reasoning": "Epiteto omerico τειχεσιβλῆτα.",
            "candidates": [{"supplement": "λῆτα", "confidence": 0.95}],
        },
    ]
    dummy_lm = DummyLM(scripted_answers)

    compiled_json = tmp_path / "compiled_rag_test.json"
    compiled_prog = compile_greek_rag_infiller(
        trainset=examples,
        lm=dummy_lm,
        retriever=None,
        optimizer_type="bootstrap",
        max_bootstrapped_demos=2,
        max_labeled_demos=2,
        output_path=compiled_json,
    )
    assert compiled_json.exists()
    assert isinstance(compiled_prog, GreekRAGInfiller)

    # Valutazione stratificata
    eval_lm = DummyLM(
        [
            {
                "philological_reasoning": "Connettivo καί.",
                "candidates": [{"supplement": "καὶ", "confidence": 0.95}],
            },
            {
                "philological_reasoning": "Epiteto omerico.",
                "candidates": [{"supplement": "λῆτα", "confidence": 0.95}],
            },
        ]
    )
    metrics = evaluate_rag_on_cases(
        cases=dev_cases,
        lm=eval_lm,
        retriever=None,
        top_k_passages=0,
        compiled_program_path=compiled_json,
    )
    assert "overall" in metrics
    assert metrics["overall"]["top1"] == 100.0
    assert metrics["overall"]["cer"] == 0.0
    md = format_rag_evaluation_markdown(metrics, model_name="Qwen/Qwen2.5-7B-Instruct")
    assert "Qwen/Qwen2.5-7B-Instruct" in md


# ==============================================================================
# 5. TEST INTEGRAZIONE FASTAPI (MODELSERVICE & SUGGESTIONSSERVICE)
# ==============================================================================


@pytest.mark.asyncio
async def test_fastapi_rag_model_creation_and_prediction():
    mock_collection = MagicMock()
    mock_fs = MagicMock()

    inserted_id = ObjectId()
    mock_collection.find_one = AsyncMock(return_value=None)
    mock_collection.insert_one = AsyncMock(
        return_value=MagicMock(inserted_id=inserted_id)
    )

    model_service = ModelService(db_collection=mock_collection, gridfs=mock_fs)
    rag_model = RAGModel(
        CHECKPOINT="Qwen/Qwen2.5-7B-Instruct",
        BACKEND="auto",
        TOP_K_PASSAGES=5,
        TYPE="RAG",
    )
    created_id = await model_service.create_model(rag_model)
    assert created_id == str(inserted_id)

    # Test SuggestionsService per un modello di tipo RAG
    stored_doc = {
        "_id": inserted_id,
        "CHECKPOINT": "Qwen/Qwen2.5-7B-Instruct",
        "BACKEND": "auto",
        "TOP_K_PASSAGES": 5,
        "COMPILED_PROGRAM_PATH": None,
        "TYPE": ModelType.RAG,
    }
    mock_collection.find_one = AsyncMock(return_value=stored_doc)
    sugg_service = SuggestionsService(db_collection=mock_collection, gridfs=mock_fs)

    with patch(
        "models.rag.inference.fill_mask_rag",
        return_value=[("και", 0.8), ("ουν", 0.2)],
    ):
        preds = await sugg_service.get_predictions(
            model_id=str(inserted_id),
            context="ἐνταῦθα δὲ [...] τοὺς λόγους",
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
        )

    assert len(preds) == 2
    assert preds[0]["token_str"] == "και"
    assert preds[0]["score"] == 0.8
    assert "και" in preds[0]["sentence"]

    # Verifica che _predict_rag alleghi philological_reasoning e retrieved_passages quando restituiti da fill_mask_rag
    with patch(
        "models.rag.inference.fill_mask_rag",
        return_value=(
            [("λητα", 0.9), ("πλητα", 0.1)],
            {
                "philological_reasoning": "Epiteto omerico di Ares τειχεσιβλῆτα.",
                "retrieved_passages": ["[Corpus: tlg | Ilias] Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα"],
            },
        ),
    ):
        rich_preds = await sugg_service.get_predictions(
            model_id=str(inserted_id),
            context="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
        )

    assert len(rich_preds) == 2
    assert rich_preds[0]["token_str"] == "λητα"
    assert rich_preds[0]["philological_reasoning"] == "Epiteto omerico di Ares τειχεσιβλῆτα."
    assert len(rich_preds[0]["retrieved_passages"]) == 1
    assert "philological_reasoning" not in rich_preds[1]


def test_build_dspy_lm_ollama_tag_and_compact_detection():
    assert _is_compact_hf_model("Qwen/Qwen2.5-1.5B-Instruct") is True
    assert _is_compact_hf_model("Qwen/Qwen2.5-3B-Instruct") is True
    assert _is_compact_hf_model("Qwen/Qwen2.5-7B-Instruct") is False

    lm = build_dspy_lm(checkpoint="gemma4:e4b", backend="auto")
    assert isinstance(lm, dspy.LM)
    assert "gemma4:e4b" in lm.model


def test_rag_neuro_lexical_fallback_on_hf_permission_error():
    """
    Verifica che quando l'LLM remoto restituisce l'errore di permessi HF_TOKEN
    ('This authentication method does not have sufficient permissions to call Inference Providers'),
    `fill_mask_rag` attivi il circuit-breaker e degradi automaticamente al motore neuro-lessicale
    locale restituendo candidati validi, `philological_reasoning` e `retrieved_passages` senza 502.
    """
    reset_hf_api_availability()
    assert is_hf_api_unavailable() is False

    corpus = [
        "[Corpus: DCLP | Philodemus] τὸ μὲν εὐπαρακολούθητα ποιεῖν τοῖς ἀκούουσιν",
        "[Corpus: tlg | Moralia] ἐνταῦθα δὲ καὶ τοὺς λόγους αὐτοὺς ποιεῖν",
    ]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_greek_embedder, k=2)

    # Verifica `match_affix_words` sull'indice BM25 per `π[.]ιειν`
    affix_matches = retriever.lexical_index.match_affix_words(
        word_prefix="π",
        word_suffix="ιειν",
        min_gap_chars=1,
        max_gap_chars=1,
    )
    assert any(supp == "ο" and word == "ποιειν" for word, supp, _df in affix_matches)

    hf_err = RuntimeError(
        '[Qwen/Qwen2.5-7B-Instruct] litellm.APIError: HuggingfaceException - '
        '{"error":"This authentication method does not have sufficient permissions to call Inference Providers on behalf of user CNR-ILC"}'
    )
    assert is_hf_permission_or_auth_error(hf_err) is True

    with (
        patch.object(GreekRAGInfiller, "forward", side_effect=hf_err),
        patch("models.rag.inference.get_fallback_dspy_lms", return_value=[]),
        patch("models.rag.inference._get_cached_mlm", side_effect=RuntimeError("skip heavy MLM in unit test")),
    ):
        preds, details = fill_mask_rag(
            text="μὲν εὐπαρακολούθητα π[.]ιειν",
            checkpoint="Qwen/Qwen2.5-7B-Instruct",
            backend="auto",
            retriever=retriever,
            K=5,
            return_details=True,
            allow_local_fallback=True,
        )

    assert is_hf_api_unavailable() is True
    assert len(preds) >= 1
    assert preds[0][0] == "ο"
    assert "neuro-lessicale locale" in details["philological_reasoning"]
    assert len(details["retrieved_passages"]) == 2
    reset_hf_api_availability()


# ==============================================================================
# 6. TEST HUMAN-IN-THE-LOOP (FASE 1: FEEDBACK LOG & FASE 2: IN-SESSION REFINEMENT)
# ==============================================================================


def test_hitl_in_session_refinement_filters_rejected_candidates_and_injects_feedback():
    """
    Verifica che `format_gap_constraints` e `fill_mask_rag` (Fase 2 HITL):
    1. Includano le indicazioni del filologo (`human_feedback`) e i candidati scartati
       in `gap_constraints`.
    2. Filtrino deterministicamente qualsiasi candidato coincidente (anche a meno di
       accenti/spiriti) con `rejected_candidates`.
    """
    constraints_str = format_gap_constraints(
        min_chars=4,
        max_chars=4,
        word_prefix="τειχεσιβ",
        human_feedback="Preferisci epiteto omerico epicizzante",
        rejected_candidates=["πλῆτα"],
    )
    assert "Preferisci epiteto omerico epicizzante" in constraints_str
    assert "πλῆτα" in constraints_str

    dummy_lm = DummyLM(
        [
            {
                "philological_reasoning": "Escludendo πλῆτα su indicazione del filologo, l'epiteto omerico è τειχεσιβλῆτα.",
                "candidates": [
                    {"supplement": "πλῆτα", "confidence": 0.99},
                    {"supplement": "λῆτα", "confidence": 0.90},
                ],
            }
        ]
    )

    preds, details = fill_mask_rag(
        text="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
        lm=dummy_lm,
        retriever=None,
        top_k_passages=0,
        K=5,
        return_details=True,
        human_feedback="Preferisci epiteto omerico epicizzante",
        rejected_candidates=["πλητα"],
    )

    returned_tokens = [tok for tok, _score in preds]
    assert "πλητα" not in returned_tokens
    assert "λητα" in returned_tokens
    assert "Preferisci epiteto omerico epicizzante" in details["gap_constraints"]


@pytest.mark.asyncio
async def test_hitl_feedback_persistence_and_service_filtering():
    """
    Verifica che `SuggestionsService.save_feedback` (Fase 1 HITL) salvi il documento
    su MongoDB e che `SuggestionsService.get_predictions` (Fase 2 HITL) escluda i
    `rejected_candidates` e inoltri `human_feedback` al predittore RAG.
    """
    from backend.api.models import FeedbackCreateRequest

    mock_collection = MagicMock()
    mock_fs = MagicMock()
    mock_feedback_collection = MagicMock()

    feedback_id = ObjectId()
    mock_feedback_collection.insert_one = AsyncMock(
        return_value=MagicMock(inserted_id=feedback_id)
    )

    sugg_service = SuggestionsService(
        db_collection=mock_collection,
        gridfs=mock_fs,
        feedback_db=mock_feedback_collection,
    )

    fb_req = FeedbackCreateRequest(
        model_id="67f000000000000000000001",
        context="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
        token_str="λητα",
        sentence="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλητα",
        is_accepted=True,
        notes="Epiteto omerico attestato in Il. 5.31",
        score=0.985,
        rank=1,
        reconstructed_word="τειχεσιβλητα",
        tlg_attested=True,
        candidate_reasoning="Epiteto formulare dell'Iliade riferito al dio Ares",
        model_label="gs-GreBerta + RAG",
        model_type="BERT",
        checkpoint="CNR-ILC/gs-GreBerta",
        use_rag=True,
        top_k=5,
        alternative_candidates=[
            {"token_str": "βλητα", "score": 0.82, "rank": 2, "tlg_attested": False},
            {"token_str": "πλητα", "score": 0.45, "rank": 3, "tlg_attested": False},
        ],
    )
    saved = await sugg_service.save_feedback(fb_req)
    assert saved["id"] == str(feedback_id)
    assert saved["status"] == "saved"
    mock_feedback_collection.insert_one.assert_awaited_once()
    inserted_doc = mock_feedback_collection.insert_one.call_args[0][0]
    assert inserted_doc["token_str"] == "λητα"
    assert inserted_doc["is_accepted"] is True
    assert inserted_doc["score"] == 0.985
    assert inserted_doc["rank"] == 1
    assert inserted_doc["reconstructed_word"] == "τειχεσιβλητα"
    assert inserted_doc["tlg_attested"] is True
    assert inserted_doc["model_label"] == "gs-GreBerta + RAG"
    assert inserted_doc["model_type"] == "BERT"
    assert inserted_doc["checkpoint"] == "CNR-ILC/gs-GreBerta"
    assert inserted_doc["use_rag"] is True
    assert len(inserted_doc["alternative_candidates"]) == 2
    assert "created_at" in inserted_doc

    # Verifica che get_predictions filtri rejected_candidates e inoltri human_feedback
    model_id = ObjectId()
    mock_collection.find_one = AsyncMock(
        return_value={
            "_id": model_id,
            "CHECKPOINT": "Qwen/Qwen2.5-7B-Instruct",
            "BACKEND": "auto",
            "TOP_K_PASSAGES": 5,
            "COMPILED_PROGRAM_PATH": None,
            "TYPE": ModelType.RAG,
        }
    )

    with patch(
        "models.rag.inference.fill_mask_rag",
        return_value=([("πλητα", 0.6), ("λητα", 0.4)], {}),
    ) as mocked_rag:
        filtered_preds = await sugg_service.get_predictions(
            model_id=str(model_id),
            context="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
            human_feedback="Solo forme omeriche",
            rejected_candidates=["πλῆτα"],
        )

    assert len(filtered_preds) == 1
    assert filtered_preds[0]["token_str"] == "λητα"
    assert mocked_rag.call_args.kwargs["human_feedback"] == "Solo forme omeriche"
    assert mocked_rag.call_args.kwargs["rejected_candidates"] == ["πλῆτα"]


# ==============================================================================
# 7. TEST ATTESTAZIONI NEL CORPUS (COT CONSULTABILE) E VALUTAZIONE TEST_ABS.CSV
# ==============================================================================


def test_corpus_attestations_and_rag_impact_on_test_abs():
    """
    Verifica che:
    1. `parse_passage_metadata` e `resolve_candidate_attestations` identifichino
       esattamente dove un suggerimento del retriever è attestato nella collezione
       di documenti (corpus_id, source_id, attested_form, passage, doc_freq).
    2. `fill_mask_rag(..., return_details=True)` restituisca `candidate_attestations`
       e arricchisca `philological_reasoning` (CoT) con la citazione del corpus.
    3. `load_cases_from_test_abs_csv` ed `evaluate_rag_impact_on_test_abs` valutino
       `test_abs.csv` confrontando No-RAG vs With-RAG e generando il report Markdown.
    """
    meta = parse_passage_metadata("[Corpus: DCLP | P. Bagnall. 13] Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα")
    assert meta["corpus_id"] == "DCLP"
    assert meta["source_id"] == "P. Bagnall. 13"
    assert "τειχεσιβλῆτα" in meta["passage"]

    corpus = [
        "[Corpus: DCLP | P. Bagnall. 13] Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα",
        "[Corpus: PHerc. 1004 | col. 64] οὐ γὰρ ἦν φανερώτερα τὰ κατ' αὐτὰ λείπων ὑπὲρ ὧν ἐποίει τοὺς λόγους",
    ]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_greek_embedder, k=2)

    atts = retriever.find_attestations(
        supplement="λητα",
        word_prefix="τειχεσιβ",
        retrieved_passages=[corpus[0]],
    )
    assert len(atts) == 1
    assert atts[0]["corpus_id"] == "DCLP"
    assert atts[0]["source_id"] == "P. Bagnall. 13"
    assert atts[0]["attested_form"] == "τειχεσιβλῆτα"
    assert "**τειχεσιβλῆτα**" in atts[0]["highlighted_passage"]
    assert atts[0]["doc_freq"] >= 1

    dummy_lm = DummyLM(
        [
            {
                "philological_reasoning": "Analisi contestuale del participio presente dai documenti recuperati.",
                "candidates": [
                    {
                        "supplement": "ι",
                        "confidence": 0.90,
                        "rationale": "Integra il participio presente attivo λείπων coerente col verbo ἐποίει.",
                    }
                ],
            }
        ]
    )
    preds, details = fill_mask_rag(
        text="τὰ κατ' αὐτὰ λε[.]πων ὑπὲρ",
        lm=dummy_lm,
        retriever=retriever,
        top_k_passages=1,
        K=5,
        return_details=True,
    )
    assert preds[0][0] == "ι"
    assert "candidate_attestations" in details
    assert "ι" in details["candidate_attestations"]
    assert details["candidate_attestations"]["ι"][0]["corpus_id"] == "PHerc. 1004"
    assert "**λείπων**" in details["candidate_attestations"]["ι"][0]["highlighted_passage"]
    assert "PHerc. 1004 | col. 64" in details["philological_reasoning"]
    assert "**λείπων**" in details["philological_reasoning"]
    # Verifica CoT di 2° livello (rationale specifico per suggerimento + attestazione evidenziata)
    assert "candidate_rationales" in details
    assert "ι" in details["candidate_rationales"]
    assert "participio presente attivo" in details["candidate_rationales"]["ι"]
    assert "**λείπων**" in details["candidate_rationales"]["ι"]
    # Verifica restituzione sia dei top_k passaggi primari sia di tutti i loci similes trovati
    assert len(details["retrieved_passages"]) == 1
    assert len(details["all_retrieved_passages"]) == 2

    # Verifica il caricamento da test_abs.csv e il confronto No-RAG vs With-RAG
    csv_cases = load_cases_from_test_abs_csv("test_abs.csv", max_cases=3)
    assert len(csv_cases) == 3

    # Test di evaluate_rag_impact_on_test_abs su un caso controllato dove RAG recupera l'attestazione
    test_case = [
        DevCase(
            x="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
            y=["λητα"],
            gap_length=4,
            corpus_id="PHerc. 1004",
            file_id="R 1 | col. 64",
            gap_type="suffix",
        )
    ]
    ablation_lm = DummyLM(
        [
            # 1a chiamata (No-RAG): l'LLM senza documenti sbaglia supplemento
            {
                "philological_reasoning": "Ipotesi generica senza contesto documentale.",
                "candidates": [{"supplement": "ωτα", "confidence": 0.70}],
            },
            {
                "candidates": [{"supplement": "ωταc", "confidence": 0.70}],
            },
            # 2a chiamata (With-RAG): con il documento recuperato propone il supplemento corretto
            {
                "philological_reasoning": "Attestato in P. Bagnall. 13 come τειχεσιβλῆτα.",
                "candidates": [{"supplement": "λῆτα", "confidence": 0.95}],
            },
        ]
    )
    impact = evaluate_rag_impact_on_test_abs(
        cases=test_case,
        lm=ablation_lm,
        retriever=retriever,
        top_k_passages=2,
    )
    assert impact["no_rag"]["overall"]["top1"] == 0.0
    assert impact["with_rag"]["overall"]["top1"] == 100.0
    assert impact["delta"]["overall"]["top1"] == 100.0
    assert impact["corpus_attestation_analysis"]["gold_attested_count"] == 1
    md_report = format_rag_impact_markdown(impact, model_name="Qwen/Qwen2.5-7B-Instruct")
    assert "With-RAG" in md_report
    assert "DCLP | P. Bagnall. 13" in md_report


# ==============================================================================
# 8. TEST POST-PROCESSING ATTESTAZIONE LESSICALE TLG (BOUNDARY RECONSTRUCTION)
# ==============================================================================


@pytest.mark.asyncio
async def test_tlg_boundary_reconstruction_and_postprocessing():
    """
    Verifica il post-processing di attestazione lessicale sul TLG (`tlg.wl.gz`):
    1. `get_normalized_vocab` carica il lessico pre-normalizzato uniformando `ς` -> `σ`
       ed escludendo consonanti isolate da elisione (`δ`, `τ`).
    2. `check_tlg_attestation` e `postprocess_tlg_attestations` ricostruiscono la forma
       con prefisso e/o suffisso senza alterare score o ranking dei suggerimenti.
    3. `SuggestionsService.get_predictions` valorizza `tlg_attested` e `reconstructed_word`
       sia per i modelli MLM (BERT) dopo HCB Beam Search sia per DSPy RAG.
    """
    from models.bert.inference.vocab import (
        check_tlg_attestation,
        get_normalized_vocab,
        postprocess_tlg_attestations,
    )

    vocab = get_normalized_vocab()
    assert len(vocab) > 500_000
    # Verifica normalizzazione sigma finale (ς -> σ) e presenza di forme omeriche/classiche del TLG
    assert "τειχεσιβλητα" in vocab
    assert "λογοσ" in vocab
    assert "ανθρωπων" in vocab
    # Verifica che consonanti singole spurie da elisione (δ', τ') non siano attestate come parole intere
    assert "δ" not in vocab
    assert "τ" not in vocab
    assert "ο" in vocab

    # 1. Boundary reconstruction con prefisso ("τειχεσιβ" + "λητα" -> "τειχεσιβλητα")
    attested_pref, recon_pref = check_tlg_attestation(
        supplement="λῆτα",
        context_with_gap="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
        vocab=vocab,
    )
    assert attested_pref is True
    assert recon_pref == "τειχεσιβλῆτα"

    # 2. Boundary reconstruction con prefisso E suffisso ("τει" + "χεσι" + "βλῆτα" -> "τειχεσιβλῆτα")
    attested_both, recon_both = check_tlg_attestation(
        supplement="χεσι",
        context_with_gap="βροτολοιγὲ μιαιφόνε τει[....]βλῆτα",
        vocab=vocab,
    )
    assert attested_both is True
    assert recon_both == "τειχεσιβλῆτα"

    # 3. Forma inesistente nel TLG ("τειχεσιβ" + "ζζζζ" -> False)
    attested_fake, recon_fake = check_tlg_attestation(
        supplement="ζζζζ",
        context_with_gap="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
        vocab=vocab,
    )
    assert attested_fake is False
    assert recon_fake == "τειχεσιβζζζζ"

    # 4. Invarianza di ranking e score durante postprocess_tlg_attestations
    raw_cands = [("ζζζζ", 0.75), ("λητα", 0.25)]
    annotated = postprocess_tlg_attestations(
        candidates=raw_cands,
        context_with_gap="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
        vocab=vocab,
    )
    assert [a["token_str"] for a in annotated] == ["ζζζζ", "λητα"]
    assert [a["score"] for a in annotated] == [0.75, 0.25]
    assert annotated[0]["tlg_attested"] is False
    assert annotated[1]["tlg_attested"] is True
    assert annotated[1]["reconstructed_word"] == "τειχεσιβλητα"

    # 5. Integrazione in SuggestionsService per modelli BERT e RAG
    mock_collection = MagicMock()
    sugg_service = SuggestionsService(
        db_collection=mock_collection,
        gridfs=MagicMock(),
        feedback_db=MagicMock(),
    )
    bert_id = ObjectId()
    mock_collection.find_one = AsyncMock(
        return_value={
            "_id": bert_id,
            "CHECKPOINT": "CNR-ILC/gs-GreBerta",
            "TYPE": ModelType.BERT,
        }
    )
    sugg_service._bert_cache["CNR-ILC/gs-GreBerta"] = (MagicMock(), MagicMock())
    with patch(
        "backend.api.services.suggestions_service.fill_mask",
        return_value=[("ζζζζ", 0.70), ("λητα", 0.30)],
    ):
        bert_preds = await sugg_service.get_predictions(
            model_id=str(bert_id),
            context="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
        )
    assert len(bert_preds) == 2
    assert bert_preds[0]["token_str"] == "ζζζζ"
    assert bert_preds[0]["tlg_attested"] is False
    assert bert_preds[1]["token_str"] == "λητα"
    assert bert_preds[1]["tlg_attested"] is True
    assert bert_preds[1]["reconstructed_word"] == "τειχεσιβλητα"


@pytest.mark.asyncio
async def test_explicit_bert_neuro_lexical_rag_a_priori():
    """
    Verifica che il modello neuro-lessicale (BERT + RAG) possa essere scelto a priori
    (sia tramite checkpoint BERT o backend='neuro_lexical', sia tramite use_rag=True
    su un modello BERT) senza tentare la connessione a LLM esterni e senza etichette di fallback.
    """
    assert is_bert_checkpoint("CNR-ILC/gs-GreBerta") is True
    assert is_bert_checkpoint("CNR-ILC/gs-aristoBERTo") is True
    assert is_bert_checkpoint("CNR-ILC/gs-Logion") is True
    assert is_bert_checkpoint("Qwen/Qwen2.5-72B-Instruct") is False
    assert is_bert_checkpoint("meta-llama/Llama-3.3-70B-Instruct") is False

    corpus = [
        "[Corpus: tlg | Hom. Il. 5.31] Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα",
    ]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_greek_embedder, k=1)

    with (
        patch("models.rag.inference.build_dspy_lm") as mock_build_lm,
        patch(
            "models.rag.inference._get_cached_mlm",
            return_value=(MagicMock(), MagicMock()),
        ),
        patch(
            "models.rag.inference.fill_mask",
            return_value=[("λητα", -0.2), ("πολι", -1.4)],
        ),
    ):
        results, details = fill_mask_rag(
            text="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
            checkpoint="CNR-ILC/gs-GreBerta",
            backend="neuro_lexical",
            retriever=retriever,
            K=5,
            return_details=True,
        )
        # Non deve mai invocare build_dspy_lm quando il modello scelto è BERT / neuro_lexical
        mock_build_lm.assert_not_called()

    assert len(results) >= 1
    assert results[0][0] == "λητα"
    assert "neuro-lessicale locale" in details["philological_reasoning"]
    assert "fallback automatico" not in details["philological_reasoning"]

    # Verifica anche l'accostamento on-the-fly BERT + RAG tramite use_rag=True in SuggestionsService
    mock_collection = MagicMock()
    sugg_service = SuggestionsService(
        db_collection=mock_collection,
        gridfs=MagicMock(),
        feedback_db=MagicMock(),
    )
    bert_id = ObjectId()
    mock_collection.find_one = AsyncMock(
        return_value={
            "_id": bert_id,
            "CHECKPOINT": "CNR-ILC/gs-aristoBERTo",
            "TYPE": ModelType.BERT,
        }
    )
    with patch(
        "models.rag.inference.fill_mask_rag",
        return_value=(
            [("λητα", 0.92)],
            {
                "philological_reasoning": "Sintesi filologica eseguita in modalità neuro-lessicale locale (Retrieval Ibrido BM25+gs-aristoBERTo + HCB Beam Search)",
                "retrieved_passages": ["[Corpus: tlg | Hom. Il. 5.31] Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα"],
                "all_retrieved_passages": ["[Corpus: tlg | Hom. Il. 5.31] Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα"],
                "candidate_attestations": {},
                "candidate_rationales": {"λητα": "Completa la forma τειχεσιβλητα."},
                "tlg_attestations": {"λητα": {"tlg_attested": True, "reconstructed_word": "τειχεσιβλητα"}},
            },
        ),
    ) as mock_rag:
        rag_bert_preds = await sugg_service.get_predictions(
            model_id=str(bert_id),
            context="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
            use_rag=True,
        )
        mock_rag.assert_called_once()
        assert mock_rag.call_args.kwargs["checkpoint"] == "CNR-ILC/gs-aristoBERTo"
        assert mock_rag.call_args.kwargs["backend"] == "neuro_lexical"

    assert len(rag_bert_preds) == 1
    assert rag_bert_preds[0]["token_str"] == "λητα"
    assert "gs-aristoBERTo" in rag_bert_preds[0]["philological_reasoning"]


@pytest.mark.asyncio
async def test_batch_parallel_predictions_with_barrier():
    """
    Verifica che `get_batch_predictions` esegua in parallelo le chiamate ai modelli consultati
    sincronizzandole tramite barriera (`asyncio.Barrier`) e restituendo i metadati del modello
    di provenienza per ciascuna suggestion box.
    """
    bert_id = ObjectId()
    rag_id = ObjectId()
    models_db = {
        bert_id: {
            "_id": bert_id,
            "CHECKPOINT": "CNR-ILC/gs-GreBerta",
            "TYPE": ModelType.BERT,
        },
        rag_id: {
            "_id": rag_id,
            "CHECKPOINT": "Qwen/Qwen2.5-72B-Instruct",
            "BACKEND": "auto",
            "TOP_K_PASSAGES": 5,
            "TYPE": ModelType.RAG,
        },
    }

    mock_collection = MagicMock()
    mock_collection.find_one = AsyncMock(
        side_effect=lambda q: models_db.get(q.get("_id"))
    )
    sugg_service = SuggestionsService(
        db_collection=mock_collection,
        gridfs=MagicMock(),
        feedback_db=MagicMock(),
    )
    sugg_service._bert_cache["CNR-ILC/gs-GreBerta"] = (MagicMock(), MagicMock())

    with (
        patch(
            "backend.api.services.suggestions_service.fill_mask",
            return_value=[("λητα", 0.85)],
        ),
        patch(
            "models.rag.inference.fill_mask_rag",
            return_value=([("βλητα", 0.91)], {"philological_reasoning": "Analisi Qwen"}),
        ),
    ):
        batch_res = await sugg_service.get_batch_predictions(
            model_ids=[str(bert_id), str(rag_id)],
            context="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσι[....]",
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
            use_rag=False,
        )

    assert len(batch_res) == 2
    assert batch_res[0]["model_id"] == str(bert_id)
    assert batch_res[0]["model_label"] == "gs-GreBerta"
    assert batch_res[0]["model_type"] == "BERT"
    assert batch_res[0]["predictions"][0]["token_str"] == "λητα"

    assert batch_res[1]["model_id"] == str(rag_id)
    assert batch_res[1]["model_label"] == "Qwen2.5-72B-Instruct"
    assert batch_res[1]["model_type"] == "RAG"
    assert batch_res[1]["predictions"][0]["token_str"] == "βλητα"


@pytest.mark.asyncio
async def test_sublinear_dot_validation_rejection():
    """
    Verifica che stringhe contenenti punti sublineari (U+0323) vengano rifiutate
    sollevando `InvalidContextError` con messaggio 'la stringa contiene carattere sconosciuti'.
    """
    from backend.api.exceptions import InvalidContextError

    sugg_service = SuggestionsService(
        db_collection=MagicMock(),
        gridfs=MagicMock(),
        feedback_db=MagicMock(),
    )
    # Contesto con punto sublineare U+0323 (es. α̣)
    bad_context = "τὰ κατ' α\u0323ὐτὰ [....] ὑπὲρ"
    with pytest.raises(InvalidContextError, match="la stringa contiene carattere sconosciuti"):
        await sugg_service.get_predictions(
            model_id=str(ObjectId()),
            context=bad_context,
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
        )


@pytest.mark.asyncio
async def test_editor_markers_validation_rejection():
    """
    Verifica che contesti contenenti caratteri di aggiunta (<>) o rimozione ({})
    degli editori vengano rifiutati sollevando `InvalidContextError`.
    """
    from backend.api.exceptions import InvalidContextError

    sugg_service = SuggestionsService(
        db_collection=MagicMock(),
        gridfs=MagicMock(),
        feedback_db=MagicMock(),
    )
    # Contesto con aggiunta dell'editore (<>)
    bad_addition = "τὰ <κατ'> αὐτὰ [....] ὑπὲρ"
    with pytest.raises(InvalidContextError, match="la stringa contiene carattere sconosciuti"):
        await sugg_service.get_predictions(
            model_id=str(ObjectId()),
            context=bad_addition,
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
        )

    # Contesto con rimozione dell'editore ({})
    bad_deletion = "τὰ {κατ'} αὐτὰ [....] ὑπὲρ"
    with pytest.raises(InvalidContextError, match="la stringa contiene carattere sconosciuti"):
        await sugg_service.get_predictions(
            model_id=str(ObjectId()),
            context=bad_deletion,
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
        )


@pytest.mark.asyncio
async def test_session_id_propagation_in_suggestions_service():
    """
    Verifica che `SuggestionsService.get_predictions` e `get_batch_predictions`
    inoltrino `session_id` (e `model_id`) a `fill_mask_rag` quando valorizzato,
    preservando la retrocompatibilità quando è omesso.
    """
    rag_id = ObjectId()
    mock_collection = MagicMock()
    mock_collection.find_one = AsyncMock(
        return_value={
            "_id": rag_id,
            "CHECKPOINT": "Qwen/Qwen2.5-72B-Instruct",
            "BACKEND": "auto",
            "TOP_K_PASSAGES": 5,
            "TYPE": ModelType.RAG,
        }
    )
    sugg_service = SuggestionsService(
        db_collection=mock_collection,
        gridfs=MagicMock(),
        feedback_db=MagicMock(),
    )

    with patch(
        "models.rag.inference.fill_mask_rag",
        return_value=([("λητα", 0.9)], {"philological_reasoning": "Test"}),
    ) as mock_rag:
        await sugg_service.get_predictions(
            model_id=str(rag_id),
            context="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
            session_id="sess-xyz-123",
        )
        assert mock_rag.call_args.kwargs["session_id"] == "sess-xyz-123"
        assert mock_rag.call_args.kwargs["model_id"] == str(rag_id)

        await sugg_service.get_batch_predictions(
            model_ids=[str(rag_id)],
            context="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
            session_id="sess-batch-999",
        )
        assert mock_rag.call_args.kwargs["session_id"] == "sess-batch-999"

        # Quando session_id è omesso non viene aggiunto alcun kwarg superfluo
        await sugg_service.get_predictions(
            model_id=str(rag_id),
            context="Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]",
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
        )
        assert "session_id" not in mock_rag.call_args.kwargs


@pytest.mark.asyncio
async def test_uppercase_greek_around_lacuna_preserves_sentence_case_and_affixes():
    """
    Verifica che lettere maiuscole (anche con diacritici combinatori) adiacenti alla lacuna
    vengano estratte correttamente come prefissi/suffissi e che il contesto originale non
    venga convertito in minuscolo nella sentence restituita da _predict_bert e _predict_rag.
    """
    from models.bert.inference.vocab import extract_lacuna_affixes
    from models.rag.modules import extract_lacuna_metadata

    # Diacritico combinatorio non precomposto su maiuscola (Α + U+0313)
    decomposed_ctx = "Α\u0313νθεντ[...]ου"
    pref, suff = extract_lacuna_affixes(decomposed_ctx)
    assert pref == "Ἀνθεντ"
    assert suff == "ου"

    meta = extract_lacuna_metadata(decomposed_ctx)
    assert meta["word_prefix"] == "Ἀνθεντ"
    assert meta["word_suffix"] == "ου"

    mock_collection = MagicMock()
    sugg_service = SuggestionsService(
        db_collection=mock_collection,
        gridfs=MagicMock(),
        feedback_db=MagicMock(),
    )

    bert_id = ObjectId()
    mock_collection.find_one = AsyncMock(
        return_value={
            "_id": bert_id,
            "CHECKPOINT": "CNR-ILC/gs-GreBerta",
            "TYPE": ModelType.BERT,
        }
    )
    sugg_service._bert_cache["CNR-ILC/gs-GreBerta"] = (MagicMock(), MagicMock())
    with patch(
        "backend.api.services.suggestions_service.fill_mask",
        return_value=[("ΛΗΤΑ", 0.9)],
    ):
        bert_preds = await sugg_service.get_predictions(
            model_id=str(bert_id),
            context="Ἆρες Ἆρες ΤΕΙΧΕΣΙΒ[....]",
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
        )
    assert bert_preds[0]["sentence"] == "Ἆρες Ἆρες ΤΕΙΧΕΣΙΒλητα"
    assert bert_preds[0]["reconstructed_word"] == "τειχεσιβλητα"

    rag_id = ObjectId()
    mock_collection.find_one = AsyncMock(
        return_value={
            "_id": rag_id,
            "CHECKPOINT": "Qwen/Qwen2.5-7B-Instruct",
            "BACKEND": "auto",
            "TOP_K_PASSAGES": 5,
            "TYPE": ModelType.RAG,
        }
    )
    with patch(
        "models.rag.inference.fill_mask_rag",
        return_value=(
            [("λητα", 0.95)],
            {"tlg_attestations": {"λητα": {"tlg_attested": True, "reconstructed_word": "τειχεσιβλητα"}}},
        ),
    ):
        rag_preds = await sugg_service.get_predictions(
            model_id=str(rag_id),
            context="Ἆρες Ἆρες ΤΕΙΧΕΣΙΒ[....]",
            num_tokens=1,
            num_predictions=PredictionCount.FIVE,
        )
    assert rag_preds[0]["sentence"] == "Ἆρες Ἆρες ΤΕΙΧΕΣΙΒλητα"
    assert rag_preds[0]["reconstructed_word"] == "τειχεσιβλητα"


def test_attestation_score_calibration_reranks_double_attested_over_tlg_only():
    """
    Verifica la calibrazione pre-ranking a 4 livelli basata sulle attestazioni (TLG + Retriever):
    1. `calibrate_candidate_attestation_score` rispetta l'ordinamento Tier 1 > Tier 2 > Tier 3 > Tier 4
       e distingue i candidati confermati dal modello rispetto ai soli match per affisso (`is_index_only`).
    2. In `fill_mask_rag` (sia con `DummyLM` sia in modalità `neuro_lexical` BERT+RAG), un candidato
       con confidenza iniziale inferiore ma attestato sia nel TLG sia dal retriever scavalca
       un candidato attestato solo lessicamente nel TLG (Tier 3) o non attestato (Tier 4),
       con separazione softmax amplificata da `RAG_SOFTMAX_TEMPERATURE` e nota in CoT di 2° livello.
    3. Un candidato estratto solo da `match_affix_words` senza supporto di BERT/LLM non scavalca
       un candidato generato dal modello contestuale e confermato sia nel TLG sia nei corpora.
    """
    assert 0.0 < RAG_SOFTMAX_TEMPERATURE < 1.0

    # 1. Test diretto sui 4 tier della funzione di calibrazione
    base = 0.80
    s_t1, t1 = calibrate_candidate_attestation_score(
        base_score=base,
        is_tlg_attested=True,
        attestations=[{"source_type": "retrieved_passage", "doc_freq": 3}],
    )
    s_t2, t2 = calibrate_candidate_attestation_score(
        base_score=base,
        is_tlg_attested=True,
        attestations=[{"source_type": "corpus_index", "doc_freq": 3}],
        is_index_only=False,
    )
    s_t2_idx, t2_idx = calibrate_candidate_attestation_score(
        base_score=base,
        is_tlg_attested=True,
        attestations=[{"source_type": "corpus_index", "doc_freq": 3}],
        is_index_only=True,
    )
    s_t3_tlg, t3_tlg = calibrate_candidate_attestation_score(
        base_score=base,
        is_tlg_attested=True,
        attestations=[],
    )
    s_t3_corp, t3_corp = calibrate_candidate_attestation_score(
        base_score=base,
        is_tlg_attested=False,
        attestations=[{"source_type": "retrieved_passage", "doc_freq": 1}],
    )
    s_t4, t4 = calibrate_candidate_attestation_score(
        base_score=base,
        is_tlg_attested=False,
        attestations=[],
    )

    assert (t1, t2, t2_idx, t3_tlg, t3_corp, t4) == (1, 2, 2, 3, 3, 4)
    assert s_t1 > s_t2 > s_t2_idx > s_t3_tlg > s_t4
    assert s_t3_corp > s_t4

    # 2. End-to-end LLM + RAG: Tier 1 (TLG + retrieved_passage) supera Tier 3 (solo TLG) e Tier 4
    # Nota: il passo parallelo contiene 'νόμον' senza vicino comune ('ἔθηκαν'), così il reranking
    # dipende interamente dalla calibrazione pre-ranking e non da extract_parallel_attestations.
    llm_corpus = [
        "[Corpus: tlg | Leges] περὶ τούτων νόμον κείμενον ἀνέγραψαν",
    ]
    llm_retriever = GreekHybridRetriever(
        corpus=llm_corpus,
        embedder=_dummy_greek_embedder,
        k=1,
    )
    dummy_lm = DummyLM(
        [
            {
                "philological_reasoning": "Analisi sintattica del complemento oggetto.",
                "candidates": [
                    {"supplement": "ζζζζζ", "confidence": 0.90, "rationale": "Ipotesi non attestata."},
                    {"supplement": "λόγον", "confidence": 0.88, "rationale": "Attestato solo nel lessico TLG."},
                    {"supplement": "νόμον", "confidence": 0.78, "rationale": "Coerente col passo legale."},
                ],
            }
        ]
    )
    llm_preds, llm_details = fill_mask_rag(
        text="ἐνταῦθα δὲ [.....] ἔθηκαν οἱ παλαιοί",
        lm=dummy_lm,
        retriever=llm_retriever,
        top_k_passages=1,
        K=5,
        normalize_probs=True,
        return_details=True,
    )

    assert [tok for tok, _ in llm_preds] == ["νομον", "λογον", "ζζζζζ"]
    assert math.isclose(sum(score for _, score in llm_preds), 1.0, rel_tol=1e-5)
    assert llm_preds[0][1] > llm_preds[1][1] > llm_preds[2][1]
    assert llm_details["tlg_attestations"]["νομον"]["attestation_tier"] == 1
    assert llm_details["tlg_attestations"]["λογον"]["attestation_tier"] == 3
    assert llm_details["tlg_attestations"]["ζζζζζ"]["attestation_tier"] == 4
    assert "doppia attestazione" in llm_details["candidate_rationales"]["νομον"]

    # 3. End-to-end BERT + RAG (neuro_lexical): Tier 2 (TLG + corpus_index) supera Tier 3 (solo TLG)
    # Costruiamo 26 passaggi dove i primi 25 contengono parole della query e solo il 26° contiene 'τύπον',
    # così 'τυπον' resta fuori da all_retrieved_passages (pool=25) ma è presente in corpus_index.
    nl_corpus = [
        f"[Corpus: DCLP | P. Filler {i}] ἐνταῦθα δὲ ἔθηκαν οἱ παλαιοί ῥῆμα_{i}"
        for i in range(25)
    ] + [
        "[Corpus: tlg | Plato Leg.] περὶ τούτων τύπον κείμενον ἀνέγραψαν",
    ]
    nl_retriever = GreekHybridRetriever(
        corpus=nl_corpus,
        embedder=_dummy_greek_embedder,
        k=1,
    )
    with (
        patch(
            "models.rag.inference._get_cached_mlm",
            return_value=(MagicMock(), MagicMock()),
        ),
        patch(
            "models.rag.inference.fill_mask",
            return_value=[("λογον", -0.2), ("τυπον", -0.4)],
        ),
    ):
        nl_preds, nl_details = fill_mask_rag(
            text="ἐνταῦθα δὲ [.....] ἔθηκαν οἱ παλαιοί",
            checkpoint="CNR-ILC/gs-GreBerta",
            backend="neuro_lexical",
            retriever=nl_retriever,
            top_k_passages=1,
            K=5,
            normalize_probs=True,
            return_details=True,
        )

    assert [tok for tok, _ in nl_preds] == ["τυπον", "λογον"]
    assert nl_details["tlg_attestations"]["τυπον"]["attestation_tier"] == 2
    assert nl_details["tlg_attestations"]["λογον"]["attestation_tier"] == 3
    assert "doppia attestazione" in nl_details["candidate_rationales"]["τυπον"]

    # 4. Protezione contro candidati index-only (match_affix_words senza supporto BERT):
    # 'ἄνθρωπος' occorre in 10 documenti ma non è proposto da BERT, mentre 'ἀνθρώπων' è proposto da BERT
    # ed è attestato sia nel TLG sia nel corpus.
    idx_corpus = [
        f"[Corpus: tlg | Doc {i}] περὶ δὲ τοῦτο ἄνθρωπος ἀγαθός ἐστιν ἀριθμὸς_{i}"
        for i in range(10)
    ] + [
        "[Corpus: tlg | Doc 10] περὶ δὲ τοῦτο ἀνθρώπων ἀγαθῶν βίος",
    ]
    idx_retriever = GreekHybridRetriever(
        corpus=idx_corpus,
        embedder=_dummy_greek_embedder,
        k=1,
    )
    with (
        patch(
            "models.rag.inference._get_cached_mlm",
            return_value=(MagicMock(), MagicMock()),
        ),
        patch(
            "models.rag.inference.fill_mask",
            return_value=[("ων", -0.2)],
        ),
    ):
        idx_preds, _idx_details = fill_mask_rag(
            text="καὶ τούτων ἀνθρωπ[..] ἀγαθῶν",
            checkpoint="CNR-ILC/gs-GreBerta",
            backend="neuro_lexical",
            retriever=idx_retriever,
            top_k_passages=1,
            K=5,
            normalize_probs=True,
            return_details=True,
        )

    assert idx_preds[0][0] == "ων"
    assert any(tok == "οσ" for tok, _ in idx_preds)


def test_build_rag_corpus_extra_dirs_author_map_and_work_stratification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import json

    base_dir = tmp_path / "data"
    extra_dir = base_dir / "rag_corpora"
    base_dir.mkdir()
    extra_dir.mkdir()

    # Opera filosofica molto lunga (20 blocchi distinti) in base_dir
    base_tlg = [
        {
            "corpus_id": "tlg",
            "file_id": "tlg0059001.xml",
            "title": "Respublica",
            "language": "grc",
            "training_text": f"περὶ δικαιοσύνης καὶ πόλεως λόγος ἀγαθὸς ἀριθμὸς_{i} ἐν τῷ διαλόγῳ",
        }
        for i in range(20)
    ]
    (base_dir / "tlg_0.json").write_text(json.dumps(base_tlg), encoding="utf-8")

    # 5 opere brevi (1 blocco ciascuna) + 1 duplicato di tlg0059001 in extra_dir
    extra_tlg = [
        {
            "corpus_id": "tlg",
            "file_id": f"tlg001200{i}.xml",
            "title": f"Poema_{i}",
            "author": "Homerus",
            "language": "grc",
            "training_text": f"μῆνιν ἄειδε θεὰ πηληϊάδεω ἀχιλλῆος ἔπος_{i} ὀλύμπια δώματ",
        }
        for i in range(1, 6)
    ] + [
        {
            "corpus_id": "tlg",
            "file_id": "tlg0059001.xml",
            "title": "Respublica DUPLICATE",
            "language": "grc",
            "training_text": "διπλοῦν κείμενον ὅπερ οὐ δεῖ εἰσαχθῆναι πάλιν",
        }
    ]
    (extra_dir / "tlg_rag_0.json").write_text(json.dumps(extra_tlg), encoding="utf-8")
    (extra_dir / "tlg_author_map.json").write_text(
        json.dumps({"tlg0059001.xml": "Plato", "tlg0012001.xml": "Homerus"}),
        encoding="utf-8",
    )
    (extra_dir / "selection_import_report.json").write_text(
        json.dumps({"total_selection_works": 5}), encoding="utf-8"
    )

    monkeypatch.setattr("backend.core.cleaner.DATA_PATH", base_dir)
    corpus = build_rag_corpus_from_data(
        corpus_set=["tlg"],
        max_passages=8,
        extra_data_dirs=[extra_dir],
        use_default_extra_dirs=False,
        stratify_by_work=True,
    )

    assert len(corpus) == 8
    sources = [parse_passage_metadata(p)["source_id"] for p in corpus]
    # Tutte e 6 le opere distinte devono essere rappresentate almeno una volta prima del 2° giro
    assert "Plato — Respublica" in sources
    for i in range(1, 6):
        assert f"Homerus — Poema_{i}" in sources
    # Il duplicato di tlg0059001 in extra_dir non deve essere stato incluso
    assert all("Respublica DUPLICATE" not in s for s in sources)
    assert all("διπλοῦν κείμενον" not in p for p in corpus)

    # Verifica risoluzione attestazioni con il nuovo header Autore — Opera
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_greek_embedder, k=2)
    atts = resolve_candidate_attestations(
        supplement="ος",
        word_prefix="λογ",
        retriever=retriever,
    )
    assert atts
    assert atts[0]["corpus_id"] == "tlg"
    assert atts[0]["source_id"] == "Plato — Respublica"


def test_greek_rag_infiller_deepcopy_shares_retriever_without_warnings(caplog):
    """
    Verifica che `GreekRAGInfiller.deepcopy()` (usato da `MIPROv2` e `BootstrapFewShot`)
    cloni in modo indipendente i predittori DSPy ma mantenga per riferimento
    `GreekHybridRetriever` (che contiene `dspy.Embeddings`/`Unbatchify`), senza
    emettere warning né errori di `__del__` su `stop_event`.
    """
    import logging

    corpus = [
        "[Corpus: tlg | Plato] ἐνταῦθα δὲ καὶ τοὺς λόγους αὐτοὺς καθ' αὑτοὺς",
        "[Corpus: DCLP | P. Bagnall. 13] Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβλῆτα",
    ]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_dummy_greek_embedder, k=1)
    student = GreekRAGInfiller(retriever=retriever, top_k_passages=1)

    with caplog.at_level(logging.WARNING):
        cloned = student.deepcopy()

    assert cloned is not student
    assert cloned.retriever is retriever
    assert cloned.generate_infill is not student.generate_infill
    assert cloned.refine_infill is not student.refine_infill
    assert "Failed to deep copy attribute 'retriever'" not in caplog.text

    # Verifica che le mutazioni sui predittori del clone non tocchino l'originale
    cloned.generate_infill.signature = cloned.generate_infill.signature.with_instructions(
        "Istruzione ottimizzata di prova."
    )
    assert (
        student.generate_infill.signature.instructions
        != cloned.generate_infill.signature.instructions
    )


def test_selective_opt_in_compiled_program_routes_and_env(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.api.main import app
    from backend.api.routes.models import get_service
    from backend.config.settings import parse_rag_compiled_programs_env

    # 1. Parsing env opt-in (vuoto di default, supporta sia JSON sia key=value)
    assert parse_rag_compiled_programs_env("") == {}
    assert parse_rag_compiled_programs_env(
        '{"Qwen/Qwen2.5-72B-Instruct": "models/rag/checkpoints/compiled_rag_qwen2_5_72b_instruct.json"}'
    ) == {
        "Qwen/Qwen2.5-72B-Instruct": "models/rag/checkpoints/compiled_rag_qwen2_5_72b_instruct.json"
    }
    assert parse_rag_compiled_programs_env(
        "Qwen/Qwen2.5-72B-Instruct=a.json, meta-llama/Llama-3.3-70B-Instruct=b.json"
    ) == {
        "Qwen/Qwen2.5-72B-Instruct": "a.json",
        "meta-llama/Llama-3.3-70B-Instruct": "b.json",
    }

    compiled_file = tmp_path / "compiled_rag_optin.json"
    compiled_file.write_text('{"generate_infill": {"demos": []}}', encoding="utf-8")

    rag_id = ObjectId()
    bert_id = ObjectId()
    store = {
        str(rag_id): {
            "_id": rag_id,
            "CHECKPOINT": "Qwen/Qwen2.5-72B-Instruct",
            "BACKEND": "auto",
            "TOP_K_PASSAGES": 5,
            "COMPILED_PROGRAM_PATH": None,
            "TYPE": ModelType.RAG,
        },
        str(bert_id): {
            "_id": bert_id,
            "CHECKPOINT": "CNR-ILC/gs-GreBerta",
            "TYPE": ModelType.BERT,
        },
    }

    async def _fake_find_one(query):
        oid = query.get("_id")
        if oid is not None:
            doc = store.get(str(oid))
            return dict(doc) if doc else None
        for doc in store.values():
            if all(doc.get(k) == v for k, v in query.items()):
                return dict(doc)
        return None

    async def _fake_insert_one(doc):
        new_id = ObjectId()
        saved = dict(doc)
        saved["_id"] = new_id
        store[str(new_id)] = saved
        return MagicMock(inserted_id=new_id)

    async def _fake_update_one(filt, update):
        doc = store.get(str(filt.get("_id")))
        if doc and "$set" in update:
            doc.update(update["$set"])
        return MagicMock(matched_count=1 if doc else 0)

    mock_collection = MagicMock()
    mock_collection.find_one = AsyncMock(side_effect=_fake_find_one)
    mock_collection.insert_one = AsyncMock(side_effect=_fake_insert_one)
    mock_collection.update_one = AsyncMock(side_effect=_fake_update_one)

    service = ModelService(db_collection=mock_collection, gridfs=MagicMock())
    app.dependency_overrides[get_service] = lambda: service
    try:
        client = TestClient(app)

        # 2. POST /models rifiuta percorsi inesistenti (400) e accetta path validi (201)
        resp_bad_post = client.post(
            "/models",
            json={
                "CHECKPOINT": "meta-llama/Llama-3.1-8B-Instruct",
                "BACKEND": "auto",
                "TOP_K_PASSAGES": 5,
                "COMPILED_PROGRAM_PATH": str(tmp_path / "missing.json"),
                "TYPE": "RAG",
            },
        )
        assert resp_bad_post.status_code == 400

        resp_ok_post = client.post(
            "/models",
            json={
                "CHECKPOINT": "meta-llama/Llama-3.1-8B-Instruct",
                "BACKEND": "auto",
                "TOP_K_PASSAGES": 5,
                "COMPILED_PROGRAM_PATH": str(compiled_file),
                "TYPE": "RAG",
            },
        )
        assert resp_ok_post.status_code == 201

        # 3. PATCH /models/{id} attiva selettivamente il JSON sul modello RAG esistente
        resp_patch_on = client.patch(
            f"/models/{rag_id}",
            json={"COMPILED_PROGRAM_PATH": str(compiled_file)},
        )
        assert resp_patch_on.status_code == 200
        assert resp_patch_on.json()["model"]["COMPILED_PROGRAM_PATH"] == str(compiled_file)

        # 4. PATCH /models/{id} con null ripristina la modalità base
        resp_patch_off = client.patch(
            f"/models/{rag_id}",
            json={"COMPILED_PROGRAM_PATH": None},
        )
        assert resp_patch_off.status_code == 200
        assert resp_patch_off.json()["model"]["COMPILED_PROGRAM_PATH"] is None

        # 5. PATCH rifiuta file assenti o modelli non-RAG con 400
        resp_patch_missing = client.patch(
            f"/models/{rag_id}",
            json={"COMPILED_PROGRAM_PATH": str(tmp_path / "missing.json")},
        )
        assert resp_patch_missing.status_code == 400

        resp_patch_bert = client.patch(
            f"/models/{bert_id}",
            json={"COMPILED_PROGRAM_PATH": str(compiled_file)},
        )
        assert resp_patch_bert.status_code == 400
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_init_models_applies_selective_opt_in_map(tmp_path: Path, monkeypatch):
    compiled_file = tmp_path / "compiled_rag_qwen2_5_72b_instruct.json"
    compiled_file.write_text('{"generate_infill": {"demos": []}}', encoding="utf-8")

    monkeypatch.setattr(
        "backend.api.services.model_service.RAG_COMPILED_PROGRAMS",
        {"Qwen/Qwen2.5-72B-Instruct": str(compiled_file)},
    )

    mock_collection = MagicMock()
    mock_collection.find_one = AsyncMock(return_value=None)
    inserted_counter = 0

    async def _fake_insert(doc):
        nonlocal inserted_counter
        inserted_counter += 1
        return MagicMock(inserted_id=f"id-{inserted_counter}")

    mock_collection.insert_one = AsyncMock(side_effect=_fake_insert)
    service = ModelService(db_collection=mock_collection, gridfs=MagicMock())

    with patch.object(
        service, "_create_ngram_model_from_params", new=AsyncMock(return_value="ngram-id")
    ), patch.object(
        service, "_create_bert_model_from_checkpoint", new=AsyncMock(return_value="bert-id")
    ):
        await service.init_models()

    inserted_docs = [call.args[0] for call in mock_collection.insert_one.call_args_list]
    qwen_doc = next(
        d for d in inserted_docs if d.get("CHECKPOINT") == "Qwen/Qwen2.5-72B-Instruct"
    )
    llama_doc = next(
        d for d in inserted_docs if d.get("CHECKPOINT") == "meta-llama/Llama-3.3-70B-Instruct"
    )
    assert qwen_doc["COMPILED_PROGRAM_PATH"] == str(compiled_file)
    assert llama_doc["COMPILED_PROGRAM_PATH"] is None


def test_evaluate_rag_compiled_vs_baseline_with_dummylm(tmp_path: Path):
    # Salva un programma DSPy reale compilato/base su disco per il confronto
    prog = GreekRAGInfiller(retriever=None, enable_refinement=False)
    compiled_file = tmp_path / "compiled_test.json"
    prog.save(str(compiled_file))

    cases = [
        DevCase(
            x="ἐνταῦθα δὲ [...] τοὺς λόγους",
            y=["καὶ"],
            gap_length=3,
            corpus_id="tlg",
            file_id="tlg0007081.xml",
            gap_type="word",
        )
    ]

    dummy_lm = DummyLM(
        [
            # Baseline
            {
                "philological_reasoning": "Tentativo baseline errato.",
                "candidates": [{"supplement": "γὰρ", "confidence": 0.9}],
            },
            # Compiled
            {
                "philological_reasoning": "Connettivo καί esatto.",
                "candidates": [{"supplement": "καὶ", "confidence": 0.95}],
            },
        ]
    )

    report = evaluate_rag_compiled_vs_baseline(
        cases=cases,
        compiled_program_path=compiled_file,
        lm=dummy_lm,
        retriever=None,
        top_k_passages=0,
    )
    assert report["baseline"]["overall"]["top1"] == 0.0
    assert report["compiled"]["overall"]["top1"] == 100.0
    assert report["delta"]["overall"]["top1"] == 100.0
    md = format_rag_compiled_comparison_markdown(report, model_name="Qwen/Qwen2.5-72B-Instruct")
    assert "Baseline Top-1" in md
    assert "+100.00 pp" in md


def test_normalize_and_load_manual_demos_simplified_and_raw_formats(tmp_path: Path):
    from models.rag.icl import load_manual_demos_from_json, normalize_manual_demos

    # 1. Formato semplificato con sintassi UI `*...*` e lacuna contestuale `[...]`
    simplified = [
        {
            "context_with_gap": "εἰ μόνοϲ [...] ὁ πλημ*..*λῶν λαλεῖν ὀκνήϲειε",
            "supplement": "με",
            "text_category": "phil.",
            "alternatives": ["κα", "το"],
        }
    ]
    norm = normalize_manual_demos(simplified)
    assert len(norm) == 1
    d = norm[0]
    assert "[..]" in d["context_with_gap"]
    assert "<UNK>" in d["context_with_gap"]
    assert "Filosofia" in d["text_category"]
    assert "esattamente 2 lettere" in d["gap_constraints"]
    assert d["retrieved_passages"] == []
    assert d["candidates"][0]["supplement"] == "με"
    assert "πλημμελῶν" in d["candidates"][0]["rationale"]
    assert d["candidates"][1]["supplement"] == "κα"
    assert "Sul piano spaziale" in d["philological_reasoning"]

    # 2. Formato raw completo e caricamento da file JSON + oggetto `{"demos": [...]}`
    raw_file = tmp_path / "demos.json"
    raw_payload = {
        "demos": [
            {
                "context_with_gap": "τοῦτο [..] ἀληθές",
                "text_category": "Filosofia (phil.)",
                "gap_constraints": "esattamente 2 lettere greche",
                "retrieved_passages": ["[Corpus: tlg | Plat.] τοῦτο γε ἀληθές."],
                "num_candidates": 5,
                "philological_reasoning": "Ragionamento manuale completo.",
                "candidates": [{"supplement": "γε", "confidence": 0.9, "rationale": "Particella."}],
                "extra_ignored_field": "non deve restare",
            }
        ]
    }
    raw_file.write_text(json.dumps(raw_payload, ensure_ascii=False), encoding="utf-8")
    loaded = load_manual_demos_from_json(raw_file)
    assert len(loaded) == 1
    assert "extra_ignored_field" not in loaded[0]
    assert loaded[0]["philological_reasoning"] == "Ragionamento manuale completo."
    assert loaded[0]["retrieved_passages"] == ["[Corpus: tlg | Plat.] τοῦτο γε ἀληθές."]

    # 3. Validazione errori
    with pytest.raises(ValueError, match="lacuna"):
        normalize_manual_demos([{"context_with_gap": "testo senza lacuna", "supplement": "με"}])
    with pytest.raises(ValueError, match="supplement"):
        normalize_manual_demos([{"context_with_gap": "τοῦτο [..] ἀληθές"}])


def test_fill_mask_rag_and_cli_inject_manual_demos_without_retrieval(tmp_path: Path, monkeypatch):
    from models.rag.inference import main as inference_cli_main

    dummy_lm = DummyLM(
        [
            {
                "philological_reasoning": "Iniezione manuale verificata senza retrieval dei demo.",
                "candidates": [{"supplement": "γὰρ", "confidence": 0.95, "rationale": "Particella esplicativa."}],
            }
        ]
    )
    preds, details = fill_mask_rag(
        text="τοῦτο [...] ἀληθές ἐστιν",
        lm=dummy_lm,
        retriever=None,
        use_default_retriever=False,
        top_k_passages=0,
        K=5,
        normalize_probs=True,
        return_details=True,
        demos=[
            {
                "context_with_gap": "εἰ μόνοϲ ὁ πλημ*..*λῶν λαλεῖν ὀκνήϲειε",
                "supplement": "με",
            }
        ],
    )
    assert preds and preds[0][0] == "γαρ"
    assert details["demos_count"] == 1
    assert details["retrieved_passages"] == []
    # Verifica che il demo sia effettivamente finito nei messaggi inviati al LM
    last_prompt = str(dummy_lm.history[-1])
    assert "πλημ[..]λῶν" in last_prompt

    # Verifica CLI --demos-json
    demos_file = tmp_path / "cli_demos.json"
    demos_file.write_text(
        json.dumps([{"context_with_gap": "καὶ [..] λόγον", "supplement": "τὸ"}]),
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def _fake_fill_mask_rag(**kwargs):
        captured.update(kwargs)
        return [("γαρ", 0.9)], {
            "text_categories": [],
            "text_category": "Non specificata",
            "gap_constraints": "3 lettere",
            "retrieved_passages": [],
            "philological_reasoning": "ok",
            "candidate_attestations": {},
            "usage": {},
        }

    monkeypatch.setattr("models.rag.inference.fill_mask_rag", _fake_fill_mask_rag)
    monkeypatch.setattr(
        "sys.argv",
        ["inference.py", "--text", "τοῦτο [...] ἀληθές", "--demos-json", str(demos_file)],
    )
    inference_cli_main()
    assert len(captured["demos"]) == 1
    assert captured["demos"][0]["candidates"][0]["supplement"] == "τὸ"


def test_fastapi_post_predictions_and_batch_with_manual_demos():
    from fastapi.testclient import TestClient

    from backend.api.main import app
    from backend.api.routes.predictions import get_service

    rag_id = ObjectId()
    bert_id = ObjectId()
    mock_collection = MagicMock()

    async def _find_one(query: dict[str, Any]):
        oid = query.get("_id")
        if oid == rag_id:
            return {
                "_id": rag_id,
                "CHECKPOINT": "Qwen/Qwen2.5-72B-Instruct",
                "BACKEND": "auto",
                "TOP_K_PASSAGES": 5,
                "TYPE": ModelType.RAG,
            }
        if oid == bert_id:
            return {
                "_id": bert_id,
                "CHECKPOINT": "CNR-ILC/gs-GreBerta",
                "TYPE": ModelType.BERT,
            }
        return None

    mock_collection.find_one = AsyncMock(side_effect=_find_one)
    sugg_service = SuggestionsService(db_collection=mock_collection, gridfs=MagicMock())
    app.dependency_overrides[get_service] = lambda: sugg_service

    captured_calls: list[dict[str, Any]] = []

    def _fake_fill_mask_rag(**kwargs):
        captured_calls.append(kwargs)
        return [("γαρ", 0.92)], {
            "philological_reasoning": "CoT con demo manuale.",
            "retrieved_passages": [],
            "all_retrieved_passages": [],
            "candidate_attestations": {},
            "candidate_rationales": {"γαρ": "Particella esplicativa."},
            "tlg_attestations": {"γαρ": {"tlg_attested": True, "reconstructed_word": "γαρ"}},
        }

    try:
        with patch("models.rag.inference.fill_mask_rag", side_effect=_fake_fill_mask_rag), patch.object(
            sugg_service,
            "_predict_bert",
            new=AsyncMock(
                return_value=[
                    {
                        "sentence": "τοῦτο γαρ ἀληθές",
                        "token_str": "γαρ",
                        "score": 0.88,
                        "tlg_attested": True,
                        "reconstructed_word": "γαρ",
                    }
                ]
            ),
        ):
            client = TestClient(app)

            # 1. POST /predictions con scheda semplificata
            resp_single = client.post(
                "/predictions",
                json={
                    "model_id": str(rag_id),
                    "context": "τοῦτο [...] ἀληθές",
                    "num_predictions": 5,
                    "demos": [
                        {
                            "context_with_gap": "εἰ μόνοϲ ὁ πλημ*..*λῶν λαλεῖν ὀκνήϲειε",
                            "supplement": "με",
                        }
                    ],
                },
            )
            assert resp_single.status_code == 200
            assert resp_single.json()["predictions"][0]["token_str"] == "γαρ"
            assert len(captured_calls) == 1
            assert len(captured_calls[0]["demos"]) == 1
            assert captured_calls[0]["demos"][0]["candidates"][0]["supplement"] == "με"

            # 2. POST /predictions/batch su RAG + BERT: i demos raggiungono solo RAG, BERT non fallisce
            captured_calls.clear()
            resp_batch = client.post(
                "/predictions/batch",
                json={
                    "model_ids": [str(rag_id), str(bert_id)],
                    "context": "τοῦτο [...] ἀληθές",
                    "num_predictions": 5,
                    "demos": [
                        {
                            "context_with_gap": "καὶ [..] λόγον",
                            "supplement": "τὸ",
                        }
                    ],
                },
            )
            assert resp_batch.status_code == 200
            assert len(resp_batch.json()["results"]) == 2
            assert len(captured_calls) == 1
            assert captured_calls[0]["demos"][0]["candidates"][0]["supplement"] == "τὸ"

            # 3. Demo invalido (manca supplement) -> HTTP 400
            resp_bad = client.post(
                "/predictions",
                json={
                    "model_id": str(rag_id),
                    "context": "τοῦτο [...] ἀληθές",
                    "num_predictions": 5,
                    "demos": [{"context_with_gap": "καὶ [..] λόγον"}],
                },
            )
            assert resp_bad.status_code == 400
    finally:
        app.dependency_overrides.clear()




