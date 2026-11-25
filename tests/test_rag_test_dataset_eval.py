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
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from dspy.utils.dummies import DummyLM

from models.rag.evaluation import (
    evaluate_model_on_rag_test_cases,
    evaluate_models_on_rag_test_dataset,
    format_rag_test_evaluation_markdown,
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
    assert audit["skipped_empty_count"] == 17
    quarantined_ids = {q["case_id"] for q in audit["quarantined"]}
    # Verifica che i principali refusi reali siano quarantenati e nessun falso positivo su casi validi noti
    for expected_q in ("gs-0081", "gs-0164", "gs-0188", "gs-0293", "gs-0329", "gs-0042", "gs-0025", "gs-0288"):
        assert expected_q in quarantined_ids
    for expected_valid in ("gs-0027", "gs-0078", "gs-0100", "gs-0196", "gs-0229", "gs-0243", "gs-0270", "gs-0313", "gs-0348"):
        assert expected_valid not in quarantined_ids

    by_id = {c.case_id: c for c in cases}
    assert len(by_id) == len(cases)
    assert "gs-0175" in by_id and "gs-0175#2" in by_id
    assert "οὐ[...]" in by_id["gs-0078"].x and "<UNK>" in by_id["gs-0078"].x
    assert by_id["gs-0031"].char_tolerance_hint == 1
    assert by_id["gs-0002"].char_tolerance_hint == 0

    subset, sub_sum = sample_balanced_subset(cases, target_size=250, seed=42)
    assert len(subset) == 250
    assert sub_sum["counts_by_difficulty"]["3"] == sum(1 for c in cases if c.difficulty == 3)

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
