"""
Test unitari offline (0 chiamate API) per il protocollo scientifico di valutazione RAG:
- Sanificazione omoglifi latini in `Frammento Testuale` e `Supplemento Parole` preservando `<UNK>`
- Clustering Union-Find e split Group-Disjoint con zero leakage tra colonne e sottostringhe
- `GreekIclExampleBank` label-free, regola diversità multi-parola e accoppiamento simmetrico No-RAG/With-RAG
- `No-RAG` puramente parametrico (senza re-ranking `tlg.wl.gz`), ablation offline `+TLG Lexicon`,
  matrice fattoriale 2x2 `{Zero-Shot, ICL} x {No-RAG, With-RAG}` e correzione Holm-Bonferroni
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from dspy.utils.dummies import DummyLM

from models.rag.evaluation import (
    compute_holm_bonferroni,
    evaluate_models_on_rag_test_dataset,
    format_rag_test_evaluation_markdown,
    recompute_lexicon_ablation_records,
)
from models.rag.icl import GreekIclExampleBank
from models.rag.inference import fill_mask_rag
from models.rag.rag_test_dataset import (
    RagTestCase,
    _fix_latin_homoglyphs_in_greek_text,
    build_case_context_clusters,
    load_rag_test_dataset,
    save_split_manifest,
    split_rag_test_dataset,
)
from models.rag.retriever import GreekHybridRetriever, normalize_for_retrieval


def _mini_embedder(texts: list[str]) -> np.ndarray:
    dim = 32
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        norm = normalize_for_retrieval(t)
        for idx in range(max(1, len(norm) - 2)):
            chunk = norm[idx : idx + 3]
            out[i, sum(ord(c) * (j + 1) for j, c in enumerate(chunk)) % dim] += 1.0
        n = np.linalg.norm(out[i])
        out[i] = out[i] / n if n > 0 else np.eye(1, dim, 0, dtype=np.float32)[0]
    return out


def _make_case(
    cid: str,
    pap: str,
    loc: str,
    x: str,
    y: list[str],
    diff: int = 1,
    gap_type: str = "default",
    is_mw: bool = False,
    tags: list[str] | None = None,
) -> RagTestCase:
    return RagTestCase(
        case_id=cid,
        row_index=0,
        difficulty=diff,
        papyrus=pap,
        location=loc,
        text_categories=["phil."],
        x=x,
        y=y,
        alternatives=[],
        gold_word=y[0],
        gap_length_dots=len(y[0].replace(" ", "")),
        gap_length_gold=len(y[0].replace(" ", "")),
        char_tolerance_hint=0,
        gap_type=gap_type,
        is_multi_word=is_mw,
        space_note="spazio noto",
        motivation_tags=tags or ["spazio", "grammatica", "sintassi"],
        paleography_note="",
        gold_reasoning="Accordo sintattico e morfologico.",
        gold_parallels="Plat. Phd. 101c",
        macro_context_note="Contesto filosofico.",
    )


def test_fix_latin_homoglyphs_preserves_unk_and_recovers_gs0398():
    fixed, changed = _fix_latin_homoglyphs_in_greek_text(
        "Mέντωρ *.......*oδε λέγουcιν <UNK> UNK"
    )
    assert changed is True
    assert fixed == "Μέντωρ *.......*οδε λέγουσιν <UNK> UNK"

    # Verifica reale su rag-test-dataset.csv: gs-0398 recuperato, gs-0391 resta in quarantena
    cases, audit = load_rag_test_dataset("rag-test-dataset.csv")
    valid_ids = {c.case_id for c in cases}
    quarantined_ids = {q["case_id"] for q in audit["quarantined"]}
    assert len(cases) == 506
    assert "gs-0398" in valid_ids
    assert "gs-0391" in quarantined_ids


def test_group_disjoint_clustering_prevents_column_and_substring_leakage():
    # Due casi con stessa colonna e altri due su colonne diverse ma finestra testuale sovrapposta (>=25 car.)
    shared_body = "προεξεργαζώμεθα δὲ τὰς ἐπαγωγὰς κατὰ μέρος"
    c1 = _make_case("c1", "PHerc. 1032", "Col. 10", f"αὐτὸ {shared_body} [..]", ["τε"])
    c2 = _make_case("c2", "PHerc. 1032", "Col. 10", "ἄλλο τελείως ἀνεξάρτητο [..] κείμενο", ["γε"])
    c3 = _make_case("c3", "PHerc. 1032", "Col. 11", f"καὶ {shared_body} τι", ["τι"])
    c4 = _make_case("c4", "PHerc. 1004", "Col. 1", "ἐν τῷ λόγῳ [....] φιλοσοφίας", ["περὶ"])
    c5 = _make_case("c5", "PHerc. 1004", "Col. 2", "οὐδὲν ἧττον [....] ἀλήθεια", ["ἐστὶ"])

    clusters = build_case_context_clusters([c1, c2, c3, c4, c5], min_shared_chars=25)
    # c1, c2, c3 devono fondersi in un solo cluster; c4 e c5 restano separati -> 3 cluster totali
    assert len(clusters) == 3

    tr, te, summary = split_rag_test_dataset(
        [c1, c2, c3, c4, c5],
        train_ratio=0.4,
        seed=42,
        group_disjoint=True,
    )
    assert summary["group_disjoint"] is True
    assert summary["shared_locations_count"] == 0
    assert summary["context_substring_leak_count"] == 0
    assert {c.case_id for c in tr}.isdisjoint({c.case_id for c in te})


def test_icl_example_bank_symmetric_pairing_diversity_and_anti_leakage():
    corpus = [
        "[Corpus: tlg | Plat.] Πλάτων περὶ ψυχῆς καὶ ἀληθείας λέγει.",
        "[Corpus: DCLP | PHerc. 1020] τοῦτο γὰρ ἀναγκαῖον εἶναι δοκεῖ.",
    ]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_mini_embedder, k=1)

    train_cases = [
        _make_case("tr-1", "PHerc. 1032", "Col. 1", "Πλάτων περὶ [.....] λέγει", ["ψυχῆς"], gap_type="word", is_mw=False),
        _make_case("tr-2", "PHerc. 1032", "Col. 2", "τοῦτο γὰρ [.........] δοκεῖ", ["ἀναγκαῖον"], gap_type="word", is_mw=False),
        _make_case("tr-3", "PHerc. 1032", "Col. 3", "οὐδὲν [.....] εἶναι φαίνεται", ["δῆλον"], gap_type="word", is_mw=False),
        _make_case("tr-4", "PHerc. 1020", "Col. 4", "περὶ τῶν [.....] πραγμάτων", ["ὄντων"], gap_type="word", is_mw=False),
        _make_case("tr-mw", "PHerc. 1004", "Col. 9", "λόγον δὲ [.....] φησίν", ["οὐ δεῖ"], gap_type="word", is_mw=True),
        _make_case("tr-leak", "PHerc. 1020", "Col. 99", "μοναδικὸν [.....] ἀπόσπασμα", ["τέλος"], gap_type="word", is_mw=False),
    ]
    bank = GreekIclExampleBank(train_cases, retriever=retriever, top_k_passages=1)
    assert len(bank) == 6

    demos_no, ids_no = bank.select_demos(
        query_text="τοῦτο γὰρ [.....] εἶναι δοκεῖ",
        min_chars=5,
        max_chars=5,
        text_categories=["phil."],
        k_demos=4,
        with_rag=False,
        exclude_papyrus_location=("PHerc. 1020", "Col. 99"),
    )
    demos_yes, ids_yes = bank.select_demos(
        query_text="τοῦτο γὰρ [.....] εἶναι δοκεῖ",
        min_chars=5,
        max_chars=5,
        text_categories=["phil."],
        k_demos=4,
        with_rag=True,
        exclude_papyrus_location=("PHerc. 1020", "Col. 99"),
    )

    assert ids_no == ids_yes
    assert len(ids_no) == 4
    assert "tr-leak" not in ids_no
    # Slot diversità multi-parola garantito per lacuna >= 4 caratteri
    assert "tr-mw" in ids_no

    for d_no, d_yes in zip(demos_no, demos_yes):
        assert d_no["retrieved_passages"] == []
        assert "luoghi paralleli" not in d_no["philological_reasoning"].lower()
        assert "luoghi paralleli" in d_yes["philological_reasoning"].lower()


def test_pure_parametric_no_rag_vs_offline_lexicon_ablation(tmp_path: Path):
    # Verifica che in No-RAG puro il candidato non attestato 'ζζζζζ' (confidence 0.95)
    # NON venga sorpassato da 'λογον' (confidence 0.85, attestato in TLG), mentre in
    # recompute_lexicon_ablation_records il bonus TLG (+0.05) e la penalità (-0.20) ribaltino il ranking.
    dummy_lm = DummyLM(
        [
            {
                "philological_reasoning": "Spazio di cinque lettere compatibile col verbo.",
                "candidates": [
                    {"supplement": "ζζζζζ", "confidence": 0.95, "rationale": "Ipotesi parametrica pura."},
                    {"supplement": "λόγον", "confidence": 0.85, "rationale": "Secondo candidato."},
                ],
            }
        ]
    )
    preds, details = fill_mask_rag(
        text="ἐνταῦθα δὲ [.....] ἔθηκαν οἱ παλαιοί",
        lm=dummy_lm,
        retriever=None,
        use_default_retriever=False,
        top_k_passages=0,
        K=5,
        normalize_probs=True,
        return_details=True,
    )
    assert details["lexicon_calibrated"] is False
    assert [p for p, _ in preds][:2] == ["ζζζζζ", "λογον"]
    assert details["uncalibrated_candidates"]

    case = _make_case("c-lex", "PHerc. 1032", "Col. 1", "ἐνταῦθα δὲ [.....] ἔθηκαν οἱ παλαιοί", ["λογον"])
    fake_no_rag_rec = {
        "case_id": "c-lex",
        "mode": "no_rag",
        "preds": [p for p, _ in preds],
        "scores": [s for _, s in preds],
        "uncalibrated_candidates": details["uncalibrated_candidates"],
        "gold_targets": ["λογον"],
        "alternatives": [],
        "error": None,
    }
    lex_recs = recompute_lexicon_ablation_records([fake_no_rag_rec], {"c-lex": case}, K=5)
    assert len(lex_recs) == 1
    assert lex_recs[0]["mode"] == "no_rag_lexicon"
    assert lex_recs[0]["preds"][0] == "λογον"


def test_holm_bonferroni_and_2x2_icl_evaluation_pipeline(tmp_path: Path):
    # Verifica monotonicità step-down di Holm-Bonferroni
    holm = compute_holm_bonferroni({"m1": 0.0002, "m2": 0.015, "m3": 0.04})
    assert holm["m1"]["adjusted_p"] == pytest.approx(0.0006)
    assert holm["m1"]["significance_holm"] == "***"
    assert holm["m2"]["adjusted_p"] == pytest.approx(0.03)
    assert holm["m2"]["significance_holm"] == "*"
    assert holm["m3"]["adjusted_p"] == pytest.approx(0.04)
    assert holm["m3"]["reject_null"] is True

    # Test end-to-end offline con DummyLM su split manifest (icl_demos=2 + ablate_zero_shot=True)
    csv_path = tmp_path / "mini.csv"
    csv_path.write_text(
        "\n".join(
            [
                "ID,Difficoltà,Provenienza,Frammento Testuale,Supplemento Caretteri,Supplemento Parole,Integrazioni plausibili alternative,Spazio in Lacuna,Fenomeno Paleografici,Grammatica e Sintassi,Attestazione e Luoghi Paralleli,Confronto con il contesto micro e macro della fonte,Motivazione Principale per la scelta",
                'tr-1,1,PHerc. 1020 Col. 1,"Πλάτων περὶ *....* λέγει",ψυχη,ψυχῆ,,,,"quattro lettere",TLG,contesto,"spazio, grammatica"',
                'tr-2,2,PHerc. 1020 Col. 2,"τοῦτο *...* ἀληθές",γαρ,γὰρ,,,,"tre lettere",TLG,contesto,"grammatica"',
                'te-1,1,PHerc. 1032 Col. 3,"καὶ *...* λόγον",τον,τὸν,,,,"tre lettere",TLG,contesto,"sintassi"',
                'te-2,2,PHerc. 1004 Col. 4,"οὐδὲν *....* εἶναι",δηλο,δῆλο,,,,"quattro lettere",TLG,contesto,"contesto"',
            ]
        ),
        encoding="utf-8",
    )
    cases, audit = load_rag_test_dataset(csv_path)
    split_manifest = tmp_path / "split.json"
    tr_cases = [c for c in cases if c.case_id.startswith("tr-")]
    te_cases = [c for c in cases if c.case_id.startswith("te-")]
    save_split_manifest(
        split_manifest,
        train_cases=tr_cases,
        test_cases=te_cases,
        split_summary={
            "seed": 42,
            "train": {"size": 2, "counts_by_difficulty": {"1": 1, "2": 1}, "counts_by_papyrus": {"PHerc. 1020": 2}},
            "test": {"size": 2, "counts_by_difficulty": {"1": 1, "2": 1}, "counts_by_papyrus": {"PHerc. 1032": 1, "PHerc. 1004": 1}},
        },
        audit_report=audit,
        csv_path=csv_path,
    )

    corpus = [
        "[Corpus: tlg | Plat.] Πλάτων περὶ ψυχῆς καὶ τὸν λόγον λέγει.",
        "[Corpus: DCLP | PHerc. 1004] οὐδὲν δῆλο εἶναι δοκεῖ.",
    ]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_mini_embedder, k=1)

    dummy_lm = DummyLM(
        [
            {
                "philological_reasoning": "Spazio e sintassi coerenti coi passi paralleli.",
                "candidates": [{"supplement": "τον", "confidence": 0.9, "rationale": "Articolo."}],
            }
            for _ in range(16)
        ]
    )

    report = evaluate_models_on_rag_test_dataset(
        csv_path=csv_path,
        models=["mock/test-llm"],
        lm_overrides={"mock/test-llm": dummy_lm},
        backend="cloud_api",
        retriever=retriever,
        top_k_passages=1,
        split_manifest_path=split_manifest,
        eval_split="test",
        audit_md_path=tmp_path / "audit.md",
        checkpoint_dir=tmp_path / "ckpts",
        icl_demos=2,
        ablate_zero_shot=True,
    )
    res = report["models"]["mock/test-llm"]
    assert set(res["modes"].keys()) == {
        "no_rag",
        "no_rag_lexicon",
        "with_rag",
        "no_rag_zeroshot",
        "with_rag_zeroshot",
    }
    assert res["delta_lexicon"] is not None
    assert res["delta_2x2"] is not None
    assert "holm_bonferroni" in report
    md = format_rag_test_evaluation_markdown(report)
    assert "## 9. Scomposizione Lessico Statico vs Retrieval Contestuale" in md
    assert "## 10. Ablation Fattoriale 2×2" in md
    assert "$p_{\\text{Holm}}$" in md


def test_icl_bank_strict_grounding_quality_filter_and_richness_ranking():
    corpus = [
        "[Corpus: tlg | Plat.] Πλάτων περὶ ψυχῆς καὶ ἀληθείας λέγει.",
        "[Corpus: DCLP | PHerc. 1020] τοῦτο γὰρ ἀναγκαῖον εἶναι δοκεῖ.",
    ]
    retriever = GreekHybridRetriever(corpus=corpus, embedder=_mini_embedder, k=1)

    c_matched = _make_case(
        "tr-match",
        "PHerc. 1032",
        "Col. 1",
        "Πλάτων περὶ [.....] λέγει",
        ["ψυχῆς"],
        gap_type="word",
    )
    c_matched = RagTestCase(
        **{
            **c_matched.__dict__,
            "gold_parallels": "Plat. Phd. 101c; Epic. RS 25",
            "macro_context_note": "Plut. Adv. Col. 1122A-D",
        }
    )

    c_unmatched = _make_case(
        "tr-nomatch",
        "PHerc. 1032",
        "Col. 2",
        "ἄλλος [.....] φησίν",
        ["σοφίας"],
        gap_type="word",
    )
    c_unmatched = RagTestCase(
        **{
            **c_unmatched.__dict__,
            "gold_parallels": "Arist. EN 1096b30",
            "macro_context_note": "Philod., De rhet., col. 59, 13-14",
        }
    )

    c_empty_reasoning = _make_case(
        "tr-empty",
        "PHerc. 1032",
        "Col. 3",
        "καὶ [.....] εἶναι",
        ["τοῦτο"],
        gap_type="word",
    )
    c_empty_reasoning = RagTestCase(**{**c_empty_reasoning.__dict__, "gold_reasoning": ""})

    # 1. Filtro qualità di default: esclude il caso privo di gold_reasoning
    bank = GreekIclExampleBank([c_matched, c_unmatched, c_empty_reasoning], retriever=retriever, top_k_passages=1)
    assert len(bank) == 2

    bank_unfiltered = GreekIclExampleBank(
        [c_matched, c_unmatched, c_empty_reasoning],
        retriever=retriever,
        top_k_passages=1,
        require_gold_reasoning=False,
    )
    assert len(bank_unfiltered) == 3

    demos_no, ids_no = bank.select_demos(
        query_text="Πλάτων περὶ [.....] ἔφη",
        min_chars=5,
        max_chars=5,
        text_categories=["phil."],
        k_demos=2,
        with_rag=False,
    )
    demos_yes, ids_yes = bank.select_demos(
        query_text="Πλάτων περὶ [.....] ἔφη",
        min_chars=5,
        max_chars=5,
        text_categories=["phil."],
        k_demos=2,
        with_rag=True,
    )
    assert ids_no == ids_yes == ["tr-match", "tr-nomatch"]

    # Grounding stretto: nessuna citazione bibliografica esterna dal CSV
    for d in demos_no + demos_yes:
        cot = d["philological_reasoning"]
        assert "Plat. Phd. 101c" not in cot
        assert "Plut. Adv. Col." not in cot
        assert "Arist. EN" not in cot
        assert "Philod., De rhet." not in cot

    # tr-match (indice 0) ha riscontro diretto in [Corpus: tlg | Plat.]
    assert "tlg | Plat." in demos_yes[0]["philological_reasoning"]
    assert "riscontro diretto nei passi paralleli recuperati" in demos_yes[0]["philological_reasoning"]
    # tr-nomatch (indice 1) non ha riscontro letterale della forma target nei passi recuperati
    assert "non offrono un riscontro letterale" in demos_yes[1]["philological_reasoning"]

    # 2. A parità strutturale e testuale, l'esempio più ricco vince su quello scarno
    c_poor = RagTestCase(
        **{
            **_make_case("tr-a-poor", "PHerc. 1004", "Col. 10", "ταῦτα [....] λέγω", ["καλὰ"], gap_type="word").__dict__,
            "space_note": "",
            "motivation_tags": [],
            "gold_reasoning": "Breve nota.",
            "alternatives": [],
        }
    )
    c_rich = RagTestCase(
        **{
            **_make_case("tr-b-rich", "PHerc. 1004", "Col. 11", "ταῦτα [....] λέγω", ["καλὰ"], gap_type="word").__dict__,
            "space_note": "quattro lettere",
            "motivation_tags": ["spazio", "grammatica", "sintassi"],
            "gold_reasoning": "L'aggettivo neutro plurale καλὰ funge da oggetto diretto di λέγω e si accorda esattamente con il dimostrativo ταῦτα nella proposizione dichiarativa.",
            "alternatives": ["μέγα"],
        }
    )
    bank_richness = GreekIclExampleBank([c_poor, c_rich], retriever=None)
    _, ids_rich_no = bank_richness.select_demos(
        query_text="πάντα [....] φησίν",
        min_chars=4,
        max_chars=4,
        text_categories=["phil."],
        k_demos=2,
        with_rag=False,
    )
    _, ids_rich_yes = bank_richness.select_demos(
        query_text="πάντα [....] φησίν",
        min_chars=4,
        max_chars=4,
        text_categories=["phil."],
        k_demos=2,
        with_rag=True,
    )
    assert ids_rich_no == ids_rich_yes == ["tr-b-rich", "tr-a-poor"]


def test_icl_bank_on_real_train_split_filters_missing_reasoning_and_external_citations():
    import json

    split_path = Path("eval/results/rag_test_split_20_80.json")
    csv_path = Path("rag-test-dataset.csv")
    if not split_path.is_file() or not csv_path.is_file():
        pytest.skip("Dataset o manifest split non presenti nel workspace")

    cases, _ = load_rag_test_dataset(csv_path)
    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    train_ids = set(manifest["train_case_ids"])
    train_cases = [c for c in cases if c.case_id in train_ids]

    bank = GreekIclExampleBank(train_cases, retriever=None)
    assert len(bank) == 101

    demos_no, ids_no = bank.select_demos(
        query_text="οὐδὲν [.....] εἶναι δοκεῖ",
        min_chars=5,
        max_chars=5,
        text_categories=["phil."],
        k_demos=4,
        with_rag=False,
    )
    demos_yes, ids_yes = bank.select_demos(
        query_text="οὐδὲν [.....] εἶναι δοκεῖ",
        min_chars=5,
        max_chars=5,
        text_categories=["phil."],
        k_demos=4,
        with_rag=True,
    )
    assert ids_no == ids_yes
    assert len(ids_no) == 4
    for d in demos_no + demos_yes:
        cot = d["philological_reasoning"]
        assert "Plut. Adv. Col." not in cot
        assert "Philod., De rhet." not in cot
        assert "Euthd." not in cot
