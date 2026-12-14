"""
Suite di test offline (100% senza chiamate API) per lo studio controllato ICL (CoT) +
ottimizzazione DSPy GEPA + few-shot dinamico k-NN sulle 7 dimensioni di `rag-test-dataset.csv`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import dspy
from dspy.utils.dummies import DummyLM

from models.rag.evaluation import (
    _compute_rag_test_bucket_metrics,
    compute_paired_statistical_analysis,
    compute_wilcoxon_paired,
)
from models.rag.icl import (
    _ALLOWED_EDITORIAL_DEMO_FIELDS,
    _ALLOWED_UNSTEERED_DEMO_FIELDS,
    GreekIclExampleBank,
    adapt_demos_for_prompt_profile,
)
from models.rag.inference import fill_mask_rag
from models.rag.modules import GreekRAGInfiller
from models.rag.optimizer import (
    REQUIRED_COT_AXES,
    compile_greek_rag_infiller,
    greek_infilling_gepa_metric,
    rag_test_cases_to_dspy_examples,
    split_train_val_cases_cluster_disjoint,
)
from models.rag.rag_test_dataset import RagTestCase, save_split_manifest
from models.rag.signatures import (
    EditorialGreekCandidate,
    GreekEditorialInfillingSignature,
    GreekUnsteeredInfillingSignature,
    UnsteeredGreekCandidate,
    get_infilling_signature,
    resolve_prompt_profile,
)
from models.rag.steering_study import (
    create_or_load_steering_subset_manifest,
    format_steering_study_markdown,
    run_steering_study,
    save_steering_study_outputs,
    verify_zero_leakage_against_train,
)


class _DummyRetriever:
    """Mock minimale di `GreekHybridRetriever` per test offline."""

    def __call__(
        self,
        query: str,
        k: int = 5,
        word_prefix: str = "",
        word_suffix: str = "",
        exclude_query_overlap: bool = True,
        min_chars: int = 1,
        max_chars: int = 20,
    ):
        return dspy.Prediction(
            passages=[
                "[tlg | Pl. Phd. 101c] οὐκ εὐλαβοῖο ἂν λέγειν περὶ τῶν πλημμελούντων καὶ σοφῶν",
                "[tlg | Arist. EN 1096b] τὰ γὰρ κυριώτατα τῶν προτεθέντων εὐθὺς ἐξελέγχει",
            ][:k],
            all_passages=[
                "[tlg | Pl. Phd. 101c] οὐκ εὐλαβοῖο ἂν λέγειν περὶ τῶν πλημμελούντων καὶ σοφῶν",
            ],
            multi_word_spans=[],
        )


def _make_synthetic_cases(n_train: int = 12, n_test: int = 12) -> tuple[list[RagTestCase], list[RagTestCase]]:
    """Genera coppie disjoint train/test su colonne e testi distinti."""
    stems = [
        ("εἰ μόνοϲ ὁ πλημ[..]λῶν λαλεῖν ὀκνήϲειε", "με", "μυ", "πλημμελῶν", 2),
        ("οὐδ’ ἄν που τοϲαῦτ’ εὐλαβ[.]ῖτ’ ἀνέκαθεν", "ο", "ε", "εὐλαβοῖτ’", 1),
        ("καὶ γὰρ κ[.]ὶ ὁλοϲχερῶϲ γε μηθὲν ἰκανόν", "α", "ε", "καὶ", 1),
        ("τοῦ μὲν [.]πὲρ αὐτῶν ἀμφοτέροιϲ ταῦτα δώϲαντοϲ", "υ", "α", "ὑπὲρ", 1),
        ("τὰ γὰρ κυριώτατα τῶν π[..]τεθέντων ἥπτετο", "ρο", "ρα", "προτεθέντων", 2),
        ("οὔτε κατῆγεν ἡ ἀδολεϲχία τι δεῖγμα ὀ[...]ν", "ρθο", "ρθω", "ὀρθὸν", 3),
        ("γε [........]ελέγχειϲ ἐν τοῖϲ λόγοιϲ", "ϲαυτον εξ", "τουτον εξ", "ϲαυτὸν ἐξελέγχειϲ", 8),
        ("ἄν τε ϲὺ ἐμοὶ ἐπακολουθήϲη[.]ϲ ἄν τ’ ἐγώ ϲοι", "ι", "ϲ", "ἐπακολουθήϲηιϲ", 1),
        ("οὐθὲν ἡμῖ[.] ἀμφοτέροιϲ διοίϲει", "ν", "ϲ", "ἡμῖν", 1),
        ("καὶ οὐ μόνον ὁ Πλάτων τοιοῦτόϲ ἐϲτιν ἀλλὰ [....] φιλοϲόφων", "και των", "υπερ των", "καὶ τῶν", 7),
        ("τοῦτο δ’ εἰ θέλειϲ πάλιν ὃν τρόπον ὁ Πλά[.]ων", "τ", "ν", "Πλάτων", 1),
        ("τὸ γὰρ μ[..]αβαίνειν ἐκ τῶν ϲυνδέϲμων", "ετ", "ητ", "μεταβαίνειν", 2),
    ]
    train_stems = stems[:6]
    test_stems = stems[6:]
    train: list[RagTestCase] = []
    test: list[RagTestCase] = []
    for idx in range(n_train):
        frag, gold, alt, full_w, g_len = train_stems[idx % len(train_stems)]
        train.append(
            RagTestCase(
                case_id=f"tr-{idx:03d}",
                row_index=idx,
                difficulty=(idx % 3) + 1,
                papyrus="PHerc. 1032" if idx % 2 == 0 else "PHerc. 1020",
                location=f"Col. {10 + idx}",
                text_categories=["phil."],
                x=f"πρῶτον {idx} {frag} τέλοϲ {idx}",
                y=[gold],
                alternatives=[alt] if len(alt) == g_len else [],
                gold_word=full_w,
                gap_length_dots=g_len,
                gap_length_gold=g_len,
                char_tolerance_hint=0,
                gap_type="word" if " " in gold else "default",
                is_multi_word=" " in gold,
                space_note=f"{g_len} lettere",
                motivation_tags=["spazio", "grammatica", "sintassi", "attestazioni", "contesto", "paleografia"],
                paleography_note="sin. vert.",
                gold_reasoning=f"Analisi morfo-sintattica per '{full_w}' nel costrutto del passo {idx}.",
                gold_parallels=f"Pl. Phd. 101c attesta {full_w}",
                macro_context_note=f"Discussione dialettica sul lessico filosofico {idx}.",
            )
        )
    for idx in range(n_test):
        frag, gold, alt, full_w, g_len = test_stems[idx % len(test_stems)]
        test.append(
            RagTestCase(
                case_id=f"te-{idx:03d}",
                row_index=100 + idx,
                difficulty=(idx % 3) + 1,
                papyrus="PHerc. 1004" if idx % 2 == 0 else "PHerc. 1021",
                location=f"Col. {60 + idx}",
                text_categories=["phil."],
                x=f"δεύτερον {idx} {frag} ἀρχή {idx}",
                y=[gold],
                alternatives=[alt] if len(alt) == g_len else [],
                gold_word=full_w,
                gap_length_dots=g_len,
                gap_length_gold=g_len,
                char_tolerance_hint=0,
                gap_type="word" if " " in gold else "default",
                is_multi_word=" " in gold,
                space_note=f"{g_len} lettere",
                motivation_tags=["spazio", "grammatica", "sintassi", "attestazioni", "contesto"],
                paleography_note="arcus.",
                gold_reasoning=f"Accordo sintattico e morfologico per '{full_w}' nella frase {idx}.",
                gold_parallels=f"Arist. EN 1096b attesta {full_w}",
                macro_context_note=f"Contesto polemico sull'argomentazione {idx}.",
            )
        )
    return train, test


def test_unsteered_signature_schema_parity_and_no_refusal_triggers():
    """Verifica assenza di trigger Anthropic e parità di schema con `GreekEditorialInfillingSignature`."""
    assert resolve_prompt_profile("unsteered") == "unsteered"
    assert get_infilling_signature("unsteered") is GreekUnsteeredInfillingSignature

    doc = (GreekUnsteeredInfillingSignature.__doc__ or "").lower()
    for forbidden in ("cot", "chain-of-thought", "macro cot", "micro cot", "philological_reasoning"):
        assert forbidden not in doc
    # Non deve elencare le 7 dimensioni del dataset nelle istruzioni neutre
    assert "7 dimensioni" not in doc
    assert "dimensioni filologiche" not in doc

    assert set(GreekUnsteeredInfillingSignature.input_fields.keys()) == set(
        GreekEditorialInfillingSignature.input_fields.keys()
    )
    assert set(GreekUnsteeredInfillingSignature.output_fields.keys()) == set(
        GreekEditorialInfillingSignature.output_fields.keys()
    )
    assert set(UnsteeredGreekCandidate.model_fields.keys()) == set(
        EditorialGreekCandidate.model_fields.keys()
    )
    assert _ALLOWED_UNSTEERED_DEMO_FIELDS == _ALLOWED_EDITORIAL_DEMO_FIELDS


def test_icl_bank_neutral_wording_and_unsteered_adaptation():
    """Verifica sanitizzazione neutra dei demo k-NN e adattamento al profilo `unsteered`."""
    train, test = _make_synthetic_cases(n_train=10, n_test=4)
    bank = GreekIclExampleBank(
        train,
        retriever=_DummyRetriever(),
        encoder_mode="char_3gram",
        neutral_editorial_wording=True,
    )
    demos, ids = bank.select_demos(
        query_text=test[0].x,
        min_chars=2,
        max_chars=2,
        k_demos=3,
        with_rag=True,
    )
    assert len(demos) == 3
    assert len(ids) == 3
    adapted = adapt_demos_for_prompt_profile(demos, "unsteered")
    for d in adapted:
        assert "editorial_note" in d
        assert "philological_reasoning" not in d
        assert "cot" not in d["editorial_note"].lower()
        for c in d["candidates"]:
            assert "justification" in c
            assert "rationale" not in c


def test_rag_infiller_dynamic_knn_deepcopy_and_compiled_preservation():
    """
    Verifica che `GreekRAGInfiller` supporti `icl_bank` dinamico in `forward`,
    che `copy.deepcopy` non cloni la banca k-NN, e che `fill_mask_rag` preservi
    le istruzioni compilate insieme a `demos` k-NN dinamici in profilo `unsteered`.
    """
    train, test = _make_synthetic_cases(n_train=10, n_test=2)
    bank = GreekIclExampleBank(
        train,
        retriever=_DummyRetriever(),
        encoder_mode="char_3gram",
        neutral_editorial_wording=True,
    )
    mod = GreekRAGInfiller(
        retriever=_DummyRetriever(),
        top_k_passages=2,
        enable_refinement=False,
        prompt_profile="unsteered",
        icl_bank=bank,
        icl_k_demos=2,
    )
    mod_copy = copy.deepcopy(mod)
    assert mod_copy.icl_bank is mod.icl_bank
    assert mod_copy.icl_k_demos == 2

    dummy = DummyLM(
        [
            {
                "editorial_note": (
                    "Sul piano spaziale servono due lettere in scriptio continua. "
                    "Morfologicamente il participio richiede -με-, confermato nei passi paralleli "
                    "e nel contesto filosofico rispetto alle alternative."
                ),
                "candidates": [
                    {
                        "supplement": test[0].y[0],
                        "confidence": 0.92,
                        "justification": f"Ricostruisce {test[0].gold_word} ({test[0].gap_length_dots} lettere), forma coerente con la reggenza.",
                        "attestations": [],
                    }
                ],
            }
        ]
    )
    with dspy.context(lm=dummy):
        pred = mod(
            context_with_gap=test[0].x,
            min_chars=test[0].gap_length_dots,
            max_chars=test[0].gap_length_dots,
            num_candidates=3,
        )
    assert pred.candidates and pred.candidates[0].supplement
    assert mod.generate_infill.demos == []


def test_cluster_disjoint_train_val_and_gepa_dynamic_knn_compilation(tmp_path: Path):
    """
    Verifica split interno `inner_train`/`inner_val` cluster-disjoint, metrica GEPA
    con wording neutro, compilazione GEPA con `icl_bank` dinamico e sidecar `.meta.json`.
    """
    train, _ = _make_synthetic_cases(n_train=12, n_test=2)
    inner_tr, inner_val = split_train_val_cases_cluster_disjoint(
        train, val_ratio=0.25, max_val_cases=4, seed=42
    )
    assert inner_tr and inner_val
    leak = verify_zero_leakage_against_train(inner_tr, inner_val)
    assert leak == {"shared_case_ids": 0, "shared_locations": 0, "substring_overlaps": 0}

    # Verifica assenza di trigger CoT nel feedback GEPA con wording editoriale neutro
    examples = rag_test_cases_to_dspy_examples(inner_tr[:2], retriever=_DummyRetriever())
    weak_pred = dspy.Prediction(
        editorial_note="Breve.",
        candidates=[EditorialGreekCandidate(supplement="με", confidence=0.8, justification="")],
    )
    fb_pred = greek_infilling_gepa_metric(examples[0], weak_pred, neutral_editorial_wording=True)
    assert "macro cot" not in fb_pred.feedback.lower()
    assert "micro cot" not in fb_pred.feedback.lower()

    # Compilazione offline GEPA mockata per verificare il cablaggio student + dynamic k-NN + .meta.json
    bank = GreekIclExampleBank(
        inner_tr,
        retriever=_DummyRetriever(),
        encoder_mode="char_3gram",
        neutral_editorial_wording=True,
    )
    out_json = tmp_path / "compiled_steering_test.json"
    dummy = DummyLM([{"editorial_note": "Nota.", "candidates": [{"supplement": "με", "confidence": 0.9, "justification": "Test."}]}] * 20)

    class _FakeDetailedResults:
        best_idx = 0
        val_aggregate_subscores = [0.78]
        total_metric_calls = 4
        num_full_val_evals = 1

    class _FakeGEPA:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def compile(self, student, *, trainset, valset=None):
            assert student.icl_bank is bank
            assert student.icl_k_demos == 2
            assert student.prompt_profile == "unsteered"
            out = copy.deepcopy(student)
            out.generate_infill.signature = out.generate_infill.signature.with_instructions(
                "Istruzione ottimizzata sulle 7 dimensioni filologiche."
            )
            out.detailed_results = _FakeDetailedResults()
            return out

    with patch("models.rag.optimizer.dspy.GEPA", _FakeGEPA):
        compiled = compile_greek_rag_infiller(
            trainset=examples,
            valset=rag_test_cases_to_dspy_examples(inner_val[:1], retriever=_DummyRetriever()),
            lm=dummy,
            retriever=_DummyRetriever(),
            optimizer_type="gepa",
            output_path=out_json,
            prompt_profile="unsteered",
            icl_bank=bank,
            icl_k_demos=2,
            gepa_max_metric_calls=8,
            enable_refinement=False,
        )

    assert compiled.generate_infill.demos == []
    assert out_json.is_file()
    meta_file = out_json.with_suffix(".meta.json")
    assert meta_file.is_file()
    meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta_data["optimizer_type"] == "gepa"
    assert meta_data["prompt_profile"] == "unsteered"
    assert meta_data["icl_k_demos"] == 2
    assert meta_data["instructions_changed"] is True
    assert meta_data["gepa_results"]["best_val_score"] == 0.78


def test_raw_reasoning_isolation_micro_cot_fix_and_wilcoxon(tmp_path: Path):
    """
    Verifica:
    1) `fill_mask_rag` espone `raw_llm_reasoning` / `raw_candidate_rationales` prima dell'arricchimento post-hoc;
    2) `_compute_rag_test_bucket_metrics` usa `top_candidate_rationales` e popola tutti e 7 gli `axis_*`;
    3) `compute_wilcoxon_paired` e `compute_paired_statistical_analysis` calcolano Wilcoxon + Coupling.
    """
    train, test = _make_synthetic_cases(n_train=6, n_test=4)
    dummy = DummyLM(
        [
            {
                "editorial_note": (
                    "Spazio di due lettere in scriptio continua. "
                    "Morfologia: participio nominativo maschile singolare concordato con il soggetto. "
                    "Nel contesto argomentativo la forma si oppone alle alternative meno plausibili."
                ),
                "candidates": [
                    {
                        "supplement": "με",
                        "confidence": 0.95,
                        "justification": "Ricostruisce πλημμελῶν (2 lettere), participio presente nominativo concordato con ὁ.",
                        "attestations": [],
                    }
                ],
            }
        ]
    )
    preds, details = fill_mask_rag(
        text="εἰ μόνοϲ ὁ πλημ[..]λῶν λαλεῖν ὀκνήϲειε",
        lm=dummy,
        retriever=_DummyRetriever(),
        top_k_passages=2,
        n_chars=2,
        char_tolerance=0,
        K=3,
        prompt_profile="unsteered",
        return_details=True,
        allow_local_fallback=False,
    )
    assert preds
    assert "raw_llm_reasoning" in details
    assert "Attestazioni nel corpus:" not in details["raw_llm_reasoning"]
    assert "raw_candidate_rationales" in details

    case_map = {c.case_id: c for c in test[:2]}
    base_recs = [
        {
            "case_id": test[0].case_id,
            "preds": [test[0].alternatives[0] if test[0].alternatives else "xx"],
            "gold_targets": test[0].y,
            "alternatives": test[0].alternatives,
            "motivation_tags": test[0].motivation_tags,
            "raw_llm_reasoning": "Nota molto breve.",
            "top_candidate_rationales": [""],
            "latency_ms": 100.0,
            "cost_usd": 0.01,
        },
        {
            "case_id": test[1].case_id,
            "preds": list(test[1].y),
            "gold_targets": test[1].y,
            "alternatives": test[1].alternatives,
            "motivation_tags": test[1].motivation_tags,
            "raw_llm_reasoning": "Nota breve.",
            "top_candidate_rationales": [""],
            "latency_ms": 100.0,
            "cost_usd": 0.01,
        },
    ]
    target_recs = [
        {
            "case_id": test[0].case_id,
            "preds": list(test[0].y),
            "gold_targets": test[0].y,
            "alternatives": test[0].alternatives,
            "motivation_tags": test[0].motivation_tags,
            "raw_llm_reasoning": (
                "Sul piano spaziale servono le lettere richieste in scriptio continua; "
                "l'analisi grammaticale e sintattica conferma la reggenza nel contesto micro e macro, "
                "supportata dai luoghi paralleli rispetto alle alternative e motivazione finale."
            ),
            "top_candidate_rationales": [
                f"Ricostruisce {test[0].gold_word}: forma nominale/verbale coerente con sintassi e lessico del passo."
            ],
            "latency_ms": 110.0,
            "cost_usd": 0.02,
        },
        {
            "case_id": test[1].case_id,
            "preds": list(test[1].y),
            "gold_targets": test[1].y,
            "alternatives": test[1].alternatives,
            "motivation_tags": test[1].motivation_tags,
            "raw_llm_reasoning": (
                "Sul piano spaziale, paleografico e morfo-sintattico l'integrazione concorda col contesto, "
                "trovando attestazioni parallele e risultando preferibile alle alternative per motivazione sintattica."
            ),
            "top_candidate_rationales": [
                f"Ricostruisce {test[1].gold_word}: accordo morfo-sintattico esatto rispetto alle alternative concorrenti."
            ],
            "latency_ms": 110.0,
            "cost_usd": 0.02,
        },
    ]

    bm_target = _compute_rag_test_bucket_metrics(target_recs, case_map=case_map)
    for ax in REQUIRED_COT_AXES:
        assert f"axis_{ax}" in bm_target
        assert bm_target[f"axis_{ax}"] > 0.0
    assert bm_target["mean_reasoning_alignment_score"] > 70.0

    w_res = compute_wilcoxon_paired([10.0, 20.0, 30.0, 40.0], [50.0, 60.0, 70.0, 80.0])
    assert w_res["n_nonzero"] == 4
    assert w_res["mean_diff"] == 40.0
    w_zero = compute_wilcoxon_paired([10.0, 20.0], [10.0, 20.0])
    assert w_zero["p_value"] == 1.0

    paired = compute_paired_statistical_analysis(base_recs, target_recs, case_map=case_map)
    assert paired["wilcoxon"]["reasoning_alignment"]["mean_diff"] > 0.0
    assert paired["reasoning_accuracy_coupling"]["by_mcnemar_cell"]["helped"]["count"] == 1
    assert paired["reasoning_accuracy_coupling"]["by_mcnemar_cell"]["helped"]["mean_delta_reasoning_alignment_pp"] > 0.0


def test_steering_study_end_to_end_manifest_resume_and_report(tmp_path: Path):
    """Verifica end-to-end: manifest subset anti-leakage, 3 bracci con resume e report MD/JSON/CSV."""
    train, test = _make_synthetic_cases(n_train=10, n_test=12)
    split_manifest = tmp_path / "split.json"
    save_split_manifest(
        split_manifest,
        train_cases=train,
        test_cases=test,
        split_summary={"train": {}, "test": {}},
    )
    sub_manifest = tmp_path / "subset_6.json"
    tr_loaded, sub_cases, payload = create_or_load_steering_subset_manifest(
        csv_path=tmp_path / "nonexistent.csv",
        split_manifest_path=split_manifest,
        subset_manifest_path=sub_manifest,
        subset_size=6,
        seed=42,
    )
    assert len(tr_loaded) == 10
    assert len(sub_cases) == 6
    assert payload["subset_summary"]["leakage_audit"] == {
        "shared_case_ids": 0,
        "shared_locations": 0,
        "substring_overlaps": 0,
    }

    # Salva un programma compilato minimo per il braccio `dspy_opt_knn_icl`
    compiled_p = tmp_path / "compiled.json"
    prog = GreekRAGInfiller(prompt_profile="unsteered", enable_refinement=False)
    prog.generate_infill.signature = prog.generate_infill.signature.with_instructions(
        "Istruzione ottimizzata su spazio, paleografia, grammatica, sintassi, attestazioni, contesto e alternative."
    )
    prog.save(str(compiled_p))
    compiled_p.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "optimizer_type": "gepa",
                "num_train": 8,
                "num_val": 2,
                "total_cost_usd": 0.42,
                "initial_instructions": "Base",
                "optimized_instructions": "Ottimizzata",
                "instructions_changed": True,
            }
        ),
        encoding="utf-8",
    )

    def _fake_fill_mask_rag(**kwargs):
        ctx = kwargs["text"]
        matched_case = next(c for c in sub_cases if c.x == ctx)
        has_compiled = bool(kwargs.get("compiled_program_path"))
        has_demos = bool(kwargs.get("demos"))
        gold = matched_case.y[0]
        if has_compiled and has_demos:
            top1 = gold
            note = (
                "Sul piano spaziale, paleografico, grammaticale, sintattico, contestuale, "
                "delle attestazioni parallele e delle alternative la scelta è univoca."
            )
            rat = f"Ricostruisce {matched_case.gold_word} in pieno accordo sintattico e contestuale."
        elif has_demos:
            top1 = gold
            note = "Analisi grammaticale e spaziale per la lacuna nel passo."
            rat = f"Forma {matched_case.gold_word} coerente."
        else:
            top1 = "α" * max(1, len(gold))
            note = "Nota libera."
            rat = "Ipotesi."
        return [(top1, 0.9)], {
            "philological_reasoning": note,
            "raw_llm_reasoning": note,
            "retrieved_passages": ["[tlg | Test] paso parallelo"],
            "candidate_attestations": {},
            "candidate_rationales": {top1: rat},
            "raw_candidate_rationales": {top1: rat},
            "word_prefix": "",
            "word_suffix": "",
            "latency_ms": 50.0,
            "usage": {"input_tokens": 100, "output_tokens": 40, "total_tokens": 140, "cost_usd": 0.01, "lm_calls": 1, "cache_hits": 0},
        }

    ckpt_dir = tmp_path / "ckpts"
    dummy_lm = DummyLM([{"editorial_note": "x", "candidates": []}])
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=_fake_fill_mask_rag):
        report = run_steering_study(
            cases=sub_cases,
            train_cases=tr_loaded,
            model="anthropic/claude-opus-5-5",
            backend="cloud_api",
            lm=dummy_lm,
            retriever=_DummyRetriever(),
            arms=["unsteered_zeroshot", "knn_icl_cot", "dspy_opt_knn_icl"],
            compiled_path=compiled_p,
            checkpoint_dir=ckpt_dir,
            icl_demos=2,
            icl_encoder="char_3gram",
            request_delay=0.0,
        )

    assert report["arm_summaries"]["dspy_opt_knn_icl"]["overall"]["top1"] == 100.0
    assert (
        report["arm_summaries"]["dspy_opt_knn_icl"]["overall"]["mean_reasoning_alignment_score"]
        > report["arm_summaries"]["unsteered_zeroshot"]["overall"]["mean_reasoning_alignment_score"]
    )
    assert "unsteered_zeroshot__vs__dspy_opt_knn_icl" in report["pairwise_statistics"]
    assert "top1" in report["holm_bonferroni"]

    md_p, json_p, csv_p = save_steering_study_outputs(
        report,
        output_md=tmp_path / "study.md",
        output_json=tmp_path / "study.json",
        output_csv=tmp_path / "study.csv",
    )
    assert md_p.is_file() and json_p.is_file() and csv_p.is_file()
    md_text = format_steering_study_markdown(report)
    assert "Copertura sulle 7 Dimensioni di Ragionamento" in md_text
    assert "Motivazione principale della scelta" in md_text
    assert "| Top-1 Strict (McNemar) | 6 | 6 | 0 |" in md_text
    assert "Reasoning–Accuracy Coupling" in md_text

    # Verifica resume a zero nuove chiamate in modalità recompute_only
    with patch("models.rag.evaluation.fill_mask_rag", side_effect=AssertionError("Non deve chiamare LLM")):
        recomputed = run_steering_study(
            cases=sub_cases,
            train_cases=tr_loaded,
            model="anthropic/claude-opus-5-5",
            backend="cloud_api",
            lm=dummy_lm,
            retriever=_DummyRetriever(),
            arms=["unsteered_zeroshot", "knn_icl_cot", "dspy_opt_knn_icl"],
            compiled_path=compiled_p,
            checkpoint_dir=ckpt_dir,
            icl_demos=2,
            icl_encoder="char_3gram",
            recompute_only=True,
        )
    assert recomputed["arm_summaries"]["dspy_opt_knn_icl"]["overall"]["top1"] == 100.0


def test_anthropic_5_no_temperature_with_reasoning_none():
    """Verifica che su Claude 5+ `temperature` venga omessa anche con `reasoning_effort='none'`."""
    from models.rag.lm import resolve_cloud_lm_kwargs

    t5, m5, ex5, eff5 = resolve_cloud_lm_kwargs(
        "anthropic", "claude-opus-5-5", temperature=0.2, reasoning_effort="none"
    )
    assert t5 is None
    assert m5 == 16384
    assert ex5 == {}
    assert eff5 == "none"

    t4, m4, _, _ = resolve_cloud_lm_kwargs(
        "anthropic", "claude-opus-4-6", temperature=0.2, reasoning_effort="none"
    )
    assert t4 == 0.2
    assert m4 == 16384


def test_steering_study_refusal_retry_and_per_arm_isolation(tmp_path: Path):
    """
    Verifica:
    1) Un refusal stocastico su un caso viene ritentato con `max_refusal_retries=1`
       accumulando `cost_usd` e `lm_calls` nel record salvato;
    2) Il circuit-breaker da refusal è isolato per braccio: se il braccio 1 supera
       `max_consecutive_refusals`, il braccio 2 viene comunque eseguito integralmente.
    """
    train, test = _make_synthetic_cases(n_train=6, n_test=2)
    dummy_lm = DummyLM([{"editorial_note": "x", "candidates": []}])

    # 1) Retry su refusal stocastico
    calls_retry: list[str] = []

    def _retry_mock(**kwargs):
        case = kwargs["case"]
        calls_retry.append(case.case_id)
        if len(calls_retry) == 1:
            return {
                "case_id": case.case_id,
                "mode": kwargs["mode_name"],
                "checkpoint": kwargs["checkpoint"],
                "preds": [],
                "scores": [],
                "gold_targets": list(case.y),
                "alternatives": list(case.alternatives),
                "motivation_tags": list(case.motivation_tags),
                "input_tokens": 100,
                "output_tokens": 10,
                "total_tokens": 110,
                "cost_usd": 0.01,
                "lm_calls": 1,
                "cache_hits": 0,
                "latency_ms": 20.0,
                "error": "stop_reason=refusal (category=reasoning_extraction)",
                "run_signature": kwargs["run_signature"],
            }
        return {
            "case_id": case.case_id,
            "mode": kwargs["mode_name"],
            "checkpoint": kwargs["checkpoint"],
            "preds": list(case.y),
            "scores": [0.9],
            "gold_targets": list(case.y),
            "alternatives": list(case.alternatives),
            "motivation_tags": list(case.motivation_tags),
            "raw_llm_reasoning": "Nota spaziale grammaticale sintattica.",
            "top_candidate_rationales": ["Giustificazione valida."],
            "input_tokens": 200,
            "output_tokens": 50,
            "total_tokens": 250,
            "cost_usd": 0.05,
            "lm_calls": 1,
            "cache_hits": 0,
            "latency_ms": 30.0,
            "error": None,
            "run_signature": kwargs["run_signature"],
        }

    with patch("models.rag.steering_study._run_case_for_mode", side_effect=_retry_mock):
        rep1 = run_steering_study(
            cases=test[:1],
            train_cases=train,
            model="anthropic/claude-opus-5-5",
            backend="cloud_api",
            lm=dummy_lm,
            retriever=_DummyRetriever(),
            arms=["unsteered_zeroshot"],
            checkpoint_dir=tmp_path / "ckpt_retry",
            icl_demos=0,
            request_delay=0.0,
            max_refusal_retries=1,
            max_consecutive_refusals=2,
            max_total_refusals=5,
        )
    row1 = rep1["paired_cases"][0]
    assert row1["unsteered_zeroshot_error"] == ""
    assert row1["unsteered_zeroshot_hit_top1"] is True
    assert abs(row1["unsteered_zeroshot_cost_usd"] - 0.06) < 1e-9
    ckpt_files = list((tmp_path / "ckpt_retry").glob("*.jsonl"))
    assert len(ckpt_files) == 1
    saved_rec1 = json.loads(ckpt_files[0].read_text(encoding="utf-8").splitlines()[0])
    assert saved_rec1["lm_calls"] == 2
    assert abs(saved_rec1["cost_usd"] - 0.06) < 1e-9

    # 2) Isolamento per-braccio del refusal circuit-breaker
    def _per_arm_mock(**kwargs):
        case = kwargs["case"]
        mode = kwargs["mode_name"]
        if mode == "unsteered_zeroshot":
            return {
                "case_id": case.case_id,
                "mode": mode,
                "checkpoint": kwargs["checkpoint"],
                "preds": [],
                "scores": [],
                "gold_targets": list(case.y),
                "alternatives": list(case.alternatives),
                "motivation_tags": list(case.motivation_tags),
                "input_tokens": 100,
                "output_tokens": 10,
                "total_tokens": 110,
                "cost_usd": 0.01,
                "lm_calls": 1,
                "cache_hits": 0,
                "latency_ms": 15.0,
                "error": "stop_reason=refusal (reasoning_extraction)",
                "run_signature": kwargs["run_signature"],
            }
        return {
            "case_id": case.case_id,
            "mode": mode,
            "checkpoint": kwargs["checkpoint"],
            "preds": list(case.y),
            "scores": [0.9],
            "gold_targets": list(case.y),
            "alternatives": list(case.alternatives),
            "motivation_tags": list(case.motivation_tags),
            "raw_llm_reasoning": "Nota spaziale grammaticale sintattica.",
            "top_candidate_rationales": ["Giustificazione valida."],
            "input_tokens": 250,
            "output_tokens": 60,
            "total_tokens": 310,
            "cost_usd": 0.04,
            "lm_calls": 1,
            "cache_hits": 0,
            "latency_ms": 25.0,
            "error": None,
            "run_signature": kwargs["run_signature"],
        }

    with patch("models.rag.steering_study._run_case_for_mode", side_effect=_per_arm_mock):
        rep2 = run_steering_study(
            cases=test,
            train_cases=train,
            model="anthropic/claude-opus-5-5",
            backend="cloud_api",
            lm=dummy_lm,
            retriever=_DummyRetriever(),
            arms=["unsteered_zeroshot", "knn_icl_cot"],
            checkpoint_dir=tmp_path / "ckpt_iso",
            icl_demos=2,
            icl_encoder="char_3gram",
            request_delay=0.0,
            max_refusal_retries=0,
            max_consecutive_refusals=1,
            max_total_refusals=2,
        )
    assert rep2["arm_summaries"]["unsteered_zeroshot"]["overall"]["num_completed"] == 0
    assert "Refusal circuit-breaker" in rep2["paired_cases"][1]["unsteered_zeroshot_error"]
    assert rep2["arm_summaries"]["knn_icl_cot"]["overall"]["num_completed"] == len(test)

