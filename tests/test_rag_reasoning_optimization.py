"""
Test unitari e di integrazione offline (con DummyLM) per la pipeline di ottimizzazione
guidata dalle categorie/assi di ragionamento su `rag-test-dataset.csv`:
- Split stratificato dinamico train/test (25%/75%), manifest JSON con SHA-256 e zero overlap
- Sintesi CoT pulita senza tracce d'inchiostro diplomatiche né campi solo-training
- Rubric deterministico `score_dataset_reasoning_alignment`, alternative plausibili e feedback GEPA
- `GuidedReasoningTeacher` solo-training e compilazione `MIPROv2` / `BootstrapFewShot` / `GEPA`
  con sanitizzazione dei `demos` (zero data leakage)
- Valutazione comparativa Baseline vs Compiled sullo split Test con breakdown `by_motivation`
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import dspy
import pytest
from dspy.adapters import ChatAdapter
from dspy.utils.dummies import DummyLM

from models.rag.evaluation import (
    evaluate_models_on_rag_test_dataset,
    format_rag_test_evaluation_markdown,
)
from models.rag.modules import GreekRAGInfiller
from models.rag.optimizer import (
    REQUIRED_COT_AXES,
    REQUIRED_COT_AXES_NO_RAG,
    GuidedReasoningTeacher,
    compile_greek_rag_infiller,
    greek_infilling_dspy_metric,
    greek_infilling_gepa_metric,
    rag_test_cases_to_dspy_examples,
    score_dataset_reasoning_alignment,
    synthesize_clean_gold_reasoning,
)
from models.rag.rag_test_dataset import (
    RagTestCase,
    load_rag_test_dataset,
    load_split_manifest,
    save_split_manifest,
    split_rag_test_dataset,
    split_train_val_cases,
)
from models.rag.signatures import GreekCandidate, GreekInfillingSignature


def _sample_rag_cases() -> list[RagTestCase]:
    """Costruisce un mini-dataset strutturato rappresentativo per test offline."""
    return [
        RagTestCase(
            case_id="case-001",
            row_index=0,
            difficulty=1,
            papyrus="PHerc. 1032",
            location="Col. 58",
            text_categories=["phil."],
            x="εἰ μόνοϲ ὁ πλημ[..]λῶν λαλεῖν ὀκνήϲειε",
            y=["με"],
            alternatives=["μυ"],
            gold_word="πλημμελῶν",
            gap_length_dots=2,
            gap_length_gold=2,
            char_tolerance_hint=0,
            gap_type="default",
            is_multi_word=False,
            space_note="due lettere",
            motivation_tags=["spazio", "grammatica", "sintassi", "paleografia", "attestazioni"],
            paleography_note="3 ω sin. inf. vert. (π, τ)",
            gold_reasoning="Nominativo participio presente attivo concordato con ὁ, soggetto di λαλεῖν ὀκνήσειε.",
            gold_parallels="Plutarco Adv. Col. 1119f attesta πλημμελῶν",
            macro_context_note="Polemica epicurea contro Colote.",
        ),
        RagTestCase(
            case_id="case-002",
            row_index=1,
            difficulty=2,
            papyrus="PHerc. 1020",
            location="Col. 104",
            text_categories=["phil."],
            x="οὐδ’ ἄν που τοϲαῦτ’ εὐλαβ[.]ῖτ’ ἀνέκαθεν",
            y=["ο"],
            alternatives=["ε"],
            gold_word="εὐλαβοῖτ’",
            gap_length_dots=1,
            gap_length_gold=1,
            char_tolerance_hint=0,
            gap_type="default",
            is_multi_word=False,
            space_note="una lettera",
            motivation_tags=["spazio", "grammatica", "sintassi", "attestazioni"],
            paleography_note="12 λι sin. inf. vert.",
            gold_reasoning="La particella ἄν richiede l'ottativo presente medio in -οῖτο.",
            gold_parallels="Plat. Phd. 101c: οὐκ εὐλαβοῖο ἂν λέγειν",
            macro_context_note="",
        ),
        RagTestCase(
            case_id="case-003",
            row_index=2,
            difficulty=3,
            papyrus="PHerc. 1004",
            location="Col. 39",
            text_categories=["phil.", "rhet."],
            x="τῶν ἐπαγωγῶν οὔτε κατη[...] ἀδολεϲχία τι δεῖγμα",
            y=["γεν"],
            alternatives=["γορ"],
            gold_word="κατῆγεν",
            gap_length_dots=3,
            gap_length_gold=3,
            char_tolerance_hint=0,
            gap_type="suffix",
            is_multi_word=False,
            space_note="tre lettere",
            motivation_tags=["spazio", "sintassi", "contesto"],
            paleography_note="",
            gold_reasoning="Richiede un verbo finito coordinato con οὔτε che regga τι δεῖγμα.",
            gold_parallels="Plat. Men. 80e: ἐριστικὸν λόγον κατάγεις",
            macro_context_note="Critica dell'ἀδολεσχία retorica.",
        ),
        RagTestCase(
            case_id="case-004",
            row_index=3,
            difficulty=1,
            papyrus="PHerc. 1018",
            location="Col. 37",
            text_categories=["phil.", "biogr."],
            x="τοῦ μὲν [.]πὲρ αὐτῶν ταῦτα δώϲαντοϲ",
            y=["υ"],
            alternatives=[],
            gold_word="ὑπὲρ",
            gap_length_dots=1,
            gap_length_gold=1,
            char_tolerance_hint=0,
            gap_type="default",
            is_multi_word=False,
            space_note="una lettera",
            motivation_tags=["spazio", "sintassi", "paleografia"],
            paleography_note="9 ]ερ (π, τ, υ)",
            gold_reasoning="Preposizione ὑπέρ con il genitivo αὐτῶν dipendente da δώσαντος.",
            gold_parallels="Arist. EN 1096b30: ὑπὲρ αὐτῶν",
            macro_context_note="",
        ),
    ]


def test_split_rag_test_dataset_stratification_and_manifest_roundtrip(tmp_path: Path):
    csv_path = Path("rag-test-dataset.csv")
    assert csv_path.is_file()
    cases, audit = load_rag_test_dataset(csv_path)
    assert len(cases) == 846

    train_a, test_a, summary_a = split_rag_test_dataset(cases, train_ratio=0.20, seed=42)
    train_b, test_b, _ = split_rag_test_dataset(cases, train_ratio=0.20, seed=42)

    assert len(train_a) > 0 and len(test_a) > 0
    assert [c.case_id for c in train_a] == [c.case_id for c in train_b]
    assert [c.case_id for c in test_a] == [c.case_id for c in test_b]

    assert summary_a["group_disjoint"] is True
    assert summary_a["shared_locations_count"] == 0
    assert summary_a["context_substring_leak_count"] == 0

    train_ids = {c.case_id for c in train_a}
    test_ids = {c.case_id for c in test_a}
    assert train_ids.isdisjoint(test_ids)
    assert len(train_ids | test_ids) == 846

    # Tutte le difficoltà e tutti i 6 tag devono comparire in entrambi gli split;
    # gli 8 papiri multi-cluster compaiono in train mentre tutti e 9 i papiri (incluso PHerc. 164) compaiono in test.
    for bucket_key in ("counts_by_difficulty", "counts_by_motivation"):
        assert set(summary_a["train"][bucket_key].keys()) == set(summary_a["test"][bucket_key].keys())
    assert set(summary_a["train"]["counts_by_papyrus"].keys()) == {
        "PHerc. 1004",
        "PHerc. 1014",
        "PHerc. 1018",
        "PHerc. 1020",
        "PHerc. 1021",
        "PHerc. 1032",
        "PHerc. 1390",
        "PHerc. 1506",
    }
    assert set(summary_a["test"]["counts_by_papyrus"].keys()) == {
        "PHerc. 1004",
        "PHerc. 1014",
        "PHerc. 1018",
        "PHerc. 1020",
        "PHerc. 1021",
        "PHerc. 1032",
        "PHerc. 1390",
        "PHerc. 1506",
        "PHerc. 164",
    }

    # Split stratificato da 500 casi di test dal complemento del train
    tr_500, te_500, sum_500 = split_rag_test_dataset(cases, train_ratio=0.20, test_size=500, seed=42)
    assert len(tr_500) == len(train_a)
    assert len(te_500) == 500
    assert sum_500["shared_locations_count"] == 0
    assert sum_500["context_substring_leak_count"] == 0
    assert len(sum_500["test"]["counts_by_papyrus"]) == 9

    # Split espliciti train_size / test_size e split interno train/val
    tr_fixed, te_fixed, _ = split_rag_test_dataset(cases, train_size=40, test_size=120, seed=7)
    assert len(tr_fixed) == 40
    assert len(te_fixed) == 120
    assert {c.case_id for c in tr_fixed}.isdisjoint({c.case_id for c in te_fixed})

    inner_tr, inner_val = split_train_val_cases(train_a, val_ratio=0.25, seed=42)
    assert len(inner_tr) > 0 and len(inner_val) > 0
    assert len(inner_tr) + len(inner_val) == len(train_a)
    assert {c.case_id for c in inner_tr}.isdisjoint({c.case_id for c in inner_val})

    manifest_path = tmp_path / "split_manifest.json"
    save_split_manifest(
        manifest_path,
        train_cases=train_a,
        test_cases=test_a,
        split_summary=summary_a,
        audit_report=audit,
        csv_path=csv_path,
    )
    loaded_train, loaded_test, meta = load_split_manifest(manifest_path)
    assert [c.case_id for c in loaded_train] == [c.case_id for c in train_a]
    assert [c.case_id for c in loaded_test] == [c.case_id for c in test_a]
    assert len(meta["csv_sha256"]) == 64


def test_synthesize_clean_gold_reasoning_excludes_diplomatic_traces():
    case = _sample_rag_cases()[0]
    cot = synthesize_clean_gold_reasoning(case)

    forbidden_kv_headers = (
        "Spazio:",
        "Vincoli testuali:",
        "Grammatica e sintassi:",
        "Attestazioni e luoghi paralleli:",
        "Contesto:",
        "Alternative plausibili:",
        "Motivazione principale:",
    )
    for hdr in forbidden_kv_headers:
        assert hdr not in cot

    score_prose, notes_prose, breakdown_prose = score_dataset_reasoning_alignment(
        reasoning=cot,
        motivation_tags=case.motivation_tags,
        reference_reasoning=case.gold_reasoning,
        reference_parallels=case.gold_parallels,
        reference_macro_context=case.macro_context_note,
        space_note=case.space_note,
        candidates=[
            GreekCandidate(
                supplement="με",
                confidence=0.95,
                rationale="Ricostruisce πλημμελῶν (2 lettere): participio nominativo maschile singolare concordato con ὁ, preferito a πλημμυρῶν nel contesto polemico.",
            )
        ],
    )
    assert score_prose >= 0.85
    for ax in REQUIRED_COT_AXES:
        assert breakdown_prose[ax] >= 0.6
    assert not notes_prose

    # Nessun simbolo o codice di traccia diplomatica dal campo `paleography_note`
    assert "sin. inf. vert." not in cot
    assert "ω" not in cot
    assert "(π, τ)" not in cot

    # Anche con campi minimi e senza attestazioni (No-RAG), restano presenti in prosa continua tutte le categorie ammesse
    bare_case = RagTestCase(
        case_id="case-bare",
        row_index=9,
        difficulty=1,
        papyrus="PHerc. 1032",
        location="Col. 1",
        text_categories=["phil."],
        x="τὸ [..] ὕειν",
        y=["μὴ"],
        alternatives=[],
        gold_word="μὴ",
        gap_length_dots=2,
        gap_length_gold=2,
        char_tolerance_hint=0,
        gap_type="word",
        is_multi_word=False,
        space_note="",
        motivation_tags=[],
        paleography_note="",
        gold_reasoning="",
        gold_parallels="",
        macro_context_note="",
    )
    cot_no_rag = synthesize_clean_gold_reasoning(bare_case, include_attestations=False)
    for hdr in forbidden_kv_headers:
        assert hdr not in cot_no_rag
    assert "luoghi paralleli" not in cot_no_rag.lower()
    assert "passi paralleli" not in cot_no_rag.lower()

    _, _, breakdown_no_rag = score_dataset_reasoning_alignment(reasoning=cot_no_rag)
    for ax in REQUIRED_COT_AXES_NO_RAG:
        assert breakdown_no_rag[ax] >= 0.6


def test_rag_test_cases_to_dspy_examples_strict_runtime_inputs_and_no_adapter_leak():
    cases = _sample_rag_cases()
    examples = rag_test_cases_to_dspy_examples(cases, retriever=None, top_k_passages=0)
    assert len(examples) == len(cases)

    expected_runtime_inputs = {
        "context_with_gap",
        "text_category",
        "min_chars",
        "max_chars",
        "word_prefix",
        "word_suffix",
    }
    adapter = ChatAdapter()
    for ex in examples:
        assert set(ex.inputs().keys()) == expected_runtime_inputs
        # Nessun testo grezzo di tracce diplomatiche salvato sull'Example
        assert not hasattr(ex, "paleography_note")
        msgs = adapter.format(
            GreekInfillingSignature,
            demos=[ex],
            inputs={
                "context_with_gap": "τὸ κ[.]ὶ ὕειν",
                "text_category": "Filosofia (phil.)",
                "gap_constraints": "Lunghezza richiesta: esattamente 1 lettera greca",
                "retrieved_passages": [],
                "num_candidates": 5,
            },
        )
        rendered = "\n".join(m["content"] for m in msgs)
        for forbidden in ("motivation_tags", "gold_supplement", "gold_alternatives", "gold_parallels", "sin. inf. vert."):
            assert forbidden not in rendered
        # Nessuna frase fatta generica nei rationale dei demo né nei gold/alternative
        for cand in ex.candidates:
            rat_low = cand.rationale.lower()
            assert "conforme a spazio, sintassi e contesto" not in rat_low
            assert "alternativa filologicamente plausibile rispetto al contesto" not in rat_low
            assert len(cand.rationale) >= 25

    # Verifica preservazione dello spazio singolo per target multi-parola nei demo compilati
    mw_case = RagTestCase(
        case_id="case-mw",
        row_index=99,
        difficulty=3,
        papyrus="PHerc. 1032",
        location="Col. 73",
        text_categories=["phil."],
        x="τί δεῖ ϲ[...]νγενέϲθαι",
        y=["οι ε"],
        alternatives=["οφον γ"],
        gold_word="ϲοι ἐνγενέϲθαι",
        gap_length_dots=3,
        gap_length_gold=4,
        char_tolerance_hint=1,
        gap_type="default",
        is_multi_word=True,
        space_note="tre lettere",
        motivation_tags=["spazio", "grammatica", "sintassi"],
        paleography_note="",
        gold_reasoning="Richiede il dativo σοι davanti all'infinito ἐνγενέσθαι.",
        gold_parallels="",
        macro_context_note="",
    )
    mw_examples = rag_test_cases_to_dspy_examples([mw_case], retriever=None, top_k_passages=0)
    assert len(mw_examples) == 1
    assert mw_examples[0].gold_supplement == "οι ε"
    assert mw_examples[0].candidates[0].supplement == "οι ε"


def test_score_dataset_reasoning_alignment_and_metrics_with_alternatives_and_gepa():
    ex = rag_test_cases_to_dspy_examples([_sample_rag_cases()[0]], retriever=None, top_k_passages=0)[0]

    aligned_pred = dspy.Prediction(
        philological_reasoning=(
            "Sul piano spaziale, la lacuna richiede esattamente due lettere in scriptio continua tra il prefisso 'πλημ' "
            "e il suffisso 'λῶν', mantenendo continuità ortografica e vincoli testuali osservabili coi bordi superstiti. "
            "Dal punto di vista grammaticale e sintattico, serve un participio nominativo maschile singolare concordato con ὁ, soggetto di λαλεῖν ὀκνήσειε. "
            "Sul fronte delle attestazioni e dei luoghi paralleli, i loci paralleli in Plutarco confermano πλημμελῶν. "
            "Nel contesto micro- e macro-testuale, la voce aderisce sul piano lessicale alla polemica epicurea contro Colote. "
            "Valutando le integrazioni alternative plausibili rispetto a πλημμελῶν, πλημμυρῶν è meno persuasivo nel contesto filosofico. "
            "In conclusione, la motivazione principale che rende prioritaria la scelta è la convergenza decisiva di vincolo spaziale, morfo-sintassi e paralleli."
        ),
        candidates=[
            GreekCandidate(
                supplement="με",
                confidence=0.95,
                rationale="Ricostruisce πλημμελῶν (2 lettere): participio nominativo maschile singolare concordato con ὁ, preferito a πλημμυρῶν per uso polemico.",
            )
        ],
    )
    score_good, notes_good, breakdown_good = score_dataset_reasoning_alignment(
        reasoning=aligned_pred.philological_reasoning,
        motivation_tags=ex.motivation_tags,
        reference_reasoning=ex.gold_reasoning,
        reference_parallels=ex.gold_parallels,
        reference_macro_context=ex.macro_context_note,
        space_note=ex.space_note,
        candidates=aligned_pred.candidates,
    )
    assert score_good >= 0.85
    assert breakdown_good["spazio"] == 1.0
    assert breakdown_good["attestazioni"] == 1.0
    assert breakdown_good["alternative"] == 1.0
    assert breakdown_good["motivazione"] == 1.0
    assert not notes_good

    # Una CoT parziale (mancano contesto, alternative e motivazione) o con Micro CoT boilerplate viene penalizzata
    partial_boilerplate_pred = dspy.Prediction(
        philological_reasoning=(
            "Spazio: due lettere tra prefisso e suffisso. Grammatica e sintassi: participio nominativo concordato con ὁ. "
            "Attestazioni: Plutarco conferma πλημμελῶν."
        ),
        candidates=[
            GreekCandidate(
                supplement="με",
                confidence=0.95,
                rationale="Integrazione conforme a spazio, sintassi e contesto.",
            )
        ],
    )
    score_partial, notes_partial, _ = score_dataset_reasoning_alignment(
        reasoning=partial_boilerplate_pred.philological_reasoning,
        motivation_tags=ex.motivation_tags,
        reference_reasoning=ex.gold_reasoning,
        reference_parallels=ex.gold_parallels,
        reference_macro_context=ex.macro_context_note,
        space_note=ex.space_note,
        candidates=partial_boilerplate_pred.candidates,
    )
    assert score_partial < score_good - 0.15
    assert any("frasi fatte" in n.lower() for n in notes_partial)
    assert any("assi di ragionamento trascurati" in n.lower() for n in notes_partial)

    weak_pred = dspy.Prediction(
        philological_reasoning="Inserisco due lettere casuali.",
        candidates=[GreekCandidate(supplement="μυ", confidence=0.6, rationale="")],
    )
    score_weak, notes_weak, breakdown_weak = score_dataset_reasoning_alignment(
        reasoning=weak_pred.philological_reasoning,
        motivation_tags=ex.motivation_tags,
        reference_reasoning=ex.gold_reasoning,
        reference_parallels=ex.gold_parallels,
        candidates=weak_pred.candidates,
    )
    assert score_weak < 0.35
    assert breakdown_weak["attestazioni"] == 0.0
    assert any("Assi di ragionamento trascurati" in n for n in notes_weak)

    # Credito parziale per alternativa plausibile (`μυ`) vs errore completo (`ξξ`)
    alt_pred = dspy.Prediction(
        philological_reasoning=aligned_pred.philological_reasoning,
        candidates=[GreekCandidate(supplement="μυ", confidence=0.8, rationale="Alternativa metrica/lessicale.")],
    )
    wrong_pred = dspy.Prediction(
        philological_reasoning=aligned_pred.philological_reasoning,
        candidates=[GreekCandidate(supplement="ξξ", confidence=0.8, rationale="Tentativo errato.")],
    )
    assert greek_infilling_dspy_metric(ex, aligned_pred) > greek_infilling_dspy_metric(ex, alt_pred)
    assert greek_infilling_dspy_metric(ex, alt_pred) > greek_infilling_dspy_metric(ex, wrong_pred)

    # Durante bootstrapping (`trace is not None`), una CoT debole viene scartata anche con gold match
    gold_weak_cot = dspy.Prediction(
        philological_reasoning="Ok.",
        candidates=[GreekCandidate(supplement="με", confidence=0.9, rationale="")],
    )
    assert greek_infilling_dspy_metric(ex, aligned_pred, trace=[("step", {}, {})]) is True
    assert greek_infilling_dspy_metric(ex, gold_weak_cot, trace=[("step", {}, {})]) is False

    gepa_out = greek_infilling_gepa_metric(ex, weak_pred)
    assert 0.0 <= gepa_out.score < 0.5
    assert "Alternativa plausibile" in gepa_out.feedback or "Top-1 è un'alternativa plausibile" in gepa_out.feedback
    assert "Assi di ragionamento trascurati" in gepa_out.feedback


def test_guided_reasoning_teacher_and_bootstrap_miprov2_gepa_zero_leakage(tmp_path: Path):
    cases = _sample_rag_cases()
    trainset = rag_test_cases_to_dspy_examples(cases[:3], retriever=None, top_k_passages=0)
    valset = rag_test_cases_to_dspy_examples(cases[3:], retriever=None, top_k_passages=0)

    rich_cots = [
        {
            "philological_reasoning": (
                "Spazio: due lettere tra prefisso 'πλημ' e suffisso 'λῶν'. "
                "Vincoli testuali: continuità ortografica in scriptio continua tra i bordi superstiti. "
                "Grammatica e sintassi: participio nominativo concordato con ὁ, soggetto di λαλεῖν. "
                "Attestazioni e luoghi paralleli: parallelo πλημμελῶν in Plutarco. "
                "Contesto: polemica epicurea contro Colote. "
                "Alternative plausibili: πλημμυρῶν è meno aderente al registro filosofico. "
                "Motivazione principale: convergenza di spazio, sintassi e paralleli."
            ),
            "candidates": [{"supplement": "με", "confidence": 0.95, "rationale": "Ricostruisce πλημμελῶν (2 lettere), participio nominativo attestato in Plutarco nel contesto polemico."}],
        },
        {
            "philological_reasoning": (
                "Spazio: una lettera. Vincoli testuali: continuità tra εὐλαβ e ῖτ’. "
                "Grammatica e sintassi: ἄν richiede l'ottativo presente medio in -οῖτο. "
                "Attestazioni e luoghi paralleli: parallelo in Platone Fedone 101c. "
                "Contesto: argomentazione filosofica ipotetica. "
                "Alternative plausibili: εὐλαβεῖτ’ viola la costruzione potenziale. "
                "Motivazione principale: vincolo modale di ἄν e spazio di una lettera."
            ),
            "candidates": [{"supplement": "ο", "confidence": 0.95, "rationale": "Forma l'ottativo εὐλαβοῖτ’ (1 lettera) richiesto dalla particella potenziale ἄν."}],
        },
        {
            "philological_reasoning": (
                "Spazio: tre lettere dopo prefisso 'κατη'. Vincoli testuali: continuità dopo prefisso 'κατη'. "
                "Grammatica e sintassi: verbo finito coordinato con οὔτε che regge l'accusativo τι δεῖγμα. "
                "Attestazioni e luoghi paralleli: Plat. Men. 80e attesta κατάγω. "
                "Contesto: critica polemica dell'ἀδολεσχία retorica. "
                "Alternative plausibili: κατη[γορεῖ] richiede predicazione assente. "
                "Motivazione principale: reggenza transitiva e coerenza argomentativa."
            ),
            "candidates": [{"supplement": "γεν", "confidence": 0.9, "rationale": "Completa l'imperfetto κατῆγεν (3 lettere) che regge τι δεῖγμα meglio di κατηγορεῖ."}],
        },
    ]

    # 1. Verifica che GuidedReasoningTeacher inietti lo steering solo in forward() e ripristini la Signature
    teacher = GuidedReasoningTeacher.from_examples(trainset, retriever=None, top_k_passages=0)
    orig_instructions = teacher.generate_infill.signature.instructions
    seen_instructions: list[str] = []

    orig_predict_forward = teacher.generate_infill.forward

    def _spy_generate(**kwargs):
        seen_instructions.append(teacher.generate_infill.signature.instructions)
        return orig_predict_forward(**kwargs)

    teacher.generate_infill.forward = _spy_generate  # type: ignore[method-assign]
    with dspy.context(lm=DummyLM(rich_cots)):
        pred = teacher(
            context_with_gap=trainset[0].context_with_gap,
            min_chars=trainset[0].min_chars,
            max_chars=trainset[0].max_chars,
            word_prefix=trainset[0].word_prefix,
            word_suffix=trainset[0].word_suffix,
            text_category=trainset[0].text_category,
            num_candidates=3,
        )
    assert pred.candidates[0].supplement == "με"
    assert len(seen_instructions) == 1
    assert "GUIDA DI RAGIONAMENTO" in seen_instructions[0]
    assert "sin. inf. vert." not in seen_instructions[0]
    # Dopo forward la signature originale deve essere ripristinata intatta
    assert teacher.generate_infill.signature.instructions == orig_instructions

    # 2. Compilazione BootstrapFewShot con GuidedReasoningTeacher e verifica JSON privo di leakage
    boot_out = tmp_path / "compiled_bootstrap.json"
    boot_prog = compile_greek_rag_infiller(
        trainset=trainset,
        lm=DummyLM(rich_cots * 3),
        retriever=None,
        top_k_passages=0,
        optimizer_type="bootstrap",
        max_bootstrapped_demos=2,
        max_labeled_demos=1,
        use_guided_teacher=True,
        output_path=boot_out,
    )
    assert boot_out.is_file()
    saved_payload = json.loads(boot_out.read_text(encoding="utf-8"))
    allowed_keys = set(GreekInfillingSignature.fields.keys())
    demos_in_file = saved_payload["generate_infill"]["demos"]
    assert len(demos_in_file) >= 1
    for demo in demos_in_file:
        assert set(demo.keys()).issubset(allowed_keys)
        for forbidden in ("motivation_tags", "gold_supplement", "gold_reasoning", "gold_parallels", "space_note"):
            assert forbidden not in demo

    # Ricaricamento su un modulo fresco e inferenza su caso test senza colonne di training
    reloaded = GreekRAGInfiller(retriever=None, top_k_passages=0, enable_refinement=False)
    reloaded.load(str(boot_out))
    with dspy.context(
        lm=DummyLM(
            [
                {
                    "philological_reasoning": "Spazio: una lettera; sintassi: preposizione ὑπέρ con genitivo.",
                    "candidates": [{"supplement": "υ", "confidence": 0.92, "rationale": "Preposizione ὑπέρ."}],
                }
            ]
        )
    ):
        test_pred = reloaded(context_with_gap=valset[0].context_with_gap, num_candidates=3)
    assert test_pred.candidates[0].supplement == "υ"

    # 3. Compilazione MIPROv2 (verifica passaggio di valset, teacher e sanitizzazione demos)
    captured_mipro: dict[str, object] = {}

    class _FakeMIPROv2:
        def __init__(self, **kwargs):
            captured_mipro["init"] = kwargs

        def compile(self, student, **kwargs):
            captured_mipro["compile"] = kwargs
            # Simula LabeledFewShot che lascia campi extra nei demos prima della sanitizzazione
            student.generate_infill.demos = [dict(trainset[0].toDict())]
            return student

    mipro_out = tmp_path / "compiled_mipro.json"
    with patch("dspy.MIPROv2", _FakeMIPROv2):
        mipro_prog = compile_greek_rag_infiller(
            trainset=trainset,
            valset=valset,
            lm=DummyLM(rich_cots),
            retriever=None,
            top_k_passages=0,
            optimizer_type="miprov2",
            max_bootstrapped_demos=3,
            max_labeled_demos=2,
            use_guided_teacher=True,
            output_path=mipro_out,
        )
    assert captured_mipro["init"]["max_bootstrapped_demos"] == 3
    assert captured_mipro["init"]["max_labeled_demos"] == 2
    assert isinstance(captured_mipro["compile"]["teacher"], GuidedReasoningTeacher)
    assert captured_mipro["compile"]["valset"] == valset
    assert captured_mipro["compile"]["fewshot_aware_proposer"] is True
    assert set(mipro_prog.generate_infill.demos[0].keys()).issubset(allowed_keys)

    # 4. Compilazione GEPA (verifica metrica feedback e zero demos)
    captured_gepa: dict[str, object] = {}

    class _FakeGEPA:
        def __init__(self, **kwargs):
            captured_gepa["init"] = kwargs

        def compile(self, student, **kwargs):
            captured_gepa["compile"] = kwargs
            return student

    with patch("dspy.GEPA", _FakeGEPA):
        gepa_prog = compile_greek_rag_infiller(
            trainset=trainset,
            valset=valset,
            lm=DummyLM(rich_cots),
            retriever=None,
            top_k_passages=0,
            optimizer_type="gepa",
        )
    assert callable(captured_gepa["init"]["metric"])
    assert captured_gepa["compile"]["valset"] == valset
    assert gepa_prog.generate_infill.demos == []


def test_evaluate_models_on_split_manifest_baseline_vs_compiled_and_motivation_breakdown(tmp_path: Path):
    cases = _sample_rag_cases()
    train_cases, test_cases, split_summary = split_rag_test_dataset(cases, train_size=2, seed=42)
    split_manifest = tmp_path / "split_manifest.json"
    save_split_manifest(
        split_manifest,
        train_cases=train_cases,
        test_cases=test_cases,
        split_summary=split_summary,
    )

    # Prepara un file JSON compilato minimale per il test set
    compiled_path = tmp_path / "compiled_icl.json"
    prog = GreekRAGInfiller(retriever=None, top_k_passages=0)
    prog.save(str(compiled_path))

    # Risposte DummyLM ordinate: prima with_rag (errata/debole), poi with_rag_compiled (esatta + allineata)
    base_responses = [
        {
            "philological_reasoning": "Tentativo generico senza dettaglio.",
            "candidates": [{"supplement": "α" * max(1, c.gap_length_dots), "confidence": 0.6}],
        }
        for c in test_cases
    ]
    comp_responses = [
        {
            "philological_reasoning": (
                f"Spazio: {c.space_note}. Grammatica e sintassi: {c.gold_reasoning} "
                f"Attestazioni e luoghi paralleli: {c.gold_parallels} Contesto: {c.macro_context_note}"
            ),
            "candidates": [
                {
                    "supplement": c.y[0],
                    "confidence": 0.95,
                    "rationale": "Conforme a spazio, sintassi e paralleli.",
                }
            ],
        }
        for c in test_cases
    ]
    dummy_lm = DummyLM(base_responses + comp_responses)
    model_id = "Dummy/Test-LM"

    report = evaluate_models_on_rag_test_dataset(
        csv_path="rag-test-dataset.csv",
        models=[model_id],
        lm_overrides={model_id: dummy_lm},
        compiled_map={model_id: str(compiled_path)},
        split_manifest_path=split_manifest,
        eval_split="test",
        include_no_rag=False,
        top_k_passages=0,
        checkpoint_dir=None,
        audit_md_path=None,
    )

    assert report["eval_split"] == "test"
    assert report["include_no_rag"] is False
    model_res = report["models"][model_id]
    assert "no_rag" not in model_res["modes"]
    assert "with_rag" in model_res["modes"]
    assert "with_rag_compiled" in model_res["modes"]

    comp_overall = model_res["modes"]["with_rag_compiled"]["overall"]
    base_overall = model_res["modes"]["with_rag"]["overall"]
    assert comp_overall["top1"] == 100.0
    assert comp_overall["mean_reasoning_alignment_score"] > base_overall["mean_reasoning_alignment_score"]
    assert "by_motivation" in model_res["delta_compiled"]
    assert "with_rag_vs_compiled" in model_res["statistical_analysis"]

    md = format_rag_test_evaluation_markdown(report)
    assert "With-RAG Compiled" in md
    assert "Delta ($\\Delta$ Compiled vs RAG)" in md
    assert "Breakdown per Categoria/Tag di Ragionamento (`by_motivation`)" in md
    assert "With-RAG vs Compiled" in md


def test_compiled_program_adapts_demos_for_no_rag_and_formats_wire_prompt(tmp_path: Path):
    from models.rag.inference import _load_or_create_infiller

    cases = _sample_rag_cases()
    ex = rag_test_cases_to_dspy_examples([cases[0]], retriever=None, top_k_passages=0)[0]
    demo_dict = {k: v for k, v in ex.toDict().items() if k in set(GreekInfillingSignature.fields.keys())}
    demo_dict["retrieved_passages"] = ["[Corpus: tlg | Plut. Adv. Col. 1119f] πλημμελῶν"]

    prog = GreekRAGInfiller(retriever=None, top_k_passages=5)
    prog.generate_infill.demos = [demo_dict]
    compiled_json = tmp_path / "shared_compiled.json"
    prog.save(str(compiled_json))

    # In modalità No-RAG (retriever=None, top_k_passages=0) i demo compilati vengono ripuliti in-memory
    infiller_no_rag = _load_or_create_infiller(
        retriever=None,
        top_k_passages=0,
        compiled_program_path=compiled_json,
    )
    loaded_demo = infiller_no_rag.generate_infill.demos[0]
    assert loaded_demo["retrieved_passages"] == []
    assert "luoghi paralleli" not in loaded_demo["philological_reasoning"].lower()
    assert "passi paralleli" not in loaded_demo["philological_reasoning"].lower()
    assert "Spazio:" not in loaded_demo["philological_reasoning"]

    # Verifica prompt wire-level formattato tramite ChatAdapter (system + demo + user)
    msgs = ChatAdapter().format(
        infiller_no_rag.generate_infill.signature,
        demos=infiller_no_rag.generate_infill.demos,
        inputs={
            "context_with_gap": "οὐδ’ ἄν που τοϲαῦτ’ εὐλαβ[.]ῖτ’ ἀνέκαθεν",
            "text_category": "Filosofia (phil.)",
            "gap_constraints": "esattamente 1 lettera greca",
            "retrieved_passages": [],
            "num_candidates": 5,
        },
    )
    assert msgs[0]["role"] == "system"
    assert "discorso filologico continuo" in msgs[0]["content"]
    assert "SENZA etichette chiave-valore" in msgs[0]["content"]
    assert "VIETATO usare formule generiche" in msgs[0]["content"]
    full_prompt = "\n".join(str(m["content"]) for m in msgs)
    assert "sin. inf. vert." not in full_prompt
    assert "motivation_tags" not in full_prompt


def test_synthesize_clean_gold_reasoning_strict_grounding_alignment():
    case = _sample_rag_cases()[0]
    passages = [
        "[Corpus: tlg | Plut. Adv. Col. 1119f] εἰ μόνος ὁ πλημμελῶν λαλεῖν ὀκνήσειε.",
    ]
    cot_grounded = synthesize_clean_gold_reasoning(
        case,
        include_attestations=True,
        retrieved_passages=passages,
        strict_grounding=True,
    )
    assert "tlg | Plut. Adv. Col. 1119f" in cot_grounded
    assert "Plat. Legg. 795d" not in cot_grounded

    score, notes, breakdown = score_dataset_reasoning_alignment(
        reasoning=cot_grounded,
        motivation_tags=case.motivation_tags,
        reference_reasoning=case.gold_reasoning,
        space_note=case.space_note,
        candidates=[
            GreekCandidate(
                supplement="με",
                confidence=0.95,
                rationale="Ricostruisce πλημμελῶν (2 lettere): participio nominativo maschile singolare concordato con ὁ, preferito a πλημμυρῶν nel contesto polemico.",
            )
        ],
    )
    assert score >= 0.85
    for ax in REQUIRED_COT_AXES:
        assert breakdown[ax] >= 0.6
    assert not notes
