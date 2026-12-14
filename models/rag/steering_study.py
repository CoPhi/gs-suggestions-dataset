"""
Orchestratore dedicato per lo studio controllato su modelli di frontiera (Claude-5.5-Opus):
confronta in condizioni strettamente accoppiate su `With-RAG` (k=5, `dots_adaptive`, `<cla>`):
1. `unsteered_zeroshot`: ragionamento libero dell'LLM senza steering né esempi (`prompt_profile="unsteered"`, 0-shot).
2. `knn_icl_cot`: prompt neutro + few-shot dinamico k-NN (`m=4` demo dalla banca train disgiunta con CoT a 7 assi).
3. `dspy_opt_knn_icl`: istruzioni ottimizzate da DSPy (`GEPA` / `MIPROv2`) sulle 7 dimensioni di `rag-test-dataset.csv`
   condizionate al few-shot dinamico k-NN (`m=4` sia in compilazione sia a test time).

Supporta anche il 4° braccio opzionale `dspy_opt_zeroshot` per la matrice 2×2 completa.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import dspy

from backend.config.settings import (
    RAG_COMPILED_DIR,
    RAG_DEFAULT_EMBEDDER,
    RAG_TOP_K_PASSAGES,
)
from models.rag.evaluation import (
    _RunBudgetTracker,
    _aggregate_mode_stratifications,
    _append_checkpoint_record,
    _checkpoint_file_path,
    _compute_case_ids_sha256,
    _is_fatal_provider_error,
    _is_refusal_error,
    _load_checkpoint_records,
    _make_skipped_case_record,
    _run_case_for_mode,
    _strict_norm,
    compute_holm_bonferroni,
    compute_paired_statistical_analysis,
)
from models.rag.icl import GreekIclExampleBank, IclEncoderMode
from models.rag.lm import (
    build_dspy_lm,
    resolve_dspy_cache_enabled,
    resolve_frontier_reasoning_effort,
)
from models.rag.optimizer import (
    DATASET_REASONING_AXES,
    REQUIRED_COT_AXES,
    compile_greek_rag_infiller,
    rag_test_cases_to_dspy_examples,
    split_train_val_cases_cluster_disjoint,
)
from models.rag.rag_test_dataset import (
    RagTestCase,
    _compute_file_sha256,
    _norm_cmp,
    has_greek_substring_overlap,
    load_rag_test_dataset,
    load_split_manifest,
    sample_balanced_subset,
)
from models.rag.retriever import GreekHybridRetriever, get_or_build_default_retriever

DEFAULT_STEERING_MODEL = "anthropic/claude-opus-5-5"
DEFAULT_SPLIT_MANIFEST = Path("eval/results/manifests/rag_test_split_500.json")
DEFAULT_SUBSET_MANIFEST = Path("eval/results/manifests/claude_steering_subset_150.json")
DEFAULT_COMPILED_PATH = RAG_COMPILED_DIR / "compiled_steering_claude_opus_5_5.json"
DEFAULT_CHECKPOINT_DIR = Path("eval/results/checkpoints/steering_study")
DEFAULT_OUTPUT_MD = Path("eval/results/predictions/steering_study/claude_steering_study.md")
DEFAULT_OUTPUT_JSON = Path("eval/results/predictions/steering_study/claude_steering_study.json")
DEFAULT_OUTPUT_CSV = Path("eval/results/predictions/steering_study/claude_steering_study_cases.csv")

CANONICAL_STEERING_ARMS: tuple[str, ...] = (
    "unsteered_zeroshot",
    "knn_icl_cot",
    "dspy_opt_knn_icl",
    "dspy_opt_zeroshot",
)
DEFAULT_ARMS: tuple[str, ...] = (
    "unsteered_zeroshot",
    "knn_icl_cot",
    "dspy_opt_knn_icl",
)

_AXIS_DISPLAY_NAMES: dict[str, str] = {
    "spazio": "Spazio in lacuna",
    "paleografia": "Vincoli testuali / paleografia",
    "grammatica": "Grammatica e morfologia",
    "sintassi": "Sintassi e reggenze",
    "attestazioni": "Attestazioni e luoghi paralleli",
    "contesto": "Contesto micro/macro",
    "alternative": "Alternative plausibili",
    "motivazione": "Motivazione principale della scelta",
}


@dataclass(frozen=True)
class SteeringArmSpec:
    """Configurazione di un singolo braccio sperimentale dello studio."""

    name: str
    prompt_profile: Literal["default", "editorial", "unsteered"]
    icl_demos: int
    use_compiled: bool
    description: str


def resolve_arm_spec(arm_name: str, *, icl_demos: int = 4) -> SteeringArmSpec:
    """Restituisce la configurazione canonica del braccio richiesto."""
    clean = arm_name.strip().lower()
    if clean == "unsteered_zeroshot":
        return SteeringArmSpec(
            name="unsteered_zeroshot",
            prompt_profile="unsteered",
            icl_demos=0,
            use_compiled=False,
            description="LLM senza steering (prompt neutro minimo, 0-shot, ragionamento libero)",
        )
    if clean == "knn_icl_cot":
        return SteeringArmSpec(
            name="knn_icl_cot",
            prompt_profile="unsteered",
            icl_demos=max(1, int(icl_demos)),
            use_compiled=False,
            description=f"Prompt neutro + Few-Shot Dinamico k-NN (m={max(1, int(icl_demos))} demo CoT)",
        )
    if clean == "dspy_opt_knn_icl":
        return SteeringArmSpec(
            name="dspy_opt_knn_icl",
            prompt_profile="unsteered",
            icl_demos=max(1, int(icl_demos)),
            use_compiled=True,
            description=f"Istruzioni ottimizzate DSPy (7 dimensioni) + Few-Shot Dinamico k-NN (m={max(1, int(icl_demos))})",
        )
    if clean == "dspy_opt_zeroshot":
        return SteeringArmSpec(
            name="dspy_opt_zeroshot",
            prompt_profile="unsteered",
            icl_demos=0,
            use_compiled=True,
            description="Istruzioni ottimizzate DSPy (7 dimensioni) in regime 0-shot",
        )
    raise ValueError(
        f"Braccio non riconosciuto: {arm_name!r}. Valori ammessi: {CANONICAL_STEERING_ARMS}"
    )


def verify_zero_leakage_against_train(
    train_cases: Sequence[RagTestCase],
    subset_cases: Sequence[RagTestCase],
    *,
    min_shared_chars: int = 25,
) -> dict[str, int]:
    """
    Verifica rigorosa che il subset estratto condivida zero `case_id`, zero `(papyrus, location)`
    e zero sottostringhe greche contigue >= `min_shared_chars` con il pool `train`.
    """
    train_ids = {c.case_id for c in train_cases}
    train_locs = {
        (c.papyrus.strip(), c.location.strip())
        for c in train_cases
        if c.papyrus.strip() and c.location.strip()
    }
    train_norms = [_norm_cmp(c.x) for c in train_cases if c.x]

    id_overlaps = 0
    loc_overlaps = 0
    substr_overlaps = 0
    for c in subset_cases:
        if c.case_id in train_ids:
            id_overlaps += 1
        loc = (c.papyrus.strip(), c.location.strip())
        if loc[0] and loc[1] and loc in train_locs:
            loc_overlaps += 1
        c_norm = _norm_cmp(c.x)
        if c_norm and any(
            has_greek_substring_overlap(c_norm, t_norm, min_chars=min_shared_chars)
            for t_norm in train_norms
        ):
            substr_overlaps += 1

    return {
        "shared_case_ids": id_overlaps,
        "shared_locations": loc_overlaps,
        "substring_overlaps": substr_overlaps,
    }


def create_or_load_steering_subset_manifest(
    *,
    csv_path: str | Path = "rag-test-dataset.csv",
    split_manifest_path: str | Path = DEFAULT_SPLIT_MANIFEST,
    subset_manifest_path: str | Path = DEFAULT_SUBSET_MANIFEST,
    subset_size: int = 150,
    seed: int = 42,
    force_rebuild: bool = False,
) -> tuple[list[RagTestCase], list[RagTestCase], dict[str, Any]]:
    """
    Genera o ricarica il manifest bloccato del subset di valutazione (`N=150` bilanciato 50/50/50)
    campionato esclusivamente dal pool `test` di `split_manifest_path`, garantendo zero data leakage.
    Restituisce `(train_cases, subset_cases, manifest_payload)`.
    """
    csv_p = Path(csv_path)
    split_p = Path(split_manifest_path)
    sub_p = Path(subset_manifest_path)

    train_cases, test_cases, split_meta = load_split_manifest(split_p)
    csv_sha = _compute_file_sha256(csv_p) if csv_p.is_file() else ""
    expected_csv_sha = str(split_meta.get("source_csv_sha256") or "")
    if csv_sha and expected_csv_sha and csv_sha != expected_csv_sha:
        raise ValueError(
            f"Mismatch SHA-256 tra '{csv_p}' ({csv_sha[:12]}) e split manifest '{split_p}' ({expected_csv_sha[:12]})."
        )

    parent_sha = _compute_file_sha256(split_p)
    if sub_p.is_file() and not force_rebuild:
        payload = json.loads(sub_p.read_text(encoding="utf-8"))
        stored_parent_sha = str(payload.get("parent_split_manifest_sha256") or "")
        stored_csv_sha = str(payload.get("source_csv_sha256") or "")
        stored_cases = [RagTestCase.from_dict(item) for item in payload.get("cases", [])]
        if (
            len(stored_cases) == int(subset_size)
            and (not stored_parent_sha or stored_parent_sha == parent_sha)
            and (not csv_sha or not stored_csv_sha or stored_csv_sha == csv_sha)
        ):
            return train_cases, stored_cases, payload

    subset_cases, subset_summary = sample_balanced_subset(
        list(test_cases),
        target_size=int(subset_size),
        seed=int(seed),
    )
    leakage = verify_zero_leakage_against_train(train_cases, subset_cases)
    if any(v > 0 for v in leakage.values()):
        raise RuntimeError(
            f"Rilevato data leakage nel subset campionato rispetto al pool train: {leakage}"
        )

    tags_cov = dict(
        sorted(Counter(t for c in subset_cases for t in (c.motivation_tags or [])).items())
    )
    subset_summary["counts_by_motivation_tag"] = tags_cov
    subset_summary["with_gold_reasoning_count"] = sum(
        1 for c in subset_cases if (c.gold_reasoning or "").strip()
    )
    subset_summary["with_alternatives_count"] = sum(1 for c in subset_cases if c.alternatives)
    subset_summary["leakage_audit"] = leakage

    payload = {
        "source_csv": str(csv_p),
        "source_csv_sha256": csv_sha or expected_csv_sha,
        "parent_split_manifest": str(split_p),
        "parent_split_manifest_sha256": parent_sha,
        "stratification_mode": "balanced_difficulty",
        "subset_summary": subset_summary,
        "case_ids": [c.case_id for c in subset_cases],
        "cases": [c.to_dict() for c in subset_cases],
    }
    sub_p.parent.mkdir(parents=True, exist_ok=True)
    sub_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return train_cases, subset_cases, payload


def compile_steering_program(
    *,
    train_cases: Sequence[RagTestCase],
    retriever: GreekHybridRetriever,
    lm: dspy.BaseLM,
    compiled_path: str | Path = DEFAULT_COMPILED_PATH,
    optimizer_type: Literal["gepa", "miprov2"] = "gepa",
    icl_demos: int = 4,
    icl_encoder: IclEncoderMode = "auto",
    val_ratio: float = 0.25,
    max_val_cases: int = 24,
    gepa_max_metric_calls: int = 100,
    mipro_auto: Literal["light", "medium", "heavy"] = "light",
    num_threads: int = 1,
    enable_refinement: bool = False,
    seed: int = 42,
) -> Path:
    """
    Compila le istruzioni DSPy partendo da `GreekUnsteeredInfillingSignature` (`prompt_profile='unsteered'`)
    con `GreekIclExampleBank` dinamico k-NN attivo *durante* la compilazione e split interno
    `inner_train`/`inner_val` cluster-disjoint.
    """
    inner_train_cases, inner_val_cases = split_train_val_cases_cluster_disjoint(
        train_cases,
        val_ratio=val_ratio,
        max_val_cases=max_val_cases,
        seed=seed,
    )
    leakage = verify_zero_leakage_against_train(inner_train_cases, inner_val_cases)
    if any(v > 0 for v in leakage.values()):
        raise RuntimeError(
            f"Leakage interno tra inner_train e inner_val in compilazione: {leakage}"
        )

    icl_bank = (
        GreekIclExampleBank(
            inner_train_cases,
            retriever=retriever,
            top_k_passages=RAG_TOP_K_PASSAGES,
            gap_len_mode="dots_adaptive",
            use_tlg_categories=True,
            require_gold_reasoning=True,
            encoder_mode=icl_encoder,
            neutral_editorial_wording=True,
        )
        if icl_demos > 0
        else None
    )

    trainset = rag_test_cases_to_dspy_examples(
        inner_train_cases,
        retriever=retriever,
        top_k_passages=RAG_TOP_K_PASSAGES,
        gap_len_mode="dots_adaptive",
        use_tlg_categories=True,
    )
    valset = (
        rag_test_cases_to_dspy_examples(
            inner_val_cases,
            retriever=retriever,
            top_k_passages=RAG_TOP_K_PASSAGES,
            gap_len_mode="dots_adaptive",
            use_tlg_categories=True,
        )
        if inner_val_cases
        else []
    )

    out_p = Path(compiled_path)
    compile_greek_rag_infiller(
        trainset=trainset,
        valset=valset or None,
        lm=lm,
        retriever=retriever,
        top_k_passages=RAG_TOP_K_PASSAGES,
        optimizer_type=optimizer_type,
        max_bootstrapped_demos=0,
        max_labeled_demos=0,
        output_path=out_p,
        mipro_auto=mipro_auto,
        prompt_profile="unsteered",
        icl_bank=icl_bank,
        icl_k_demos=icl_demos,
        gepa_max_metric_calls=gepa_max_metric_calls if optimizer_type == "gepa" else None,
        num_threads=num_threads,
        enable_refinement=enable_refinement,
        seed=seed,
    )
    return out_p


def run_steering_study(
    *,
    cases: Sequence[RagTestCase],
    train_cases: Sequence[RagTestCase],
    model: str = DEFAULT_STEERING_MODEL,
    backend: Literal["auto", "hf_api", "local", "openai_compatible", "cloud_api"] = "cloud_api",
    lm: dspy.BaseLM | None = None,
    retriever: GreekHybridRetriever | None = None,
    arms: Sequence[str] = DEFAULT_ARMS,
    compiled_path: str | Path = DEFAULT_COMPILED_PATH,
    checkpoint_dir: str | Path = DEFAULT_CHECKPOINT_DIR,
    subset_manifest_sha256: str = "",
    icl_demos: int = 4,
    icl_encoder: IclEncoderMode = "auto",
    top_k_passages: int = RAG_TOP_K_PASSAGES,
    reasoning_effort: str | None = "none",
    max_tokens: int | None = None,
    max_cost_usd: float | None = None,
    request_delay: float = 1.0,
    max_consecutive_refusals: int = 5,
    max_total_refusals: int = 15,
    max_refusal_retries: int = 1,
    recompute_only: bool = False,
    resume: bool = True,
    use_cache: bool | None = None,
    K: int = 20,
    limit: int | None = None,
) -> dict[str, Any]:
    """
    Esegue in modo accoppiato e resumable i bracci sperimentali sullo stesso subset test.
    """
    eval_cases = list(cases[:limit]) if (limit is not None and limit > 0) else list(cases)
    case_map = {c.case_id: c for c in eval_cases}
    train_sha = _compute_case_ids_sha256(train_cases)

    eff_effort = resolve_frontier_reasoning_effort(
        checkpoint=model,
        backend=backend,
        reasoning_effort=reasoning_effort,
    )
    eff_cache = resolve_dspy_cache_enabled(use_cache, default=False)
    active_lm = lm or build_dspy_lm(
        checkpoint=model,
        backend=backend,
        reasoning_effort=eff_effort,
        max_tokens=max_tokens,
        cache=eff_cache,
    )

    arm_specs = [resolve_arm_spec(a, icl_demos=icl_demos) for a in arms]
    needs_icl = any(spec.icl_demos > 0 for spec in arm_specs)
    icl_bank: GreekIclExampleBank | None = None
    if needs_icl:
        icl_bank = GreekIclExampleBank(
            train_cases,
            retriever=retriever,
            top_k_passages=top_k_passages,
            gap_len_mode="dots_adaptive",
            use_tlg_categories=True,
            require_gold_reasoning=True,
            encoder_mode=icl_encoder,
            neutral_editorial_wording=True,
        )

    compiled_p = Path(compiled_path)
    compiled_sha = _compute_file_sha256(compiled_p) if compiled_p.is_file() else ""
    compiled_meta: dict[str, Any] = {}
    meta_p = compiled_p.with_suffix(".meta.json")
    if meta_p.is_file():
        try:
            compiled_meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            compiled_meta = {}

    budget_tracker = _RunBudgetTracker(max_cost_usd) if max_cost_usd is not None else None
    records_by_arm: dict[str, list[dict[str, Any]]] = {}
    fatal_error: str | None = None

    for spec in arm_specs:
        arm_refusal_abort: str | None = None
        arm_total_refusals = 0
        if spec.use_compiled and not compiled_p.is_file() and not recompute_only:
            raise FileNotFoundError(
                f"Programma DSPy compilato mancante per il braccio '{spec.name}': '{compiled_p}'."
            )

        run_sig: dict[str, Any] = {
            "study": "claude_steering_v1",
            "arm": spec.name,
            "checkpoint": model,
            "prompt_profile": spec.prompt_profile,
            "gap_len_mode": "dots_adaptive",
            "use_tlg_categories": True,
            "top_k_passages": top_k_passages,
            "icl_demos": spec.icl_demos,
            "icl_encoder": icl_bank.encoder_descriptor if (icl_bank is not None and spec.icl_demos > 0) else None,
            "icl_bank_sha256": train_sha if spec.icl_demos > 0 else None,
            "compiled_sha256": compiled_sha if spec.use_compiled else None,
            "reasoning_effort": eff_effort,
            "manifest_sha256": subset_manifest_sha256,
        }
        ckpt_path = _checkpoint_file_path(checkpoint_dir, model, spec.name)
        cached = _load_checkpoint_records(ckpt_path, run_sig) if resume else {}
        results_by_id = {c.case_id: cached[c.case_id] for c in eval_cases if c.case_id in cached}
        pending = [c for c in eval_cases if c.case_id not in results_by_id]

        if not pending:
            print(f"[Steering Study | {spec.name}] {len(eval_cases)}/{len(eval_cases)} da cache")
        elif recompute_only:
            for c in pending:
                results_by_id[c.case_id] = _make_skipped_case_record(
                    c,
                    checkpoint=model,
                    mode_name=spec.name,
                    backend=backend,
                    run_signature=run_sig,
                    error_message="Skipped (recompute_only: assente nel checkpoint)",
                )
        elif fatal_error is not None:
            print(f"[Steering Study | {spec.name}] Salto {len(pending)} casi per arresto fatale: {fatal_error}")
        else:
            print(
                f"[Steering Study | {spec.name}] Avvio {len(pending)}/{len(eval_cases)} casi "
                f"(cache hit: {len(cached)}, icl_demos={spec.icl_demos}, compiled={spec.use_compiled})"
            )
            consecutive_refusals = 0
            for idx, case in enumerate(pending, 1):
                if fatal_error is not None:
                    break
                if budget_tracker is not None and budget_tracker.is_exceeded():
                    spent, _ = budget_tracker.snapshot()
                    print(
                        f"[Steering Study | {spec.name}] Cap budget raggiunto (${spent:.4f}): arresto sicuro."
                    )
                    break

                burned_in = 0
                burned_out = 0
                burned_tot = 0
                burned_calls = 0
                burned_cache = 0
                burned_cost = 0.0
                burned_lat = 0.0
                n_refusal_attempts = max(0, int(max_refusal_retries)) + 1
                rec: dict[str, Any] = {}

                for refusal_attempt in range(n_refusal_attempts):
                    rec = _run_case_for_mode(
                        case=case,
                        checkpoint=model,
                        mode_name=spec.name,
                        lm=active_lm,
                        backend=backend,
                        retriever=retriever,
                        top_k_passages=top_k_passages,
                        compiled_program_path=compiled_p if spec.use_compiled else None,
                        gap_len_mode="dots_adaptive",
                        use_tlg_categories=True,
                        allow_local_fallback=False,
                        K=K,
                        run_signature=run_sig,
                        max_transient_retries=2,
                        retry_base_delay=5.0,
                        reasoning_effort=eff_effort,
                        max_tokens=max_tokens,
                        icl_bank=icl_bank if spec.icl_demos > 0 else None,
                        icl_demos=spec.icl_demos,
                        prompt_profile=spec.prompt_profile,
                        request_delay=request_delay,
                        use_cache=eff_cache,
                    )
                    if budget_tracker is not None and float(rec.get("cost_usd", 0.0) or 0.0) > 0.0:
                        budget_tracker.add_cost(rec.get("cost_usd", 0.0))

                    err_s = str(rec.get("error") or "")
                    if (not err_s and rec.get("preds")) or not _is_refusal_error(err_s):
                        break
                    if refusal_attempt >= n_refusal_attempts - 1:
                        break
                    if budget_tracker is not None and budget_tracker.is_exceeded():
                        break

                    # I falsi positivi `reasoning_extraction` sono spesso stocastici: tracciamo i costi
                    # del tentativo fallito e ritentiamo il caso in modo limitato dopo una breve pausa.
                    burned_in += int(rec.get("input_tokens") or 0)
                    burned_out += int(rec.get("output_tokens") or 0)
                    burned_tot += int(rec.get("total_tokens") or 0)
                    burned_calls += int(rec.get("lm_calls") or 0)
                    burned_cache += int(rec.get("cache_hits") or 0)
                    burned_cost += float(rec.get("cost_usd") or 0.0)
                    burned_lat += float(rec.get("latency_ms") or 0.0)
                    if request_delay > 0:
                        time.sleep(max(2.0, float(request_delay)))

                if burned_calls > 0:
                    rec["input_tokens"] = int(rec.get("input_tokens") or 0) + burned_in
                    rec["output_tokens"] = int(rec.get("output_tokens") or 0) + burned_out
                    rec["total_tokens"] = int(rec.get("total_tokens") or 0) + burned_tot
                    rec["lm_calls"] = int(rec.get("lm_calls") or 0) + burned_calls
                    rec["cache_hits"] = int(rec.get("cache_hits") or 0) + burned_cache
                    rec["cost_usd"] = round(float(rec.get("cost_usd") or 0.0) + burned_cost, 6)
                    rec["latency_ms"] = round(float(rec.get("latency_ms") or 0.0) + burned_lat, 2)

                results_by_id[case.case_id] = rec

                if not rec.get("error") and rec.get("preds"):
                    consecutive_refusals = 0
                    _append_checkpoint_record(ckpt_path, rec)
                else:
                    err_str = str(rec.get("error") or "")
                    if _is_fatal_provider_error(err_str):
                        fatal_error = err_str.splitlines()[0][:240]
                        print(f"[Steering Study | {spec.name}] Errore fatale provider: {fatal_error}")
                        break
                    if _is_refusal_error(err_str):
                        consecutive_refusals += 1
                        arm_total_refusals += 1
                        if max_consecutive_refusals > 0 and consecutive_refusals >= max_consecutive_refusals:
                            arm_refusal_abort = f"Refusal circuit-breaker ({consecutive_refusals} consecutivi)"
                        elif max_total_refusals > 0 and arm_total_refusals >= max_total_refusals:
                            arm_refusal_abort = f"Refusal circuit-breaker ({arm_total_refusals} totali nel braccio)"
                        if arm_refusal_abort is not None:
                            print(
                                f"[Steering Study | {spec.name}] {arm_refusal_abort} — arresto sicuro del braccio."
                            )
                            break

                done_n = len(results_by_id)
                if done_n % 15 == 0 or done_n == len(eval_cases):
                    spent_now = budget_tracker.snapshot()[0] if budget_tracker else sum(
                        float(r.get("cost_usd", 0.0) or 0.0) for r in results_by_id.values()
                    )
                    print(
                        f"[Steering Study | {spec.name}] {done_n}/{len(eval_cases)} completati "
                        f"(spesa arm=${spent_now:.3f})"
                    )

        if fatal_error is not None:
            skip_reason = f"Skipped (provider_fatal: {fatal_error})"
        elif arm_refusal_abort is not None:
            skip_reason = f"Skipped ({arm_refusal_abort})"
        else:
            skip_reason = "Skipped (budget cap reached)"
        for c in eval_cases:
            if c.case_id not in results_by_id:
                results_by_id[c.case_id] = _make_skipped_case_record(
                    c,
                    checkpoint=model,
                    mode_name=spec.name,
                    backend=backend,
                    run_signature=run_sig,
                    error_message=skip_reason,
                )
        records_by_arm[spec.name] = [results_by_id[c.case_id] for c in eval_cases]

    arm_summaries = {
        spec.name: _aggregate_mode_stratifications(
            records_by_arm[spec.name],
            case_map=case_map,
            gap_len_mode="dots_adaptive",
        )
        for spec in arm_specs
    }

    # Confronti accoppiati su tutte le coppie ordinate di bracci
    arm_names = [s.name for s in arm_specs]
    pair_specs: list[tuple[str, str]] = []
    for i in range(len(arm_names)):
        for j in range(i + 1, len(arm_names)):
            pair_specs.append((arm_names[i], arm_names[j]))

    pairwise_stats: dict[str, dict[str, Any]] = {}
    for base_arm, target_arm in pair_specs:
        pair_key = f"{base_arm}__vs__{target_arm}"
        pairwise_stats[pair_key] = compute_paired_statistical_analysis(
            records_by_arm[base_arm],
            records_by_arm[target_arm],
            case_map=case_map,
        )

    # Correzione Holm-Bonferroni congiunta sui p-value delle coppie valutate
    holm_by_metric: dict[str, dict[str, Any]] = {}
    for m_key in ("top1", "top5", "plausible_top1", "plausible_top5"):
        raw_p_map = {
            pk: float(stats_obj["mcnemar"][m_key]["mcnemar_p"])
            for pk, stats_obj in pairwise_stats.items()
            if stats_obj.get("n_paired", 0) > 0
        }
        holm_by_metric[m_key] = compute_holm_bonferroni(raw_p_map)

    for w_key in ("reasoning_alignment", "priority_axes_coverage", "mrr", "char_accuracy"):
        raw_p_map = {
            pk: float(stats_obj["wilcoxon"][w_key]["p_value"])
            for pk, stats_obj in pairwise_stats.items()
            if stats_obj.get("n_paired", 0) > 0
        }
        holm_by_metric[f"wilcoxon_{w_key}"] = compute_holm_bonferroni(raw_p_map)

    # Costruisce i record accoppiati per-caso per CSV e ispezione qualitativa
    by_arm_id = {
        arm: {r["case_id"]: r for r in recs}
        for arm, recs in records_by_arm.items()
    }
    paired_cases: list[dict[str, Any]] = []
    for c in eval_cases:
        gold_norms = {_strict_norm(g) for g in c.y if _strict_norm(g)}
        plaus_norms = gold_norms | {_strict_norm(a) for a in c.alternatives if _strict_norm(a)}
        row: dict[str, Any] = {
            "case_id": c.case_id,
            "difficulty": c.difficulty,
            "papyrus": c.papyrus,
            "location": c.location,
            "policy": c.gap_type,
            "is_multi_word": c.is_multi_word,
            "motivation_tags": "|".join(c.motivation_tags),
            "context_with_gap": c.x,
            "gold": " / ".join(c.y),
            "alternatives": "; ".join(c.alternatives),
        }
        for arm in arm_names:
            rec = by_arm_id[arm].get(c.case_id, {})
            preds = rec.get("preds") or []
            top1 = preds[0] if preds else ""
            row[f"{arm}_top1"] = top1
            row[f"{arm}_hit_top1"] = bool(top1 and _strict_norm(top1) in gold_norms)
            row[f"{arm}_hit_top5"] = any(_strict_norm(p) in gold_norms for p in preds[:5])
            row[f"{arm}_plaus_top1"] = bool(top1 and _strict_norm(top1) in plaus_norms)
            row[f"{arm}_cost_usd"] = round(float(rec.get("cost_usd", 0.0) or 0.0), 6)
            row[f"{arm}_editorial_note"] = str(
                rec.get("raw_llm_reasoning")
                if rec.get("raw_llm_reasoning") is not None
                else (rec.get("philological_reasoning") or "")
            )
            row[f"{arm}_error"] = rec.get("error") or ""
        paired_cases.append(row)

    total_cost_usd = round(
        sum(float(arm_summaries[a]["overall"].get("total_cost_usd", 0.0)) for a in arm_names),
        6,
    )

    return {
        "metadata": {
            "model": model,
            "backend": backend,
            "reasoning_effort": eff_effort,
            "num_cases": len(eval_cases),
            "arms": [
                {
                    "name": s.name,
                    "prompt_profile": s.prompt_profile,
                    "icl_demos": s.icl_demos,
                    "use_compiled": s.use_compiled,
                    "description": s.description,
                }
                for s in arm_specs
            ],
            "icl_encoder": icl_bank.encoder_descriptor if icl_bank is not None else None,
            "compiled_path": str(compiled_p) if compiled_p.is_file() else None,
            "compiled_sha256": compiled_sha or None,
            "compiled_meta": compiled_meta or None,
            "subset_manifest_sha256": subset_manifest_sha256,
            "total_cost_usd": total_cost_usd,
            "fatal_error": fatal_error,
        },
        "arm_summaries": arm_summaries,
        "pairwise_statistics": pairwise_stats,
        "holm_bonferroni": holm_by_metric,
        "paired_cases": paired_cases,
    }


def format_steering_study_markdown(report: Mapping[str, Any]) -> str:
    """Genera il report Markdown accademico completo dello studio controllato."""
    meta = report.get("metadata") or {}
    arm_summaries = report.get("arm_summaries") or {}
    pairwise = report.get("pairwise_statistics") or {}
    holm = report.get("holm_bonferroni") or {}
    arms_info = meta.get("arms") or []
    arm_names = [a["name"] for a in arms_info]

    lines: list[str] = [
        "# Valutazione Controllata ICL (CoT) + Ottimizzazione DSPy GEPA + Dynamic k-NN su Claude-5.5-Opus",
        "",
        f"- **Modello**: `{meta.get('model')}` (`reasoning_effort={meta.get('reasoning_effort')}`)",
        f"- **Casi valutati**: `{meta.get('num_cases')}` (Regime `With-RAG` $k=5$, `dots_adaptive`, `<cla>` attivi)",
        f"- **Encoder k-NN**: `{meta.get('icl_encoder') or 'n/d'}` | **Costo totale valutazione**: `${float(meta.get('total_cost_usd') or 0.0):.4f}`",
    ]
    if meta.get("fatal_error"):
        lines.append(f"- **Avviso arresto anticipato**: `{meta['fatal_error']}`")
    lines.append("")

    # 1. Tabella comparativa multi-braccio
    lines.extend(
        [
            "## 1. Confronto Complessivo tra Bracci Sperimentali",
            "",
            "| Braccio | Profilo / Config | Completati | Top-1 Strict | Top-5 Strict | Top-1 Plaus. | Top-5 Plaus. | MRR | 1-CER | Len@1 | Ground@1 | Reason. Align | Costo / 100 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for info in arms_info:
        name = info["name"]
        ov = (arm_summaries.get(name) or {}).get("overall") or {}
        cfg_desc = f"`{info['prompt_profile']}` (k-NN={info['icl_demos']}, opt={info['use_compiled']})"
        lines.append(
            f"| `{name}` | {cfg_desc} | {int(ov.get('num_completed', 0))}/{int(ov.get('num_cases', 0))} | "
            f"**{ov.get('top1', 0.0):.2f}%** | {ov.get('top5', 0.0):.2f}% | "
            f"{ov.get('plausible_top1', 0.0):.2f}% | {ov.get('plausible_top5', 0.0):.2f}% | "
            f"{ov.get('mrr', 0.0):.2f}% | {ov.get('char_accuracy', 0.0):.2f}% | "
            f"{ov.get('length_compliance_top1', 0.0):.1f}% | {ov.get('top1_grounded_passage_rate', 0.0):.1f}% | "
            f"{ov.get('mean_reasoning_alignment_score', 0.0):.1f}% | ${ov.get('cost_per_100_cases_usd', 0.0):.2f} |"
        )
    lines.append("")

    # 2. Analisi Statistica Accoppiata (McNemar + Holm-Bonferroni + Wilcoxon + Bootstrap CI)
    lines.extend(
        [
            "## 2. Analisi Statistica Accoppiata (McNemar Esatto + Holm-Bonferroni + Wilcoxon + Bootstrap CI 95%)",
            "",
            "| Confronto | Metrica | N | Helped ($b$) | Hurt ($c$) | $\\Delta$ [CI 95%] | $p$ raw | $p_{\\text{Holm}}$ | Sig. |",
            "| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |",
        ]
    )
    for pk, st in pairwise.items():
        n_p = int(st.get("n_paired", 0))
        base_a, target_a = pk.split("__vs__", 1)
        label = f"`{base_a}` vs `{target_a}`"
        for m_key, m_lbl in (
            ("top1", "Top-1 Strict (McNemar)"),
            ("top5", "Top-5 Strict (McNemar)"),
            ("plausible_top1", "Top-1 Plaus. (McNemar)"),
        ):
            mc = (st.get("mcnemar") or {}).get(m_key) or {}
            ci = (st.get("bootstrap_ci_95") or {}).get(m_key) or {}
            h_entry = ((holm.get(m_key) or {}).get(pk)) or {}
            lines.append(
                f"| {label} | {m_lbl} | {n_p} | {int(mc.get('rag_helped', mc.get('helped', 0)))} | "
                f"{int(mc.get('rag_hurt', mc.get('hurt', 0)))} | "
                f"{ci.get('delta', 0.0):+.2f}% [{ci.get('ci_low', 0.0):+.2f}, {ci.get('ci_high', 0.0):+.2f}] | "
                f"{mc.get('mcnemar_p', 1.0):.6f} | {h_entry.get('adjusted_p', mc.get('mcnemar_p', 1.0)):.6f} | "
                f"`{h_entry.get('significance_holm', mc.get('significance', 'ns'))}` |"
            )
        w_align = (st.get("wilcoxon") or {}).get("reasoning_alignment") or {}
        ci_align = (st.get("bootstrap_ci_95") or {}).get("reasoning_alignment") or {}
        h_align = ((holm.get("wilcoxon_reasoning_alignment") or {}).get(pk)) or {}
        lines.append(
            f"| {label} | Reason. Align (Wilcoxon) | {n_p} | — | — | "
            f"{ci_align.get('delta', 0.0):+.2f}% [{ci_align.get('ci_low', 0.0):+.2f}, {ci_align.get('ci_high', 0.0):+.2f}] | "
            f"{w_align.get('p_value', 1.0):.6f} | {h_align.get('adjusted_p', w_align.get('p_value', 1.0)):.6f} | "
            f"`{h_align.get('significance_holm', w_align.get('significance', 'ns'))}` |"
        )
    lines.append("")

    # 3. Copertura sulle 7 Dimensioni di Ragionamento
    lines.extend(
        [
            "## 3. Copertura sulle 7 Dimensioni di Ragionamento (`rag-test-dataset.csv`)",
            "",
            "| Dimensione Filologica | " + " | ".join(f"`{a}`" for a in arm_names) + " |",
            "| :--- | " + " | ".join("---:" for _ in arm_names) + " |",
        ]
    )
    for ax in REQUIRED_COT_AXES:
        vals = " | ".join(
            f"{((arm_summaries.get(a) or {}).get('overall') or {}).get(f'axis_{ax}', 0.0):.1f}%"
            for a in arm_names
        )
        lines.append(f"| **{_AXIS_DISPLAY_NAMES.get(ax, ax)}** (`{ax}`) | {vals} |")
    lines.append("")

    # 4. Breakdown per Difficoltà e Struttura
    lines.extend(
        [
            "## 4. Breakdown per Difficoltà (`1`, `2`, `3`) e Struttura (`single_word` vs `multi_word`)",
            "",
            "| Braccio | Sottoinsieme | Casi | Top-1 Strict | Top-5 Strict | MRR | Reason. Align |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for a in arm_names:
        summary = arm_summaries.get(a) or {}
        for d in ("1", "2", "3"):
            bm = (summary.get("by_difficulty") or {}).get(d)
            if bm:
                lines.append(
                    f"| `{a}` | Difficoltà {d} | {int(bm.get('num_completed', 0))} | "
                    f"**{bm.get('top1', 0.0):.2f}%** | {bm.get('top5', 0.0):.2f}% | "
                    f"{bm.get('mrr', 0.0):.2f}% | {bm.get('mean_reasoning_alignment_score', 0.0):.1f}% |"
                )
        for st_key in ("single_word", "multi_word"):
            bm = (summary.get("by_word_structure") or {}).get(st_key)
            if bm:
                lines.append(
                    f"| `{a}` | `{st_key}` | {int(bm.get('num_completed', 0))} | "
                    f"**{bm.get('top1', 0.0):.2f}%** | {bm.get('top5', 0.0):.2f}% | "
                    f"{bm.get('mrr', 0.0):.2f}% | {bm.get('mean_reasoning_alignment_score', 0.0):.1f}% |"
                )
    lines.append("")

    # 5. Reasoning-Accuracy Coupling
    lines.extend(["## 5. Diagnostica Reasoning–Accuracy Coupling", ""])
    for pk, st in pairwise.items():
        base_a, target_a = pk.split("__vs__", 1)
        coup = st.get("reasoning_accuracy_coupling") or {}
        by_cell = coup.get("by_mcnemar_cell") or {}
        lines.append(f"### `{base_a}` vs `{target_a}`")
        lines.append(
            f"- Mediana `Reason. Align` su `{target_a}`: **{coup.get('target_median_alignment_pct', 0.0):.1f}%** — "
            f"Top-1 sopra mediana: **{coup.get('target_top1_high_alignment_pct', 0.0):.2f}%** (`n={coup.get('n_high_alignment', 0)}`) vs "
            f"sotto mediana: **{coup.get('target_top1_low_alignment_pct', 0.0):.2f}%** (`n={coup.get('n_low_alignment', 0)}`)"
        )
        lines.append(
            f"- $\\Delta$ `Reason. Align` (e assi prioritari): "
            f"**Helped** (`n={by_cell.get('helped', {}).get('count', 0)}`): `{by_cell.get('helped', {}).get('mean_delta_reasoning_alignment_pp', 0.0):+.2f} pp` (`{by_cell.get('helped', {}).get('mean_delta_priority_axes_pp', 0.0):+.2f} pp` assi); "
            f"**Hurt** (`n={by_cell.get('hurt', {}).get('count', 0)}`): `{by_cell.get('hurt', {}).get('mean_delta_reasoning_alignment_pp', 0.0):+.2f} pp`; "
            f"**Both Right** (`n={by_cell.get('both_right', {}).get('count', 0)}`): `{by_cell.get('both_right', {}).get('mean_delta_reasoning_alignment_pp', 0.0):+.2f} pp`; "
            f"**Both Wrong** (`n={by_cell.get('both_wrong', {}).get('count', 0)}`): `{by_cell.get('both_wrong', {}).get('mean_delta_reasoning_alignment_pp', 0.0):+.2f} pp`"
        )
        lines.append("")

    # 6. Diff delle istruzioni DSPy
    c_meta = meta.get("compiled_meta") or {}
    if c_meta:
        lines.extend(
            [
                "## 6. Istruzioni Sintetizzate da DSPy (`initial` vs `optimized`)",
                "",
                f"- **Ottimizzatore**: `{c_meta.get('optimizer_type')}` | **Train/Val**: `{c_meta.get('num_train')}/{c_meta.get('num_val')}` | **Costo compilazione**: `${float(c_meta.get('total_cost_usd') or 0.0):.4f}`",
                f"- **Istruzioni modificate**: `{c_meta.get('instructions_changed')}`",
                "",
                "**Istruzione iniziale (`unsteered`)**:",
                "```text",
                str(c_meta.get("initial_instructions") or "").strip(),
                "```",
                "",
                "**Istruzione ottimizzata da DSPy**:",
                "```text",
                str(c_meta.get("optimized_instructions") or "").strip(),
                "```",
                "",
            ]
        )

    return "\n".join(lines)


def save_steering_study_outputs(
    report: Mapping[str, Any],
    *,
    output_md: str | Path = DEFAULT_OUTPUT_MD,
    output_json: str | Path = DEFAULT_OUTPUT_JSON,
    output_csv: str | Path = DEFAULT_OUTPUT_CSV,
) -> tuple[Path, Path, Path]:
    """Salva report Markdown, JSON completo e CSV accoppiato per caso."""
    md_p = Path(output_md)
    json_p = Path(output_json)
    csv_p = Path(output_csv)
    for p in (md_p, json_p, csv_p):
        p.parent.mkdir(parents=True, exist_ok=True)

    md_p.write_text(format_steering_study_markdown(report), encoding="utf-8")
    json_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = list(report.get("paired_cases") or [])
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_p.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return md_p, json_p, csv_p


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Studio controllato ICL (CoT) + DSPy GEPA + Dynamic k-NN su Claude-5.5-Opus."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="eval",
        choices=["subset", "compile", "eval", "recompute"],
        help="Fase da eseguire: subset | compile | eval | recompute",
    )
    parser.add_argument("--csv-path", type=str, default="rag-test-dataset.csv")
    parser.add_argument("--split-manifest", type=str, default=str(DEFAULT_SPLIT_MANIFEST))
    parser.add_argument("--subset-manifest", type=str, default=str(DEFAULT_SUBSET_MANIFEST))
    parser.add_argument("--subset-size", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-rebuild-subset", action="store_true")
    parser.add_argument("--model", type=str, default=DEFAULT_STEERING_MODEL)
    parser.add_argument(
        "--backend",
        type=str,
        default="cloud_api",
        choices=["auto", "hf_api", "local", "openai_compatible", "cloud_api"],
    )
    parser.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS))
    parser.add_argument("--optimizer", type=str, default="gepa", choices=["gepa", "miprov2"])
    parser.add_argument("--gepa-max-metric-calls", type=int, default=100)
    parser.add_argument("--max-val-cases", type=int, default=24)
    parser.add_argument("--icl-demos", type=int, default=4)
    parser.add_argument(
        "--icl-encoder",
        type=str,
        default="auto",
        choices=["auto", "dense_centered", "dense_raw", "char_3gram"],
    )
    parser.add_argument("--compiled-path", type=str, default=str(DEFAULT_COMPILED_PATH))
    parser.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CHECKPOINT_DIR))
    # Default `none` in eval/recompute: sui modelli always-on-thinking (`claude-opus-5-5`)
    # omette `output_config.effort` eseguendo tutti e 3 i bracci in modo simmetrico con adaptive thinking standard.
    parser.add_argument("--reasoning-effort", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-cost-usd", type=float, default=None)
    parser.add_argument("--request-delay", type=float, default=1.0)
    parser.add_argument("--max-consecutive-refusals", type=int, default=5)
    parser.add_argument("--max-total-refusals", type=int, default=15)
    parser.add_argument("--max-refusal-retries", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--output-md", type=str, default=str(DEFAULT_OUTPUT_MD))
    parser.add_argument("--output-json", type=str, default=str(DEFAULT_OUTPUT_JSON))
    parser.add_argument("--output-csv", type=str, default=str(DEFAULT_OUTPUT_CSV))
    args = parser.parse_args()

    train_cases, subset_cases, sub_payload = create_or_load_steering_subset_manifest(
        csv_path=args.csv_path,
        split_manifest_path=args.split_manifest,
        subset_manifest_path=args.subset_manifest,
        subset_size=args.subset_size,
        seed=args.seed,
        force_rebuild=args.force_rebuild_subset,
    )
    sub_sha = _compute_file_sha256(Path(args.subset_manifest))
    print(
        f"[Steering Study] Subset manifest '{args.subset_manifest}': "
        f"{len(subset_cases)} casi test (diff={sub_payload['subset_summary']['counts_by_difficulty']}, "
        f"multi_word={sub_payload['subset_summary']['multi_word_count']}, "
        f"leakage={sub_payload['subset_summary'].get('leakage_audit')})"
    )
    if args.mode == "subset":
        return

    retriever = get_or_build_default_retriever(embedder_checkpoint=RAG_DEFAULT_EMBEDDER)
    requested_effort = (
        args.reasoning_effort
        if args.reasoning_effort is not None
        else ("medium" if args.mode == "compile" else "none")
    )
    eff_effort = resolve_frontier_reasoning_effort(
        checkpoint=args.model,
        backend=args.backend,
        reasoning_effort=requested_effort,
    )
    lm = None
    if args.mode in ("compile", "eval"):
        lm = build_dspy_lm(
            checkpoint=args.model,
            backend=args.backend,
            reasoning_effort=eff_effort,
            max_tokens=args.max_tokens,
            cache=False,
        )

    if args.mode == "compile":
        assert lm is not None
        out_p = compile_steering_program(
            train_cases=train_cases,
            retriever=retriever,
            lm=lm,
            compiled_path=args.compiled_path,
            optimizer_type=args.optimizer,
            icl_demos=args.icl_demos,
            icl_encoder=args.icl_encoder,
            max_val_cases=args.max_val_cases,
            gepa_max_metric_calls=args.gepa_max_metric_calls,
            num_threads=1,
            enable_refinement=False,
            seed=args.seed,
        )
        print(f"[Steering Study] Compilazione completata: '{out_p}'")
        return

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    report = run_steering_study(
        cases=subset_cases,
        train_cases=train_cases,
        model=args.model,
        backend=args.backend,
        lm=lm,
        retriever=retriever,
        arms=arm_list,
        compiled_path=args.compiled_path,
        checkpoint_dir=args.checkpoint_dir,
        subset_manifest_sha256=sub_sha,
        icl_demos=args.icl_demos,
        icl_encoder=args.icl_encoder,
        reasoning_effort=eff_effort,
        max_tokens=args.max_tokens,
        max_cost_usd=args.max_cost_usd,
        request_delay=args.request_delay,
        max_consecutive_refusals=args.max_consecutive_refusals,
        max_total_refusals=args.max_total_refusals,
        max_refusal_retries=args.max_refusal_retries,
        recompute_only=(args.mode == "recompute"),
        resume=not args.no_resume,
        limit=args.limit,
    )
    md_p, json_p, csv_p = save_steering_study_outputs(
        report,
        output_md=args.output_md,
        output_json=args.output_json,
        output_csv=args.output_csv,
    )
    print(f"[Steering Study] Report salvati: '{md_p}', '{json_p}', '{csv_p}'")


if __name__ == "__main__":
    main()
