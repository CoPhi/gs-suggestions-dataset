"""
Modulo di Valutazione e Benchmark per il Sistema DSPy RAG (`GreekRAGInfiller`).

Valuta le prestazioni di text-infilling su casi di test stratificati (`default`, `word`, `suffix`)
calcolando:
- Top-1, Top-5, Top-10, Top-20 Exact Match Accuracy (%)
- Character Error Rate (CER) e Character Accuracy (1 - CER)
- Mean Reciprocal Rank (MRR)
- BERTScore F1 @K (opzionale)
Permette inoltre il confronto diretto tra Zero-Shot LLM (senza RAG) e RAG (compilato o base).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import dspy
import numpy as np

from backend.config.settings import (
    RAG_DEFAULT_BACKEND,
    RAG_DEFAULT_EMBEDDER,
    RAG_DEFAULT_LM,
    RAG_INDEX_DIR,
    RAG_TOP_K_PASSAGES,
)
from backend.core.preprocess import get_expanded_supplement, normalize_greek
from models.bert.dataset.dev_set import DevCase, build_dev_cases
from models.bert.evaluation.metrics import (
    evaluate_bertscore_topk_text,
    evaluate_topK_text,
)
from models.bert.inference.vocab import check_tlg_attestation, get_normalized_vocab
from models.rag.icl import (
    ICL_ENCODER_MODES,
    MIN_EXEMPLARS_FOR_CENTERING,
    GreekIclExampleBank,
    IclEncoderMode,
    _resolve_retriever_embedder,
    resolve_icl_encoder_descriptor,
)
from models.rag.inference import (
    RAG_SOFTMAX_TEMPERATURE,
    calibrate_candidate_attestation_score,
    fill_mask_rag,
    is_bert_checkpoint,
    is_local_neuro_lexical_checkpoint,
)
from models.rag.lm import (
    LMRefusalError,
    LMTruncatedOutputError,
    estimate_fallback_token_cost_usd,
    is_cloud_frontier_model,
    is_frontier_execution,
    resolve_dspy_cache_enabled,
    resolve_frontier_reasoning_effort,
)
from models.rag.modules import _greek_char_len, extract_lacuna_metadata
from models.rag.optimizer import (
    REQUIRED_COT_AXES,
    compute_cer,
    score_dataset_reasoning_alignment,
    score_philological_reasoning,
)
from models.rag.rag_test_dataset import (
    RagTestCase,
    _compute_file_sha256,
    format_rag_test_audit_markdown,
    load_rag_test_dataset,
    load_split_manifest,
    load_subset_manifest,
    sample_balanced_subset,
    save_subset_manifest,
)
from models.rag.signatures import (
    PROMPT_PROFILES,
    GreekCandidate,
    PromptProfile,
    resolve_prompt_profile,
)
from models.rag.retriever import (
    GreekHybridRetriever,
    get_or_build_default_retriever,
    resolve_candidate_attestations,
)


def _strict_norm(text: str) -> str:
    norm = normalize_greek(text, case_folding="fold", strip_diacritics_flag=True)
    return re.sub(r"[\s\u200B-\u200D\uFEFF]", "", norm).strip()


def classify_case_gap_policy(context_with_gap: str) -> str:
    """
    Classifica la tipologia morfologica della lacuna target (`[...]`):
    - `'word'`: lacuna inter-parola (intera parola mancante tra spazi).
    - `'suffix'`: lacuna intra-parola finale (prefisso conservato a sinistra, suffisso vuoto).
    - `'default'`: lacuna intra-parola iniziale o centrale (suffisso o entrambi gli affissi presenti).
    """
    try:
        meta = extract_lacuna_metadata(context_with_gap)
    except Exception:
        return "default"

    if not meta["is_partial_word"]:
        return "word"
    if meta["word_prefix"] and not meta["word_suffix"]:
        return "suffix"
    return "default"


def load_cases_from_test_abs_csv(
    csv_path: str | Path = "test_abs.csv",
    max_cases: int | None = None,
    policy: str = "all",
    min_gap_length: int = 1,
    max_gap_length: int | None = None,
) -> list[DevCase]:
    """
    Carica i casi di valutazione papirologici direttamente dal file `test_abs.csv`,
    allineando `testo con supplemento` e `contesto ampio` (con fallback a `testo con supplemento`
    quando `contesto ampio` è assente o presenta varianti editoriali non sovrapponibili)
    e classificando ciascun caso secondo la policy morfologica (`default`, `word`, `suffix`).
    """
    import pandas as pd

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"File CSV di valutazione non trovato: '{path}'.")

    df = pd.read_csv(path)
    cases: list[DevCase] = []

    for row_idx, row in df.iterrows():
        raw_id = row.get("ID")
        case_id = str(raw_id).strip() if pd.notna(raw_id) and str(raw_id).strip() else f"R_row_{row_idx + 1}"
        papyrus = str(row.get("papiro herc") or "PHerc.").strip()
        luogo = str(row.get("luogo") or "").strip() if pd.notna(row.get("luogo")) else ""
        suppl_text = str(row.get("testo con supplemento") or "").strip() if pd.notna(row.get("testo con supplemento")) else ""
        context = str(row.get("contesto ampio") or "").strip() if pd.notna(row.get("contesto ampio")) else ""

        if not suppl_text:
            continue

        # Allinea i supplementi tra quadre di `testo con supplemento` dentro `contesto ampio`
        aligned_text = context if context else suppl_text
        if context:
            supplements = list(re.finditer(r"\[([^\[\]]+)\]", suppl_text))
            for suppl in supplements:
                start, end = suppl.span()
                expand = get_expanded_supplement(suppl_text, start, end)
                expand_no_brackets = expand.replace("[", "").replace("]", "")
                matches = list(re.finditer(re.escape(expand_no_brackets), aligned_text))
                if matches:
                    aligned_text = aligned_text.replace(matches[0].group(0), expand, 1)

        ab = {
            "corpus_id": papyrus,
            "file_id": f"{case_id} | {luogo}" if luogo else case_id,
            "title": luogo,
            "training_text": aligned_text,
        }
        extracted = build_dev_cases(ab, normalize=False)
        # Fallback diretto su `testo con supplemento` se `contesto ampio` non ha recepito le parentesi quadre
        if not extracted and context and aligned_text != suppl_text:
            ab["training_text"] = suppl_text
            extracted = build_dev_cases(ab, normalize=False)

        for c in extracted:
            if c.gap_length < min_gap_length:
                continue
            if max_gap_length is not None and c.gap_length > max_gap_length:
                continue
            c.gap_type = classify_case_gap_policy(c.x)
            if policy not in ("all", c.gap_type):
                continue
            cases.append(c)
            if max_cases is not None and len(cases) >= max_cases:
                return cases

    return cases


def evaluate_rag_on_cases(
    cases: Sequence[DevCase | dict[str, Any]],
    checkpoint: str = RAG_DEFAULT_LM,
    lm: dspy.BaseLM | None = None,
    backend: Literal["auto", "hf_api", "local", "openai_compatible", "cloud_api"] = RAG_DEFAULT_BACKEND,
    retriever: GreekHybridRetriever | None = None,
    top_k_passages: int = RAG_TOP_K_PASSAGES,
    compiled_program_path: str | Path | None = None,
    K: int = 20,
    compute_bertscore: bool = False,
    allow_local_fallback: bool | None = None,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
) -> dict[str, dict[str, float]]:
    """
    Valuta il modulo DSPy RAG su una sequenza di casi di test, aggregando le metriche
    per policy (`default`, `word`, `suffix`) e globalmente (`overall`).
    """
    grouped: dict[str, dict[str, list[Any]]] = defaultdict(
        lambda: {
            "preds": [],
            "golds": [],
            "contexts": [],
            "cers": [],
            "mrrs": [],
        }
    )

    for case in cases:
        if isinstance(case, DevCase):
            x_text = case.x
            gold_raw = " ".join(case.y) if isinstance(case.y, list) else str(case.y)
            gap_len = case.gap_length
            policy = getattr(case, "gap_type", "default") or "default"
            text_cats = getattr(case, "text_categories", None)
        else:
            x_text = str(case.get("x") or case.get("text") or case.get("context_with_gap") or "")
            raw_y = case.get("y") or case.get("gold_target") or case.get("gold_supplement") or ""
            gold_raw = " ".join(raw_y) if isinstance(raw_y, list) else str(raw_y)
            gap_len = case.get("gap_length")
            policy = str(case.get("policy") or case.get("gap_type") or "default")
            text_cats = (
                case.get("text_categories")
                or case.get("text_category")
                or case.get("cla")
            )

        if not x_text or not gold_raw:
            continue

        gold_norm = _strict_norm(gold_raw)
        if not gold_norm:
            continue

        try:
            eval_kwargs: dict[str, Any] = {
                "text": x_text,
                "checkpoint": checkpoint,
                "lm": lm,
                "backend": backend,
                "retriever": retriever,
                "use_default_retriever": retriever is not None or top_k_passages > 0,
                "top_k_passages": top_k_passages,
                "compiled_program_path": compiled_program_path,
                "n_chars": gap_len,
                "K": K,
                "exclude_query_overlap": True,
                "return_details": False,
                "allow_local_fallback": allow_local_fallback,
            }
            if text_cats:
                eval_kwargs["text_categories"] = text_cats
            if reasoning_effort is not None:
                eval_kwargs["reasoning_effort"] = reasoning_effort
            if max_tokens is not None:
                eval_kwargs["max_tokens"] = max_tokens
            preds = fill_mask_rag(**eval_kwargs)
        except Exception:
            preds = []

        top1_str = preds[0][0] if preds else ""
        cer_val = compute_cer(top1_str, gold_norm) if top1_str else 1.0

        rr = 0.0
        for rank_idx, (cand_str, _score) in enumerate(preds, 1):
            if _strict_norm(cand_str) == gold_norm:
                rr = 1.0 / rank_idx
                break

        for bucket in (policy, "overall"):
            grouped[bucket]["preds"].append(preds)
            grouped[bucket]["golds"].append(gold_norm)
            grouped[bucket]["contexts"].append(x_text)
            grouped[bucket]["cers"].append(cer_val)
            grouped[bucket]["mrrs"].append(rr)

    metrics_by_policy: dict[str, dict[str, float]] = {}
    for pol, data in grouped.items():
        if any(len(p) > 0 for p in data["preds"]):
            topk_res = evaluate_topK_text(data["preds"], data["golds"])
        else:
            topk_res = {"top1": 0.0, "top5": 0.0, "top10": 0.0, "top20": 0.0}
        mean_cer = float(np.mean(data["cers"])) if data["cers"] else 1.0
        mean_mrr = float(np.mean(data["mrrs"])) if data["mrrs"] else 0.0

        pol_metrics: dict[str, float] = {
            "num_cases": float(len(data["golds"])),
            "top1": float(topk_res.get("top1", 0.0)),
            "top5": float(topk_res.get("top5", 0.0)),
            "top10": float(topk_res.get("top10", 0.0)),
            "top20": float(topk_res.get("top20", 0.0)),
            "cer": mean_cer,
            "char_accuracy": max(0.0, (1.0 - mean_cer) * 100.0),
            "mrr": mean_mrr * 100.0,
        }

        if compute_bertscore and data["preds"]:
            bs = evaluate_bertscore_topk_text(
                data["preds"],
                data["golds"],
                contexts=data["contexts"],
                k_values=[1, 5, 10, 20],
            )
            pol_metrics.update(bs)

        metrics_by_policy[pol] = pol_metrics

    return metrics_by_policy


def _compute_bucket_metrics(
    preds_list: list[list[tuple[str, float]]],
    golds_list: list[str],
    cers_list: list[float],
    mrrs_list: list[float],
) -> dict[str, float]:
    """Calcola le metriche aggregate Top-K EM, CER, Char Accuracy e MRR per un bucket di casi."""
    if not golds_list:
        return {
            "num_cases": 0.0,
            "top1": 0.0,
            "top5": 0.0,
            "top10": 0.0,
            "top20": 0.0,
            "cer": 1.0,
            "char_accuracy": 0.0,
            "mrr": 0.0,
        }
    if any(len(p) > 0 for p in preds_list):
        topk_res = evaluate_topK_text(preds_list, golds_list)
    else:
        topk_res = {"top1": 0.0, "top5": 0.0, "top10": 0.0, "top20": 0.0}
    mean_cer = float(np.mean(cers_list)) if cers_list else 1.0
    mean_mrr = float(np.mean(mrrs_list)) if mrrs_list else 0.0
    return {
        "num_cases": float(len(golds_list)),
        "top1": float(topk_res.get("top1", 0.0)),
        "top5": float(topk_res.get("top5", 0.0)),
        "top10": float(topk_res.get("top10", 0.0)),
        "top20": float(topk_res.get("top20", 0.0)),
        "cer": mean_cer,
        "char_accuracy": max(0.0, (1.0 - mean_cer) * 100.0),
        "mrr": mean_mrr * 100.0,
    }


def _compute_delta_metrics(
    no_rag_m: dict[str, float],
    with_rag_m: dict[str, float],
) -> dict[str, float]:
    """Calcola il delta (With-RAG meno No-RAG) per ciascuna metrica numerica."""
    delta: dict[str, float] = {"num_cases": float(with_rag_m.get("num_cases", 0.0))}
    for k in ("top1", "top5", "top10", "top20", "cer", "char_accuracy", "mrr"):
        if k in no_rag_m or k in with_rag_m:
            delta[k] = round(float(with_rag_m.get(k, 0.0)) - float(no_rag_m.get(k, 0.0)), 4)
    return delta


def evaluate_rag_impact_on_test_abs(
    cases: Sequence[DevCase | dict[str, Any]] | None = None,
    csv_path: str | Path = "test_abs.csv",
    checkpoint: str = RAG_DEFAULT_LM,
    lm: dspy.BaseLM | None = None,
    backend: Literal["auto", "hf_api", "local", "openai_compatible", "cloud_api"] = RAG_DEFAULT_BACKEND,
    retriever: GreekHybridRetriever | None = None,
    top_k_passages: int = RAG_TOP_K_PASSAGES,
    compiled_program_path: str | Path | None = None,
    K: int = 20,
    max_cases: int | None = None,
    policy: str = "all",
    allow_local_fallback: bool | None = None,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """
    Valuta su `test_abs.csv` l'impatto dell'estensione delle capacità dell'LLM tramite
    l'aggiunta di documenti rilevanti (RAG), confrontando direttamente:
    1. **Baseline Zero-Shot (`no_rag`)**: inferenza senza documenti recuperati (`top_k_passages=0`, `retriever=None`).
    2. **Sistema Esteso con Corpus (`with_rag`)**: inferenza assistita da `GreekHybridRetriever`
       e attestazioni nella collezione di documenti definita.

    Restituisce un report completo con:
    - `no_rag`, `with_rag` e `delta` per policy (`overall`, `default`, `word`, `suffix`);
    - `by_papyrus`: disaggregazione per papiro ercolanese (`PHerc. 1004`, `PHerc. 1021`, `PHerc. 1020`, ecc.);
    - `corpus_attestation_analysis`: tasso di copertura del gold nel corpus e performance
      condizionata sui casi attestati nel corpus vs non attestati;
    - `case_records`: tracciato per singolo caso con CoT (`philological_reasoning`) e
      attestazioni puntuali nella collezione di documenti (`attestations`).
    """
    eval_cases = (
        list(cases)
        if cases is not None
        else load_cases_from_test_abs_csv(csv_path=csv_path, max_cases=max_cases, policy=policy)
    )

    active_retriever = retriever
    if active_retriever is None and top_k_passages > 0:
        active_retriever = get_or_build_default_retriever(
            index_dir=RAG_INDEX_DIR,
            embedder_checkpoint=RAG_DEFAULT_EMBEDDER,
        )

    policy_buckets_no_rag: dict[str, dict[str, list[Any]]] = defaultdict(
        lambda: {"preds": [], "golds": [], "cers": [], "mrrs": []}
    )
    policy_buckets_with_rag: dict[str, dict[str, list[Any]]] = defaultdict(
        lambda: {"preds": [], "golds": [], "cers": [], "mrrs": []}
    )
    papyrus_buckets_no_rag: dict[str, dict[str, list[Any]]] = defaultdict(
        lambda: {"preds": [], "golds": [], "cers": [], "mrrs": []}
    )
    papyrus_buckets_with_rag: dict[str, dict[str, list[Any]]] = defaultdict(
        lambda: {"preds": [], "golds": [], "cers": [], "mrrs": []}
    )
    attestation_buckets: dict[str, dict[str, dict[str, list[Any]]]] = {
        "attested": {
            "no_rag": {"preds": [], "golds": [], "cers": [], "mrrs": []},
            "with_rag": {"preds": [], "golds": [], "cers": [], "mrrs": []},
        },
        "unattested": {
            "no_rag": {"preds": [], "golds": [], "cers": [], "mrrs": []},
            "with_rag": {"preds": [], "golds": [], "cers": [], "mrrs": []},
        },
    }

    case_records: list[dict[str, Any]] = []
    gold_attested_count = 0

    for idx, case in enumerate(eval_cases):
        if isinstance(case, DevCase):
            x_text = case.x
            gold_raw = " ".join(case.y) if isinstance(case.y, list) else str(case.y)
            gap_len = case.gap_length
            pol = getattr(case, "gap_type", "") or classify_case_gap_policy(x_text)
            papyrus = case.corpus_id or "PHerc."
            file_id = case.file_id or f"case_{idx + 1}"
        else:
            x_text = str(case.get("x") or case.get("text") or case.get("context_with_gap") or "")
            raw_y = case.get("y") or case.get("gold_target") or case.get("gold_supplement") or ""
            gold_raw = " ".join(raw_y) if isinstance(raw_y, list) else str(raw_y)
            gap_len = case.get("gap_length")
            pol = str(case.get("policy") or case.get("gap_type") or classify_case_gap_policy(x_text))
            papyrus = str(case.get("corpus_id") or "PHerc.")
            file_id = str(case.get("file_id") or f"case_{idx + 1}")

        if not x_text or not gold_raw:
            continue
        gold_norm = _strict_norm(gold_raw)
        if not gold_norm:
            continue

        # 1. Valutazione Baseline Zero-Shot (senza RAG / senza documenti del corpus)
        extra_lm_kwargs: dict[str, Any] = {}
        if reasoning_effort is not None:
            extra_lm_kwargs["reasoning_effort"] = reasoning_effort
        if max_tokens is not None:
            extra_lm_kwargs["max_tokens"] = max_tokens
        try:
            preds_no_rag = fill_mask_rag(
                text=x_text,
                checkpoint=checkpoint,
                lm=lm,
                backend=backend,
                retriever=None,
                use_default_retriever=False,
                top_k_passages=0,
                compiled_program_path=compiled_program_path,
                n_chars=gap_len,
                K=K,
                exclude_query_overlap=True,
                return_details=False,
                allow_local_fallback=allow_local_fallback,
                **extra_lm_kwargs,
            )
        except Exception:
            preds_no_rag = []

        # 2. Valutazione RAG Esteso con Documenti Rilevanti e Attestazioni del Corpus (con CoT)
        try:
            rag_out = fill_mask_rag(
                text=x_text,
                checkpoint=checkpoint,
                lm=lm,
                backend=backend,
                retriever=active_retriever,
                use_default_retriever=active_retriever is not None or top_k_passages > 0,
                top_k_passages=top_k_passages,
                compiled_program_path=compiled_program_path,
                n_chars=gap_len,
                K=K,
                exclude_query_overlap=True,
                return_details=True,
                allow_local_fallback=allow_local_fallback,
                **extra_lm_kwargs,
            )
            if isinstance(rag_out, tuple) and len(rag_out) == 2:
                preds_with_rag, rag_details = rag_out
            else:
                preds_with_rag, rag_details = rag_out, {}
        except Exception:
            preds_with_rag, rag_details = [], {}

        top1_no_rag = preds_no_rag[0][0] if preds_no_rag else ""
        cer_no_rag = compute_cer(top1_no_rag, gold_norm) if top1_no_rag else 1.0
        rr_no_rag = 0.0
        for r_i, (c_str, _) in enumerate(preds_no_rag, 1):
            if _strict_norm(c_str) == gold_norm:
                rr_no_rag = 1.0 / r_i
                break

        top1_with_rag = preds_with_rag[0][0] if preds_with_rag else ""
        cer_with_rag = compute_cer(top1_with_rag, gold_norm) if top1_with_rag else 1.0
        rr_with_rag = 0.0
        for r_i, (c_str, _) in enumerate(preds_with_rag, 1):
            if _strict_norm(c_str) == gold_norm:
                rr_with_rag = 1.0 / r_i
                break

        # Verifica se il supplemento gold è attestato nella collezione di documenti (corpus)
        w_pref = str(rag_details.get("word_prefix") or "")
        w_suff = str(rag_details.get("word_suffix") or "")
        retrieved_passages = list(rag_details.get("retrieved_passages") or [])
        gold_atts = resolve_candidate_attestations(
            supplement=gold_norm,
            word_prefix=w_pref,
            word_suffix=w_suff,
            retrieved_passages=retrieved_passages,
            retriever=active_retriever,
            max_attestations=3,
        )
        is_gold_attested = len(gold_atts) > 0
        if is_gold_attested:
            gold_attested_count += 1

        att_key = "attested" if is_gold_attested else "unattested"
        for mode_key, p_list, c_val, r_val in (
            ("no_rag", preds_no_rag, cer_no_rag, rr_no_rag),
            ("with_rag", preds_with_rag, cer_with_rag, rr_with_rag),
        ):
            attestation_buckets[att_key][mode_key]["preds"].append(p_list)
            attestation_buckets[att_key][mode_key]["golds"].append(gold_norm)
            attestation_buckets[att_key][mode_key]["cers"].append(c_val)
            attestation_buckets[att_key][mode_key]["mrrs"].append(r_val)

        for bucket in (pol, "overall"):
            policy_buckets_no_rag[bucket]["preds"].append(preds_no_rag)
            policy_buckets_no_rag[bucket]["golds"].append(gold_norm)
            policy_buckets_no_rag[bucket]["cers"].append(cer_no_rag)
            policy_buckets_no_rag[bucket]["mrrs"].append(rr_no_rag)

            policy_buckets_with_rag[bucket]["preds"].append(preds_with_rag)
            policy_buckets_with_rag[bucket]["golds"].append(gold_norm)
            policy_buckets_with_rag[bucket]["cers"].append(cer_with_rag)
            policy_buckets_with_rag[bucket]["mrrs"].append(rr_with_rag)

        papyrus_buckets_no_rag[papyrus]["preds"].append(preds_no_rag)
        papyrus_buckets_no_rag[papyrus]["golds"].append(gold_norm)
        papyrus_buckets_no_rag[papyrus]["cers"].append(cer_no_rag)
        papyrus_buckets_no_rag[papyrus]["mrrs"].append(rr_no_rag)

        papyrus_buckets_with_rag[papyrus]["preds"].append(preds_with_rag)
        papyrus_buckets_with_rag[papyrus]["golds"].append(gold_norm)
        papyrus_buckets_with_rag[papyrus]["cers"].append(cer_with_rag)
        papyrus_buckets_with_rag[papyrus]["mrrs"].append(rr_with_rag)

        cand_atts_map = rag_details.get("candidate_attestations") or {}
        top1_atts = cand_atts_map.get(top1_with_rag, [])
        case_records.append(
            {
                "case_id": file_id,
                "papyrus": papyrus,
                "policy": pol,
                "context_with_gap": x_text,
                "word_prefix": w_pref,
                "word_suffix": w_suff,
                "gap_length": gap_len,
                "gold": gold_norm,
                "no_rag_top1": top1_no_rag,
                "no_rag_top5": [c for c, _ in preds_no_rag[:5]],
                "no_rag_hit_top1": _strict_norm(top1_no_rag) == gold_norm if top1_no_rag else False,
                "no_rag_hit_top5": any(_strict_norm(c) == gold_norm for c, _ in preds_no_rag[:5]),
                "with_rag_top1": top1_with_rag,
                "with_rag_top5": [c for c, _ in preds_with_rag[:5]],
                "with_rag_hit_top1": _strict_norm(top1_with_rag) == gold_norm if top1_with_rag else False,
                "with_rag_hit_top5": any(_strict_norm(c) == gold_norm for c, _ in preds_with_rag[:5]),
                "gold_attested_in_corpus": is_gold_attested,
                "gold_attestations": gold_atts,
                "top1_attestations": top1_atts,
                "philological_reasoning": str(rag_details.get("philological_reasoning") or ""),
                "retrieved_passages": retrieved_passages,
            }
        )

    no_rag_metrics: dict[str, dict[str, float]] = {}
    with_rag_metrics: dict[str, dict[str, float]] = {}
    delta_metrics: dict[str, dict[str, float]] = {}

    for pol_key in policy_buckets_with_rag.keys():
        m_no = _compute_bucket_metrics(
            policy_buckets_no_rag[pol_key]["preds"],
            policy_buckets_no_rag[pol_key]["golds"],
            policy_buckets_no_rag[pol_key]["cers"],
            policy_buckets_no_rag[pol_key]["mrrs"],
        )
        m_with = _compute_bucket_metrics(
            policy_buckets_with_rag[pol_key]["preds"],
            policy_buckets_with_rag[pol_key]["golds"],
            policy_buckets_with_rag[pol_key]["cers"],
            policy_buckets_with_rag[pol_key]["mrrs"],
        )
        no_rag_metrics[pol_key] = m_no
        with_rag_metrics[pol_key] = m_with
        delta_metrics[pol_key] = _compute_delta_metrics(m_no, m_with)

    by_papyrus: dict[str, dict[str, dict[str, float]]] = {}
    for pap_key in sorted(papyrus_buckets_with_rag.keys()):
        p_no = _compute_bucket_metrics(
            papyrus_buckets_no_rag[pap_key]["preds"],
            papyrus_buckets_no_rag[pap_key]["golds"],
            papyrus_buckets_no_rag[pap_key]["cers"],
            papyrus_buckets_no_rag[pap_key]["mrrs"],
        )
        p_with = _compute_bucket_metrics(
            papyrus_buckets_with_rag[pap_key]["preds"],
            papyrus_buckets_with_rag[pap_key]["golds"],
            papyrus_buckets_with_rag[pap_key]["cers"],
            papyrus_buckets_with_rag[pap_key]["mrrs"],
        )
        by_papyrus[pap_key] = {
            "no_rag": p_no,
            "with_rag": p_with,
            "delta": _compute_delta_metrics(p_no, p_with),
        }

    att_no = _compute_bucket_metrics(
        attestation_buckets["attested"]["no_rag"]["preds"],
        attestation_buckets["attested"]["no_rag"]["golds"],
        attestation_buckets["attested"]["no_rag"]["cers"],
        attestation_buckets["attested"]["no_rag"]["mrrs"],
    )
    att_with = _compute_bucket_metrics(
        attestation_buckets["attested"]["with_rag"]["preds"],
        attestation_buckets["attested"]["with_rag"]["golds"],
        attestation_buckets["attested"]["with_rag"]["cers"],
        attestation_buckets["attested"]["with_rag"]["mrrs"],
    )
    unatt_no = _compute_bucket_metrics(
        attestation_buckets["unattested"]["no_rag"]["preds"],
        attestation_buckets["unattested"]["no_rag"]["golds"],
        attestation_buckets["unattested"]["no_rag"]["cers"],
        attestation_buckets["unattested"]["no_rag"]["mrrs"],
    )
    unatt_with = _compute_bucket_metrics(
        attestation_buckets["unattested"]["with_rag"]["preds"],
        attestation_buckets["unattested"]["with_rag"]["golds"],
        attestation_buckets["unattested"]["with_rag"]["cers"],
        attestation_buckets["unattested"]["with_rag"]["mrrs"],
    )

    total_evaluated = len(case_records)
    return {
        "model": checkpoint,
        "dataset": str(csv_path),
        "top_k_passages": top_k_passages,
        "corpus_size": len(active_retriever.corpus) if active_retriever is not None else 0,
        "num_cases": total_evaluated,
        "no_rag": no_rag_metrics,
        "with_rag": with_rag_metrics,
        "delta": delta_metrics,
        "by_papyrus": by_papyrus,
        "corpus_attestation_analysis": {
            "gold_attested_count": gold_attested_count,
            "gold_attested_rate": round((gold_attested_count / total_evaluated) * 100.0, 2)
            if total_evaluated > 0
            else 0.0,
            "attested": {
                "no_rag": att_no,
                "with_rag": att_with,
                "delta": _compute_delta_metrics(att_no, att_with),
            },
            "unattested": {
                "no_rag": unatt_no,
                "with_rag": unatt_with,
                "delta": _compute_delta_metrics(unatt_no, unatt_with),
            },
        },
        "case_records": case_records,
    }


def format_rag_evaluation_markdown(
    results: dict[str, dict[str, float]],
    model_name: str = RAG_DEFAULT_LM,
) -> str:
    """Formatta i risultati di valutazione RAG in una tabella Markdown."""
    lines = [
        f"### Risultati Valutazione DSPy RAG (`{model_name}`)",
        "",
        "| Policy | Casi | Top-1 EM (%) | Top-5 EM (%) | Top-10 EM (%) | Top-20 EM (%) | Char Acc (%) | CER | MRR (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pol in ("overall", "default", "word", "suffix"):
        if pol not in results:
            continue
        m = results[pol]
        lines.append(
            f"| **{pol}** | {int(m.get('num_cases', 0))} "
            f"| {m.get('top1', 0.0):.2f}% "
            f"| {m.get('top5', 0.0):.2f}% "
            f"| {m.get('top10', 0.0):.2f}% "
            f"| {m.get('top20', 0.0):.2f}% "
            f"| {m.get('char_accuracy', 0.0):.2f}% "
            f"| {m.get('cer', 1.0):.4f} "
            f"| {m.get('mrr', 0.0):.2f}% |"
        )
    return "\n".join(lines)


def format_rag_impact_markdown(
    report: dict[str, Any],
    model_name: str | None = None,
    max_qualitative_examples: int = 10,
) -> str:
    """
    Formatta in Markdown il report comparativo sull'impatto del RAG (`No-RAG` vs `With-RAG`)
    su `test_abs.csv`, includendo l'analisi delle attestazioni nel corpus, la disaggregazione
    per papiro ercolanese e gli esempi di Chain-of-Thought con citazione puntuale del corpus.
    """
    mdl = model_name or report.get("model", RAG_DEFAULT_LM)
    top_k = report.get("top_k_passages", RAG_TOP_K_PASSAGES)
    corpus_sz = report.get("corpus_size", 0)
    total_n = report.get("num_cases", 0)

    no_rag = report.get("no_rag", {})
    with_rag = report.get("with_rag", {})
    delta = report.get("delta", {})

    lines = [
        f"# Valutazione Impatto RAG su `{report.get('dataset', 'test_abs.csv')}` (`{mdl}`)",
        "",
        f"- **Casi papirologici valutati**: `{total_n}`",
        f"- **Documenti indicizzati nel Corpus RAG**: `{corpus_sz}` passaggi (`top_k={top_k}` *loci similes* per query)",
        "",
        "## 1. Confronto Zero-Shot (Senza RAG) vs RAG (Con Documenti Rilevanti)",
        "",
        "| Policy | Configurazione | Casi | Top-1 EM (%) | Top-5 EM (%) | Top-10 EM (%) | Top-20 EM (%) | Char Acc (%) | CER | MRR (%) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for pol in ("overall", "default", "word", "suffix"):
        if pol not in with_rag:
            continue
        m_no = no_rag.get(pol, {})
        m_with = with_rag.get(pol, {})
        m_d = delta.get(pol, {})
        n_c = int(m_with.get("num_cases", 0))
        lines.append(
            f"| **{pol}** | No-RAG ($k=0$) | {n_c} "
            f"| {m_no.get('top1', 0.0):.2f}% | {m_no.get('top5', 0.0):.2f}% "
            f"| {m_no.get('top10', 0.0):.2f}% | {m_no.get('top20', 0.0):.2f}% "
            f"| {m_no.get('char_accuracy', 0.0):.2f}% | {m_no.get('cer', 1.0):.4f} | {m_no.get('mrr', 0.0):.2f}% |"
        )
        lines.append(
            f"| **{pol}** | **With-RAG ($k={top_k}$)** | {n_c} "
            f"| **{m_with.get('top1', 0.0):.2f}%** | **{m_with.get('top5', 0.0):.2f}%** "
            f"| **{m_with.get('top10', 0.0):.2f}%** | **{m_with.get('top20', 0.0):.2f}%** "
            f"| **{m_with.get('char_accuracy', 0.0):.2f}%** | **{m_with.get('cer', 1.0):.4f}** | **{m_with.get('mrr', 0.0):.2f}%** |"
        )
        lines.append(
            f"| **{pol}** | *Delta ($\\Delta$)* | {n_c} "
            f"| {m_d.get('top1', 0.0):+.2f}% | {m_d.get('top5', 0.0):+.2f}% "
            f"| {m_d.get('top10', 0.0):+.2f}% | {m_d.get('top20', 0.0):+.2f}% "
            f"| {m_d.get('char_accuracy', 0.0):+.2f}% | {m_d.get('cer', 0.0):+.4f} | {m_d.get('mrr', 0.0):+.2f}% |"
        )

    att_analysis = report.get("corpus_attestation_analysis", {})
    if att_analysis:
        att_count = att_analysis.get("gold_attested_count", 0)
        att_rate = att_analysis.get("gold_attested_rate", 0.0)
        lines.extend(
            [
                "",
                "## 2. Impatto della Copertura del Corpus (Casi Attestati vs Non Attestati nel Corpus)",
                "",
                f"- **Copertura lessicale del Gold nel Corpus**: `{att_count}/{total_n}` casi (**{att_rate:.2f}%**)",
                "",
                "| Sottoinsieme Casi | Configurazione | Casi | Top-1 EM (%) | Top-5 EM (%) | Top-20 EM (%) | Char Acc (%) | MRR (%) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for subset_key, subset_label in (
            ("attested", "Gold Attestato nel Corpus"),
            ("unattested", "Gold Non Attestato nel Corpus"),
        ):
            sub_data = att_analysis.get(subset_key, {})
            s_no = sub_data.get("no_rag", {})
            s_with = sub_data.get("with_rag", {})
            s_d = sub_data.get("delta", {})
            s_n = int(s_with.get("num_cases", 0))
            if s_n == 0:
                continue
            lines.append(
                f"| **{subset_label}** | No-RAG ($k=0$) | {s_n} "
                f"| {s_no.get('top1', 0.0):.2f}% | {s_no.get('top5', 0.0):.2f}% "
                f"| {s_no.get('top20', 0.0):.2f}% | {s_no.get('char_accuracy', 0.0):.2f}% | {s_no.get('mrr', 0.0):.2f}% |"
            )
            lines.append(
                f"| **{subset_label}** | **With-RAG ($k={top_k}$)** | {s_n} "
                f"| **{s_with.get('top1', 0.0):.2f}%** | **{s_with.get('top5', 0.0):.2f}%** "
                f"| **{s_with.get('top20', 0.0):.2f}%** | **{s_with.get('char_accuracy', 0.0):.2f}%** | **{s_with.get('mrr', 0.0):.2f}%** |"
            )
            lines.append(
                f"| **{subset_label}** | *Delta ($\\Delta$)* | {s_n} "
                f"| {s_d.get('top1', 0.0):+.2f}% | {s_d.get('top5', 0.0):+.2f}% "
                f"| {s_d.get('top20', 0.0):+.2f}% | {s_d.get('char_accuracy', 0.0):+.2f}% | {s_d.get('mrr', 0.0):+.2f}% |"
            )

    by_papyrus = report.get("by_papyrus", {})
    if by_papyrus:
        lines.extend(
            [
                "",
                "## 3. Performance per Papiro Ercolanese (`test_abs.csv`)",
                "",
                "| Papiro | Casi | No-RAG Top-1 (%) | With-RAG Top-1 (%) | $\\Delta$ Top-1 (%) | No-RAG Top-5 (%) | With-RAG Top-5 (%) | $\\Delta$ Top-5 (%) | With-RAG MRR (%) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pap, p_data in by_papyrus.items():
            p_no = p_data.get("no_rag", {})
            p_with = p_data.get("with_rag", {})
            p_d = p_data.get("delta", {})
            p_n = int(p_with.get("num_cases", 0))
            lines.append(
                f"| **{pap}** | {p_n} "
                f"| {p_no.get('top1', 0.0):.2f}% | **{p_with.get('top1', 0.0):.2f}%** | {p_d.get('top1', 0.0):+.2f}% "
                f"| {p_no.get('top5', 0.0):.2f}% | **{p_with.get('top5', 0.0):.2f}%** | {p_d.get('top5', 0.0):+.2f}% "
                f"| {p_with.get('mrr', 0.0):.2f}% |"
            )

    case_records = report.get("case_records") or []
    # Seleziona prioritariamente i casi in cui il RAG migliora la predizione grazie alle attestazioni nel corpus
    improved_examples = [
        r
        for r in case_records
        if r.get("with_rag_hit_top1") and not r.get("no_rag_hit_top1") and r.get("top1_attestations")
    ]
    if len(improved_examples) < max_qualitative_examples:
        for r in case_records:
            if r not in improved_examples and r.get("with_rag_hit_top1") and r.get("top1_attestations"):
                improved_examples.append(r)
            if len(improved_examples) >= max_qualitative_examples:
                break

    if improved_examples:
        lines.extend(
            [
                "",
                "## 4. Consultazione Chain-of-Thought (CoT) e Attestazioni nel Corpus (Esempi Qualitativi)",
                "",
                "| Caso (`ID | Luogo`) | Papiro | Gold | No-RAG Top-1 | With-RAG Top-1 | Attestazione nel Corpus (`[Corpus | Documento]`) | Ragionamento Filologico (CoT) |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for ex in improved_examples[:max_qualitative_examples]:
            atts = ex.get("top1_attestations") or ex.get("gold_attestations") or []
            if atts:
                a0 = atts[0]
                loc = f"{a0['corpus_id']} | {a0['source_id']}" if a0.get("source_id") else a0.get("corpus_id", "corpus")
                att_summary = f"`[{loc}]` forma **{a0.get('attested_form', ex['with_rag_top1'])}** ({a0.get('doc_freq', 1)} doc.)"
            else:
                att_summary = "—"
            cot_short = (ex.get("philological_reasoning") or "").replace("\n", " ").replace("|", "/")
            lines.append(
                f"| `{ex['case_id']}` | {ex['papyrus']} | **{ex['gold']}** | `{ex['no_rag_top1'] or '—'}` "
                f"| **{ex['with_rag_top1']}** | {att_summary} | {cot_short} |"
            )

    return "\n".join(lines)


def evaluate_rag_compiled_vs_baseline(
    cases: Sequence[DevCase | dict[str, Any]],
    compiled_program_path: str | Path,
    checkpoint: str = RAG_DEFAULT_LM,
    lm: dspy.BaseLM | None = None,
    backend: Literal["auto", "hf_api", "local", "openai_compatible", "cloud_api"] = RAG_DEFAULT_BACKEND,
    retriever: GreekHybridRetriever | None = None,
    top_k_passages: int = RAG_TOP_K_PASSAGES,
    K: int = 20,
    compute_bertscore: bool = False,
) -> dict[str, Any]:
    """
    Confronta sullo stesso set di casi le istruzioni base (`compiled_program_path=None`)
    contro un programma DSPy compilato (`.json`) per supportare la decisione opt-in.
    """
    compiled_path = Path(compiled_program_path)
    if not compiled_path.is_file():
        raise FileNotFoundError(
            f"Programma DSPy compilato non trovato in '{compiled_path}'."
        )

    baseline = evaluate_rag_on_cases(
        cases=cases,
        checkpoint=checkpoint,
        lm=lm,
        backend=backend,
        retriever=retriever,
        top_k_passages=top_k_passages,
        compiled_program_path=None,
        K=K,
        compute_bertscore=compute_bertscore,
    )
    compiled = evaluate_rag_on_cases(
        cases=cases,
        checkpoint=checkpoint,
        lm=lm,
        backend=backend,
        retriever=retriever,
        top_k_passages=top_k_passages,
        compiled_program_path=compiled_path,
        K=K,
        compute_bertscore=compute_bertscore,
    )

    delta: dict[str, dict[str, float]] = {}
    for pol in ("overall", "default", "word", "suffix"):
        if pol in baseline and pol in compiled:
            delta[pol] = _compute_delta_metrics(baseline[pol], compiled[pol])

    return {
        "model": checkpoint,
        "compiled_program_path": str(compiled_path),
        "top_k_passages": top_k_passages,
        "baseline": baseline,
        "compiled": compiled,
        "delta": delta,
    }


def format_rag_compiled_comparison_markdown(
    report: dict[str, Any],
    model_name: str | None = None,
) -> str:
    """Formatta il confronto Baseline vs Programma Compilato in una tabella Markdown."""
    mdl = model_name or report.get("model", RAG_DEFAULT_LM)
    compiled_path = report.get("compiled_program_path", "")
    baseline = report.get("baseline", {})
    compiled = report.get("compiled", {})
    delta = report.get("delta", {})

    lines = [
        f"### Confronto Opt-In Programma Compilato DSPy (`{mdl}`)",
        f"- **File compilato**: `{compiled_path}`",
        f"- **Passi recuperati (`top_k`)**: `{report.get('top_k_passages', RAG_TOP_K_PASSAGES)}`",
        "",
        "| Policy | Casi | Baseline Top-1 | Compiled Top-1 | Δ Top-1 | Baseline Top-5 | Compiled Top-5 | Δ Top-5 | Δ Char Acc | Δ MRR |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pol in ("overall", "default", "word", "suffix"):
        if pol not in baseline or pol not in compiled:
            continue
        b = baseline[pol]
        c = compiled[pol]
        d = delta.get(pol, {})
        lines.append(
            f"| **{pol}** | {int(c.get('num_cases', 0))} "
            f"| {b.get('top1', 0.0):.2f}% | {c.get('top1', 0.0):.2f}% | {d.get('top1', 0.0):+.2f} pp "
            f"| {b.get('top5', 0.0):.2f}% | {c.get('top5', 0.0):.2f}% | {d.get('top5', 0.0):+.2f} pp "
            f"| {d.get('char_accuracy', 0.0):+.2f} pp | {d.get('mrr', 0.0):+.2f} pp |"
        )
    return "\n".join(lines)


def _slugify_model_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip()).strip("_").lower()


def _parse_compiled_map(raw_map: str | dict[str, str] | None) -> dict[str, str]:
    """Parsa una mappa `checkpoint=path` separata da virgole o un dict già strutturato."""
    if not raw_map:
        return {}
    if isinstance(raw_map, dict):
        return {str(k).strip(): str(v).strip() for k, v in raw_map.items() if str(k).strip() and str(v).strip()}
    out: dict[str, str] = {}
    for entry in str(raw_map).split(","):
        item = entry.strip()
        if not item or "=" not in item:
            continue
        k, v = item.split("=", 1)
        if k.strip() and v.strip():
            out[k.strip()] = v.strip()
    return out


def _checkpoint_file_path(checkpoint_dir: str | Path, model_name: str, mode_name: str) -> Path:
    return Path(checkpoint_dir) / f"{_slugify_model_name(model_name)}__{mode_name}.jsonl"


def _compute_case_ids_sha256(cases: Sequence[RagTestCase]) -> str:
    """Restituisce un'impronta compatta e deterministica dell'insieme di case_id (es. banca ICL)."""
    joined = "\n".join(sorted(c.case_id for c in cases))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def _load_checkpoint_records(
    ckpt_path: Path,
    expected_signature: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Carica i record già completati senza errori aventi firma di esecuzione compatibile."""
    loaded: dict[str, dict[str, Any]] = {}
    if not ckpt_path.is_file():
        return loaded
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if rec.get("error"):
            continue
        if rec.get("run_signature") != expected_signature:
            continue
        cid = str(rec.get("case_id") or "").strip()
        if cid:
            loaded[cid] = rec
    return loaded


def _append_checkpoint_record(ckpt_path: Path, record: dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def compute_mcnemar_exact(
    base_hits: Sequence[bool],
    target_hits: Sequence[bool],
) -> dict[str, Any]:
    """
    Esegue il test di McNemar binomiale esatto a due code su due vettori booleani accoppiati,
    calcolando in log-space il p-value sui soli casi discordanti (`rag_helped` vs `rag_hurt`).
    """
    n_paired = min(len(base_hits), len(target_hits))
    both_correct = 0
    rag_helped = 0
    rag_hurt = 0
    both_wrong = 0

    for b_raw, t_raw in zip(base_hits[:n_paired], target_hits[:n_paired]):
        b = bool(b_raw)
        t = bool(t_raw)
        if b and t:
            both_correct += 1
        elif (not b) and t:
            rag_helped += 1
        elif b and (not t):
            rag_hurt += 1
        else:
            both_wrong += 1

    n_disc = rag_helped + rag_hurt
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(rag_helped, rag_hurt)
        # Somma in log-space delle probabilità binomiali B(n_disc, 0.5) per prevenire overflow
        log_half_n = -n_disc * math.log(2.0)
        log_fact_n = math.lgamma(n_disc + 1)
        tail_prob = 0.0
        for i in range(k + 1):
            log_p_i = log_fact_n - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + log_half_n
            tail_prob += math.exp(log_p_i)
        p_val = min(1.0, 2.0 * tail_prob)

    if p_val < 0.001:
        sig = "***"
    elif p_val < 0.01:
        sig = "**"
    elif p_val < 0.05:
        sig = "*"
    else:
        sig = "ns"

    return {
        "n_paired": n_paired,
        "both_correct": both_correct,
        "rag_helped": rag_helped,
        "rag_hurt": rag_hurt,
        "both_wrong": both_wrong,
        "net_gain": rag_helped - rag_hurt,
        "helped_rate": round((rag_helped / n_paired) * 100.0, 2) if n_paired else 0.0,
        "hurt_rate": round((rag_hurt / n_paired) * 100.0, 2) if n_paired else 0.0,
        "mcnemar_p": round(float(p_val), 6),
        "significance": sig,
    }


def compute_wilcoxon_paired(
    base_values: Sequence[float],
    target_values: Sequence[float],
) -> dict[str, Any]:
    """
    Test non parametrico di Wilcoxon signed-rank accoppiato a due code su metriche continue.
    Gestisce in sicurezza il caso degenere con tutte le differenze nulle.
    """
    n = min(len(base_values), len(target_values))
    if n == 0:
        return {
            "n_paired": 0,
            "n_nonzero": 0,
            "statistic": 0.0,
            "p_value": 1.0,
            "significance": "ns",
            "mean_diff": 0.0,
        }
    diffs = np.asarray(
        [float(target_values[i]) - float(base_values[i]) for i in range(n)],
        dtype=np.float64,
    )
    nonzero = diffs[np.abs(diffs) > 1e-12]
    mean_diff = float(np.mean(diffs))
    if len(nonzero) == 0:
        return {
            "n_paired": n,
            "n_nonzero": 0,
            "statistic": 0.0,
            "p_value": 1.0,
            "significance": "ns",
            "mean_diff": round(mean_diff, 4),
        }

    try:
        from scipy.stats import wilcoxon

        res = wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
        stat_val = float(res.statistic)
        p_val = float(res.pvalue)
    except Exception:
        # Fallback asintotico normale sui ranghi con segno se scipy non fosse disponibile
        abs_d = np.abs(nonzero)
        order = np.argsort(abs_d)
        ranks = np.empty_like(abs_d)
        ranks[order] = np.arange(1, len(abs_d) + 1, dtype=np.float64)
        w_pos = float(np.sum(ranks[nonzero > 0]))
        w_neg = float(np.sum(ranks[nonzero < 0]))
        stat_val = min(w_pos, w_neg)
        m = float(len(nonzero))
        mean_w = m * (m + 1.0) / 4.0
        std_w = math.sqrt(m * (m + 1.0) * (2.0 * m + 1.0) / 24.0)
        z = abs(stat_val - mean_w) / std_w if std_w > 0 else 0.0
        p_val = math.erfc(z / math.sqrt(2.0))

    if math.isnan(p_val):
        p_val = 1.0
    p_val = max(0.0, min(1.0, p_val))
    if p_val < 0.001:
        sig = "***"
    elif p_val < 0.01:
        sig = "**"
    elif p_val < 0.05:
        sig = "*"
    else:
        sig = "ns"
    return {
        "n_paired": n,
        "n_nonzero": int(len(nonzero)),
        "statistic": round(stat_val, 4),
        "p_value": round(p_val, 6),
        "significance": sig,
        "mean_diff": round(mean_diff, 4),
    }


def compute_holm_bonferroni(
    p_values: Mapping[str, float],
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """
    Applica la correzione step-down di Holm-Bonferroni a un dizionario `{etichetta: p_value}`
    per controllare il Family-Wise Error Rate (FWER) nei confronti multipli tra modelli.
    """
    if not p_values:
        return {}
    items = sorted(((str(k), max(0.0, min(1.0, float(v)))) for k, v in p_values.items()), key=lambda x: (x[1], x[0]))
    m = len(items)
    adjusted_by_key: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for rank_idx, (key, raw_p) in enumerate(items):
        adj = min(1.0, (m - rank_idx) * raw_p)
        running_max = max(running_max, adj)
        adj_p = round(running_max, 6)
        if adj_p < 0.001:
            sig = "***"
        elif adj_p < 0.01:
            sig = "**"
        elif adj_p < 0.05:
            sig = "*"
        else:
            sig = "ns"
        adjusted_by_key[key] = {
            "raw_p": round(raw_p, 6),
            "adjusted_p": adj_p,
            "significance_holm": sig,
            "reject_null": bool(adj_p < alpha),
        }
    return adjusted_by_key


def recompute_lexicon_ablation_records(
    no_rag_records: Sequence[dict[str, Any]],
    case_map: Mapping[str, RagTestCase],
    K: int = 20,
    vocab_path: str | None = None,
) -> list[dict[str, Any]]:
    """
    Ricalcola offline a 0 chiamate modello l'ablation `+TLG Lexicon` (`no_rag_lexicon`)
    a partire dai record `no_rag`, applicando `check_tlg_attestation` e
    `calibrate_candidate_attestation_score(attestations=[])` + softmax sui punteggi pre-calibrazione.
    """
    tlg_vocab = get_normalized_vocab(vocab_path)
    out_records: list[dict[str, Any]] = []
    temp = RAG_SOFTMAX_TEMPERATURE if RAG_SOFTMAX_TEMPERATURE > 0 else 1.0

    for rec in no_rag_records:
        cloned = dict(rec)
        cloned["mode"] = "no_rag_lexicon"
        if rec.get("error"):
            out_records.append(cloned)
            continue

        cid = str(rec.get("case_id") or "")
        case_obj = case_map.get(cid)
        w_pref = ""
        w_suff = ""
        if case_obj is not None:
            try:
                meta = extract_lacuna_metadata(case_obj.x)
                w_pref = str(meta.get("word_prefix") or "")
                w_suff = str(meta.get("word_suffix") or "")
            except Exception:
                w_pref, w_suff = "", ""

        raw_uncal = rec.get("uncalibrated_candidates")
        pool: list[tuple[str, float, bool]] = []
        if isinstance(raw_uncal, list) and raw_uncal:
            for item in raw_uncal:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    supp = str(item[0])
                    base_sc = float(item[1])
                    is_val = bool(item[2]) if len(item) >= 3 else True
                    pool.append((supp, base_sc, is_val))
        else:
            # Fallback compatibile con checkpoint legacy privi di `uncalibrated_candidates`:
            # ricostruisce pseudo-score logaritmici dai punteggi softmax/rank esistenti.
            preds = list(rec.get("preds") or [])
            scores = list(rec.get("scores") or [])
            for idx, supp in enumerate(preds):
                raw_sc = float(scores[idx]) if idx < len(scores) else max(0.05, 0.9 - 0.04 * idx)
                pseudo_base = math.log(max(raw_sc, 1e-6)) * temp if raw_sc > 0 else (-5.0 - 0.1 * idx)
                pool.append((str(supp), pseudo_base, True))

        calibrated_pool: list[tuple[str, float, bool]] = []
        for supp, base_sc, is_val in pool:
            lex_att, _ = check_tlg_attestation(
                supplement=supp,
                word_prefix=w_pref,
                word_suffix=w_suff,
                vocab=tlg_vocab,
            )
            cal_sc, _tier = calibrate_candidate_attestation_score(
                base_score=base_sc,
                is_tlg_attested=bool(lex_att),
                attestations=[],
                is_index_only=False,
                apply_unattested_penalty=bool(tlg_vocab),
            )
            calibrated_pool.append((supp, cal_sc, is_val))

        calibrated_pool.sort(key=lambda item: (item[2], item[1]), reverse=True)
        top_cands = [(supp, float(sc)) for supp, sc, _ in calibrated_pool[:K]]
        if top_cands:
            max_s = max(s for _, s in top_cands)
            unnorm = [math.exp((s - max_s) / temp) for _, s in top_cands]
            tot = sum(unnorm) or 1.0
            final_preds = [c for c, _ in top_cands]
            final_scores = [round(float(p / tot), 6) for p in unnorm]
        else:
            final_preds, final_scores = [], []

        cloned["preds"] = final_preds
        cloned["scores"] = final_scores
        cloned["input_tokens"] = 0
        cloned["output_tokens"] = 0
        cloned["total_tokens"] = 0
        cloned["cost_usd"] = 0.0
        cloned["lm_calls"] = 0
        cloned["cache_hits"] = 0
        out_records.append(cloned)

    return out_records


def compute_paired_bootstrap_ci(
    base_vals: Sequence[float],
    target_vals: Sequence[float],
    n_bootstrap: int = 2000,
    seed: int = 42,
    scale: float = 100.0,
) -> dict[str, float]:
    """
    Stima l'intervallo di confidenza Bootstrap accoppiato al 95% per la differenza media
    `(target - base) * scale` usando un generatore deterministico (`seed=42`).
    """
    n_paired = min(len(base_vals), len(target_vals))
    if n_paired == 0:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    diffs = (
        np.asarray(target_vals[:n_paired], dtype=float)
        - np.asarray(base_vals[:n_paired], dtype=float)
    ) * float(scale)
    mean_delta = float(np.mean(diffs))
    if n_paired == 1 or n_bootstrap <= 0:
        val = round(mean_delta, 2)
        return {"delta": val, "ci_low": val, "ci_high": val}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_paired, size=(int(n_bootstrap), n_paired))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "delta": round(mean_delta, 2),
        "ci_low": round(float(ci_low), 2),
        "ci_high": round(float(ci_high), 2),
    }


def _score_record_reasoning_detail(
    rec: Mapping[str, Any],
    case_obj: RagTestCase | None = None,
) -> tuple[float, float, dict[str, float]]:
    """
    Calcola `(reasoning_score_pct, alignment_score_pct, axis_breakdown_pct)` per un record,
    includendo anche le giustificazioni Top-5 dei candidati (`top_candidate_rationales`).
    """
    reasoning_txt = str(
        rec.get("raw_llm_reasoning")
        if rec.get("raw_llm_reasoning") is not None
        else (rec.get("philological_reasoning") or "")
    )
    if not reasoning_txt.strip():
        return 0.0, 0.0, {ax: 0.0 for ax in REQUIRED_COT_AXES}

    raw_preds = [str(c) for c in (rec.get("preds") or []) if str(c).strip()]
    raw_rats = list(rec.get("top_candidate_rationales") or [])
    cand_objs = [
        GreekCandidate(supplement=supp, rationale=str(rat or ""))
        for supp, rat in zip(raw_preds[:5], raw_rats)
    ]

    r_score, _ = score_philological_reasoning(
        reasoning=reasoning_txt,
        text_categories=case_obj.text_categories if case_obj is not None else None,
        candidates=cand_objs,
    )
    if case_obj is not None:
        align_score, _, axis_bd = score_dataset_reasoning_alignment(
            reasoning=reasoning_txt,
            motivation_tags=case_obj.motivation_tags,
            reference_reasoning=case_obj.gold_reasoning,
            reference_parallels=case_obj.gold_parallels,
            reference_macro_context=case_obj.macro_context_note,
            space_note=case_obj.space_note,
            candidates=cand_objs,
            text_categories=case_obj.text_categories,
        )
        axis_pct = {ax: round(float(axis_bd.get(ax, 0.0)) * 100.0, 2) for ax in REQUIRED_COT_AXES}
        return float(r_score) * 100.0, float(align_score) * 100.0, axis_pct
    return float(r_score) * 100.0, float(r_score) * 100.0, {ax: 0.0 for ax in REQUIRED_COT_AXES}


def compute_paired_statistical_analysis(
    base_records: Sequence[dict[str, Any]],
    target_records: Sequence[dict[str, Any]],
    n_bootstrap: int = 2000,
    seed: int = 42,
    case_map: Mapping[str, RagTestCase] | None = None,
) -> dict[str, Any]:
    """
    Calcola test di McNemar esatto e Bootstrap CI al 95% accoppiati per `case_id`
    sui casi completati in entrambe le configurazioni confrontate.
    """
    base_by_id = {
        str(r.get("case_id")): r
        for r in base_records
        if r.get("case_id") and not r.get("error")
    }
    target_by_id = {
        str(r.get("case_id")): r
        for r in target_records
        if r.get("case_id") and not r.get("error")
    }
    paired_ids = [
        str(r.get("case_id"))
        for r in target_records
        if str(r.get("case_id")) in base_by_id and str(r.get("case_id")) in target_by_id
    ]
    if not paired_ids:
        empty_mc = compute_mcnemar_exact([], [])
        empty_ci = {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        return {
            "n_paired": 0,
            "mcnemar": {k: dict(empty_mc) for k in ("top1", "top5", "plausible_top1", "plausible_top5")},
            "wilcoxon": {
                k: compute_wilcoxon_paired([], [])
                for k in ("reasoning_alignment", "priority_axes_coverage", "mrr", "char_accuracy")
            },
            "bootstrap_ci_95": {
                k: dict(empty_ci)
                for k in (
                    "top1",
                    "top5",
                    "plausible_top1",
                    "plausible_top5",
                    "mrr",
                    "char_accuracy",
                    "reasoning_alignment",
                )
            },
            "reasoning_accuracy_coupling": {
                "by_mcnemar_cell": {
                    c: {
                        "count": 0,
                        "mean_delta_reasoning_alignment_pp": 0.0,
                        "mean_delta_priority_axes_pp": 0.0,
                    }
                    for c in ("helped", "hurt", "both_right", "both_wrong")
                },
                "target_median_alignment_pct": 0.0,
                "target_top1_high_alignment_pct": 0.0,
                "target_top1_low_alignment_pct": 0.0,
                "n_high_alignment": 0,
                "n_low_alignment": 0,
            },
        }

    def _extract_case_vectors(rec: dict[str, Any]) -> tuple[bool, bool, bool, bool, float, float]:
        preds = [_strict_norm(c) for c in (rec.get("preds") or []) if _strict_norm(c)]
        gold_norms = [_strict_norm(g) for g in (rec.get("gold_targets") or []) if _strict_norm(g)]
        alt_norms = [_strict_norm(a) for a in (rec.get("alternatives") or []) if _strict_norm(a)]
        plaus_norms = list(dict.fromkeys(gold_norms + alt_norms))

        top1 = preds[0] if preds else ""
        hit1 = bool(top1 and top1 in gold_norms)
        hit5 = any(c in gold_norms for c in preds[:5])
        plaus1 = bool(top1 and top1 in plaus_norms)
        plaus5 = any(c in plaus_norms for c in preds[:5])

        strict_rank = 0
        for idx, cand in enumerate(preds, 1):
            if cand in gold_norms:
                strict_rank = idx
                break
        mrr = 1.0 / strict_rank if strict_rank > 0 else 0.0
        cer = min(compute_cer(top1, g) for g in gold_norms) if (top1 and gold_norms) else 1.0
        char_acc = max(0.0, 1.0 - cer)
        return hit1, hit5, plaus1, plaus5, mrr, char_acc

    b_t1: list[bool] = []
    b_t5: list[bool] = []
    b_p1: list[bool] = []
    b_p5: list[bool] = []
    b_mrr: list[float] = []
    b_cacc: list[float] = []
    b_align: list[float] = []
    b_prio_ax: list[float] = []

    t_t1: list[bool] = []
    t_t5: list[bool] = []
    t_p1: list[bool] = []
    t_p5: list[bool] = []
    t_mrr: list[float] = []
    t_cacc: list[float] = []
    t_align: list[float] = []
    t_prio_ax: list[float] = []

    for cid in paired_ids:
        rec_b = base_by_id[cid]
        rec_t = target_by_id[cid]
        v_b = _extract_case_vectors(rec_b)
        v_t = _extract_case_vectors(rec_t)
        case_obj = case_map.get(cid) if case_map else None
        _, align_b, ax_b = _score_record_reasoning_detail(rec_b, case_obj=case_obj)
        _, align_t, ax_t = _score_record_reasoning_detail(rec_t, case_obj=case_obj)

        tags = (
            [str(t).strip().lower() for t in (case_obj.motivation_tags or [])]
            if case_obj is not None
            else [str(t).strip().lower() for t in (rec_t.get("motivation_tags") or [])]
        )
        valid_tags = [t for t in tags if t in ax_t]
        prio_b = float(np.mean([ax_b[t] for t in valid_tags])) if valid_tags else float(np.mean(list(ax_b.values())))
        prio_t = float(np.mean([ax_t[t] for t in valid_tags])) if valid_tags else float(np.mean(list(ax_t.values())))

        b_t1.append(v_b[0])
        b_t5.append(v_b[1])
        b_p1.append(v_b[2])
        b_p5.append(v_b[3])
        b_mrr.append(v_b[4])
        b_cacc.append(v_b[5])
        b_align.append(align_b / 100.0)
        b_prio_ax.append(prio_b / 100.0)

        t_t1.append(v_t[0])
        t_t5.append(v_t[1])
        t_p1.append(v_t[2])
        t_p5.append(v_t[3])
        t_mrr.append(v_t[4])
        t_cacc.append(v_t[5])
        t_align.append(align_t / 100.0)
        t_prio_ax.append(prio_t / 100.0)

    # Diagnostica Reasoning-Accuracy Coupling per quadrante McNemar e mediana target
    cells: dict[str, list[int]] = {"helped": [], "hurt": [], "both_right": [], "both_wrong": []}
    for idx in range(len(paired_ids)):
        if not b_t1[idx] and t_t1[idx]:
            cells["helped"].append(idx)
        elif b_t1[idx] and not t_t1[idx]:
            cells["hurt"].append(idx)
        elif b_t1[idx] and t_t1[idx]:
            cells["both_right"].append(idx)
        else:
            cells["both_wrong"].append(idx)

    coupling_by_cell: dict[str, dict[str, Any]] = {}
    for cell_name, idxs in cells.items():
        if idxs:
            d_align = [round((t_align[i] - b_align[i]) * 100.0, 2) for i in idxs]
            d_prio = [round((t_prio_ax[i] - b_prio_ax[i]) * 100.0, 2) for i in idxs]
            coupling_by_cell[cell_name] = {
                "count": len(idxs),
                "mean_delta_reasoning_alignment_pp": round(float(np.mean(d_align)), 2),
                "mean_delta_priority_axes_pp": round(float(np.mean(d_prio)), 2),
            }
        else:
            coupling_by_cell[cell_name] = {
                "count": 0,
                "mean_delta_reasoning_alignment_pp": 0.0,
                "mean_delta_priority_axes_pp": 0.0,
            }

    median_target_align = float(np.median(t_align)) if t_align else 0.0
    high_idxs = [i for i, val in enumerate(t_align) if val >= median_target_align]
    low_idxs = [i for i, val in enumerate(t_align) if val < median_target_align]
    coupling = {
        "by_mcnemar_cell": coupling_by_cell,
        "target_median_alignment_pct": round(median_target_align * 100.0, 2),
        "target_top1_high_alignment_pct": (
            round(float(np.mean([1.0 if t_t1[i] else 0.0 for i in high_idxs])) * 100.0, 2)
            if high_idxs
            else 0.0
        ),
        "target_top1_low_alignment_pct": (
            round(float(np.mean([1.0 if t_t1[i] else 0.0 for i in low_idxs])) * 100.0, 2)
            if low_idxs
            else 0.0
        ),
        "n_high_alignment": len(high_idxs),
        "n_low_alignment": len(low_idxs),
    }

    return {
        "n_paired": len(paired_ids),
        "mcnemar": {
            "top1": compute_mcnemar_exact(b_t1, t_t1),
            "top5": compute_mcnemar_exact(b_t5, t_t5),
            "plausible_top1": compute_mcnemar_exact(b_p1, t_p1),
            "plausible_top5": compute_mcnemar_exact(b_p5, t_p5),
        },
        "wilcoxon": {
            "reasoning_alignment": compute_wilcoxon_paired(
                [x * 100.0 for x in b_align], [x * 100.0 for x in t_align]
            ),
            "priority_axes_coverage": compute_wilcoxon_paired(
                [x * 100.0 for x in b_prio_ax], [x * 100.0 for x in t_prio_ax]
            ),
            "mrr": compute_wilcoxon_paired(
                [x * 100.0 for x in b_mrr], [x * 100.0 for x in t_mrr]
            ),
            "char_accuracy": compute_wilcoxon_paired(
                [x * 100.0 for x in b_cacc], [x * 100.0 for x in t_cacc]
            ),
        },
        "bootstrap_ci_95": {
            "top1": compute_paired_bootstrap_ci(
                [1.0 if x else 0.0 for x in b_t1],
                [1.0 if x else 0.0 for x in t_t1],
                n_bootstrap=n_bootstrap,
                seed=seed,
            ),
            "top5": compute_paired_bootstrap_ci(
                [1.0 if x else 0.0 for x in b_t5],
                [1.0 if x else 0.0 for x in t_t5],
                n_bootstrap=n_bootstrap,
                seed=seed,
            ),
            "plausible_top1": compute_paired_bootstrap_ci(
                [1.0 if x else 0.0 for x in b_p1],
                [1.0 if x else 0.0 for x in t_p1],
                n_bootstrap=n_bootstrap,
                seed=seed,
            ),
            "plausible_top5": compute_paired_bootstrap_ci(
                [1.0 if x else 0.0 for x in b_p5],
                [1.0 if x else 0.0 for x in t_p5],
                n_bootstrap=n_bootstrap,
                seed=seed,
            ),
            "mrr": compute_paired_bootstrap_ci(b_mrr, t_mrr, n_bootstrap=n_bootstrap, seed=seed),
            "char_accuracy": compute_paired_bootstrap_ci(
                b_cacc, t_cacc, n_bootstrap=n_bootstrap, seed=seed
            ),
            "reasoning_alignment": compute_paired_bootstrap_ci(
                b_align, t_align, n_bootstrap=n_bootstrap, seed=seed
            ),
        },
        "reasoning_accuracy_coupling": coupling,
    }


def _compute_rag_test_bucket_metrics(
    records: Sequence[dict[str, Any]],
    case_map: dict[str, RagTestCase] | None = None,
    gap_len_mode: Literal["dots_adaptive", "dots_strict", "gold_oracle"] = "dots_adaptive",
) -> dict[str, float]:
    """
    Calcola metriche Strict Gold e Plausible-Aware (Gold ∪ Alternative), CER, Char Acc, MRR,
    rispetto del vincolo spaziale, grounding sulle attestazioni, quality score del ragionamento,
    latenza media e tasso di fallback su una lista di record di esecuzione per singolo modo.
    """
    total_n = len(records)
    completed = [r for r in records if not r.get("error")]
    err_n = total_n - len(completed)
    if not completed:
        return {
            "num_cases": float(total_n),
            "num_completed": 0.0,
            "num_errors": float(err_n),
            "top1": 0.0,
            "top5": 0.0,
            "top10": 0.0,
            "top15": 0.0,
            "top20": 0.0,
            "cer": 1.0,
            "char_accuracy": 0.0,
            "mrr": 0.0,
            "plausible_top1": 0.0,
            "plausible_top5": 0.0,
            "plausible_top10": 0.0,
            "plausible_top15": 0.0,
            "plausible_top20": 0.0,
            "plausible_mrr": 0.0,
            "length_compliance_top1": 0.0,
            "length_compliance_top5": 0.0,
            "top1_grounded_passage_rate": 0.0,
            "top1_grounded_corpus_rate": 0.0,
            "mean_reasoning_score": 0.0,
            "mean_reasoning_alignment_score": 0.0,
            **{f"axis_{ax}": 0.0 for ax in REQUIRED_COT_AXES},
            "mean_latency_ms": 0.0,
            "fallback_rate": 0.0,
            "total_input_tokens": 0.0,
            "total_output_tokens": 0.0,
            "total_tokens": 0.0,
            "total_cost_usd": 0.0,
            "mean_cost_usd_per_case": 0.0,
            "cost_per_100_cases_usd": 0.0,
            "total_lm_calls": 0.0,
            "cache_hit_rate": 0.0,
        }

    strict_hits = {1: 0, 5: 0, 10: 0, 15: 0, 20: 0}
    plaus_hits = {1: 0, 5: 0, 10: 0, 15: 0, 20: 0}
    cers: list[float] = []
    mrrs: list[float] = []
    plaus_mrrs: list[float] = []
    len_comp_top1 = 0
    len_comp_top5_rates: list[float] = []
    grounded_passage_hits = 0
    grounded_corpus_hits = 0
    reasoning_scores: list[float] = []
    alignment_scores: list[float] = []
    axis_scores_by_name: dict[str, list[float]] = {ax: [] for ax in REQUIRED_COT_AXES}
    latencies: list[float] = []
    fallbacks = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_tokens = 0
    total_cost_usd = 0.0
    total_lm_calls = 0
    total_cache_hits = 0

    for rec in completed:
        raw_preds = [str(c) for c in (rec.get("preds") or []) if str(c).strip()]
        preds = [_strict_norm(c) for c in raw_preds if _strict_norm(c)]
        gold_norms = [_strict_norm(g) for g in (rec.get("gold_targets") or []) if _strict_norm(g)]
        alt_norms = [_strict_norm(a) for a in (rec.get("alternatives") or []) if _strict_norm(a)]
        plaus_norms = list(dict.fromkeys(gold_norms + alt_norms))

        top1 = preds[0] if preds else ""
        if top1 and gold_norms:
            cers.append(min(compute_cer(top1, g) for g in gold_norms))
        else:
            cers.append(1.0)

        strict_rank = 0
        for idx, cand in enumerate(preds, 1):
            if cand in gold_norms:
                strict_rank = idx
                break
        mrrs.append(1.0 / strict_rank if strict_rank > 0 else 0.0)

        plaus_rank = 0
        for idx, cand in enumerate(preds, 1):
            if cand in plaus_norms:
                plaus_rank = idx
                break
        plaus_mrrs.append(1.0 / plaus_rank if plaus_rank > 0 else 0.0)

        for k_val in (1, 5, 10, 15, 20):
            top_slice = preds[:k_val]
            if any(c in gold_norms for c in top_slice):
                strict_hits[k_val] += 1
            if any(c in plaus_norms for c in top_slice):
                plaus_hits[k_val] += 1

        # Rispetto del vincolo spaziale [min_chars, max_chars] in scriptio continua
        cid = str(rec.get("case_id") or "")
        case_obj = case_map.get(cid) if case_map else None
        if case_obj is not None:
            n_chars, char_tol = _resolve_case_gap_args(case_obj, gap_len_mode)
        else:
            n_chars = max(1, int(rec.get("gap_length_dots") or rec.get("gap_length_gold") or 1))
            char_tol = 0
        min_c = max(1, int(n_chars) - int(char_tol))
        max_c = max(min_c, int(n_chars) + int(char_tol))

        if raw_preds:
            c1_len = _greek_char_len(raw_preds[0])
            if min_c <= c1_len <= max_c:
                len_comp_top1 += 1
            top5_raw = raw_preds[:5]
            in_bounds = sum(1 for c in top5_raw if min_c <= _greek_char_len(c) <= max_c)
            len_comp_top5_rates.append(in_bounds / len(top5_raw))
        else:
            len_comp_top5_rates.append(0.0)

        top1_atts = rec.get("top1_attestations") or []
        if top1_atts:
            grounded_corpus_hits += 1
            if any(str(a.get("source_type", "")) == "retrieved_passage" for a in top1_atts):
                grounded_passage_hits += 1

        r_score_pct, align_score_pct, axis_pct = _score_record_reasoning_detail(rec, case_obj=case_obj)
        reasoning_scores.append(r_score_pct)
        alignment_scores.append(align_score_pct)
        for ax in REQUIRED_COT_AXES:
            axis_scores_by_name[ax].append(float(axis_pct.get(ax, 0.0)))

        latencies.append(float(rec.get("latency_ms", 0.0) or 0.0))
        if rec.get("fallback_triggered"):
            fallbacks += 1
        in_tok = int(rec.get("input_tokens", 0) or 0)
        out_tok = int(rec.get("output_tokens", 0) or 0)
        tot_tok = int(rec.get("total_tokens", 0) or (in_tok + out_tok))
        total_input_tokens += in_tok
        total_output_tokens += out_tok
        total_tokens += tot_tok
        # Se il checkpoint ha cost_usd=0.0 ma token > 0 (es. Open LLM via HF Router senza
        # listino in litellm), ricava il costo reale dal listino di fallback verificato.
        rec_cost = float(rec.get("cost_usd", 0.0) or 0.0)
        eff_backend = str(rec.get("effective_backend") or "").strip().lower()
        if rec_cost <= 0.0 and (in_tok > 0 or out_tok > 0) and eff_backend not in ("local", "ollama"):
            rec_cost = estimate_fallback_token_cost_usd(
                str(rec.get("effective_model") or rec.get("checkpoint") or ""),
                in_tok,
                out_tok,
            )
        total_cost_usd += rec_cost
        total_lm_calls += int(rec.get("lm_calls", 0) or 0)
        total_cache_hits += int(rec.get("cache_hits", 0) or 0)

    n_ok = len(completed)
    mean_cer = float(np.mean(cers))
    mean_cost = total_cost_usd / n_ok
    return {
        "num_cases": float(total_n),
        "num_completed": float(n_ok),
        "num_errors": float(err_n),
        "top1": round((strict_hits[1] / n_ok) * 100.0, 2),
        "top5": round((strict_hits[5] / n_ok) * 100.0, 2),
        "top10": round((strict_hits[10] / n_ok) * 100.0, 2),
        "top15": round((strict_hits[15] / n_ok) * 100.0, 2),
        "top20": round((strict_hits[20] / n_ok) * 100.0, 2),
        "cer": round(mean_cer, 4),
        "char_accuracy": round(max(0.0, (1.0 - mean_cer) * 100.0), 2),
        "mrr": round(float(np.mean(mrrs)) * 100.0, 2),
        "plausible_top1": round((plaus_hits[1] / n_ok) * 100.0, 2),
        "plausible_top5": round((plaus_hits[5] / n_ok) * 100.0, 2),
        "plausible_top10": round((plaus_hits[10] / n_ok) * 100.0, 2),
        "plausible_top15": round((plaus_hits[15] / n_ok) * 100.0, 2),
        "plausible_top20": round((plaus_hits[20] / n_ok) * 100.0, 2),
        "plausible_mrr": round(float(np.mean(plaus_mrrs)) * 100.0, 2),
        "length_compliance_top1": round((len_comp_top1 / n_ok) * 100.0, 2),
        "length_compliance_top5": round(float(np.mean(len_comp_top5_rates)) * 100.0, 2),
        "top1_grounded_passage_rate": round((grounded_passage_hits / n_ok) * 100.0, 2),
        "top1_grounded_corpus_rate": round((grounded_corpus_hits / n_ok) * 100.0, 2),
        "mean_reasoning_score": round(float(np.mean(reasoning_scores)), 2),
        "mean_reasoning_alignment_score": round(float(np.mean(alignment_scores)), 2),
        **{
            f"axis_{ax}": round(float(np.mean(axis_scores_by_name[ax])), 2)
            for ax in REQUIRED_COT_AXES
        },
        "mean_latency_ms": round(float(np.mean(latencies)), 1),
        "fallback_rate": round((fallbacks / n_ok) * 100.0, 2),
        "total_input_tokens": float(total_input_tokens),
        "total_output_tokens": float(total_output_tokens),
        "total_tokens": float(total_tokens),
        "total_cost_usd": round(total_cost_usd, 6),
        "mean_cost_usd_per_case": round(mean_cost, 6),
        "cost_per_100_cases_usd": round(mean_cost * 100.0, 4),
        "total_lm_calls": float(total_lm_calls),
        "cache_hit_rate": round((total_cache_hits / total_lm_calls) * 100.0, 2) if total_lm_calls > 0 else 0.0,
    }


def _compute_extended_delta(base_m: dict[str, float], target_m: dict[str, float]) -> dict[str, float]:
    """Calcola la differenza `(target_m - base_m)` sulle metriche principali."""
    delta: dict[str, float] = {
        "num_cases": float(target_m.get("num_cases", 0.0)),
        "num_completed": float(
            min(
                float(base_m.get("num_completed", 0.0)),
                float(target_m.get("num_completed", 0.0)),
            )
        ),
    }
    for k in (
        "top1",
        "top5",
        "top10",
        "top15",
        "top20",
        "cer",
        "char_accuracy",
        "mrr",
        "plausible_top1",
        "plausible_top5",
        "plausible_top10",
        "plausible_top15",
        "plausible_top20",
        "plausible_mrr",
        "length_compliance_top1",
        "length_compliance_top5",
        "top1_grounded_passage_rate",
        "top1_grounded_corpus_rate",
        "mean_reasoning_score",
        "mean_reasoning_alignment_score",
    ):
        delta[k] = round(float(target_m.get(k, 0.0)) - float(base_m.get(k, 0.0)), 4)
    return delta


def _resolve_case_gap_args(
    case: RagTestCase,
    gap_len_mode: Literal["dots_adaptive", "dots_strict", "gold_oracle"],
) -> tuple[int, int]:
    if gap_len_mode == "gold_oracle":
        return max(1, int(case.gap_length_gold or case.gap_length_dots or 1)), 0
    if gap_len_mode == "dots_strict":
        return max(1, int(case.gap_length_dots or 1)), 0
    return max(1, int(case.gap_length_dots or 1)), int(case.char_tolerance_hint or 0)


def _is_transient_llm_error(exc: BaseException) -> bool:
    """
    Riconosce errori transitori di rate-limit, gateway o rete idonei al retry con backoff,
    escludendo esplicitamente errori permanenti di autenticazione, refusal ToS o troncamento max_tokens.
    """
    if isinstance(exc, (LMRefusalError, LMTruncatedOutputError)):
        return False
    msg = str(exc).lower()
    if any(
        auth_marker in msg
        for auth_marker in (
            "401",
            "403",
            "unauthorized",
            "invalid credentials",
            "sufficient permissions",
            "lmrefusalerror",
            "reasoning_extraction",
            "lmtruncatedoutputerror",
        )
    ):
        return False
    return any(
        marker in msg
        for marker in (
            "429",
            "too many requests",
            "rate limit",
            "ratelimit",
            "500",
            "internal_server_error",
            "internal server error",
            "api_error",
            "502",
            "503",
            "504",
            "529",
            "overloaded",
            "bad gateway",
            "service unavailable",
            "gateway timeout",
            "temporarily unavailable",
            "timeout",
            "timed out",
            "readerror",
            "remoteprotocolerror",
            "connection error",
            "connection reset",
            "connection aborted",
        )
    )


def _is_fatal_provider_error(error_msg: str) -> bool:
    """
    Riconosce errori permanenti o di account/credito del provider (es. LMAuthError,
    LMBillingError, sospensione organizzazione, quota esaurita, richieste malformate)
    che richiedono l'arresto immediato della valutazione evitando chiamate ripetute sui casi residui.
    """
    msg = str(error_msg or "").lower()
    return any(
        marker in msg
        for marker in (
            "lmbillingerror",
            "lmautherror",
            "lminvalidrequesterror",
            "unsupportedmodelerror",
            "invalid_request_error",
            "no credits remaining",
            "insufficient_quota",
            "credit balance is too low",
            "is suspended for this organization",
            "authenticationerror",
            "invalid api key",
            "invalid x-api-key",
        )
    )


def _is_refusal_error(error_msg: str) -> bool:
    """Riconosce rifiuti di policy/safety del provider (es. `stop_reason='refusal'`, `reasoning_extraction`)."""
    msg = str(error_msg or "").lower()
    return any(
        marker in msg
        for marker in (
            "lmrefusalerror",
            "reasoning_extraction",
            "stop_reason='refusal'",
            'stop_reason="refusal"',
            "content_filter",
        )
    )


class _RunBudgetTracker:
    """
    Contatore thread-safe della spesa API cumulata nella run corrente.
    Permette di interrompere in sicurezza la sottomissione di nuovi casi al raggiungimento
    di `max_cost_usd`, preservando i record già completati nei checkpoint JSONL.
    """

    def __init__(self, max_cost_usd: float | None = None) -> None:
        self.max_cost_usd = float(max_cost_usd) if max_cost_usd is not None else None
        self.spent_usd: float = 0.0
        self.budget_stopped: bool = False
        self._lock = threading.Lock()

    def is_exceeded(self) -> bool:
        with self._lock:
            return self.max_cost_usd is not None and self.spent_usd >= self.max_cost_usd

    def add_cost(self, delta_cost: float) -> bool:
        with self._lock:
            self.spent_usd += max(0.0, float(delta_cost or 0.0))
            if self.max_cost_usd is not None and self.spent_usd >= self.max_cost_usd:
                self.budget_stopped = True
            return self.budget_stopped

    def snapshot(self) -> tuple[float, bool]:
        with self._lock:
            return round(self.spent_usd, 6), self.budget_stopped


def _make_skipped_case_record(
    case: RagTestCase,
    *,
    checkpoint: str,
    mode_name: str,
    backend: str,
    run_signature: dict[str, Any],
    error_message: str,
) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "mode": mode_name,
        "checkpoint": checkpoint,
        "difficulty": case.difficulty,
        "papyrus": case.papyrus,
        "policy": case.gap_type,
        "is_multi_word": case.is_multi_word,
        "gap_length_dots": case.gap_length_dots,
        "gap_length_gold": case.gap_length_gold,
        "motivation_tags": list(case.motivation_tags),
        "gold_targets": list(case.y),
        "alternatives": list(case.alternatives),
        "preds": [],
        "scores": [],
        "effective_backend": backend,
        "effective_model": checkpoint,
        "fallback_triggered": False,
        "latency_ms": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "lm_calls": 0,
        "cache_hits": 0,
        "gold_attested_in_corpus": False,
        "gold_attestations": [],
        "top1_attestations": [],
        "philological_reasoning": "",
        "retrieved_passages": [],
        "error": error_message,
        "run_signature": run_signature,
    }


def _run_case_for_mode(
    case: RagTestCase,
    checkpoint: str,
    mode_name: str,
    lm: dspy.BaseLM | None,
    backend: Literal["auto", "hf_api", "local", "openai_compatible", "cloud_api"],
    retriever: GreekHybridRetriever | None,
    top_k_passages: int,
    compiled_program_path: str | Path | None,
    gap_len_mode: Literal["dots_adaptive", "dots_strict", "gold_oracle"],
    use_tlg_categories: bool,
    allow_local_fallback: bool | None,
    K: int,
    run_signature: dict[str, Any],
    max_transient_retries: int = 0,
    retry_base_delay: float = 5.0,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    icl_bank: GreekIclExampleBank | None = None,
    icl_demos: int = 0,
    prompt_profile: PromptProfile = "default",
    request_delay: float = 0.0,
    use_cache: bool | None = None,
) -> dict[str, Any]:
    """Esegue una singola predizione RAG/No-RAG su un `RagTestCase` restituendo il record serializzabile."""
    n_chars, char_tol = _resolve_case_gap_args(case, gap_len_mode)
    is_rag = not mode_name.startswith("no_rag")

    selected_demos: list[dict[str, Any]] | None = None
    selected_demo_ids: list[str] = []
    if icl_bank is not None and icl_demos > 0:
        q_ctx = case.x
        try:
            meta = extract_lacuna_metadata(case.x, n_chars=n_chars, char_tolerance=char_tol)
            q_ctx = str(meta.get("context_with_gap") or case.x)
            w_pref_q = str(meta.get("word_prefix") or "")
            w_suff_q = str(meta.get("word_suffix") or "")
            min_c_q = int(meta["min_chars"])
            max_c_q = int(meta["max_chars"])
        except Exception:
            w_pref_q, w_suff_q = "", ""
            min_c_q = max(1, n_chars - char_tol)
            max_c_q = max(min_c_q, n_chars + char_tol)

        selected_demos, selected_demo_ids = icl_bank.select_demos(
            query_text=q_ctx,
            min_chars=min_c_q,
            max_chars=max_c_q,
            word_prefix=w_pref_q,
            word_suffix=w_suff_q,
            text_categories=case.text_categories if use_tlg_categories else None,
            k_demos=icl_demos,
            with_rag=is_rag,
            exclude_case_ids={case.case_id},
            exclude_papyrus_location=(case.papyrus, case.location),
        )

    kwargs: dict[str, Any] = {
        "text": case.x,
        "checkpoint": checkpoint,
        "lm": lm,
        "backend": backend,
        "retriever": retriever if is_rag else None,
        "use_default_retriever": bool(is_rag and (retriever is not None or top_k_passages > 0)),
        "top_k_passages": top_k_passages if is_rag else 0,
        "compiled_program_path": (
            compiled_program_path
            if (compiled_program_path is not None and (mode_name == "with_rag_compiled" or is_rag))
            else None
        ),
        "n_chars": n_chars,
        "char_tolerance": char_tol,
        "K": K,
        "exclude_query_overlap": True,
        "return_details": True,
        "allow_local_fallback": allow_local_fallback,
        "enable_lexicon_calibration": True if is_rag else False,
    }
    if use_tlg_categories and case.text_categories:
        kwargs["text_categories"] = case.text_categories
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if selected_demos is not None:
        kwargs["demos"] = selected_demos
    # Sui modelli cloud di frontiera passa sempre `prompt_profile` per consentire override espliciti
    # di `'default'` rispetto al default automatico `'infilling_only'` in `fill_mask_rag`.
    if prompt_profile != "default" or is_frontier_execution(checkpoint, backend):
        kwargs["prompt_profile"] = prompt_profile
    if use_cache is not None:
        kwargs["use_cache"] = bool(use_cache)

    t0 = time.perf_counter()
    last_exc: Exception | None = None
    burned_totals: dict[str, float | int] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "lm_calls": 0,
        "cache_hits": 0,
    }
    for attempt in range(max(0, int(max_transient_retries)) + 1):
        t0 = time.perf_counter()
        try:
            out = fill_mask_rag(**kwargs)
            if isinstance(out, tuple) and len(out) == 2:
                preds_raw, details = out
            else:
                preds_raw, details = out, {}

            preds_list = [str(c) for c, _ in (preds_raw or [])]
            scores_list = [round(float(s), 6) for _, s in (preds_raw or [])]
            w_pref = str(details.get("word_prefix") or "")
            w_suff = str(details.get("word_suffix") or "")
            retrieved_passages = list(details.get("retrieved_passages") or [])
            usage = details.get("usage") or {}

            in_tok = int(usage.get("input_tokens", 0) or 0) + int(burned_totals["input_tokens"])
            out_tok = int(usage.get("output_tokens", 0) or 0) + int(burned_totals["output_tokens"])
            tot_tok = int(usage.get("total_tokens", 0) or 0) + int(burned_totals["total_tokens"])
            tot_cost = round(float(usage.get("cost_usd", 0.0) or 0.0) + float(burned_totals["cost_usd"]), 6)
            tot_calls = int(usage.get("lm_calls", 0) or 0) + int(burned_totals["lm_calls"])
            tot_hits = int(usage.get("cache_hits", 0) or 0) + int(burned_totals["cache_hits"])

            if request_delay > 0 and tot_calls > tot_hits:
                time.sleep(float(request_delay))

            # Non persistire/validare come completati i record con preds=[] nonostante error=None
            case_error: str | None = None
            if not preds_list:
                case_error = "EmptyCandidatesError: il modello non ha restituito alcun candidato valido"

            # Verifica copertura lessicale del gold nell'indice RAG (solo se retriever disponibile)
            gold_atts: list[dict[str, Any]] = []
            if retriever is not None and case.y:
                gold_atts = resolve_candidate_attestations(
                    supplement=_strict_norm(case.y[0]),
                    word_prefix=w_pref,
                    word_suffix=w_suff,
                    retrieved_passages=retrieved_passages,
                    retriever=retriever,
                    max_attestations=3,
                )

            cand_atts_map = details.get("candidate_attestations") or {}
            top1_atts = cand_atts_map.get(preds_list[0], []) if preds_list else []
            raw_cand_rats = (
                details.get("raw_candidate_rationales")
                or details.get("candidate_rationales")
                or {}
            )
            top_candidate_rationales = [str(raw_cand_rats.get(p, "") or "") for p in preds_list[:5]]

            return {
                "case_id": case.case_id,
                "mode": mode_name,
                "checkpoint": checkpoint,
                "difficulty": case.difficulty,
                "papyrus": case.papyrus,
                "policy": case.gap_type,
                "is_multi_word": case.is_multi_word,
                "gap_length_dots": case.gap_length_dots,
                "gap_length_gold": case.gap_length_gold,
                "motivation_tags": list(case.motivation_tags),
                "gold_targets": list(case.y),
                "alternatives": list(case.alternatives),
                "preds": preds_list,
                "scores": scores_list,
                "uncalibrated_candidates": list(details.get("uncalibrated_candidates") or []),
                "icl_demo_ids": selected_demo_ids,
                "effective_backend": details.get("effective_backend", backend),
                "effective_model": details.get("effective_model", checkpoint),
                "fallback_triggered": bool(details.get("fallback_triggered", False)),
                "latency_ms": float(details.get("latency_ms", round((time.perf_counter() - t0) * 1000.0, 2))),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": tot_tok,
                "cost_usd": tot_cost,
                "lm_calls": tot_calls,
                "cache_hits": tot_hits,
                "gold_attested_in_corpus": bool(gold_atts),
                "gold_attestations": gold_atts,
                "top1_attestations": top1_atts,
                "philological_reasoning": str(details.get("philological_reasoning") or ""),
                "raw_llm_reasoning": str(
                    details.get("raw_llm_reasoning")
                    if details.get("raw_llm_reasoning") is not None
                    else (details.get("philological_reasoning") or "")
                ),
                "top_candidate_rationales": top_candidate_rationales,
                "retrieved_passages": retrieved_passages,
                "error": case_error,
                "run_signature": run_signature,
            }
        except Exception as exc:
            last_exc = exc
            u_sum = getattr(exc, "_gs_usage_summary", None) or getattr(exc, "usage", None)
            if isinstance(u_sum, dict):
                b_in = int(u_sum.get("input_tokens") or u_sum.get("prompt_tokens") or 0)
                b_out = int(u_sum.get("output_tokens") or u_sum.get("completion_tokens") or 0)
                burned_totals["input_tokens"] = int(burned_totals["input_tokens"]) + b_in
                burned_totals["output_tokens"] = int(burned_totals["output_tokens"]) + b_out
                burned_totals["total_tokens"] = int(burned_totals["total_tokens"]) + int(
                    u_sum.get("total_tokens") or (b_in + b_out)
                )
                burned_totals["cost_usd"] = float(burned_totals["cost_usd"]) + float(u_sum.get("cost_usd") or 0.0)
                burned_totals["lm_calls"] = int(burned_totals["lm_calls"]) + int(u_sum.get("lm_calls") or 0)
                burned_totals["cache_hits"] = int(burned_totals["cache_hits"]) + int(u_sum.get("cache_hits") or 0)
            if attempt < max(0, int(max_transient_retries)) and _is_transient_llm_error(exc):
                # Backoff esponenziale con jitter per assorbire rate-limit 429/503 durante il fan-out parallelo
                jitter = random.uniform(0.0, 1.5) if retry_base_delay > 0 else 0.0
                delay = (retry_base_delay * (2**attempt)) + jitter
                if delay > 0:
                    time.sleep(delay)
                continue
            break

    if request_delay > 0 and int(burned_totals["lm_calls"]) > int(burned_totals["cache_hits"]):
        time.sleep(float(request_delay))

    exc_msg = f"{type(last_exc).__name__}: {last_exc}" if last_exc is not None else "UnknownError"
    return {
        "case_id": case.case_id,
        "mode": mode_name,
        "checkpoint": checkpoint,
        "difficulty": case.difficulty,
        "papyrus": case.papyrus,
        "policy": case.gap_type,
        "is_multi_word": case.is_multi_word,
        "gap_length_dots": case.gap_length_dots,
        "gap_length_gold": case.gap_length_gold,
        "motivation_tags": list(case.motivation_tags),
        "gold_targets": list(case.y),
        "alternatives": list(case.alternatives),
        "preds": [],
        "scores": [],
        "effective_backend": backend,
        "effective_model": checkpoint,
        "fallback_triggered": False,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "input_tokens": int(burned_totals["input_tokens"]),
        "output_tokens": int(burned_totals["output_tokens"]),
        "total_tokens": int(burned_totals["total_tokens"]),
        "cost_usd": round(float(burned_totals["cost_usd"]), 6),
        "lm_calls": int(burned_totals["lm_calls"]),
        "cache_hits": int(burned_totals["cache_hits"]),
        "gold_attested_in_corpus": False,
        "gold_attestations": [],
        "top1_attestations": [],
        "philological_reasoning": "",
        "retrieved_passages": [],
        "error": exc_msg,
        "run_signature": run_signature,
    }


def _aggregate_mode_stratifications(
    records: list[dict[str, Any]],
    case_map: dict[str, RagTestCase] | None = None,
    gap_len_mode: Literal["dots_adaptive", "dots_strict", "gold_oracle"] = "dots_adaptive",
) -> dict[str, Any]:
    """Calcola metriche aggregate e stratificate per un singolo `(modello, modo)`."""
    by_policy: dict[str, dict[str, float]] = {
        "overall": _compute_rag_test_bucket_metrics(records, case_map=case_map, gap_len_mode=gap_len_mode)
    }
    for pol in ("default", "word", "suffix"):
        sub = [r for r in records if r.get("policy") == pol]
        if sub:
            by_policy[pol] = _compute_rag_test_bucket_metrics(sub, case_map=case_map, gap_len_mode=gap_len_mode)

    by_difficulty: dict[str, dict[str, float]] = {}
    for diff_val in (1, 2, 3):
        sub = [r for r in records if r.get("difficulty") == diff_val]
        if sub:
            by_difficulty[str(diff_val)] = _compute_rag_test_bucket_metrics(
                sub, case_map=case_map, gap_len_mode=gap_len_mode
            )

    by_word_structure: dict[str, dict[str, float]] = {}
    for key, flag in (("single_word", False), ("multi_word", True)):
        sub = [r for r in records if bool(r.get("is_multi_word")) is flag]
        if sub:
            by_word_structure[key] = _compute_rag_test_bucket_metrics(
                sub, case_map=case_map, gap_len_mode=gap_len_mode
            )

    by_gap_length: dict[str, dict[str, float]] = {}
    le6 = [r for r in records if int(r.get("gap_length_gold") or 0) <= 6]
    gt6 = [r for r in records if int(r.get("gap_length_gold") or 0) > 6]
    if le6:
        by_gap_length["gap_le_6"] = _compute_rag_test_bucket_metrics(
            le6, case_map=case_map, gap_len_mode=gap_len_mode
        )
    if gt6:
        by_gap_length["gap_gt_6"] = _compute_rag_test_bucket_metrics(
            gt6, case_map=case_map, gap_len_mode=gap_len_mode
        )

    by_papyrus: dict[str, dict[str, float]] = {}
    for pap in sorted({str(r.get("papyrus") or "PHerc.") for r in records}):
        sub = [r for r in records if str(r.get("papyrus") or "PHerc.") == pap]
        by_papyrus[pap] = _compute_rag_test_bucket_metrics(
            sub, case_map=case_map, gap_len_mode=gap_len_mode
        )

    by_motivation: dict[str, dict[str, float]] = {}
    for tag in ("spazio", "grammatica", "sintassi", "paleografia", "attestazioni", "contesto"):
        sub = [r for r in records if tag in (r.get("motivation_tags") or [])]
        if sub:
            by_motivation[tag] = _compute_rag_test_bucket_metrics(
                sub, case_map=case_map, gap_len_mode=gap_len_mode
            )

    return {
        "overall": by_policy["overall"],
        "by_policy": by_policy,
        "by_difficulty": by_difficulty,
        "by_word_structure": by_word_structure,
        "by_gap_length": by_gap_length,
        "by_papyrus": by_papyrus,
        "by_motivation": by_motivation,
    }


def _resolve_eval_icl_encoder(
    *,
    icl_bank: GreekIclExampleBank | None,
    icl_encoder: IclEncoderMode,
    retriever: GreekHybridRetriever | None,
    train_cases: Sequence[RagTestCase] | None,
    top_k_passages: int,
    embedder_checkpoint: str = RAG_DEFAULT_EMBEDDER,
) -> str:
    """
    Risolve in modo deterministico il descrittore dell'encoder ICL per `run_signature`,
    mantenendo la stessa firma anche in modalità `--recompute-only` senza `icl_bank`.
    """
    if icl_bank is not None:
        return icl_bank.encoder_descriptor
    if icl_encoder == "char_3gram":
        return "char_3gram"
    if retriever is not None:
        emb_fn, resolved_ckpt = _resolve_retriever_embedder(retriever)
        has_dense = emb_fn is not None
        ckpt = resolved_ckpt or getattr(retriever, "embedder_checkpoint", None) or embedder_checkpoint
    else:
        has_dense = int(top_k_passages) > 0
        ckpt = embedder_checkpoint
    n_eligible = sum(
        1 for c in (train_cases or ()) if c.x and c.y and (c.gold_reasoning or "").strip()
    )
    _, descriptor = resolve_icl_encoder_descriptor(
        encoder_mode=icl_encoder,
        has_dense_embedder=has_dense,
        num_exemplars=n_eligible,
        min_exemplars_for_centering=MIN_EXEMPLARS_FOR_CENTERING,
        embedder_checkpoint=ckpt,
    )
    return descriptor


def evaluate_model_on_rag_test_cases(
    cases: Sequence[RagTestCase],
    checkpoint: str = RAG_DEFAULT_LM,
    lm: dspy.BaseLM | None = None,
    backend: Literal["auto", "hf_api", "local", "openai_compatible", "cloud_api"] = RAG_DEFAULT_BACKEND,
    retriever: GreekHybridRetriever | None = None,
    top_k_passages: int = RAG_TOP_K_PASSAGES,
    compiled_program_path: str | Path | None = None,
    gap_len_mode: Literal["dots_adaptive", "dots_strict", "gold_oracle"] = "dots_adaptive",
    use_tlg_categories: bool = True,
    allow_local_fallback: bool | None = None,
    K: int = 20,
    checkpoint_dir: str | Path | None = None,
    resume: bool = True,
    workers: int = 1,
    max_transient_retries: int | None = None,
    retry_base_delay: float = 5.0,
    recompute_only: bool = False,
    include_no_rag: bool = True,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    max_cost_usd: float | None = None,
    budget_tracker: _RunBudgetTracker | None = None,
    icl_bank: GreekIclExampleBank | None = None,
    icl_demos: int = 0,
    icl_encoder_descriptor: str | None = None,
    ablate_zero_shot: bool = False,
    include_lexicon_ablation: bool = False,
    manifest_sha256: str | None = None,
    icl_bank_sha256: str | None = None,
    prompt_profile: PromptProfile | None = None,
    generate_cot: bool | None = None,
    max_consecutive_refusals: int = 2,
    max_total_refusals: int = 3,
    request_delay: float = 0.0,
    use_cache: bool | None = None,
) -> dict[str, Any]:
    """
    Valuta un singolo modello su `RagTestCase` confrontando `no_rag` vs `with_rag`
    (e opzionalmente `with_rag_compiled` o l'ablation 2x2 `{0-shot, ICL}`), con checkpointing
    JSONL incrementale e scomposizione offline `+TLG Lexicon` (`no_rag_lexicon`).
    Supporta esecuzione parallela tramite thread pool per modelli LLM remoti,
    tracciamento token/costi e stop sicuro su `--max-cost-usd`.
    """
    is_local_model = is_local_neuro_lexical_checkpoint(checkpoint) or backend == "local"
    requested_workers = max(1, int(workers))
    # I modelli locali (BERT / Ithaca) condividono GPU/VRAM in-process: forziamo 1 worker per evitare contesa
    effective_workers = 1 if is_local_model else requested_workers
    if requested_workers > 1 and effective_workers == 1:
        print(f"[{checkpoint}] workers forzato a 1 per modello locale/BERT")

    eff_icl_demos = 0 if is_local_model else max(0, int(icl_demos))
    is_frontier = is_frontier_execution(checkpoint, backend)
    eff_prompt_profile = resolve_prompt_profile(
        prompt_profile,
        generate_cot,
        is_frontier=is_frontier,
    )
    eff_reasoning_effort = resolve_frontier_reasoning_effort(
        checkpoint=checkpoint,
        backend=backend,
        reasoning_effort=reasoning_effort,
    )
    # In valutazione disabilitiamo di default la cache DSPy (a meno di override esplicito o RAG_DSPY_CACHE=true)
    # per prevenire il replay di refusal/troncamenti cached e non alterare latenze/costi, mantenendo
    # invariata `run_sig` così i checkpoint JSONL esistenti restano riutilizzabili.
    eff_use_cache = resolve_dspy_cache_enabled(use_cache, default=False)

    eff_retries = (
        (0 if is_local_model else 2)
        if max_transient_retries is None
        else max(0, int(max_transient_retries))
    )
    eff_budget_tracker = (
        budget_tracker
        if budget_tracker is not None
        else (_RunBudgetTracker(max_cost_usd) if max_cost_usd is not None else None)
    )

    modes: list[tuple[str, str | Path | None, int]] = []
    if include_no_rag:
        modes.append(("no_rag", None, eff_icl_demos))
    modes.append(("with_rag", None, eff_icl_demos))
    if ablate_zero_shot and not is_local_model and eff_icl_demos > 0:
        if include_no_rag:
            modes.append(("no_rag_zeroshot", None, 0))
        modes.append(("with_rag_zeroshot", None, 0))
    if compiled_program_path and not is_local_neuro_lexical_checkpoint(checkpoint):
        c_path = Path(compiled_program_path)
        if c_path.is_file():
            modes.append(("with_rag_compiled", c_path, 0))

    records_by_mode: dict[str, list[dict[str, Any]]] = {}
    fatal_provider_error: str | None = None
    # Contatore cumulativo per modello (condiviso tra no_rag e with_rag) per bloccare refusal intermittenti
    total_refusals = 0
    for mode_name, comp_path, mode_icl_demos in modes:
        is_rag_mode = not mode_name.startswith("no_rag")
        run_sig: dict[str, Any] = {
            "checkpoint": checkpoint,
            "mode": mode_name,
            "gap_len_mode": gap_len_mode,
            "use_tlg_categories": bool(use_tlg_categories),
            "top_k_passages": top_k_passages if is_rag_mode else 0,
            "compiled_path": str(comp_path) if comp_path else None,
        }
        # Marca esplicitamente il protocollo puramente parametrico per evitare il riuso di vecchi checkpoint
        if not is_rag_mode:
            run_sig["no_rag_protocol"] = "pure_parametric_v2"
        if manifest_sha256:
            run_sig["manifest_sha256"] = manifest_sha256
        eff_icl_encoder_desc = (
            (icl_encoder_descriptor or (icl_bank.encoder_descriptor if icl_bank is not None else None))
            if mode_icl_demos > 0
            else None
        )
        if mode_icl_demos > 0:
            run_sig["icl_demos"] = mode_icl_demos
            if eff_icl_encoder_desc:
                run_sig["icl_encoder"] = eff_icl_encoder_desc
            if icl_bank_sha256:
                run_sig["icl_bank_sha256"] = icl_bank_sha256
        # Aggiunge i parametri cloud solo se esplicitati (o risolti di default sui frontier)
        if eff_reasoning_effort is not None:
            run_sig["reasoning_effort"] = eff_reasoning_effort
        if max_tokens is not None:
            run_sig["max_tokens"] = int(max_tokens)
        if eff_prompt_profile != "default":
            run_sig["prompt_profile"] = eff_prompt_profile
        ckpt_path = (
            _checkpoint_file_path(checkpoint_dir, checkpoint, mode_name)
            if checkpoint_dir is not None
            else None
        )
        cached = (
            _load_checkpoint_records(ckpt_path, run_sig)
            if (ckpt_path is not None and resume)
            else {}
        )

        results_by_id: dict[str, dict[str, Any]] = {
            case.case_id: cached[case.case_id]
            for case in cases
            if case.case_id in cached
        }
        pending_cases = [case for case in cases if case.case_id not in results_by_id]

        if not pending_cases:
            print(
                f"[{checkpoint} | {mode_name}] {len(cases)}/{len(cases)} casi completati "
                f"(cache hit: {len(cached)})"
            )
        elif recompute_only:
            # In modalità ricalcolo offline non invochiamo mai il modello sui casi eventualmente mancanti
            for case in pending_cases:
                results_by_id[case.case_id] = _make_skipped_case_record(
                    case,
                    checkpoint=checkpoint,
                    mode_name=mode_name,
                    backend=backend,
                    run_signature=run_sig,
                    error_message="Skipped (recompute_only: assente nel checkpoint)",
                )
            print(
                f"[{checkpoint} | {mode_name}] ricalcolo offline: {len(cached)}/{len(cases)} "
                f"casi caricati da checkpoint ({len(pending_cases)} assenti)"
            )
        elif fatal_provider_error is not None:
            print(
                f"[{checkpoint} | {mode_name}] Errore fatale provider già attivo "
                f"({fatal_provider_error}): salto {len(pending_cases)} casi residui con resume."
            )
        elif effective_workers <= 1 or len(pending_cases) <= 1:
            consecutive_refusals = 0
            for case in pending_cases:
                if fatal_provider_error is not None:
                    break
                if eff_budget_tracker is not None and eff_budget_tracker.is_exceeded():
                    spent, _ = eff_budget_tracker.snapshot()
                    print(
                        f"[{checkpoint} | {mode_name}] Cap budget raggiunto "
                        f"(${spent:.4f} >= ${eff_budget_tracker.max_cost_usd:.4f}): arresto sicuro con resume."
                    )
                    break
                rec = _run_case_for_mode(
                    case=case,
                    checkpoint=checkpoint,
                    mode_name=mode_name,
                    lm=lm,
                    backend=backend,
                    retriever=retriever,
                    top_k_passages=top_k_passages,
                    compiled_program_path=comp_path,
                    gap_len_mode=gap_len_mode,
                    use_tlg_categories=use_tlg_categories,
                    allow_local_fallback=allow_local_fallback,
                    K=K,
                    run_signature=run_sig,
                    max_transient_retries=eff_retries,
                    retry_base_delay=retry_base_delay,
                    reasoning_effort=eff_reasoning_effort,
                    max_tokens=max_tokens,
                    icl_bank=icl_bank,
                    icl_demos=mode_icl_demos,
                    prompt_profile=eff_prompt_profile,
                    request_delay=request_delay,
                    use_cache=eff_use_cache,
                )
                results_by_id[case.case_id] = rec
                # Contabilizza sempre la spesa reale, incluse eventuali chiamate fallite o rifiutate
                if eff_budget_tracker is not None and float(rec.get("cost_usd", 0.0) or 0.0) > 0.0:
                    eff_budget_tracker.add_cost(rec.get("cost_usd", 0.0))
                if not rec.get("error") and rec.get("preds"):
                    consecutive_refusals = 0
                    if ckpt_path is not None:
                        _append_checkpoint_record(ckpt_path, rec)
                else:
                    err_str = str(rec.get("error") or "")
                    if _is_fatal_provider_error(err_str):
                        fatal_provider_error = err_str.splitlines()[0][:240]
                        print(
                            f"[{checkpoint} | {mode_name}] Errore fatale provider rilevato "
                            f"({fatal_provider_error}): arresto anticipato sicuro con resume."
                        )
                        break
                    if _is_refusal_error(err_str):
                        consecutive_refusals += 1
                        total_refusals += 1
                        if max_consecutive_refusals > 0 and consecutive_refusals >= max_consecutive_refusals:
                            fatal_provider_error = (
                                f"Refusal circuit-breaker ({consecutive_refusals} consecutive refusals): "
                                f"{err_str.splitlines()[0][:180]}"
                            )
                        elif max_total_refusals > 0 and total_refusals >= max_total_refusals:
                            fatal_provider_error = (
                                f"Refusal circuit-breaker ({total_refusals} total refusals): "
                                f"{err_str.splitlines()[0][:180]}"
                            )
                        if fatal_provider_error is not None:
                            print(
                                f"[{checkpoint} | {mode_name}] {fatal_provider_error} — "
                                "arresto anticipato sicuro per evitare sospensioni/spreco budget."
                            )
                            break
                done_total = len(results_by_id)
                if done_total % 25 == 0 or done_total == len(cases):
                    print(
                        f"[{checkpoint} | {mode_name}] {done_total}/{len(cases)} casi completati"
                        + (f" (cache hit: {len(cached)})" if cached else "")
                    )
        else:
            ckpt_lock = threading.Lock()
            t_mode_start = time.perf_counter()
            new_done = 0
            new_errors = 0
            consecutive_refusals = 0
            print(
                f"[{checkpoint} | {mode_name}] avvio {len(pending_cases)} casi "
                f"con workers={effective_workers} (cache hit: {len(cached)})"
            )
            pending_iter = iter(pending_cases)
            with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                in_flight: dict[Any, RagTestCase] = {}

                def _submit_next() -> bool:
                    with ckpt_lock:
                        if fatal_provider_error is not None:
                            return False
                    if eff_budget_tracker is not None and eff_budget_tracker.is_exceeded():
                        return False
                    try:
                        nxt = next(pending_iter)
                    except StopIteration:
                        return False
                    fut = executor.submit(
                        _run_case_for_mode,
                        case=nxt,
                        checkpoint=checkpoint,
                        mode_name=mode_name,
                        lm=lm,
                        backend=backend,
                        retriever=retriever,
                        top_k_passages=top_k_passages,
                        compiled_program_path=comp_path,
                        gap_len_mode=gap_len_mode,
                        use_tlg_categories=use_tlg_categories,
                        allow_local_fallback=allow_local_fallback,
                        K=K,
                        run_signature=run_sig,
                        max_transient_retries=eff_retries,
                        retry_base_delay=retry_base_delay,
                        reasoning_effort=eff_reasoning_effort,
                        max_tokens=max_tokens,
                        icl_bank=icl_bank,
                        icl_demos=mode_icl_demos,
                        prompt_profile=eff_prompt_profile,
                        request_delay=request_delay,
                        use_cache=eff_use_cache,
                    )
                    in_flight[fut] = nxt
                    return True

                # Finestra scorrevole limitata a `effective_workers` per fermare subito il fan-out al cap di spesa
                for _ in range(effective_workers):
                    if not _submit_next():
                        break

                while in_flight:
                    done_futs, _ = wait(set(in_flight.keys()), return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        case = in_flight.pop(fut)
                        rec = fut.result()
                        with ckpt_lock:
                            results_by_id[case.case_id] = rec
                            new_done += 1
                            if eff_budget_tracker is not None and float(rec.get("cost_usd", 0.0) or 0.0) > 0.0:
                                eff_budget_tracker.add_cost(rec.get("cost_usd", 0.0))
                            if rec.get("error") or not rec.get("preds"):
                                new_errors += 1
                                err_str = str(rec.get("error") or "")
                                if fatal_provider_error is None and _is_fatal_provider_error(err_str):
                                    fatal_provider_error = err_str.splitlines()[0][:240]
                                    print(
                                        f"[{checkpoint} | {mode_name}] Errore fatale provider rilevato "
                                        f"({fatal_provider_error}): arresto anticipato sicuro con resume."
                                    )
                                elif fatal_provider_error is None and _is_refusal_error(err_str):
                                    consecutive_refusals += 1
                                    total_refusals += 1
                                    if max_consecutive_refusals > 0 and consecutive_refusals >= max_consecutive_refusals:
                                        fatal_provider_error = (
                                            f"Refusal circuit-breaker ({consecutive_refusals} consecutive refusals): "
                                            f"{err_str.splitlines()[0][:180]}"
                                        )
                                    elif max_total_refusals > 0 and total_refusals >= max_total_refusals:
                                        fatal_provider_error = (
                                            f"Refusal circuit-breaker ({total_refusals} total refusals): "
                                            f"{err_str.splitlines()[0][:180]}"
                                        )
                                    if fatal_provider_error is not None:
                                        print(
                                            f"[{checkpoint} | {mode_name}] {fatal_provider_error} — "
                                            "arresto anticipato sicuro per evitare sospensioni/spreco budget."
                                        )
                            else:
                                consecutive_refusals = 0
                                if ckpt_path is not None:
                                    _append_checkpoint_record(ckpt_path, rec)
                            done_total = len(results_by_id)
                            if done_total % 25 == 0 or done_total == len(cases):
                                elapsed = max(1e-6, time.perf_counter() - t_mode_start)
                                remaining = max(0, len(pending_cases) - new_done)
                                eta_s = (elapsed / new_done) * remaining
                                print(
                                    f"[{checkpoint} | {mode_name}] {done_total}/{len(cases)} casi completati "
                                    f"(workers={effective_workers}, cache hit: {len(cached)}, "
                                    f"errori: {new_errors}, ETA: {eta_s / 60.0:.1f}m)"
                                )
                        _submit_next()

            if eff_budget_tracker is not None and eff_budget_tracker.is_exceeded():
                spent, _ = eff_budget_tracker.snapshot()
                print(
                    f"[{checkpoint} | {mode_name}] Cap budget raggiunto "
                    f"(${spent:.4f} >= ${eff_budget_tracker.max_cost_usd:.4f}): arresto sicuro con resume."
                )

        # Marca eventuali casi non eseguiti (budget cap o errore fatale provider) senza salvarli nel checkpoint JSONL
        skip_reason = (
            f"Skipped (provider_fatal: {fatal_provider_error})"
            if fatal_provider_error is not None
            else "Skipped (budget cap reached: --max-cost-usd)"
        )
        for case in cases:
            if case.case_id not in results_by_id:
                results_by_id[case.case_id] = _make_skipped_case_record(
                    case,
                    checkpoint=checkpoint,
                    mode_name=mode_name,
                    backend=backend,
                    run_signature=run_sig,
                    error_message=skip_reason,
                )

        # Ricostruisce i record nell'ordine deterministico originale di `cases`
        records_by_mode[mode_name] = [results_by_id[case.case_id] for case in cases]

    case_map = {case.case_id: case for case in cases}
    all_case_ids = {case.case_id for case in cases}

    # Ablation offline a costo zero: scompone No-RAG parametrico -> +TLG Lexicon -> +Full RAG
    if include_lexicon_ablation and "no_rag" in records_by_mode:
        records_by_mode["no_rag_lexicon"] = recompute_lexicon_ablation_records(
            records_by_mode["no_rag"],
            case_map=case_map,
            K=K,
        )

    # Determina i casi attestati nel corpus e quelli effettivamente portati in Top-K dal retriever
    attested_ids = {
        r["case_id"]
        for r in records_by_mode.get("with_rag", [])
        if r.get("gold_attested_in_corpus")
    }
    in_top_k_ids = {
        r["case_id"]
        for r in records_by_mode.get("with_rag", [])
        if any(
            str(a.get("source_type", "")) == "retrieved_passage"
            for a in (r.get("gold_attestations") or [])
        )
    }
    in_corpus_only_ids = attested_ids - in_top_k_ids
    unattested_ids = all_case_ids - attested_ids

    mode_summaries = {
        mode_name: _aggregate_mode_stratifications(
            recs,
            case_map=case_map,
            gap_len_mode=gap_len_mode,
        )
        for mode_name, recs in records_by_mode.items()
    }

    # Analisi attestati vs non attestati nel corpus RAG (retrocompatibile a 2 fasce)
    has_no_rag = "no_rag" in records_by_mode
    att_analysis: dict[str, Any] = {
        "gold_attested_count": len(attested_ids),
        "gold_attested_rate": round((len(attested_ids) / len(cases)) * 100.0, 2) if cases else 0.0,
    }
    for att_key, cond in (("attested", True), ("unattested", False)):
        with_sub = [r for r in records_by_mode["with_rag"] if (r["case_id"] in attested_ids) is cond]
        m_with = _compute_rag_test_bucket_metrics(with_sub, case_map=case_map, gap_len_mode=gap_len_mode)
        if has_no_rag:
            no_sub = [r for r in records_by_mode["no_rag"] if (r["case_id"] in attested_ids) is cond]
            m_no = _compute_rag_test_bucket_metrics(no_sub, case_map=case_map, gap_len_mode=gap_len_mode)
            att_analysis[att_key] = {
                "no_rag": m_no,
                "with_rag": m_with,
                "delta": _compute_extended_delta(m_no, m_with),
            }
        else:
            att_analysis[att_key] = {"with_rag": m_with}

    # Matrice di attribuzione a 3 fasce disgiunte: separa utilizzo dei Top-K passi dal boost di indice globale
    retrieval_attribution: dict[str, Any] = {
        "in_top_k_passages_count": len(in_top_k_ids),
        "in_top_k_passages_rate": round((len(in_top_k_ids) / len(cases)) * 100.0, 2) if cases else 0.0,
        "in_corpus_only_count": len(in_corpus_only_ids),
        "in_corpus_only_rate": round((len(in_corpus_only_ids) / len(cases)) * 100.0, 2) if cases else 0.0,
        "unattested_count": len(unattested_ids),
        "unattested_rate": round((len(unattested_ids) / len(cases)) * 100.0, 2) if cases else 0.0,
    }
    for tier_key, id_set in (
        ("in_top_k_passages", in_top_k_ids),
        ("in_corpus_only", in_corpus_only_ids),
        ("unattested", unattested_ids),
    ):
        with_sub = [r for r in records_by_mode["with_rag"] if r["case_id"] in id_set]
        m_with = _compute_rag_test_bucket_metrics(with_sub, case_map=case_map, gap_len_mode=gap_len_mode)
        if has_no_rag:
            no_sub = [r for r in records_by_mode["no_rag"] if r["case_id"] in id_set]
            m_no = _compute_rag_test_bucket_metrics(no_sub, case_map=case_map, gap_len_mode=gap_len_mode)
            retrieval_attribution[tier_key] = {
                "no_rag": m_no,
                "with_rag": m_with,
                "delta": _compute_extended_delta(m_no, m_with),
            }
        else:
            retrieval_attribution[tier_key] = {"with_rag": m_with}

    # Test di significatività accoppiati (McNemar esatto + Bootstrap CI 95%)
    statistical_analysis: dict[str, Any] = {}
    if has_no_rag:
        statistical_analysis["no_rag_vs_with_rag"] = compute_paired_statistical_analysis(
            records_by_mode["no_rag"],
            records_by_mode["with_rag"],
        )
    if "no_rag_lexicon" in records_by_mode and has_no_rag:
        statistical_analysis["no_rag_vs_lexicon"] = compute_paired_statistical_analysis(
            records_by_mode["no_rag"],
            records_by_mode["no_rag_lexicon"],
        )
        statistical_analysis["lexicon_vs_with_rag"] = compute_paired_statistical_analysis(
            records_by_mode["no_rag_lexicon"],
            records_by_mode["with_rag"],
        )
    if "no_rag_zeroshot" in records_by_mode and "with_rag_zeroshot" in records_by_mode:
        statistical_analysis["zeroshot_no_rag_vs_with_rag"] = compute_paired_statistical_analysis(
            records_by_mode["no_rag_zeroshot"],
            records_by_mode["with_rag_zeroshot"],
        )
    if "no_rag_zeroshot" in records_by_mode and has_no_rag:
        statistical_analysis["icl_gain_no_rag"] = compute_paired_statistical_analysis(
            records_by_mode["no_rag_zeroshot"],
            records_by_mode["no_rag"],
        )
    if "with_rag_zeroshot" in records_by_mode:
        statistical_analysis["icl_gain_with_rag"] = compute_paired_statistical_analysis(
            records_by_mode["with_rag_zeroshot"],
            records_by_mode["with_rag"],
        )
    if "with_rag_compiled" in records_by_mode:
        statistical_analysis["with_rag_vs_compiled"] = compute_paired_statistical_analysis(
            records_by_mode["with_rag"],
            records_by_mode["with_rag_compiled"],
        )

    delta_lexicon: dict[str, Any] | None = None
    if "no_rag_lexicon" in mode_summaries and has_no_rag:
        delta_lexicon = {
            "no_rag_to_lexicon": _compute_extended_delta(
                mode_summaries["no_rag"]["overall"],
                mode_summaries["no_rag_lexicon"]["overall"],
            ),
            "lexicon_to_with_rag": _compute_extended_delta(
                mode_summaries["no_rag_lexicon"]["overall"],
                mode_summaries["with_rag"]["overall"],
            ),
        }

    delta_2x2: dict[str, Any] | None = None
    if "no_rag_zeroshot" in mode_summaries and "with_rag_zeroshot" in mode_summaries and has_no_rag:
        d_zs = _compute_extended_delta(
            mode_summaries["no_rag_zeroshot"]["overall"],
            mode_summaries["with_rag_zeroshot"]["overall"],
        )
        d_icl = _compute_extended_delta(
            mode_summaries["no_rag"]["overall"],
            mode_summaries["with_rag"]["overall"],
        )
        delta_2x2 = {
            "zeroshot_rag_delta": d_zs,
            "icl_rag_delta": d_icl,
            "icl_gain_no_rag": _compute_extended_delta(
                mode_summaries["no_rag_zeroshot"]["overall"],
                mode_summaries["no_rag"]["overall"],
            ),
            "icl_gain_with_rag": _compute_extended_delta(
                mode_summaries["with_rag_zeroshot"]["overall"],
                mode_summaries["with_rag"]["overall"],
            ),
            "interaction_top1": round(d_icl.get("top1", 0.0) - d_zs.get("top1", 0.0), 4),
            "interaction_top5": round(d_icl.get("top5", 0.0) - d_zs.get("top5", 0.0), 4),
        }

    # Delta complessivi e per ciascuna stratificazione principale
    delta_by_strat: dict[str, Any] = {}
    if has_no_rag:
        delta_by_strat["overall"] = _compute_extended_delta(
            mode_summaries["no_rag"]["overall"],
            mode_summaries["with_rag"]["overall"],
        )
        for strat_key in (
            "by_difficulty",
            "by_word_structure",
            "by_gap_length",
            "by_papyrus",
            "by_policy",
            "by_motivation",
        ):
            strat_delta: dict[str, dict[str, float]] = {}
            for bucket_key, m_with in mode_summaries["with_rag"].get(strat_key, {}).items():
                m_no = mode_summaries["no_rag"].get(strat_key, {}).get(bucket_key, {})
                strat_delta[bucket_key] = _compute_extended_delta(m_no, m_with)
            delta_by_strat[strat_key] = strat_delta

    delta_compiled: dict[str, Any] | None = None
    if "with_rag_compiled" in mode_summaries:
        delta_compiled = {
            "overall": _compute_extended_delta(
                mode_summaries["with_rag"]["overall"],
                mode_summaries["with_rag_compiled"]["overall"],
            )
        }
        for strat_key in (
            "by_difficulty",
            "by_word_structure",
            "by_gap_length",
            "by_papyrus",
            "by_policy",
            "by_motivation",
        ):
            comp_strat_delta: dict[str, dict[str, float]] = {}
            for bucket_key, m_comp in mode_summaries["with_rag_compiled"].get(strat_key, {}).items():
                m_base = mode_summaries["with_rag"].get(strat_key, {}).get(bucket_key, {})
                comp_strat_delta[bucket_key] = _compute_extended_delta(m_base, m_comp)
            delta_compiled[strat_key] = comp_strat_delta

    # Costruisce record accoppiati per caso (per export CSV ed esempi qualitativi)
    no_by_id = {r["case_id"]: r for r in records_by_mode.get("no_rag", [])}
    with_by_id = {r["case_id"]: r for r in records_by_mode["with_rag"]}
    comp_by_id = {r["case_id"]: r for r in records_by_mode.get("with_rag_compiled", [])}

    case_records: list[dict[str, Any]] = []
    for case in cases:
        r_no = no_by_id.get(case.case_id, {})
        r_with = with_by_id.get(case.case_id, {})
        r_comp = comp_by_id.get(case.case_id, {})
        gold_norms = {_strict_norm(g) for g in case.y if _strict_norm(g)}
        plaus_norms = gold_norms | {_strict_norm(a) for a in case.alternatives if _strict_norm(a)}

        no_preds = r_no.get("preds") or []
        with_preds = r_with.get("preds") or []
        comp_preds = r_comp.get("preds") or []
        no_top1 = no_preds[0] if no_preds else ""
        with_top1 = with_preds[0] if with_preds else ""
        comp_top1 = comp_preds[0] if comp_preds else ""

        case_records.append(
            {
                "case_id": case.case_id,
                "model": checkpoint,
                "difficulty": case.difficulty,
                "papyrus": case.papyrus,
                "location": case.location,
                "policy": case.gap_type,
                "is_multi_word": case.is_multi_word,
                "motivation_tags": list(case.motivation_tags),
                "context_with_gap": case.x,
                "gold": " / ".join(case.y),
                "alternatives": "; ".join(case.alternatives),
                "no_rag_top1": no_top1,
                "no_rag_hit_top1": _strict_norm(no_top1) in gold_norms if no_top1 else False,
                "no_rag_hit_top5": any(_strict_norm(c) in gold_norms for c in no_preds[:5]),
                "with_rag_top1": with_top1,
                "with_rag_top5": with_preds[:5],
                "with_rag_hit_top1": _strict_norm(with_top1) in gold_norms if with_top1 else False,
                "with_rag_hit_top5": any(_strict_norm(c) in gold_norms for c in with_preds[:5]),
                "plausible_hit_top1": _strict_norm(with_top1) in plaus_norms if with_top1 else False,
                "plausible_hit_top5": any(_strict_norm(c) in plaus_norms for c in with_preds[:5]),
                "compiled_top1": comp_top1,
                "compiled_top5": comp_preds[:5],
                "compiled_hit_top1": _strict_norm(comp_top1) in gold_norms if comp_top1 else False,
                "compiled_hit_top5": any(_strict_norm(c) in gold_norms for c in comp_preds[:5]),
                "compiled_plausible_hit_top1": _strict_norm(comp_top1) in plaus_norms if comp_top1 else False,
                "compiled_plausible_hit_top5": any(_strict_norm(c) in plaus_norms for c in comp_preds[:5]),
                "compiled_philological_reasoning": r_comp.get("philological_reasoning", "") if r_comp else "",
                "gold_attested_in_corpus": case.case_id in attested_ids,
                "gold_in_top_k_passages": case.case_id in in_top_k_ids,
                "effective_backend": r_with.get("effective_backend", backend),
                "effective_model": r_with.get("effective_model", checkpoint),
                "fallback_triggered": bool(r_with.get("fallback_triggered", False)),
                "latency_ms": r_with.get("latency_ms", 0.0),
                "input_tokens": int(r_with.get("input_tokens", 0) or 0),
                "output_tokens": int(r_with.get("output_tokens", 0) or 0),
                "cost_usd": round(float(r_with.get("cost_usd", 0.0) or 0.0), 6),
                "error": r_with.get("error") or r_no.get("error") or r_comp.get("error"),
                "gold_reasoning": case.gold_reasoning,
                "gold_parallels": case.gold_parallels,
                "philological_reasoning": r_with.get("philological_reasoning", ""),
                "retrieved_passages": r_with.get("retrieved_passages", []),
                "top1_attestations": r_with.get("top1_attestations", []),
            }
        )

    model_icl_encoder = (
        (icl_encoder_descriptor or (icl_bank.encoder_descriptor if icl_bank is not None else None))
        if eff_icl_demos > 0
        else None
    )
    return {
        "model": checkpoint,
        "icl_demos": eff_icl_demos,
        "icl_encoder": model_icl_encoder,
        "modes": mode_summaries,
        "delta": delta_by_strat,
        "delta_compiled": delta_compiled,
        "delta_lexicon": delta_lexicon,
        "delta_2x2": delta_2x2,
        "corpus_attestation_analysis": att_analysis,
        "retrieval_attribution_analysis": retrieval_attribution,
        "statistical_analysis": statistical_analysis,
        "case_records": case_records,
    }


def evaluate_models_on_rag_test_dataset(
    csv_path: str | Path = "rag-test-dataset.csv",
    models: Sequence[str] = (
        "CNR-ILC/gs-GreBerta",
        "CNR-ILC/gs-aristoBERTo",
        "CNR-ILC/gs-Logion",
        "CNR-ILC/gs-ithaca-tlg",
    ),
    lm_overrides: dict[str, dspy.BaseLM] | None = None,
    compiled_map: dict[str, str] | str | None = None,
    backend: Literal["auto", "hf_api", "local", "openai_compatible", "cloud_api"] = RAG_DEFAULT_BACKEND,
    retriever: GreekHybridRetriever | None = None,
    top_k_passages: int = RAG_TOP_K_PASSAGES,
    subset_size: int = 500,
    subset_seed: int = 42,
    subset_manifest_path: str | Path | None = "eval/results/manifests/rag_test_subset_500.json",
    split_manifest_path: str | Path | None = None,
    eval_split: Literal["test", "train"] = "test",
    include_no_rag: bool = True,
    audit_md_path: str | Path | None = "eval/results/manifests/rag_test_dataset_audit.md",
    gap_len_mode: Literal["dots_adaptive", "dots_strict", "gold_oracle"] = "dots_adaptive",
    use_tlg_categories: bool = True,
    allow_local_fallback: bool | None = None,
    include_quarantined: bool = False,
    checkpoint_dir: str | Path | None = "eval/results/checkpoints/legacy_250",
    resume: bool = True,
    K: int = 20,
    audit_only: bool = False,
    workers: int = 1,
    skip_compiled: bool = False,
    recompute_only: bool = False,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    limit: int | None = None,
    max_cost_usd: float | None = None,
    icl_demos: int | None = None,
    icl_encoder: IclEncoderMode = "auto",
    ablate_zero_shot: bool = False,
    include_lexicon_ablation: bool | None = None,
    prompt_profile: PromptProfile | None = None,
    generate_cot: bool | None = None,
    max_consecutive_refusals: int = 2,
    max_total_refusals: int = 3,
    request_delay: float = 0.0,
    use_cache: bool | None = None,
) -> dict[str, Any]:
    """
    Orchestra audit, campionamento riproducibile (o caricamento di uno split train/test
    disgiunto tramite `split_manifest_path`) e valutazione multi-modello No-RAG vs
    With-RAG vs With-RAG Compilato (con supporto Example Bank k-NN, ablation 2x2 e Holm-Bonferroni)
    su `rag-test-dataset.csv`.
    """
    models_clean = [m.strip() for m in models if m and m.strip()]
    all_frontier = bool(models_clean) and all(
        is_frontier_execution(m, backend) for m in models_clean
    )
    eff_prompt_profile = resolve_prompt_profile(
        prompt_profile,
        generate_cot,
        is_frontier=all_frontier,
    )
    eff_report_reasoning_effort = (
        resolve_frontier_reasoning_effort(models_clean[0], backend, reasoning_effort)
        if all_frontier
        else reasoning_effort
    )
    eff_report_use_cache = resolve_dspy_cache_enabled(use_cache, default=False)
    all_valid, audit_report = load_rag_test_dataset(
        csv_path=csv_path,
        include_quarantined=include_quarantined,
    )

    current_csv_sha = _compute_file_sha256(Path(csv_path))
    split_meta: dict[str, Any] = {}
    train_cases: list[RagTestCase] = []
    if split_manifest_path:
        s_path = Path(split_manifest_path)
        train_cases, test_cases, split_meta = load_split_manifest(s_path)
        manifest_csv_sha = str(split_meta.get("csv_sha256") or "").strip()
        if manifest_csv_sha and current_csv_sha and manifest_csv_sha != current_csv_sha:
            raise ValueError(
                f"Il manifest di split '{s_path}' ha csv_sha256='{manifest_csv_sha[:12]}...', "
                f"diverso dal CSV corrente '{csv_path}' ('{current_csv_sha[:12]}...'). "
                "Rigenera lo split con `make rag-split-dataset`."
            )
        eval_cases = test_cases if eval_split == "test" else train_cases
        split_summary_root = split_meta.get("split_summary", {})
        bucket_sum = split_summary_root.get(eval_split, {})
        subset_summary = {
            "target_size": bucket_sum.get("size", len(eval_cases)),
            "actual_size": len(eval_cases),
            "seed": split_summary_root.get("seed", subset_seed),
            "eval_split": eval_split,
            "counts_by_difficulty": bucket_sum.get("counts_by_difficulty", {}),
            "counts_by_papyrus": bucket_sum.get("counts_by_papyrus", {}),
            "counts_by_gap_type": bucket_sum.get("counts_by_gap_type", {}),
            "counts_by_motivation": bucket_sum.get("counts_by_motivation", {}),
            "multi_word_count": bucket_sum.get("multi_word_count", 0),
        }
        manifest_path: Path | None = s_path
    else:
        manifest_path = Path(subset_manifest_path) if subset_manifest_path else None
        if manifest_path is not None and manifest_path.is_file() and not include_quarantined:
            eval_cases, subset_summary = load_subset_manifest(manifest_path)
        else:
            eval_cases, subset_summary = sample_balanced_subset(
                all_valid,
                target_size=subset_size,
                seed=subset_seed,
            )
            if manifest_path is not None:
                save_subset_manifest(manifest_path, eval_cases, subset_summary, audit_report=audit_report)

    if limit is not None and int(limit) > 0 and len(eval_cases) > int(limit):
        # Applica lo smoke-test slice solo in memoria senza mai sovrascrivere il manifest fisso
        eval_cases = eval_cases[: int(limit)]
        subset_summary = dict(subset_summary)
        subset_summary["actual_size"] = len(eval_cases)
        subset_summary["limit"] = int(limit)

    audit_md = format_rag_test_audit_markdown(
        audit_report,
        subset_summary=subset_summary,
        split_summary=split_meta.get("split_summary") if split_manifest_path else None,
    )
    print("\n" + audit_md + "\n")
    if audit_md_path:
        a_path = Path(audit_md_path)
        a_path.parent.mkdir(parents=True, exist_ok=True)
        a_path.write_text(audit_md, encoding="utf-8")

    if audit_only:
        return {
            "dataset": str(csv_path),
            "audit": audit_report,
            "subset_summary": subset_summary,
            "subset_manifest_path": str(manifest_path) if manifest_path else None,
            "split_manifest_path": str(split_manifest_path) if split_manifest_path else None,
            "eval_split": eval_split if split_manifest_path else None,
            "models": {},
        }

    eff_icl_demos = (
        max(0, int(icl_demos))
        if icl_demos is not None
        else (4 if (split_manifest_path and eval_split == "test") else 0)
    )
    eff_lexicon_ablation = (
        bool(split_manifest_path)
        if include_lexicon_ablation is None
        else bool(include_lexicon_ablation)
    )

    active_retriever = retriever
    if active_retriever is None and top_k_passages > 0 and not recompute_only:
        active_retriever = get_or_build_default_retriever(
            index_dir=RAG_INDEX_DIR,
            embedder_checkpoint=RAG_DEFAULT_EMBEDDER,
        )

    has_remote_llm = any(
        not (is_local_neuro_lexical_checkpoint(m.strip()) or backend == "local")
        for m in models
        if m.strip()
    )
    icl_bank: GreekIclExampleBank | None = None
    eff_icl_encoder: str | None = None
    if eff_icl_demos > 0 and train_cases and has_remote_llm:
        if not recompute_only:
            icl_bank = GreekIclExampleBank(
                cases=train_cases,
                retriever=active_retriever,
                top_k_passages=top_k_passages,
                gap_len_mode=gap_len_mode,
                use_tlg_categories=use_tlg_categories,
                encoder_mode=icl_encoder,
            )
            eff_icl_encoder = icl_bank.encoder_descriptor
            print(
                f"[ICL Bank] Inizializzato Example Bank k-NN deterministico "
                f"con {len(icl_bank)} esempi dallo split disgiunto "
                f"(k_demos={eff_icl_demos}, encoder={eff_icl_encoder})."
            )
        else:
            eff_icl_encoder = _resolve_eval_icl_encoder(
                icl_bank=None,
                icl_encoder=icl_encoder,
                retriever=active_retriever,
                train_cases=train_cases,
                top_k_passages=top_k_passages,
                embedder_checkpoint=RAG_DEFAULT_EMBEDDER,
            )

    manifest_sha256 = (
        _compute_file_sha256(manifest_path)[:16]
        if (manifest_path is not None and manifest_path.is_file())
        else (current_csv_sha[:16] if current_csv_sha else None)
    )
    icl_bank_sha256 = (
        _compute_case_ids_sha256(train_cases)
        if (eff_icl_demos > 0 and train_cases)
        else None
    )

    parsed_compiled = _parse_compiled_map(compiled_map)
    budget_tracker = _RunBudgetTracker(max_cost_usd)
    model_results: dict[str, dict[str, Any]] = {}
    for ckpt in models:
        ckpt_clean = ckpt.strip()
        if not ckpt_clean:
            continue
        # I modelli cloud di frontiera non devono mai degradare silenziosamente a Ollama/BERT locali
        eff_fallback = (
            allow_local_fallback
            if allow_local_fallback is not None
            else (False if (backend == "cloud_api" or is_cloud_frontier_model(ckpt_clean)) else None)
        )
        model_res = evaluate_model_on_rag_test_cases(
            cases=eval_cases,
            checkpoint=ckpt_clean,
            lm=(lm_overrides or {}).get(ckpt_clean),
            backend=backend,
            retriever=active_retriever,
            top_k_passages=top_k_passages,
            compiled_program_path=None if skip_compiled else parsed_compiled.get(ckpt_clean),
            gap_len_mode=gap_len_mode,
            use_tlg_categories=use_tlg_categories,
            allow_local_fallback=eff_fallback,
            K=K,
            checkpoint_dir=checkpoint_dir,
            resume=resume,
            workers=workers,
            recompute_only=recompute_only,
            include_no_rag=include_no_rag,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            budget_tracker=budget_tracker,
            icl_bank=icl_bank,
            icl_demos=eff_icl_demos,
            icl_encoder_descriptor=eff_icl_encoder,
            ablate_zero_shot=ablate_zero_shot,
            include_lexicon_ablation=eff_lexicon_ablation,
            manifest_sha256=manifest_sha256,
            icl_bank_sha256=icl_bank_sha256,
            prompt_profile=prompt_profile,
            generate_cot=generate_cot,
            max_consecutive_refusals=max_consecutive_refusals,
            max_total_refusals=max_total_refusals,
            request_delay=request_delay,
            use_cache=use_cache,
        )
        model_results[ckpt_clean] = model_res

    # Applica la correzione multipla di Holm-Bonferroni sui p-value esatti di McNemar fra i modelli valutati
    holm_bonferroni: dict[str, dict[str, dict[str, Any]]] = {}
    for metric_key in ("top1", "top5", "plausible_top1", "plausible_top5"):
        raw_p_map: dict[str, float] = {}
        for ckpt_k, res in model_results.items():
            mc = ((res.get("statistical_analysis") or {}).get("no_rag_vs_with_rag") or {}).get("mcnemar") or {}
            if metric_key in mc and "mcnemar_p" in mc[metric_key]:
                raw_p_map[ckpt_k] = float(mc[metric_key]["mcnemar_p"])
        if raw_p_map:
            adj_map = compute_holm_bonferroni(raw_p_map)
            holm_bonferroni[metric_key] = adj_map
            for ckpt_k, adj_info in adj_map.items():
                mc_entry = model_results[ckpt_k]["statistical_analysis"]["no_rag_vs_with_rag"]["mcnemar"][metric_key]
                mc_entry["mcnemar_p_holm"] = adj_info["adjusted_p"]
                mc_entry["significance_holm"] = adj_info["significance_holm"]

    run_spent_usd, budget_stopped = budget_tracker.snapshot()
    return {
        "dataset": str(csv_path),
        "top_k_passages": top_k_passages,
        "corpus_size": len(active_retriever.corpus) if active_retriever is not None else 0,
        "gap_len_mode": gap_len_mode,
        "use_tlg_categories": use_tlg_categories,
        "icl_demos": eff_icl_demos,
        "icl_encoder": eff_icl_encoder,
        "ablate_zero_shot": bool(ablate_zero_shot),
        "include_lexicon_ablation": eff_lexicon_ablation,
        "allow_local_fallback": allow_local_fallback,
        "workers": max(1, int(workers)),
        "skip_compiled": bool(skip_compiled),
        "include_no_rag": bool(include_no_rag),
        "recompute_only": bool(recompute_only),
        "reasoning_effort": eff_report_reasoning_effort,
        "max_tokens": max_tokens,
        "prompt_profile": eff_prompt_profile,
        "dspy_cache_enabled": eff_report_use_cache,
        "limit": limit,
        "max_cost_usd": max_cost_usd,
        "run_spent_usd": run_spent_usd,
        "budget_stopped": budget_stopped,
        "subset_manifest_path": str(manifest_path) if manifest_path else None,
        "split_manifest_path": str(split_manifest_path) if split_manifest_path else None,
        "eval_split": eval_split if split_manifest_path else None,
        "subset_summary": subset_summary,
        "audit": audit_report,
        "holm_bonferroni": holm_bonferroni,
        "models": model_results,
    }


def format_rag_test_evaluation_markdown(report: dict[str, Any]) -> str:
    """Formatta in Markdown i risultati comparativi multi-modello No-RAG vs With-RAG / Compiled."""
    sub_sum = report.get("subset_summary", {})
    models_map = report.get("models", {})
    top_k = report.get("top_k_passages", RAG_TOP_K_PASSAGES)
    split_lbl = (
        f" | **Split**: `{report.get('eval_split')}` (`{report.get('split_manifest_path')}`)"
        if report.get("split_manifest_path")
        else ""
    )

    icl_lbl = (
        f" | **ICL**: `k={report.get('icl_demos')}` (`{report.get('icl_encoder') or 'char_3gram'}`)"
        if report.get("icl_demos")
        else ""
    )

    lines = [
        f"# Valutazione Impatto RAG su `{report.get('dataset', 'rag-test-dataset.csv')}`",
        "",
        f"- **Casi valutati**: `{sub_sum.get('actual_size', 0)}` (difficoltà: `{sub_sum.get('counts_by_difficulty', {})}`){split_lbl}",
        f"- **Corpus RAG indicizzato**: `{report.get('corpus_size', 0)}` passaggi (`top_k={top_k}`)",
        f"- **Vincolo lunghezza**: `{report.get('gap_len_mode', 'dots_adaptive')}` | **Categorie TLG**: `{report.get('use_tlg_categories', True)}`{icl_lbl}",
        "",
        "## 1. Confronto Comparativo Multi-Modello (No-RAG vs With-RAG / Compiled)",
        "",
        "| Modello | Configurazione | Casi | Top-1 Strict (%) | Top-5 Strict (%) | Top-15 Strict (%) | Top-20 Strict (%) | Top-1 Plaus. (%) | Top-5 Plaus. (%) | Char Acc (%) | MRR (%) | Len@1 (%) | Ground@1 (%) | Reason. Align (%) | Fallback (%) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for ckpt, res in models_map.items():
        modes = res.get("modes", {})
        delta = (res.get("delta") or {}).get("overall", {})
        delta_comp = ((res.get("delta_compiled") or {}).get("overall")) or {}
        stat_rag = (res.get("statistical_analysis") or {}).get("no_rag_vs_with_rag", {})
        stat_comp = (res.get("statistical_analysis") or {}).get("with_rag_vs_compiled", {})
        for mode_key, label in (
            ("no_rag_zeroshot", "No-RAG 0-shot ($k=0$)"),
            ("no_rag", "No-RAG ($k=0$)"),
            ("no_rag_lexicon", "No-RAG + TLG Lexicon [offline]"),
            ("with_rag_zeroshot", f"With-RAG 0-shot ($k={top_k}$)"),
            ("with_rag", f"**With-RAG ($k={top_k}$)**"),
            ("with_rag_compiled", f"**With-RAG Compiled ($k={top_k}$)**"),
        ):
            if mode_key not in modes:
                continue
            m = modes[mode_key].get("overall", {})
            lines.append(
                f"| `{ckpt}` | {label} | {int(m.get('num_completed', 0))} "
                f"| {m.get('top1', 0.0):.2f}% | {m.get('top5', 0.0):.2f}% | {m.get('top15', 0.0):.2f}% | {m.get('top20', 0.0):.2f}% "
                f"| {m.get('plausible_top1', 0.0):.2f}% | {m.get('plausible_top5', 0.0):.2f}% "
                f"| {m.get('char_accuracy', 0.0):.2f}% | {m.get('mrr', 0.0):.2f}% "
                f"| {m.get('length_compliance_top1', 0.0):.1f}% | {m.get('top1_grounded_passage_rate', 0.0):.1f}% "
                f"| {m.get('mean_reasoning_alignment_score', 0.0):.1f}% | {m.get('fallback_rate', 0.0):.1f}% |"
            )

        if delta:
            mc = stat_rag.get("mcnemar") or {}
            t1_s = str((mc.get("top1") or {}).get("significance", ""))
            t5_s = str((mc.get("top5") or {}).get("significance", ""))
            p1_s = str((mc.get("plausible_top1") or {}).get("significance", ""))
            p5_s = str((mc.get("plausible_top5") or {}).get("significance", ""))
            t1_sfx = f" ({t1_s})" if t1_s else ""
            t5_sfx = f" ({t5_s})" if t5_s else ""
            p1_sfx = f" ({p1_s})" if p1_s and p1_s != "ns" else ""
            p5_sfx = f" ({p5_s})" if p5_s and p5_s != "ns" else ""
            delta_cases = int(
                stat_rag.get("n_paired")
                if stat_rag.get("n_paired") is not None
                else (
                    delta.get("num_completed")
                    if delta.get("num_completed") is not None
                    else delta.get("num_cases", 0)
                )
            )
            lines.append(
                f"| `{ckpt}` | *Delta ($\\Delta$ RAG)* | {delta_cases} "
                f"| {delta.get('top1', 0.0):+.2f}%{t1_sfx} | {delta.get('top5', 0.0):+.2f}%{t5_sfx} | {delta.get('top15', 0.0):+.2f}% | {delta.get('top20', 0.0):+.2f}% "
                f"| {delta.get('plausible_top1', 0.0):+.2f}%{p1_sfx} | {delta.get('plausible_top5', 0.0):+.2f}%{p5_sfx} "
                f"| {delta.get('char_accuracy', 0.0):+.2f}% | {delta.get('mrr', 0.0):+.2f}% "
                f"| {delta.get('length_compliance_top1', 0.0):+.1f}% | {delta.get('top1_grounded_passage_rate', 0.0):+.1f}% "
                f"| {delta.get('mean_reasoning_alignment_score', 0.0):+.1f}% | — |"
            )

        if delta_comp:
            mc_c = stat_comp.get("mcnemar") or {}
            ct1 = str((mc_c.get("top1") or {}).get("significance", ""))
            ct5 = str((mc_c.get("top5") or {}).get("significance", ""))
            cp1 = str((mc_c.get("plausible_top1") or {}).get("significance", ""))
            cp5 = str((mc_c.get("plausible_top5") or {}).get("significance", ""))
            delta_comp_cases = int(
                stat_comp.get("n_paired")
                if stat_comp.get("n_paired") is not None
                else (
                    delta_comp.get("num_completed")
                    if delta_comp.get("num_completed") is not None
                    else delta_comp.get("num_cases", 0)
                )
            )
            lines.append(
                f"| `{ckpt}` | *Delta ($\\Delta$ Compiled vs RAG)* | {delta_comp_cases} "
                f"| {delta_comp.get('top1', 0.0):+.2f}%{f' ({ct1})' if ct1 else ''} "
                f"| {delta_comp.get('top5', 0.0):+.2f}%{f' ({ct5})' if ct5 else ''} "
                f"| {delta_comp.get('top15', 0.0):+.2f}% "
                f"| {delta_comp.get('top20', 0.0):+.2f}% "
                f"| {delta_comp.get('plausible_top1', 0.0):+.2f}%{f' ({cp1})' if cp1 and cp1 != 'ns' else ''} "
                f"| {delta_comp.get('plausible_top5', 0.0):+.2f}%{f' ({cp5})' if cp5 and cp5 != 'ns' else ''} "
                f"| {delta_comp.get('char_accuracy', 0.0):+.2f}% | {delta_comp.get('mrr', 0.0):+.2f}% "
                f"| {delta_comp.get('length_compliance_top1', 0.0):+.1f}% | {delta_comp.get('top1_grounded_passage_rate', 0.0):+.1f}% "
                f"| {delta_comp.get('mean_reasoning_alignment_score', 0.0):+.1f}% | — |"
            )

    lines.extend(
        [
            "",
            "## 2. Breakdown per Difficoltà (`1`, `2`, `3`)",
            "",
            "| Modello | Diff. | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | $\\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | With-RAG Plaus. Top-5 |",
            "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ckpt, res in models_map.items():
        no_d = res.get("modes", {}).get("no_rag", {}).get("by_difficulty", {})
        w_d = res.get("modes", {}).get("with_rag", {}).get("by_difficulty", {})
        c_d = res.get("modes", {}).get("with_rag_compiled", {}).get("by_difficulty", {})
        d_d = (res.get("delta") or {}).get("by_difficulty", {})
        dc_d = (res.get("delta_compiled") or {}).get("by_difficulty", {})
        for dk in ("1", "2", "3"):
            if dk not in w_d:
                continue
            mn, mw, mc = no_d.get(dk, {}), w_d[dk], c_d.get(dk, {})
            md = dc_d.get(dk, {}) if c_d else d_d.get(dk, {})
            no_str = f"{mn.get('top1', 0.0):.2f}%" if mn else "—"
            comp_t1 = f"**{mc.get('top1', 0.0):.2f}%**" if mc else "—"
            comp_t5 = f"**{mc.get('top5', 0.0):.2f}%**" if mc else "—"
            lines.append(
                f"| `{ckpt}` | {dk} | {int(mw.get('num_completed', 0))} "
                f"| {no_str} | **{mw.get('top1', 0.0):.2f}%** | {comp_t1} | {md.get('top1', 0.0):+.2f}% "
                f"| **{mw.get('top5', 0.0):.2f}%** | {comp_t5} | {mw.get('plausible_top5', 0.0):.2f}% |"
            )

    lines.extend(
        [
            "",
            "## 3. Breakdown Single-Word vs Multi-Word",
            "",
            "| Modello | Struttura | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 | With-RAG Char Acc |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ckpt, res in models_map.items():
        no_w = res.get("modes", {}).get("no_rag", {}).get("by_word_structure", {})
        w_w = res.get("modes", {}).get("with_rag", {}).get("by_word_structure", {})
        c_w = res.get("modes", {}).get("with_rag_compiled", {}).get("by_word_structure", {})
        for wk in ("single_word", "multi_word"):
            if wk not in w_w:
                continue
            mn, mw, mc = no_w.get(wk, {}), w_w[wk], c_w.get(wk, {})
            no_str = f"{mn.get('top1', 0.0):.2f}%" if mn else "—"
            comp_t1 = f"**{mc.get('top1', 0.0):.2f}%**" if mc else "—"
            lines.append(
                f"| `{ckpt}` | `{wk}` | {int(mw.get('num_completed', 0))} "
                f"| {no_str} | **{mw.get('top1', 0.0):.2f}%** | {comp_t1} "
                f"| {mw.get('top5', 0.0):.2f}% | {mw.get('char_accuracy', 0.0):.2f}% |"
            )

    lines.extend(
        [
            "",
            "## 4. Breakdown per Papiro e Copertura nel Corpus RAG",
            "",
            "| Modello | Papiro | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ckpt, res in models_map.items():
        no_p = res.get("modes", {}).get("no_rag", {}).get("by_papyrus", {})
        w_p = res.get("modes", {}).get("with_rag", {}).get("by_papyrus", {})
        c_p = res.get("modes", {}).get("with_rag_compiled", {}).get("by_papyrus", {})
        for pap, mw in w_p.items():
            mn, mc = no_p.get(pap, {}), c_p.get(pap, {})
            no_str = f"{mn.get('top1', 0.0):.2f}%" if mn else "—"
            comp_t1 = f"**{mc.get('top1', 0.0):.2f}%**" if mc else "—"
            lines.append(
                f"| `{ckpt}` | **{pap}** | {int(mw.get('num_completed', 0))} "
                f"| {no_str} | **{mw.get('top1', 0.0):.2f}%** | {comp_t1} "
                f"| {mw.get('top5', 0.0):.2f}% |"
            )

    lines.extend(
        [
            "",
            "### Copertura Lessicale del Gold nel Corpus (`Attested` vs `Unattested`)",
            "",
            "| Modello | Copertura Gold | Sottoinsieme | Casi | No-RAG Top-1 | With-RAG Top-1 | $\\Delta$ Top-1 | With-RAG Top-5 |",
            "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ckpt, res in models_map.items():
        att = res.get("corpus_attestation_analysis", {})
        rate = att.get("gold_attested_rate", 0.0)
        for key, lbl in (("attested", "Attestato nel Corpus"), ("unattested", "Non Attestato")):
            sub = att.get(key, {})
            mn, mw, md = sub.get("no_rag", {}), sub.get("with_rag", {}), sub.get("delta", {})
            no_str = f"{mn.get('top1', 0.0):.2f}%" if mn else "—"
            d_str = f"{md.get('top1', 0.0):+.2f}%" if md else "—"
            lines.append(
                f"| `{ckpt}` | {rate:.1f}% | {lbl} | {int(mw.get('num_completed', 0))} "
                f"| {no_str} | **{mw.get('top1', 0.0):.2f}%** | {d_str} "
                f"| {mw.get('top5', 0.0):.2f}% |"
            )

    lines.extend(
        [
            "",
            "## 5. Attribuzione Retrieval × Generazione (3 Fasce Disgiunte)",
            "",
            "| Modello | Fascia Retrieval | Casi | Quota (%) | No-RAG Top-1 | With-RAG Top-1 | $\\Delta$ Top-1 | No-RAG Top-5 | With-RAG Top-5 | $\\Delta$ Top-5 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ckpt, res in models_map.items():
        attr = res.get("retrieval_attribution_analysis") or {}
        for tier_key, lbl, rate_key in (
            ("in_top_k_passages", f"Gold in Top-{top_k} Passages", "in_top_k_passages_rate"),
            ("in_corpus_only", "Solo Indice Globale (Mancato in Top-K)", "in_corpus_only_rate"),
            ("unattested", "Non Attestato nel Corpus", "unattested_rate"),
        ):
            sub = attr.get(tier_key, {})
            if not sub:
                continue
            mn, mw, md = sub.get("no_rag", {}), sub.get("with_rag", {}), sub.get("delta", {})
            no_t1 = f"{mn.get('top1', 0.0):.2f}%" if mn else "—"
            no_t5 = f"{mn.get('top5', 0.0):.2f}%" if mn else "—"
            dt1 = f"{md.get('top1', 0.0):+.2f}%" if md else "—"
            dt5 = f"{md.get('top5', 0.0):+.2f}%" if md else "—"
            lines.append(
                f"| `{ckpt}` | {lbl} | {int(mw.get('num_completed', 0))} | {attr.get(rate_key, 0.0):.1f}% "
                f"| {no_t1} | **{mw.get('top1', 0.0):.2f}%** | {dt1} "
                f"| {no_t5} | **{mw.get('top5', 0.0):.2f}%** | {dt5} |"
            )

    lines.extend(
        [
            "",
            "## 6. Analisi Statistica Accoppiata (Helped/Hurt, McNemar Esatto + Holm-Bonferroni & Bootstrap CI 95%)",
            "",
            "| Modello | Confronto | Metrica | Casi | Both Right | Helped ($b$) | Hurt ($c$) | Both Wrong | $\\Delta$ [CI 95%] | McNemar $p$ | $p_{\\text{Holm}}$ | Sig. |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |",
        ]
    )
    for ckpt, res in models_map.items():
        stat_root = res.get("statistical_analysis") or {}
        for stat_key, comp_lbl in (
            ("no_rag_vs_with_rag", "No-RAG vs With-RAG"),
            ("no_rag_vs_lexicon", "No-RAG vs +TLG Lexicon"),
            ("lexicon_vs_with_rag", "+TLG Lexicon vs With-RAG"),
            ("zeroshot_no_rag_vs_with_rag", "0-shot: No-RAG vs With-RAG"),
            ("with_rag_vs_compiled", "With-RAG vs Compiled"),
        ):
            stat = stat_root.get(stat_key) or {}
            mc_map = stat.get("mcnemar") or {}
            ci_map = stat.get("bootstrap_ci_95") or {}
            for m_key, m_lbl in (("top1", "Top-1 Strict"), ("top5", "Top-5 Strict"), ("plausible_top5", "Top-5 Plaus.")):
                mc = mc_map.get(m_key)
                ci = ci_map.get(m_key)
                if not mc or not ci:
                    continue
                p_holm = mc.get("mcnemar_p_holm")
                p_holm_str = f"{p_holm:.6f}" if p_holm is not None else "—"
                eff_sig = mc.get("significance_holm", mc.get("significance", "ns"))
                lines.append(
                    f"| `{ckpt}` | {comp_lbl} | {m_lbl} | {int(mc.get('n_paired', 0))} "
                    f"| {int(mc.get('both_correct', 0))} | {int(mc.get('rag_helped', 0))} "
                    f"| {int(mc.get('rag_hurt', 0))} | {int(mc.get('both_wrong', 0))} "
                    f"| {ci.get('delta', 0.0):+.2f}% [{ci.get('ci_low', 0.0):+.2f}, {ci.get('ci_high', 0.0):+.2f}] "
                    f"| {mc.get('mcnemar_p', 1.0):.6f} | {p_holm_str} | `{eff_sig}` |"
                )

    lines.extend(
        [
            "",
            "## 7. Breakdown per Categoria/Tag di Ragionamento (`by_motivation`)",
            "",
            "| Modello | Tag Ragionamento | Casi | With-RAG Top-1 | Compiled Top-1 | $\\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | Reason. Align Base (%) | Reason. Align Comp (%) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ckpt, res in models_map.items():
        w_m = res.get("modes", {}).get("with_rag", {}).get("by_motivation", {})
        c_m = res.get("modes", {}).get("with_rag_compiled", {}).get("by_motivation", {})
        dc_m = (res.get("delta_compiled") or {}).get("by_motivation", {})
        for tag in ("spazio", "grammatica", "sintassi", "paleografia", "attestazioni", "contesto"):
            if tag not in w_m:
                continue
            mw = w_m[tag]
            mc = c_m.get(tag, {})
            dm = dc_m.get(tag, {})
            c_t1 = f"**{mc.get('top1', 0.0):.2f}%**" if mc else "—"
            c_t5 = f"**{mc.get('top5', 0.0):.2f}%**" if mc else "—"
            dt1 = f"{dm.get('top1', 0.0):+.2f}%" if dm else "—"
            c_align = f"{mc.get('mean_reasoning_alignment_score', 0.0):.1f}%" if mc else "—"
            lines.append(
                f"| `{ckpt}` | `{tag}` | {int(mw.get('num_completed', 0))} "
                f"| {mw.get('top1', 0.0):.2f}% | {c_t1} | {dt1} "
                f"| {mw.get('top5', 0.0):.2f}% | {c_t5} "
                f"| {mw.get('mean_reasoning_alignment_score', 0.0):.1f}% | {c_align} |"
            )

    lines.extend(
        [
            "",
            "## 8. Efficienza, Token e Costi API",
            "",
            "| Modello | Configurazione | Completati | Latenza Media (ms) | Input Token | Output Token | Costo Totale (USD) | Costo / 100 Casi (USD) | Cache Hit (%) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ckpt, res in models_map.items():
        modes = res.get("modes", {})
        for mode_key, label in (
            ("no_rag_zeroshot", "No-RAG 0-shot ($k=0$)"),
            ("no_rag", "No-RAG ($k=0$)"),
            ("with_rag_zeroshot", f"With-RAG 0-shot ($k={top_k}$)"),
            ("with_rag", f"**With-RAG ($k={top_k}$)**"),
            ("with_rag_compiled", f"**With-RAG Compiled ($k={top_k}$)**"),
        ):
            if mode_key not in modes:
                continue
            m = modes[mode_key].get("overall", {})
            lines.append(
                f"| `{ckpt}` | {label} | {int(m.get('num_completed', 0))} "
                f"| {m.get('mean_latency_ms', 0.0):.1f} "
                f"| {int(m.get('total_input_tokens', 0)):,} "
                f"| {int(m.get('total_output_tokens', 0)):,} "
                f"| ${m.get('total_cost_usd', 0.0):.4f} "
                f"| ${m.get('cost_per_100_cases_usd', 0.0):.4f} "
                f"| {m.get('cache_hit_rate', 0.0):.1f}% |"
            )

    has_lex = any(res.get("delta_lexicon") for res in models_map.values())
    if has_lex:
        lines.extend(
            [
                "",
                "## 9. Scomposizione Lessico Statico vs Retrieval Contestuale (`No-RAG → +TLG Lexicon → +Full RAG`)",
                "",
                "| Modello | Pure No-RAG Top-1 | +TLG Lexicon Top-1 | Full RAG Top-1 | $\\Delta$ Lexicon (Top-1) | $\\Delta$ Context RAG (Top-1) | Pure No-RAG Top-5 | +TLG Lexicon Top-5 | Full RAG Top-5 |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ckpt, res in models_map.items():
            dl = res.get("delta_lexicon")
            if not dl:
                continue
            modes = res.get("modes", {})
            m_no = (modes.get("no_rag") or {}).get("overall", {})
            m_lx = (modes.get("no_rag_lexicon") or {}).get("overall", {})
            m_wr = (modes.get("with_rag") or {}).get("overall", {})
            d_lx = dl.get("no_rag_to_lexicon", {})
            d_ctx = dl.get("lexicon_to_with_rag", {})
            lines.append(
                f"| `{ckpt}` | {m_no.get('top1', 0.0):.2f}% | {m_lx.get('top1', 0.0):.2f}% | **{m_wr.get('top1', 0.0):.2f}%** "
                f"| {d_lx.get('top1', 0.0):+.2f}% | {d_ctx.get('top1', 0.0):+.2f}% "
                f"| {m_no.get('top5', 0.0):.2f}% | {m_lx.get('top5', 0.0):.2f}% | **{m_wr.get('top5', 0.0):.2f}%** |"
            )

    has_2x2 = any(res.get("delta_2x2") for res in models_map.values())
    if has_2x2:
        lines.extend(
            [
                "",
                "## 10. Ablation Fattoriale 2×2 (`{Zero-Shot, ICL} × {No-RAG, With-RAG}`)",
                "",
                "| Modello | 0-shot No-RAG Top-1 | 0-shot With-RAG Top-1 | $\\Delta\\text{RAG}_{0\\text{-shot}}$ | ICL No-RAG Top-1 | ICL With-RAG Top-1 | $\\Delta\\text{RAG}_{\\text{ICL}}$ | $\\Delta\\text{ICL}_{\\text{No-RAG}}$ | $\\Delta\\text{ICL}_{\\text{With-RAG}}$ |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ckpt, res in models_map.items():
            d2 = res.get("delta_2x2")
            if not d2:
                continue
            modes = res.get("modes", {})
            zs_no = (modes.get("no_rag_zeroshot") or {}).get("overall", {})
            zs_wr = (modes.get("with_rag_zeroshot") or {}).get("overall", {})
            ic_no = (modes.get("no_rag") or {}).get("overall", {})
            ic_wr = (modes.get("with_rag") or {}).get("overall", {})
            lines.append(
                f"| `{ckpt}` | {zs_no.get('top1', 0.0):.2f}% | {zs_wr.get('top1', 0.0):.2f}% | {d2['zeroshot_rag_delta'].get('top1', 0.0):+.2f}% "
                f"| {ic_no.get('top1', 0.0):.2f}% | **{ic_wr.get('top1', 0.0):.2f}%** | {d2['icl_rag_delta'].get('top1', 0.0):+.2f}% "
                f"| {d2['icl_gain_no_rag'].get('top1', 0.0):+.2f}% | {d2['icl_gain_with_rag'].get('top1', 0.0):+.2f}% |"
            )

    if report.get("budget_stopped"):
        lines.extend(
            [
                "",
                f"> **Nota budget**: esecuzione interrotta al raggiungimento di `--max-cost-usd={report.get('max_cost_usd')}` "
                f"(spesa registrata nella run: `${report.get('run_spent_usd', 0.0):.4f}`). "
                "I casi già completati sono salvati nei checkpoint JSONL per il resume incrementale.",
            ]
        )

    return "\n".join(lines)


def _save_rag_test_predictions_csv(report: dict[str, Any], csv_out_path: Path) -> None:
    """Esporta in CSV i record affiancati caso-per-modello per revisione filologica."""
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for ckpt, res in (report.get("models") or {}).items():
        for rec in res.get("case_records") or []:
            atts = rec.get("top1_attestations") or []
            att_str = "; ".join(
                f"[{a['corpus_id']}" + (f" | {a['source_id']}]" if a.get("source_id") else "]")
                + f" {a.get('attested_form', '')} ({a.get('doc_freq', 1)} doc.)"
                for a in atts
            )
            rows.append(
                {
                    "model": ckpt,
                    "case_id": rec.get("case_id"),
                    "difficulty": rec.get("difficulty"),
                    "papyrus": rec.get("papyrus"),
                    "location": rec.get("location"),
                    "policy": rec.get("policy"),
                    "is_multi_word": rec.get("is_multi_word"),
                    "context_with_gap": rec.get("context_with_gap"),
                    "gold": rec.get("gold"),
                    "alternatives": rec.get("alternatives"),
                    "no_rag_top1": rec.get("no_rag_top1"),
                    "no_rag_hit_top1": rec.get("no_rag_hit_top1"),
                    "no_rag_hit_top5": rec.get("no_rag_hit_top5"),
                    "with_rag_top1": rec.get("with_rag_top1"),
                    "with_rag_top5": " | ".join(rec.get("with_rag_top5") or []),
                    "with_rag_hit_top1": rec.get("with_rag_hit_top1"),
                    "with_rag_hit_top5": rec.get("with_rag_hit_top5"),
                    "plausible_hit_top1": rec.get("plausible_hit_top1"),
                    "plausible_hit_top5": rec.get("plausible_hit_top5"),
                    "compiled_top1": rec.get("compiled_top1"),
                    "gold_attested_in_corpus": rec.get("gold_attested_in_corpus"),
                    "effective_backend": rec.get("effective_backend"),
                    "effective_model": rec.get("effective_model"),
                    "fallback_triggered": rec.get("fallback_triggered"),
                    "latency_ms": rec.get("latency_ms"),
                    "input_tokens": rec.get("input_tokens", 0),
                    "output_tokens": rec.get("output_tokens", 0),
                    "cost_usd": rec.get("cost_usd", 0.0),
                    "error": rec.get("error"),
                    "corpus_attestations": att_str,
                    "gold_reasoning": rec.get("gold_reasoning"),
                    "gold_parallels": rec.get("gold_parallels"),
                    "philological_reasoning": rec.get("philological_reasoning"),
                }
            )
    if rows:
        csv_out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(csv_out_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Valutazione del sistema DSPy RAG su test_abs.csv e dataset di benchmark papirologici."
    )
    parser.add_argument(
        "--lm",
        type=str,
        default=RAG_DEFAULT_LM,
        help=f"Modello LLM Hugging Face da valutare (default: {RAG_DEFAULT_LM})",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=RAG_DEFAULT_BACKEND,
        choices=["auto", "hf_api", "local", "openai_compatible", "cloud_api"],
        help="Backend di esecuzione dell'LLM",
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default=None,
        help="Percorso al file CSV papirologico da valutare direttamente (es. test_abs.csv)",
    )
    parser.add_argument(
        "--compare-no-rag",
        action="store_true",
        help="Confronta direttamente Zero-Shot senza RAG (k=0) vs RAG con documenti rilevanti sul dataset selezionato",
    )
    parser.add_argument(
        "--eval-dataset",
        type=str,
        default="CNR-ILC/gs-dataset-eval",
        help="Dataset Hugging Face di valutazione (default: CNR-ILC/gs-dataset-eval)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Split da valutare (default: test)",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default="all",
        choices=["default", "word", "suffix", "all"],
        help="Policy di lacuna da valutare (default: all)",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Numero massimo di casi da valutare (default: tutti per test_abs.csv, 100 per HF dataset)",
    )
    parser.add_argument(
        "--top-k-passages",
        type=int,
        default=RAG_TOP_K_PASSAGES,
        help="Numero di passi paralleli da recuperare (0 per valutare Zero-Shot senza RAG)",
    )
    parser.add_argument(
        "--compiled-path",
        type=str,
        default=None,
        help="Percorso opzionale al programma DSPy compilato (.json)",
    )
    parser.add_argument(
        "--compare-compiled",
        action="store_true",
        help="Confronta le istruzioni base (baseline) vs --compiled-path sugli stessi casi per validare l'opt-in",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Percorso opzionale per salvare le metriche in formato JSON",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default=None,
        help="Percorso opzionale per salvare il report comparativo in formato Markdown",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Percorso opzionale per salvare il dettaglio caso-per-caso (con CoT e attestazioni) in CSV",
    )
    parser.add_argument(
        "--rag-test-csv",
        type=str,
        default=None,
        help="Percorso a un dataset strutturato tipo rag-test-dataset.csv per valutazione multi-modello stratificata",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Esegue solo l'audit di qualità e il campionamento del subset su --rag-test-csv senza inferenza",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=500,
        help="Dimensione del subset bilanciato per difficoltà da valutare su --rag-test-csv (0 = tutto)",
    )
    parser.add_argument(
        "--subset-seed",
        type=int,
        default=42,
        help="Seed deterministico per il campionamento stratificato del subset",
    )
    parser.add_argument(
        "--subset-manifest",
        type=str,
        default="eval/results/manifests/rag_test_subset_500.json",
        help="Percorso al manifest JSON fisso del subset campionato",
    )
    parser.add_argument(
        "--split-manifest",
        type=str,
        default=None,
        help="Percorso opzionale al manifest JSON di split train/test disgiunto",
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        default="test",
        choices=["test", "train"],
        help="Quale porzione dello --split-manifest valutare (default: test)",
    )
    parser.add_argument(
        "--skip-no-rag",
        action="store_true",
        help="Salta la modalità no_rag e confronta direttamente With-RAG Baseline vs With-RAG Compiled",
    )
    parser.add_argument(
        "--audit-md",
        type=str,
        default="eval/results/manifests/rag_test_dataset_audit.md",
        help="Percorso dove salvare il report Markdown dell'audit e dei casi quarantenati",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Lista separata da virgole di modelli da valutare su --rag-test-csv (es. gs-GreBerta,gs-aristoBERTo,gs-Logion)",
    )
    parser.add_argument(
        "--compiled-map",
        type=str,
        default=None,
        help="Mappa modello=percorso_compilato.json separata da virgole per confronti Base vs Compiled",
    )
    parser.add_argument(
        "--gap-len-mode",
        type=str,
        default="dots_adaptive",
        choices=["dots_adaptive", "dots_strict", "gold_oracle"],
        help="Strategia per il vincolo lunghezza lacuna (default: dots_adaptive)",
    )
    parser.add_argument(
        "--no-tlg-categories",
        action="store_true",
        help="Disattiva l'invio automatico delle categorie TLG (<cla>) dedotte dalla Provenienza",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Disabilita il fallback automatico locale per i modelli LLM remoti",
    )
    parser.add_argument(
        "--include-quarantined",
        action="store_true",
        help="Include nella valutazione anche i casi segnalati in quarantena dall'audit",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="eval/results/checkpoints/legacy_250",
        help="Directory per il salvataggio incrementale JSONL caso-per-caso (resume automatico)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignora eventuali checkpoint JSONL esistenti e riesegue tutti i casi da zero",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Numero di worker paralleli per i modelli LLM remoti su --rag-test-csv (forzato a 1 per modelli BERT/locali; default: 1)",
    )
    parser.add_argument(
        "--skip-compiled",
        action="store_true",
        help="Salta temporaneamente la valutazione della modalità with_rag_compiled anche se --compiled-map è configurato",
    )
    parser.add_argument(
        "--recompute-only",
        action="store_true",
        help="Ricalcola tutte le metriche, l'attribuzione e la statistica dai soli checkpoint JSONL esistenti senza inferenze",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        choices=["none", "minimal", "low", "medium", "high"],
        help="Livello opzionale di reasoning/thinking per modelli cloud di frontiera (default 'medium')",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Numero massimo di token generati dall'LLM (override provider-aware)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limita in memoria il numero di casi valutati del subset/split (utile per smoke-test rapidi sui modelli a pagamento)",
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="Soglia massima di spesa USD per la run corrente; al raggiungimento arresta i nuovi casi preservando i checkpoint JSONL",
    )
    parser.add_argument(
        "--icl-demos",
        type=int,
        default=None,
        help="Numero di esempi k-NN da iniettare simmetricamente in No-RAG/With-RAG per gli LLM (default: 4 con --split-manifest test, 0 altrimenti)",
    )
    parser.add_argument(
        "--icl-encoder",
        choices=list(ICL_ENCODER_MODES),
        default="auto",
        help="Encoder k-NN per la selezione ICL: auto (usa dense_centered con retriever denso, fallback char_3gram), dense_centered, dense_raw, char_3gram",
    )
    parser.add_argument(
        "--ablate-zero-shot",
        action="store_true",
        help="Esegue anche le modalità Zero-Shot (no_rag_zeroshot, with_rag_zeroshot) sugli LLM per la matrice 2x2 {0-shot, ICL} x {No-RAG, With-RAG}",
    )
    parser.add_argument(
        "--no-lexicon-ablation",
        action="store_true",
        help="Disattiva il calcolo offline della modalità intermedia no_rag_lexicon (+TLG Lexicon)",
    )
    parser.add_argument(
        "--prompt-profile",
        type=str,
        default=None,
        choices=list(PROMPT_PROFILES),
        help="Profilo prompt per gli LLM: 'default' (CoT), 'editorial' (nota critica senza trigger CoT), 'infilling_only' (solo candidati; default automatico per modelli di frontiera)",
    )
    cot_group = parser.add_mutually_exclusive_group()
    cot_group.add_argument(
        "--cot",
        dest="generate_cot",
        action="store_true",
        default=None,
        help="Abilita esplicitamente la generazione della CoT visibile (override del default 'infilling_only' sui modelli di frontiera)",
    )
    cot_group.add_argument(
        "--no-cot",
        dest="generate_cot",
        action="store_false",
        help="Disattiva la generazione della CoT/nota critica visibile (equivalente a --prompt-profile infilling_only)",
    )
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--cache",
        dest="use_cache",
        action="store_true",
        default=None,
        help="Abilita esplicitamente la cache risposte di DSPy durante il benchmark (default: disabilitata)",
    )
    cache_group.add_argument(
        "--no-cache",
        dest="use_cache",
        action="store_false",
        help="Disattiva esplicitamente la cache risposte di DSPy (default in valutazione)",
    )
    parser.add_argument(
        "--max-consecutive-refusals",
        type=int,
        default=2,
        help="Soglia del circuit-breaker su refusal consecutivi (0 per disabilitare; default: 2)",
    )
    parser.add_argument(
        "--max-total-refusals",
        type=int,
        default=3,
        help="Soglia del circuit-breaker su refusal totali per modello anche non consecutivi (0 per disabilitare; default: 3)",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.0,
        help="Pausa in secondi dopo ogni chiamata API live (utile per evitare burst su Anthropic; default: 0.0)",
    )
    args = parser.parse_args()

    if args.rag_test_csv:
        models_list = (
            [m.strip() for m in args.models.split(",") if m.strip()]
            if args.models
            else [args.lm]
        )
        compiled_map = _parse_compiled_map(args.compiled_map)
        if args.compiled_path and len(models_list) == 1 and models_list[0] not in compiled_map:
            compiled_map[models_list[0]] = args.compiled_path

        report = evaluate_models_on_rag_test_dataset(
            csv_path=args.rag_test_csv,
            models=models_list,
            compiled_map=compiled_map,
            backend=args.backend,
            top_k_passages=max(1, args.top_k_passages) if not args.audit_only else args.top_k_passages,
            subset_size=args.subset_size,
            subset_seed=args.subset_seed,
            subset_manifest_path=args.subset_manifest or None,
            split_manifest_path=args.split_manifest or None,
            eval_split=args.eval_split,
            include_no_rag=not args.skip_no_rag,
            audit_md_path=args.audit_md or None,
            gap_len_mode=args.gap_len_mode,
            use_tlg_categories=not args.no_tlg_categories,
            allow_local_fallback=False if args.no_fallback else None,
            include_quarantined=args.include_quarantined,
            checkpoint_dir=args.checkpoint_dir or None,
            resume=not args.no_resume,
            audit_only=args.audit_only,
            workers=max(1, args.workers),
            skip_compiled=args.skip_compiled,
            recompute_only=args.recompute_only,
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.max_tokens,
            limit=args.limit,
            max_cost_usd=args.max_cost_usd,
            icl_demos=args.icl_demos,
            icl_encoder=args.icl_encoder,
            ablate_zero_shot=args.ablate_zero_shot,
            include_lexicon_ablation=False if args.no_lexicon_ablation else None,
            prompt_profile=args.prompt_profile,
            generate_cot=args.generate_cot,
            max_consecutive_refusals=args.max_consecutive_refusals,
            max_total_refusals=args.max_total_refusals,
            request_delay=args.request_delay,
            use_cache=args.use_cache,
        )
        if args.audit_only:
            return

        # In modalità recompute-only preserva `corpus_size` da un JSON esistente se il retriever non è stato caricato
        if args.recompute_only and not report.get("corpus_size"):
            for candidate_json in (args.output_json, "eval/results/predictions/rag_test_retrieval_evaluation.json"):
                if candidate_json and Path(candidate_json).is_file():
                    try:
                        prev = json.loads(Path(candidate_json).read_text(encoding="utf-8"))
                        if prev.get("corpus_size"):
                            report["corpus_size"] = int(prev["corpus_size"])
                            break
                    except Exception:
                        pass

        md_report = format_rag_test_evaluation_markdown(report)
        print("\n" + md_report + "\n")

        if args.output_md:
            md_path = Path(args.output_md)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(md_report, encoding="utf-8")
            print(f"Report Markdown salvato in '{md_path}'.")
        if args.output_csv:
            _save_rag_test_predictions_csv(report, Path(args.output_csv))
            print(f"Predizioni salvate in '{args.output_csv}'.")
        if args.output_json:
            out_path = Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Risultati JSON salvati in '{out_path}'.")
        return

    retriever = (
        get_or_build_default_retriever(
            index_dir=RAG_INDEX_DIR,
            embedder_checkpoint=RAG_DEFAULT_EMBEDDER,
        )
        if args.top_k_passages > 0
        else None
    )

    if args.csv_path or args.compare_no_rag:
        csv_target = args.csv_path or "test_abs.csv"
        all_cases = load_cases_from_test_abs_csv(
            csv_path=csv_target,
            max_cases=args.max_cases,
            policy=args.policy,
        )
        report = evaluate_rag_impact_on_test_abs(
            cases=all_cases,
            csv_path=csv_target,
            checkpoint=args.lm,
            backend=args.backend,
            retriever=retriever,
            top_k_passages=max(1, args.top_k_passages),
            compiled_program_path=args.compiled_path,
            allow_local_fallback=False if args.no_fallback else None,
            reasoning_effort=args.reasoning_effort,
            max_tokens=args.max_tokens,
        )
        md_report = format_rag_impact_markdown(report, model_name=args.lm)
        print("\n" + md_report + "\n")

        if args.output_md:
            md_path = Path(args.output_md)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(md_report, encoding="utf-8")
            print(f"Report Markdown salvato in '{md_path}'.")

        if args.output_csv and report.get("case_records"):
            import pandas as pd

            csv_out_path = Path(args.output_csv)
            csv_out_path.parent.mkdir(parents=True, exist_ok=True)
            rows_for_csv = []
            for r in report["case_records"]:
                atts = r.get("top1_attestations") or []
                att_str = "; ".join(
                    f"[{a['corpus_id']}" + (f" | {a['source_id']}]" if a.get("source_id") else "]") + f" {a.get('attested_form', '')} ({a.get('doc_freq', 1)} doc.)"
                    for a in atts
                )
                rows_for_csv.append(
                    {
                        "case_id": r["case_id"],
                        "papyrus": r["papyrus"],
                        "policy": r["policy"],
                        "context_with_gap": r["context_with_gap"],
                        "gold": r["gold"],
                        "no_rag_top1": r["no_rag_top1"],
                        "no_rag_hit_top1": r["no_rag_hit_top1"],
                        "no_rag_hit_top5": r["no_rag_hit_top5"],
                        "with_rag_top1": r["with_rag_top1"],
                        "with_rag_hit_top1": r["with_rag_hit_top1"],
                        "with_rag_hit_top5": r["with_rag_hit_top5"],
                        "gold_attested_in_corpus": r["gold_attested_in_corpus"],
                        "corpus_attestations": att_str,
                        "philological_reasoning": r["philological_reasoning"],
                    }
                )
            pd.DataFrame(rows_for_csv).to_csv(csv_out_path, index=False)
            print(f"Predizioni e attestazioni salvate in '{csv_out_path}'.")

        if args.output_json:
            out_path = Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Risultati JSON salvati in '{out_path}'.")
        return

    from scripts.evaluate_comparison import load_cases_by_policy

    max_c = args.max_cases if args.max_cases is not None else 100
    cases_by_policy = load_cases_by_policy(
        dataset_name=args.eval_dataset,
        split=args.split,
        max_cases=max_c,
        policy=args.policy,
    )
    all_cases = []
    for pol, pol_cases in cases_by_policy.items():
        for c in pol_cases:
            c.gap_type = pol
            all_cases.append(c)

    if args.compare_compiled:
        if not args.compiled_path:
            raise ValueError(
                "--compare-compiled richiede --compiled-path <percorso_file.json>."
            )
        comp_report = evaluate_rag_compiled_vs_baseline(
            cases=all_cases,
            compiled_program_path=args.compiled_path,
            checkpoint=args.lm,
            backend=args.backend,
            retriever=retriever,
            top_k_passages=args.top_k_passages,
        )
        comp_md = format_rag_compiled_comparison_markdown(comp_report, model_name=args.lm)
        print("\n" + comp_md + "\n")

        if args.output_md:
            md_path = Path(args.output_md)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(comp_md, encoding="utf-8")
            print(f"Report Markdown salvato in '{md_path}'.")
        if args.output_json:
            out_path = Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(comp_report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"Risultati salvati in '{out_path}'.")
        return

    results = evaluate_rag_on_cases(
        cases=all_cases,
        checkpoint=args.lm,
        backend=args.backend,
        retriever=retriever,
        top_k_passages=args.top_k_passages,
        compiled_program_path=args.compiled_path,
        allow_local_fallback=False if args.no_fallback else None,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
    )

    md_table = format_rag_evaluation_markdown(results, model_name=args.lm)
    print("\n" + md_table + "\n")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Risultati salvati in '{out_path}'.")


if __name__ == "__main__":
    main()
