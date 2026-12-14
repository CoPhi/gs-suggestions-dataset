"""
Modulo di Valutazione IR e Ablation Isolata per il Retriever Ibrido (`GreekHybridRetriever`).

Valuta la componente di retrieval indipendentemente dal modello generativo (0 chiamate LLM),
confrontando tre configurazioni sullo stesso indice e sullo stesso subset stratificato:
- `bm25_only` (`lexical_weight=1.0, semantic_weight=0.0`)
- `dense_only` (`lexical_weight=0.0, semantic_weight=1.0`)
- `hybrid_rrf` (`lexical_weight=0.55, semantic_weight=0.45`)

Calcola metriche IR standard (`Hit@1/3/5/10/20`, `Plausible Hit@K`, `MRR@20`, `nDCG@5/10`,
`Corpus Ceiling` e `Conditional Recall@5`), la metrica secondaria `Author/Parallel Hit@K`
sui casi annotati con `gold_parallels` e i test di significatività McNemar su `Hit@5`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from backend.config.settings import RAG_DEFAULT_EMBEDDER, RAG_INDEX_DIR
from backend.core.preprocess import normalize_greek
from models.rag.evaluation import compute_mcnemar_exact
from models.rag.modules import extract_lacuna_metadata
from models.rag.rag_test_dataset import (
    RagTestCase,
    _compute_file_sha256,
    load_rag_test_dataset,
    load_split_manifest,
    load_subset_manifest,
    sample_balanced_subset,
    save_subset_manifest,
)
from models.rag.retriever import (
    GreekHybridRetriever,
    _is_overlapping_leakage,
    get_or_build_default_retriever,
    normalize_for_retrieval,
    parse_passage_metadata,
)

DEFAULT_ABLATION_CONFIGS: tuple[tuple[str, float, float], ...] = (
    ("bm25_only", 1.0, 0.0),
    ("dense_only", 0.0, 1.0),
    ("hybrid_rrf", 0.55, 0.45),
)

# Mappa canonica degli autori classici tra abbreviazioni filologiche (`gold_parallels`) e header del corpus TLG/DCLP
_AUTHOR_PATTERNS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("plato", (r"\bplat(?:o|one)?(?=\.|\b)",), ("plato", "platone")),
    ("aristotle", (r"\barist(?:ot(?:el[ei]s?)?)?(?=\.|\b)",), ("aristot", "aristotele")),
    ("philodemus", (r"\bphilod(?:em(?:us)?)?(?=\.|\b)", r"\bfilodemo\b"), ("philodem", "p.herc", "pherc")),
    ("epicurus", (r"\bepic(?:ur(?:us)?)?(?=\.|\b)",), ("epicur",)),
    ("xenophon", (r"\bxen(?:oph(?:on)?)?(?=\.|\b)", r"\bsenofonte\b"), ("xenoph",)),
    ("lysias", (r"\blys(?:ias)?(?=\.|\b)", r"\blisia\b"), ("lysias",)),
    ("thucydides", (r"\bthuc(?:yd(?:ides)?)?(?=\.|\b)", r"\btucidide\b"), ("thucyd",)),
    ("homer", (r"\bhom(?:er(?:us)?)?(?=\.|\b)", r"\bil(?=\.)", r"\bod(?=\.)", r"\bomero\b"), ("homer", "ilias", "odyssea")),
    ("demosthenes", (r"\bdem(?:osth(?:enes)?)?(?=\.|\b)",), ("demosth",)),
    ("isocrates", (r"\bisocr(?:ates)?(?=\.|\b)",), ("isocr",)),
    ("dionysius_hal", (r"\bdion\.?\s*hal(?=\.|\b)", r"\bdionigi\b"), ("dionysius hal", "dionysii")),
    ("galen", (r"\bgal(?:en(?:us)?)?(?=\.|\b)",), ("galen",)),
    ("plutarch", (r"\bplut(?:arch(?:us)?)?(?=\.|\b)",), ("plutarch",)),
    ("sextus", (r"\bsext(?:us)?(?=\.|\b)",), ("sextus",)),
    ("diogenes_laert", (r"\bdiog\.?\s*laert(?=\.|\b)", r"\bd\.?\s*l(?=\.|\b)"), ("diogenes laert",)),
    ("stobaeus", (r"\bstob(?:aeus)?(?=\.|\b)",), ("stobaeus",)),
    ("polybius", (r"\bpolyb(?:ius)?(?=\.|\b)",), ("polyb",)),
    ("euripides", (r"\beur(?:ip(?:ides)?)?(?=\.|\b)",), ("eurip",)),
    ("sophocles", (r"\bsoph(?:ocl(?:es)?)?(?=\.|\b)",), ("sophocl",)),
    ("aeschylus", (r"\baesch(?:yl(?:us)?)?(?=\.|\b)",), ("aeschyl",)),
    ("herodotus", (r"\bherod(?:ot(?:us)?)?(?=\.|\b)", r"\bhdt(?=\.|\b)"), ("herodot",)),
    ("chrysippus", (r"\bchrysipp(?:us)?\b", r"\bsvf\b"), ("chrysipp",)),
    ("theophrastus", (r"\btheophr(?:ast(?:us)?)?(?=\.|\b)",), ("theophr",)),
    ("democritus", (r"\bdemocr(?:it(?:us)?)?(?=\.|\b)",), ("democr",)),
    ("hermogenes", (r"\bhermog(?:en(?:es)?)?(?=\.|\b)",), ("hermog",)),
    ("philo", (r"\bphilo(?:n)?\b", r"\bfilone\b"), ("philo ", "philo,")),
)

_GREEK_SEQ_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]+(?:\s+[\u0370-\u03FF\u1F00-\u1FFF]+)*")


def _norm_greek_words(text: str) -> str:
    """Normalizza il testo greco preservando gli spazi tra parole per il matching multi-parola."""
    norm = normalize_greek(text or "", case_folding="fold", strip_diacritics_flag=True)
    norm = re.sub(r"[^\w\s]", " ", norm)
    return re.sub(r"\s+", " ", norm).strip()


def _norm_greek_compact(text: str) -> str:
    """Normalizza il testo greco rimuovendo diacritici e spazi (scriptio continua)."""
    norm = normalize_greek(text or "", case_folding="fold", strip_diacritics_flag=True)
    return re.sub(r"[\W\d_]+", "", norm).strip()


def extract_parallel_signals(gold_parallels: str) -> tuple[set[str], list[str]]:
    """
    Estrae i segnali di confronto da `gold_parallels`:
    1. Set di chiavi autore canoniche riconosciute dalle abbreviazioni filologiche.
    2. Sequenze greche inline sufficientemente distintive (>= 2 parole oppure >= 5 caratteri).
    """
    raw = (gold_parallels or "").strip()
    if not raw:
        return set(), []

    low = raw.lower()
    author_keys: set[str] = set()
    for canon, patterns, _header_tokens in _AUTHOR_PATTERNS:
        if any(re.search(pat, low) for pat in patterns):
            author_keys.add(canon)

    greek_phrases: list[str] = []
    seen_phrases: set[str] = set()
    for match in _GREEK_SEQ_RE.findall(raw):
        norm_seq = _norm_greek_words(match)
        compact = norm_seq.replace(" ", "")
        words = norm_seq.split()
        if (len(words) >= 2 or len(compact) >= 5) and norm_seq not in seen_phrases:
            seen_phrases.add(norm_seq)
            greek_phrases.append(norm_seq)

    return author_keys, greek_phrases


def passage_matches_parallel(
    raw_passage: str,
    author_keys: set[str],
    greek_phrases: list[str],
) -> bool:
    """Verifica se un passaggio recuperato corrisponde all'autore o alla frase greca di `gold_parallels`."""
    if not raw_passage or (not author_keys and not greek_phrases):
        return False

    meta = parse_passage_metadata(raw_passage)
    header_low = f"{meta.get('corpus_id', '')} {meta.get('source_id', '')}".lower()
    if author_keys:
        for canon, _patterns, header_tokens in _AUTHOR_PATTERNS:
            if canon in author_keys and any(tok in header_low for tok in header_tokens):
                return True

    if greek_phrases:
        body_words = _norm_greek_words(meta.get("passage", ""))
        body_compact = body_words.replace(" ", "")
        for phrase in greek_phrases:
            if " " in phrase:
                if phrase in body_words or phrase.replace(" ", "") in body_compact:
                    return True
            elif re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", body_words):
                return True
    return False


def _extract_reconstructed_targets(
    case: RagTestCase,
    include_alternatives: bool = False,
) -> list[str]:
    """Costruisce le forme lessicali intere attese (`word_prefix + supp + word_suffix`) normalizzate."""
    meta = extract_lacuna_metadata(case.x)
    w_pref = str(meta.get("word_prefix") or "")
    w_suff = str(meta.get("word_suffix") or "")

    supps = list(case.y or [])
    if include_alternatives:
        supps.extend(case.alternatives or [])

    targets: list[str] = []
    seen: set[str] = set()
    for supp in supps:
        reconstructed = f"{w_pref}{supp}{w_suff}".strip()
        norm_w = _norm_greek_words(reconstructed)
        if norm_w and norm_w not in seen:
            seen.add(norm_w)
            targets.append(norm_w)
    return targets


def passage_matches_targets(
    raw_passage: str,
    targets: Sequence[str],
    is_multi_word: bool = False,
) -> bool:
    """Verifica la presenza oggettiva della forma ricostruita nel testo di un passaggio recuperato."""
    if not raw_passage or not targets:
        return False

    meta = parse_passage_metadata(raw_passage)
    body = meta.get("passage", "")
    body_words = _norm_greek_words(body)
    if not body_words:
        return False
    body_word_set = set(body_words.split())
    body_compact = body_words.replace(" ", "") if is_multi_word else ""

    for tgt in targets:
        if " " in tgt or is_multi_word:
            if f" {tgt} " in f" {body_words} ":
                return True
            tgt_compact = tgt.replace(" ", "")
            if len(tgt_compact) >= 4 and tgt_compact in body_compact:
                return True
        else:
            if tgt in body_word_set:
                return True
    return False


def count_corpus_relevant_docs(
    case: RagTestCase,
    retriever: GreekHybridRetriever,
    targets: Sequence[str],
    max_count: int = 20,
) -> int:
    """
    Conta i documenti dell'indice globale che attestano almeno una forma target
    (escludendo gli overlap con la query per coerenza col filtro anti-leakage).
    Interrompe a `max_count` perché `Corpus Ceiling` e `IDCG@K` saturano oltre `max(ks)`.
    """
    if not targets:
        return 0

    query_norm = normalize_for_retrieval(case.x)
    lex_idx = retriever.lexical_index

    candidate_doc_ids: set[int] = set()
    for tgt in targets:
        words = tgt.split()
        if not words:
            continue
        # Usa i postings della prima parola (o della forma intera) per evitare scansioni complete su 20k doc
        key = f"w:{words[0]}"
        postings = (
            lex_idx.get_postings(key)
            if hasattr(lex_idx, "get_postings")
            else list(lex_idx.postings.get(key, ()))
        )
        for doc_idx, _tf in postings:
            candidate_doc_ids.add(int(doc_idx))

    rel_count = 0
    for doc_idx in candidate_doc_ids:
        if doc_idx < 0 or doc_idx >= len(retriever.corpus):
            continue
        raw_p = retriever.corpus[doc_idx]
        meta = parse_passage_metadata(raw_p)
        clean_p = meta.get("passage", "")
        if not clean_p:
            continue
        if query_norm and _is_overlapping_leakage(query_norm, normalize_for_retrieval(clean_p)):
            continue
        if passage_matches_targets(raw_p, targets, is_multi_word=case.is_multi_word):
            rel_count += 1
            if max_count > 0 and rel_count >= max_count:
                break
    return rel_count


def _compute_dcg_at_k(relevances: Sequence[int], k: int) -> float:
    dcg = 0.0
    for idx, rel in enumerate(relevances[:k], 1):
        if rel > 0:
            dcg += 1.0 / math.log2(idx + 1)
    return dcg


def compute_retrieval_bucket_metrics(
    records: Sequence[dict[str, Any]],
    ks: Sequence[int] = (1, 3, 5, 10, 15, 20),
) -> dict[str, float]:
    """Calcola le metriche IR aggregate (`Hit@K`, `Plausible Hit@K`, `MRR@20`, `nDCG@5/10`, latenza)."""
    n = len(records)
    if n == 0:
        empty: dict[str, float] = {
            "num_cases": 0.0,
            "plausible_hit@5": 0.0,
            "plausible_hit@20": 0.0,
            "mrr@20": 0.0,
            "ndcg@5": 0.0,
            "ndcg@10": 0.0,
            "mean_latency_ms": 0.0,
        }
        for k_val in ks:
            empty[f"hit@{k_val}"] = 0.0
        return empty

    hits = {k_val: 0 for k_val in ks}
    plaus_5 = 0
    plaus_20 = 0
    mrrs: list[float] = []
    ndcg5s: list[float] = []
    ndcg10s: list[float] = []
    latencies: list[float] = []

    for rec in records:
        rel_gold: list[int] = list(rec.get("rel_gold") or [])
        rel_plaus: list[int] = list(rec.get("rel_plaus") or [])
        global_rel = int(rec.get("global_rel_count") or 0)

        for k_val in ks:
            if any(rel_gold[:k_val]):
                hits[k_val] += 1
        if any(rel_plaus[:5]):
            plaus_5 += 1
        if any(rel_plaus[:20]):
            plaus_20 += 1

        rr = 0.0
        for rank_idx, rel in enumerate(rel_gold[:20], 1):
            if rel > 0:
                rr = 1.0 / rank_idx
                break
        mrrs.append(rr)

        for k_ndcg, target_list in ((5, ndcg5s), (10, ndcg10s)):
            ideal_n = min(k_ndcg, max(global_rel, sum(rel_gold[:k_ndcg])))
            if ideal_n <= 0:
                target_list.append(0.0)
            else:
                idcg = _compute_dcg_at_k([1] * ideal_n, k_ndcg)
                dcg = _compute_dcg_at_k(rel_gold, k_ndcg)
                target_list.append(dcg / idcg if idcg > 0 else 0.0)

        latencies.append(float(rec.get("latency_ms", 0.0) or 0.0))

    out: dict[str, float] = {"num_cases": float(n)}
    for k_val in ks:
        out[f"hit@{k_val}"] = round((hits[k_val] / n) * 100.0, 2)
    out["plausible_hit@5"] = round((plaus_5 / n) * 100.0, 2)
    out["plausible_hit@20"] = round((plaus_20 / n) * 100.0, 2)
    out["mrr@20"] = round(float(np.mean(mrrs)) * 100.0, 2)
    out["ndcg@5"] = round(float(np.mean(ndcg5s)) * 100.0, 2)
    out["ndcg@10"] = round(float(np.mean(ndcg10s)) * 100.0, 2)
    out["mean_latency_ms"] = round(float(np.mean(latencies)), 2)
    return out


def _compute_parallel_bucket_metrics(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Calcola `Author/Parallel Hit@5/10/20` e `MRR` sui soli casi con `gold_parallels` valutabile."""
    evaluable = [r for r in records if r.get("has_parallel_signals")]
    n = len(evaluable)
    if n == 0:
        return {
            "n_evaluable": 0.0,
            "author_parallel_hit@5": 0.0,
            "author_parallel_hit@10": 0.0,
            "author_parallel_hit@20": 0.0,
            "author_parallel_mrr": 0.0,
        }
    h5 = 0
    h10 = 0
    h20 = 0
    mrrs: list[float] = []
    for rec in evaluable:
        rel_p = list(rec.get("rel_parallel") or [])
        if any(rel_p[:5]):
            h5 += 1
        if any(rel_p[:10]):
            h10 += 1
        if any(rel_p[:20]):
            h20 += 1
        rr = 0.0
        for idx, val in enumerate(rel_p[:20], 1):
            if val > 0:
                rr = 1.0 / idx
                break
        mrrs.append(rr)
    return {
        "n_evaluable": float(n),
        "author_parallel_hit@5": round((h5 / n) * 100.0, 2),
        "author_parallel_hit@10": round((h10 / n) * 100.0, 2),
        "author_parallel_hit@20": round((h20 / n) * 100.0, 2),
        "author_parallel_mrr": round(float(np.mean(mrrs)) * 100.0, 2),
    }


def evaluate_retriever_ablation(
    cases: Sequence[RagTestCase],
    retriever: GreekHybridRetriever,
    ks: Sequence[int] = (1, 3, 5, 10, 15, 20),
    configs: Sequence[tuple[str, float, float]] = DEFAULT_ABLATION_CONFIGS,
) -> dict[str, Any]:
    """
    Esegue la valutazione comparativa (ablation) del retriever su `BM25-only`, `Dense-only`
    e `Hybrid RRF` in un singolo pass (pre-calcolando BM25 e batch embedding delle query)
    e preservando i pesi originali del retriever.
    """
    max_k = max(20, max(ks))
    candidate_pool_size = min(len(retriever.corpus), max(max_k * 5, 25))
    rrf_k = int(getattr(retriever, "rrf_k", 60))

    # Pre-calcola target gold/plausibili, Corpus Ceiling (con early-stop a max_k) e query arricchite
    precomputed: dict[str, dict[str, Any]] = {}
    ceiling_count = 0
    parallel_count = 0
    for case in cases:
        meta = extract_lacuna_metadata(case.x)
        clean_ctx = str(meta.get("context_with_gap") or case.x)
        w_pref = str(meta.get("word_prefix") or "")
        w_suff = str(meta.get("word_suffix") or "")

        gold_targets = _extract_reconstructed_targets(case, include_alternatives=False)
        plaus_targets = _extract_reconstructed_targets(case, include_alternatives=True)
        global_rel = count_corpus_relevant_docs(case, retriever, gold_targets, max_count=max_k)
        if global_rel > 0:
            ceiling_count += 1
        author_keys, greek_phrases = extract_parallel_signals(case.gold_parallels)
        has_parallel = bool(author_keys or greek_phrases)
        if has_parallel:
            parallel_count += 1

        # Costruisce il piano di query condiviso con GreekHybridRetriever.forward (Dual-Path + Multi-View)
        t_plan0 = time.perf_counter()
        plan = retriever.prepare_query_plan(
            query=clean_ctx,
            word_prefix=w_pref,
            word_suffix=w_suff,
            min_chars=meta.get("min_chars"),
            max_chars=meta.get("max_chars"),
            exclude_query_overlap=True,
        )
        plan_ms = (time.perf_counter() - t_plan0) * 1000.0

        precomputed[case.case_id] = {
            "clean_context": clean_ctx,
            "enriched_query": plan["enriched_query"],
            "query_norm": plan["query_norm"],
            "dense_queries": plan["dense_queries"],
            "span_doc_ranking": plan["span_doc_ranking"],
            "eff_span_weight": float(plan["eff_span_weight"]),
            "plan_latency_ms": plan_ms,
            "word_prefix": w_pref,
            "word_suffix": w_suff,
            "gold_targets": gold_targets,
            "plaus_targets": plaus_targets,
            "global_rel_count": global_rel,
            "author_keys": author_keys,
            "greek_phrases": greek_phrases,
            "has_parallel_signals": has_parallel,
        }

    orig_lex_w = retriever.lexical_weight
    orig_sem_w = retriever.semantic_weight
    dense_ready = bool(retriever.enable_dense and retriever.dspy_embeddings is not None)

    # 1. Un solo passaggio lessicale BM25 per tutti i casi
    lex_results_by_id: dict[str, list[tuple[int, float]]] = {}
    lex_latency_by_id: dict[str, float] = {}
    if any(lex_w > 0 for _n, lex_w, _s in configs):
        for case in cases:
            info = precomputed[case.case_id]
            t0 = time.perf_counter()
            lex_results_by_id[case.case_id] = retriever.lexical_index.search(
                info["enriched_query"],
                top_k=candidate_pool_size,
            )
            lex_latency_by_id[case.case_id] = (time.perf_counter() - t0) * 1000.0
        print(f"[Retrieval] Ranking BM25 completato per {len(cases)} query", flush=True)

    # 2. Un solo passaggio denso Multi-View batched per tutti i casi
    dense_indices_by_id: dict[str, list[int]] = {}
    dense_latency_by_id: dict[str, float] = {}
    if dense_ready and cases and any(sem_w > 0 for _n, _l, sem_w in configs):
        corpus_emb = getattr(retriever.dspy_embeddings, "corpus_embeddings", None)
        if (
            isinstance(corpus_emb, np.ndarray)
            and corpus_emb.ndim == 2
            and corpus_emb.shape[0] == len(retriever.corpus)
            and retriever.dspy_embedder is not None
        ):
            t_dense_start = time.perf_counter()
            flat_queries: list[str] = []
            case_slices: list[tuple[int, int]] = []
            for c in cases:
                d_qs = precomputed[c.case_id]["dense_queries"] or [
                    precomputed[c.case_id]["query_norm"] or precomputed[c.case_id]["enriched_query"]
                ]
                start_i = len(flat_queries)
                flat_queries.extend(d_qs)
                case_slices.append((start_i, len(flat_queries)))

            all_q_embs = np.asarray(retriever.dspy_embedder(flat_queries), dtype=np.float32)
            all_q_norms = np.maximum(np.linalg.norm(all_q_embs, axis=1, keepdims=True), 1e-12)
            all_q_normed = all_q_embs / all_q_norms

            w_h = min(0.8, max(0.0, float(getattr(retriever, "dense_hypothesis_weight", 0.40))))
            fused_rows: list[np.ndarray] = []
            for start_i, end_i in case_slices:
                if end_i - start_i > 1:
                    hyp_mean = np.mean(all_q_normed[start_i + 1 : end_i], axis=0)
                    fused = (1.0 - w_h) * all_q_normed[start_i] + w_h * hyp_mean
                    fused = fused / max(float(np.linalg.norm(fused)), 1e-12)
                    fused_rows.append(fused.astype(np.float32))
                else:
                    fused_rows.append(all_q_normed[start_i].astype(np.float32))
            q_embs_norm = np.vstack(fused_rows)

            c_embs = np.asarray(corpus_emb, dtype=np.float32)
            c_norms = np.maximum(np.linalg.norm(c_embs, axis=1, keepdims=True), 1e-12)
            c_embs_norm = c_embs / c_norms

            sim_mat = q_embs_norm @ c_embs_norm.T
            n_corpus = c_embs_norm.shape[0]
            for row_idx, case in enumerate(cases):
                scores_row = sim_mat[row_idx]
                if candidate_pool_size < n_corpus:
                    top_unsorted = np.argpartition(scores_row, -candidate_pool_size)[-candidate_pool_size:]
                    top_sorted = top_unsorted[np.argsort(scores_row[top_unsorted])[::-1]]
                else:
                    top_sorted = np.argsort(scores_row)[::-1][:candidate_pool_size]
                dense_indices_by_id[case.case_id] = [int(i) for i in top_sorted]
            per_q_ms = ((time.perf_counter() - t_dense_start) * 1000.0) / len(cases)
            for case in cases:
                dense_latency_by_id[case.case_id] = per_q_ms
        else:
            # Fallback generico per embedder/indici custom (es. FAISS o mock in unit test)
            for case in cases:
                info = precomputed[case.case_id]
                t0 = time.perf_counter()
                dense_indices_by_id[case.case_id] = retriever._search_dense_multi_view(
                    dense_queries=info["dense_queries"],
                    top_k=candidate_pool_size,
                )
                dense_latency_by_id[case.case_id] = (time.perf_counter() - t0) * 1000.0
        print(f"[Retrieval] Ranking Dense completato per {len(cases)} query", flush=True)

    # Cache locale per evitare ri-normalizzazioni ripetute dei passaggi durante il filtro anti-leakage
    passage_norm_cache: dict[int, str] = {}

    def _get_passage_norm(doc_idx: int) -> str:
        cached_norm = passage_norm_cache.get(doc_idx)
        if cached_norm is None:
            cached_norm = normalize_for_retrieval(retriever.corpus[doc_idx])
            passage_norm_cache[doc_idx] = cached_norm
        return cached_norm

    config_results: dict[str, Any] = {}
    hit5_by_config: dict[str, list[bool]] = {}
    skipped_configs: list[str] = []

    try:
        for cfg_name, lex_w, sem_w in configs:
            if sem_w > 0 and lex_w <= 0 and not dense_ready:
                skipped_configs.append(cfg_name)
                print(f"[Retrieval Ablation] Config '{cfg_name}' saltata (dense retrieval non attivo).", flush=True)
                continue

            retriever.lexical_weight = float(lex_w)
            retriever.semantic_weight = float(sem_w)

            cfg_records: list[dict[str, Any]] = []
            for idx, case in enumerate(cases, 1):
                info = precomputed[case.case_id]
                t_rrf0 = time.perf_counter()
                rrf_scores: dict[int, float] = defaultdict(float)

                if lex_w > 0:
                    for rank_idx, (doc_idx, _score) in enumerate(lex_results_by_id.get(case.case_id, ())):
                        rrf_scores[int(doc_idx)] += float(lex_w) / (rrf_k + rank_idx + 1)

                    eff_span_w = info["eff_span_weight"]
                    if eff_span_w > 0 and info["span_doc_ranking"]:
                        for rank_idx, doc_idx in enumerate(info["span_doc_ranking"][:candidate_pool_size]):
                            rrf_scores[int(doc_idx)] += eff_span_w / (rrf_k + rank_idx + 1)

                if sem_w > 0 and dense_ready:
                    for rank_idx, doc_idx in enumerate(dense_indices_by_id.get(case.case_id, ())):
                        rrf_scores[int(doc_idx)] += float(sem_w) / (rrf_k + rank_idx + 1)

                if not rrf_scores:
                    for fallback_idx in range(min(max_k, len(retriever.corpus))):
                        rrf_scores[fallback_idx] = 1.0 / (rrf_k + fallback_idx + 1)

                sorted_candidates = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
                passages: list[str] = []
                q_norm = info["query_norm"]
                for doc_idx, _score in sorted_candidates:
                    if q_norm and _is_overlapping_leakage(q_norm, _get_passage_norm(doc_idx)):
                        continue
                    passages.append(retriever.corpus[doc_idx])
                    if len(passages) >= max_k:
                        break

                rrf_ms = (time.perf_counter() - t_rrf0) * 1000.0
                est_latency_ms = round(
                    info["plan_latency_ms"]
                    + (lex_latency_by_id.get(case.case_id, 0.0) if lex_w > 0 else 0.0)
                    + (dense_latency_by_id.get(case.case_id, 0.0) if (sem_w > 0 and dense_ready) else 0.0)
                    + rrf_ms,
                    2,
                )

                rel_gold = [
                    1 if passage_matches_targets(p, info["gold_targets"], is_multi_word=case.is_multi_word) else 0
                    for p in passages
                ]
                rel_plaus = [
                    1 if passage_matches_targets(p, info["plaus_targets"], is_multi_word=case.is_multi_word) else 0
                    for p in passages
                ]
                rel_parallel = [
                    1 if (
                        info["has_parallel_signals"]
                        and passage_matches_parallel(p, info["author_keys"], info["greek_phrases"])
                    )
                    else 0
                    for p in passages
                ]
                cfg_records.append(
                    {
                        "case_id": case.case_id,
                        "difficulty": case.difficulty,
                        "is_multi_word": case.is_multi_word,
                        "papyrus": case.papyrus,
                        "global_rel_count": info["global_rel_count"],
                        "has_parallel_signals": info["has_parallel_signals"],
                        "rel_gold": rel_gold,
                        "rel_plaus": rel_plaus,
                        "rel_parallel": rel_parallel,
                        "latency_ms": est_latency_ms,
                    }
                )
            print(f"[Retrieval | {cfg_name}] {len(cases)}/{len(cases)} query valutate", flush=True)

            hit5_by_config[cfg_name] = [any(r["rel_gold"][:5]) for r in cfg_records]

            ceiling_recs = [r for r in cfg_records if r["global_rel_count"] > 0]
            by_diff = {
                str(d): compute_retrieval_bucket_metrics(
                    [r for r in cfg_records if r["difficulty"] == d], ks=ks
                )
                for d in (1, 2, 3)
                if any(r["difficulty"] == d for r in cfg_records)
            }
            by_struct = {
                lbl: compute_retrieval_bucket_metrics(
                    [r for r in cfg_records if bool(r["is_multi_word"]) is flag], ks=ks
                )
                for lbl, flag in (("single_word", False), ("multi_word", True))
                if any(bool(r["is_multi_word"]) is flag for r in cfg_records)
            }
            by_pap = {
                pap: compute_retrieval_bucket_metrics(
                    [r for r in cfg_records if r["papyrus"] == pap], ks=ks
                )
                for pap in sorted({str(r["papyrus"]) for r in cfg_records})
            }

            config_results[cfg_name] = {
                "lexical_weight": float(lex_w),
                "semantic_weight": float(sem_w),
                "overall": compute_retrieval_bucket_metrics(cfg_records, ks=ks),
                "on_corpus_ceiling": compute_retrieval_bucket_metrics(ceiling_recs, ks=ks),
                "author_parallel": _compute_parallel_bucket_metrics(cfg_records),
                "by_difficulty": by_diff,
                "by_word_structure": by_struct,
                "by_papyrus": by_pap,
            }
    finally:
        # Ripristina sempre i pesi originali per evitare effetti collaterali sul retriever condiviso
        retriever.lexical_weight = orig_lex_w
        retriever.semantic_weight = orig_sem_w

    comparisons: dict[str, Any] = {}
    if "hybrid_rrf" in hit5_by_config:
        for base_cfg in ("bm25_only", "dense_only"):
            if base_cfg in hit5_by_config:
                comparisons[f"hybrid_rrf_vs_{base_cfg}_hit5"] = compute_mcnemar_exact(
                    hit5_by_config[base_cfg],
                    hit5_by_config["hybrid_rrf"],
                )

    n_total = len(cases)
    return {
        "corpus_size": len(retriever.corpus),
        "num_cases": n_total,
        "ks": list(ks),
        "corpus_ceiling_count": ceiling_count,
        "corpus_ceiling_rate": round((ceiling_count / n_total) * 100.0, 2) if n_total else 0.0,
        "author_parallel_evaluable_count": parallel_count,
        "skipped_configs": skipped_configs,
        "configs": config_results,
        "mcnemar_comparisons": comparisons,
    }


def format_retrieval_evaluation_markdown(report: dict[str, Any]) -> str:
    """Formatta in Markdown il report IR comparativo di ablation del retriever."""
    cfgs = report.get("configs") or {}
    lines = [
        "# Valutazione Isolata del Retrieval Ibrido & Ablation Study (0 Chiamate LLM)",
        "",
        f"- **Casi valutati**: `{report.get('num_cases', 0)}` | **Corpus indicizzato**: `{report.get('corpus_size', 0)}` passaggi",
        f"- **Corpus Ceiling (gold attestato nell'indice)**: `{report.get('corpus_ceiling_count', 0)}/{report.get('num_cases', 0)}` (`{report.get('corpus_ceiling_rate', 0.0):.2f}%`)",
        f"- **Casi con `gold_parallels` valutabili**: `{report.get('author_parallel_evaluable_count', 0)}`",
        "",
        "## 1. Ablation Study: BM25-Only vs Dense-Only vs Hybrid RRF",
        "",
        "| Configurazione | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | Hit@10 (%) | Hit@15 (%) | Hit@20 (%) | MRR@20 (%) | nDCG@5 (%) | Cond. Recall@5 (%) | Author/Parallel Hit@5 (%) | Latenza (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "bm25_only": "BM25-only (1.0 / 0.0)",
        "dense_only": "Dense-only (0.0 / 1.0)",
        "hybrid_rrf": "**Hybrid RRF (0.55 / 0.45)**",
    }
    for cfg_key, res in cfgs.items():
        ov = res.get("overall") or {}
        ceil_m = res.get("on_corpus_ceiling") or {}
        par_m = res.get("author_parallel") or {}
        lines.append(
            f"| {labels.get(cfg_key, cfg_key)} | {ov.get('hit@1', 0.0):.2f}% | {ov.get('hit@3', 0.0):.2f}% "
            f"| **{ov.get('hit@5', 0.0):.2f}%** | {ov.get('hit@10', 0.0):.2f}% | {ov.get('hit@15', 0.0):.2f}% | {ov.get('hit@20', 0.0):.2f}% "
            f"| {ov.get('mrr@20', 0.0):.2f}% | {ov.get('ndcg@5', 0.0):.2f}% "
            f"| {ceil_m.get('hit@5', 0.0):.2f}% | {par_m.get('author_parallel_hit@5', 0.0):.2f}% "
            f"| {ov.get('mean_latency_ms', 0.0):.1f} |"
        )

    comps = report.get("mcnemar_comparisons") or {}
    if comps:
        lines.extend(
            [
                "",
                "## 2. Significatività McNemar Esatta su Hit@5",
                "",
                "| Confronto | Both Right | Hybrid Helped ($b$) | Hybrid Hurt ($c$) | Net Gain | McNemar $p$ | Sig. |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for comp_name, mc in comps.items():
            lines.append(
                f"| `{comp_name}` | {int(mc.get('both_correct', 0))} | {int(mc.get('rag_helped', 0))} "
                f"| {int(mc.get('rag_hurt', 0))} | {int(mc.get('net_gain', 0)):+d} "
                f"| {mc.get('mcnemar_p', 1.0):.6f} | `{mc.get('significance', 'ns')}` |"
            )

    lines.extend(
        [
            "",
            "## 3. Breakdown Hybrid RRF per Difficoltà e Struttura",
            "",
            "| Segmento | Valore | Casi | Hit@1 (%) | Hit@5 (%) | Hit@20 (%) | MRR@20 (%) | nDCG@5 (%) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    hyb = cfgs.get("hybrid_rrf") or next(iter(cfgs.values()), {})
    for seg_title, seg_key in (("Difficoltà", "by_difficulty"), ("Struttura", "by_word_structure"), ("Papiro", "by_papyrus")):
        for b_key, b_m in (hyb.get(seg_key) or {}).items():
            lines.append(
                f"| {seg_title} | `{b_key}` | {int(b_m.get('num_cases', 0))} "
                f"| {b_m.get('hit@1', 0.0):.2f}% | **{b_m.get('hit@5', 0.0):.2f}%** "
                f"| {b_m.get('hit@20', 0.0):.2f}% | {b_m.get('mrr@20', 0.0):.2f}% | {b_m.get('ndcg@5', 0.0):.2f}% |"
            )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Valuta il retriever ibrido RAG (BM25 vs Dense vs Hybrid RRF) su rag-test-dataset.csv."
    )
    parser.add_argument(
        "--rag-test-csv",
        type=str,
        default="rag-test-dataset.csv",
        help="Percorso a rag-test-dataset.csv",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=500,
        help="Dimensione del subset stratificato da valutare",
    )
    parser.add_argument(
        "--subset-seed",
        type=int,
        default=42,
        help="Seed deterministico per il campionamento del subset",
    )
    parser.add_argument(
        "--subset-manifest",
        type=str,
        default="eval/results/manifests/rag_test_subset_500.json",
        help="Percorso al manifest JSON fisso del subset",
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
        "--output-md",
        type=str,
        default="eval/results/predictions/rag_test_retrieval_evaluation.md",
        help="Percorso report Markdown per la valutazione IR",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="eval/results/predictions/rag_test_retrieval_evaluation.json",
        help="Percorso output JSON per la valutazione IR",
    )
    args = parser.parse_args()

    all_valid, audit_report = load_rag_test_dataset(csv_path=args.rag_test_csv)
    current_csv_sha = _compute_file_sha256(Path(args.rag_test_csv))
    if args.split_manifest:
        manifest_path = Path(args.split_manifest)
        train_cases, test_cases, split_meta = load_split_manifest(manifest_path)
        manifest_csv_sha = str(split_meta.get("csv_sha256") or "").strip()
        if manifest_csv_sha and current_csv_sha and manifest_csv_sha != current_csv_sha:
            raise ValueError(
                f"Il manifest di split '{manifest_path}' ha csv_sha256='{manifest_csv_sha[:12]}...', "
                f"diverso dal CSV corrente '{args.rag_test_csv}' ('{current_csv_sha[:12]}...'). "
                "Rigenera lo split con `make rag-split-dataset`."
            )
        eval_cases = test_cases if args.eval_split == "test" else train_cases
        split_sum = (split_meta.get("split_summary") or {}).get(args.eval_split, {})
        subset_summary = {
            "target_size": split_sum.get("size", len(eval_cases)),
            "actual_size": len(eval_cases),
            "eval_split": args.eval_split,
            "counts_by_difficulty": split_sum.get("counts_by_difficulty", {}),
            "counts_by_papyrus": split_sum.get("counts_by_papyrus", {}),
        }
    else:
        manifest_path = Path(args.subset_manifest) if args.subset_manifest else None
        if manifest_path is not None and manifest_path.is_file():
            eval_cases, subset_summary = load_subset_manifest(manifest_path)
        else:
            eval_cases, subset_summary = sample_balanced_subset(
                all_valid,
                target_size=args.subset_size,
                seed=args.subset_seed,
            )
            if manifest_path is not None:
                save_subset_manifest(manifest_path, eval_cases, subset_summary, audit_report=audit_report)

    retriever = get_or_build_default_retriever(
        index_dir=RAG_INDEX_DIR,
        embedder_checkpoint=RAG_DEFAULT_EMBEDDER,
    )
    report = evaluate_retriever_ablation(cases=eval_cases, retriever=retriever)
    report["dataset"] = str(args.rag_test_csv)
    report["subset_manifest_path"] = str(manifest_path) if manifest_path else None
    report["split_manifest_path"] = str(args.split_manifest) if args.split_manifest else None
    report["eval_split"] = args.eval_split if args.split_manifest else None
    report["subset_summary"] = subset_summary

    md = format_retrieval_evaluation_markdown(report)
    print("\n" + md + "\n")

    if args.output_md:
        md_path = Path(args.output_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")
        print(f"Report Retrieval Markdown salvato in '{md_path}'.")
    if args.output_json:
        json_path = Path(args.output_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Risultati Retrieval JSON salvati in '{json_path}'.")


if __name__ == "__main__":
    main()
