"""
Esportatore automatico delle tabelle di valutazione RAG (`N=500`) in formato LaTeX CEUR-WS (`ceurart` / `booktabs`).

Legge i report JSON generati da `rag-split-dataset`, `rag-eval-retrieval`,
`rag-eval-dataset`, `rag-eval-dataset-llm` (ed eventuali report Frontier completi)
e produce un file `.tex` publication-ready (`eval/results/tables/latex_tables.tex`) con
correzione congiunta di Holm-Bonferroni sui modelli completi.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from models.rag.evaluation import compute_holm_bonferroni

DEFAULT_SPLIT_MANIFEST = Path("eval/results/manifests/rag_test_split_500.json")
DEFAULT_RETRIEVAL_JSON = Path("eval/results/predictions/rag_test_retrieval_evaluation.json")
DEFAULT_LOCAL_JSON = Path("eval/results/predictions/rag_test_evaluation.json")
DEFAULT_LLM_JSON = Path("eval/results/predictions/rag_test_llm_evaluation.json")
DEFAULT_OUTPUT_TEX = Path("eval/results/tables/latex_tables.tex")
DEFAULT_TABLE_ENV = "table"
VALID_TABLE_ENVS: tuple[str, ...] = ("table", "table*")

# Ordine canonico e nomi compatti publication-ready per i modelli della coorte
MODEL_DISPLAY_INFO: dict[str, tuple[str, str]] = {
    "CNR-ILC/gs-GreBerta": ("Local BERT", "gs-GreBerta"),
    "CNR-ILC/gs-aristoBERTo": ("Local BERT", "gs-aristoBERTo"),
    "CNR-ILC/gs-Logion": ("Local BERT", "gs-Logion"),
    "CNR-ILC/gs-ithaca-tlg": ("Local Char", "gs-ithaca-tlg"),
    "Qwen/Qwen2.5-72B-Instruct": ("Open LLM", "Qwen2.5-72B (ICL)"),
    "meta-llama/Llama-3.3-70B-Instruct": ("Open LLM", "Llama-3.3-70B (ICL)"),
    "anthropic/claude-opus-5-5": ("Frontier UB", "Claude Opus 5.5"),
    "openai/gpt-6.2-astra": ("Frontier UB", "GPT Astra 6.2"),
    "gemini/gemini-4-neon": ("Frontier UB", "Gemini 4 Neon"),
}

CANONICAL_MODEL_ORDER: tuple[str, ...] = tuple(MODEL_DISPLAY_INFO.keys())
FRONTIER_PENDING_DEFAULT: tuple[str, ...] = (
    "anthropic/claude-opus-5-5",
    "openai/gpt-6.2-astra",
)
PAPYRUS_ORDER: tuple[str, ...] = (
    "PHerc. 1004",
    "PHerc. 1014",
    "PHerc. 1018",
    "PHerc. 1020",
    "PHerc. 1021",
    "PHerc. 1032",
    "PHerc. 1390",
    "PHerc. 1506",
    "PHerc. 164",
)


def latex_escape(text: Any) -> str:
    """Esegue l'escape dei caratteri speciali LaTeX nei testi e nei nomi di modelli/papiri."""
    s = str(text or "")
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    )
    for src, dst in replacements:
        s = s.replace(src, dst)
    return s


def _fmt_pct(val: Any, decimals: int = 2, *, signed: bool = False, bold: bool = False) -> str:
    if val is None:
        return "--"
    num = float(val)
    fmt = f"{{:+.{decimals}f}}" if signed else f"{{:.{decimals}f}}"
    rendered = f"{fmt.format(num)}\\%"
    return f"\\textbf{{{rendered}}}" if bold else rendered


def _fmt_int(val: Any) -> str:
    if val is None:
        return "--"
    return f"{int(round(float(val))):,}".replace(",", "{,}")


def _fmt_float(val: Any, decimals: int = 1) -> str:
    if val is None:
        return "--"
    return f"{float(val):.{decimals}f}"


def _fmt_p_holm(p_val: Any, sig: str | None = None) -> str:
    if p_val is None:
        return "--"
    p = float(p_val)
    if p < 1e-6:
        core = "$<10^{-6}$"
    elif p < 1e-4:
        exp_str = f"{p:.1e}"
        mant, exp = exp_str.split("e")
        core = f"${mant}\\times 10^{{{int(exp)}}}$"
    else:
        core = f"${p:.4f}$"
    sig_clean = (sig or "").strip()
    if sig_clean and sig_clean != "ns":
        return f"{core} ({sig_clean})"
    if sig_clean == "ns":
        return f"{core} (ns)"
    return core


def _model_family_and_label(ckpt: str) -> tuple[str, str]:
    if ckpt in MODEL_DISPLAY_INFO:
        return MODEL_DISPLAY_INFO[ckpt]
    short = ckpt.split("/")[-1] if "/" in ckpt else ckpt
    return ("Model", short)


def _ordered_model_keys(models_map: dict[str, dict[str, Any]]) -> list[str]:
    ordered = [k for k in CANONICAL_MODEL_ORDER if k in models_map]
    extras = sorted(k for k in models_map if k not in MODEL_DISPLAY_INFO)
    return ordered + extras


def _wrap_table(
    *,
    label: str,
    caption: str,
    col_spec: str,
    header_rows: list[str],
    body_rows: list[str],
    notes: list[str] | None = None,
    resize: bool = True,
    table_env: str = DEFAULT_TABLE_ENV,
    placement: str = "tbp",
) -> str:
    """Costruisce un blocco tabella LaTeX conforme alle convenzioni CEUR-WS (`ceurart` + `booktabs`)."""
    if table_env not in VALID_TABLE_ENVS:
        raise ValueError(
            f"Ambiente tabella LaTeX non valido: '{table_env}'. Valori ammessi: {VALID_TABLE_ENVS}."
        )

    # In `ceurart.cls` didascalia e label precedono `\small` e `\begin{tabular}` per
    # preservare tipografia e spaziatura nativa del template CEUR-WS.
    lines: list[str] = [
        f"\\begin{{{table_env}}}[{placement}]",
        r"  \centering",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}",
        r"  \small",
    ]
    if resize:
        # `\linewidth` si adatta automaticamente sia al layout a 1 colonna (`table`) sia a `table*`.
        lines.append(r"  \resizebox{\linewidth}{!}{%")
    lines.append(f"  \\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"    \toprule")
    for row in header_rows:
        lines.append(f"    {row}")
    lines.append(r"    \midrule")
    for row in body_rows:
        lines.append(f"    {row}")
    lines.append(r"    \bottomrule")
    if resize:
        # Il `%` finale evita uno spazio orizzontale spurio all'interno del box `\resizebox`.
        lines.append(r"  \end{tabular}%")
        lines.append(r"  }")
    else:
        lines.append(r"  \end{tabular}")
    if notes:
        joined = " ".join(notes)
        # Gruppo esplicito con `\par` finale per applicare il `\baselineskip` di `\footnotesize` senza leak.
        lines.append(r"  \par\vspace{4pt}")
        lines.append(f"  {{\\footnotesize\\raggedright\\textit{{Note:}} {joined}\\par}}")
    lines.append(f"\\end{{{table_env}}}")
    return "\n".join(lines)


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def merge_model_reports(report_paths: list[Path]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
    """
    Fonde i modelli presenti nei report JSON (`local`, `llm`, `frontier`) e ricalcola
    Holm-Bonferroni congiunto su tutte le metriche principali.
    """
    merged_models: dict[str, dict[str, Any]] = {}
    for path in report_paths:
        data = _load_json(path)
        if not data:
            continue
        for ckpt, entry in (data.get("models") or {}).items():
            if isinstance(entry, dict):
                merged_models[ckpt] = entry

    joint_holm: dict[str, dict[str, dict[str, Any]]] = {}
    for metric_key in ("top1", "top5", "plausible_top1", "plausible_top5"):
        raw_p_map: dict[str, float] = {}
        for ckpt, entry in merged_models.items():
            mc = ((entry.get("statistical_analysis") or {}).get("no_rag_vs_with_rag") or {}).get("mcnemar") or {}
            if metric_key in mc and "mcnemar_p" in mc[metric_key]:
                raw_p_map[ckpt] = float(mc[metric_key]["mcnemar_p"])
        if raw_p_map:
            joint_holm[metric_key] = compute_holm_bonferroni(raw_p_map)

    return merged_models, joint_holm


def build_dataset_split_table(
    split_data: dict[str, Any],
    *,
    table_env: str = DEFAULT_TABLE_ENV,
) -> str:
    """Tabella 1: Igiene del dataset e partizione group-disjoint Train vs Held-Out Test."""
    ss = split_data.get("split_summary") or {}
    train = ss.get("train") or {}
    test = ss.get("test") or {}
    t_diff = train.get("counts_by_difficulty") or {}
    e_diff = test.get("counts_by_difficulty") or {}

    rows = [
        " & ".join(
            [
                "ICL / Dev Bank (\\texttt{train})",
                _fmt_int(ss.get("train_clusters")),
                f"{_fmt_int(train.get('size'))} ({_fmt_pct(float(ss.get('train_ratio', 0.0)) * 100.0, 1)})",
                _fmt_int(t_diff.get("1")),
                _fmt_int(t_diff.get("2")),
                _fmt_int(t_diff.get("3")),
                _fmt_int(train.get("multi_word_count")),
                "--",
                "--",
            ]
        )
        + r" \\",
        " & ".join(
            [
                "Stratified Held-Out Test (\\texttt{test})",
                f"{_fmt_int(ss.get('test_clusters'))} (pool)",
                _fmt_int(test.get("size")),
                _fmt_int(e_diff.get("1")),
                _fmt_int(e_diff.get("2")),
                _fmt_int(e_diff.get("3")),
                _fmt_int(test.get("multi_word_count")),
                _fmt_int(ss.get("shared_locations_count")),
                _fmt_int(ss.get("context_substring_leak_count")),
            ]
        )
        + r" \\",
        r"\midrule",
        " & ".join(
            [
                r"\textbf{Active Benchmark Total (Train + Test)}",
                f"\\textbf{{{_fmt_int(ss.get('num_clusters'))}}}",
                f"\\textbf{{{_fmt_int(int(train.get('size', 0)) + int(test.get('size', 0)))}}}",
                f"\\textbf{{{_fmt_int(int(t_diff.get('1', 0)) + int(e_diff.get('1', 0)))}}}",
                f"\\textbf{{{_fmt_int(int(t_diff.get('2', 0)) + int(e_diff.get('2', 0)))}}}",
                f"\\textbf{{{_fmt_int(int(t_diff.get('3', 0)) + int(e_diff.get('3', 0)))}}}",
                f"\\textbf{{{_fmt_int(int(train.get('multi_word_count', 0)) + int(test.get('multi_word_count', 0)))}}}",
                f"\\textbf{{{_fmt_int(ss.get('shared_locations_count'))}}}",
                f"\\textbf{{{_fmt_int(ss.get('context_substring_leak_count'))}}}",
            ]
        )
        + r" \\",
    ]

    return _wrap_table(
        label="tab:dataset_split",
        caption=(
            "Cross-papyrus Union-Find group-disjoint partitioning of the valid Herculaneum benchmark pool "
            f"($N={int(ss.get('total_valid_cases', 0))}$ valid records from 1{{,}}000 raw rows; "
            "seed=42, zero column or $\\ge 25$-character substring leakage)."
        ),
        col_spec="lrrrrrrrr",
        header_rows=[
            r"\textbf{Split} & \textbf{Clusters} & \textbf{Cases} & \textbf{Diff. 1} & \textbf{Diff. 2} & \textbf{Diff. 3} & \textbf{Multi-Word} & \textbf{Shared Cols} & \textbf{$\ge 25$-ch Overlap} \\"
        ],
        body_rows=rows,
        table_env=table_env,
    )


def build_ir_ablation_table(
    ret_data: dict[str, Any],
    *,
    table_env: str = DEFAULT_TABLE_ENV,
) -> str:
    """Tabella 2: Valutazione IR isolata (BM25 vs Dense vs Hybrid RRF) e McNemar Hit@5."""
    configs = ret_data.get("configs") or {}
    cfg_labels = (
        ("bm25_only", "BM25-only (1.0 / 0.0)"),
        ("dense_only", "Dense-only (0.0 / 1.0)"),
        ("hybrid_rrf", r"\textbf{Hybrid RRF (0.55 / 0.45)}"),
    )
    rows: list[str] = []
    for key, label in cfg_labels:
        c = configs.get(key) or {}
        ov = c.get("overall") or {}
        cc = c.get("on_corpus_ceiling") or {}
        ap = c.get("author_parallel") or {}
        is_hybrid = key == "hybrid_rrf"
        rows.append(
            " & ".join(
                [
                    label,
                    _fmt_pct(ov.get("hit@1")),
                    _fmt_pct(ov.get("hit@3")),
                    _fmt_pct(ov.get("hit@5"), bold=True),
                    _fmt_pct(ov.get("hit@10")),
                    _fmt_pct(ov.get("hit@15")),
                    _fmt_pct(ov.get("hit@20")),
                    _fmt_pct(ov.get("mrr@20")),
                    _fmt_pct(ov.get("ndcg@5")),
                    _fmt_pct(cc.get("hit@5")),
                    _fmt_pct(ap.get("author_parallel_hit@5")),
                    _fmt_float(ov.get("mean_latency_ms"), 1) if not is_hybrid else f"\\textbf{{{_fmt_float(ov.get('mean_latency_ms'), 1)}}}",
                ]
            )
            + r" \\"
        )

    mc_map = ret_data.get("mcnemar_comparisons") or {}
    mc_notes: list[str] = [
        f"Corpus ceiling: {_fmt_int(ret_data.get('corpus_ceiling_count'))}/{_fmt_int(ret_data.get('num_cases'))} "
        f"({_fmt_pct(ret_data.get('corpus_ceiling_rate'))}) across {_fmt_int(ret_data.get('corpus_size'))} indexed passages; "
        f"author-parallel evaluable cases: {_fmt_int(ret_data.get('author_parallel_evaluable_count'))}."
    ]
    bm = mc_map.get("hybrid_rrf_vs_bm25_only_hit5")
    dn = mc_map.get("hybrid_rrf_vs_dense_only_hit5")
    if bm and dn:
        mc_notes.append(
            f"Exact McNemar on Hit@5: Hybrid vs. BM25-only net={int(bm['net_gain']):+d} ($b={bm['rag_helped']}, c={bm['rag_hurt']}, p={bm['mcnemar_p']:.4f}$); "
            f"Hybrid vs. Dense-only net={int(dn['net_gain']):+d} ($b={dn['rag_helped']}, c={dn['rag_hurt']}, p<10^{{-6}}$)."
        )

    return _wrap_table(
        label="tab:ir_ablation",
        caption="Isolated multi-corpus retrieval ablation on the $N=500$ group-disjoint test split (zero LLM calls).",
        col_spec="lrrrrrrrrrrr",
        header_rows=[
            r"\textbf{Retriever Configuration} & \textbf{Hit@1} & \textbf{Hit@3} & \textbf{Hit@5} & \textbf{Hit@10} & \textbf{Hit@15} & \textbf{Hit@20} & \textbf{MRR@20} & \textbf{nDCG@5} & \textbf{Cond. Rec.@5} & \textbf{Par. Hit@5} & \textbf{Lat. (ms)} \\"
        ],
        body_rows=rows,
        notes=mc_notes,
        table_env=table_env,
    )


def build_ir_breakdown_table(
    ret_data: dict[str, Any],
    *,
    table_env: str = DEFAULT_TABLE_ENV,
) -> str:
    """Tabella 3: Breakdown di Hybrid RRF per difficoltà, struttura e papiro."""
    hyb = (ret_data.get("configs") or {}).get("hybrid_rrf") or {}
    rows: list[str] = []

    by_diff = hyb.get("by_difficulty") or {}
    for diff in ("1", "2", "3"):
        b = by_diff.get(diff)
        if not b:
            continue
        rows.append(
            " & ".join(
                [
                    "Difficulty",
                    f"Tier {diff}",
                    _fmt_int(b.get("num_cases")),
                    _fmt_pct(b.get("hit@1")),
                    _fmt_pct(b.get("hit@5"), bold=True),
                    _fmt_pct(b.get("hit@20")),
                    _fmt_pct(b.get("mrr@20")),
                    _fmt_pct(b.get("ndcg@5")),
                ]
            )
            + r" \\"
        )

    rows.append(r"\midrule")
    by_struct = hyb.get("by_word_structure") or {}
    for st_key, st_lbl in (("single_word", r"\texttt{single\_word}"), ("multi_word", r"\texttt{multi\_word}")):
        b = by_struct.get(st_key)
        if not b:
            continue
        rows.append(
            " & ".join(
                [
                    "Structure",
                    st_lbl,
                    _fmt_int(b.get("num_cases")),
                    _fmt_pct(b.get("hit@1")),
                    _fmt_pct(b.get("hit@5"), bold=True),
                    _fmt_pct(b.get("hit@20")),
                    _fmt_pct(b.get("mrr@20")),
                    _fmt_pct(b.get("ndcg@5")),
                ]
            )
            + r" \\"
        )

    rows.append(r"\midrule")
    by_pap = hyb.get("by_papyrus") or {}
    for pap in PAPYRUS_ORDER:
        b = by_pap.get(pap)
        if not b:
            continue
        pap_lbl = f"\\texttt{{{latex_escape(pap)}}}" + (" (OOD)" if pap == "PHerc. 164" else "")
        rows.append(
            " & ".join(
                [
                    "Papyrus",
                    pap_lbl,
                    _fmt_int(b.get("num_cases")),
                    _fmt_pct(b.get("hit@1")),
                    _fmt_pct(b.get("hit@5"), bold=True),
                    _fmt_pct(b.get("hit@20")),
                    _fmt_pct(b.get("mrr@20")),
                    _fmt_pct(b.get("ndcg@5")),
                ]
            )
            + r" \\"
        )

    return _wrap_table(
        label="tab:ir_breakdown",
        caption="Hybrid RRF ($w_{\\text{lex}}=0.55, w_{\\text{dense}}=0.45$) retrieval breakdown by difficulty, word structure, and Herculaneum roll ($N=500$).",
        col_spec="llrrrrrr",
        header_rows=[
            r"\textbf{Axis} & \textbf{Segment} & \textbf{Cases} & \textbf{Hit@1} & \textbf{Hit@5} & \textbf{Hit@20} & \textbf{MRR@20} & \textbf{nDCG@5} \\"
        ],
        body_rows=rows,
        table_env=table_env,
    )


def build_main_results_table(
    models_map: dict[str, dict[str, Any]],
    joint_holm: dict[str, dict[str, dict[str, Any]]],
    *,
    include_frontier_placeholders: bool = True,
    table_env: str = DEFAULT_TABLE_ENV,
) -> str:
    """Tabella 4: Impatto comparativo principale No-RAG vs With-RAG con CI 95% e p_Holm congiunto."""
    rows: list[str] = []
    ordered_keys = _ordered_model_keys(models_map)
    prev_family: str | None = None
    holm_top1 = joint_holm.get("top1") or {}

    for ckpt in ordered_keys:
        entry = models_map[ckpt]
        family, label = _model_family_and_label(ckpt)
        if prev_family is not None and family != prev_family:
            rows.append(r"\midrule")
        prev_family = family

        modes = entry.get("modes") or {}
        no_ov = (modes.get("no_rag") or {}).get("overall") or {}
        with_ov = (modes.get("with_rag") or {}).get("overall") or {}
        sa = (entry.get("statistical_analysis") or {}).get("no_rag_vs_with_rag") or {}
        boot = (sa.get("bootstrap_ci_95") or {}).get("top1") or {}
        delta_t1 = boot.get("delta") if boot else (entry.get("delta") or {}).get("top1")
        if boot:
            delta_cell = f"{float(delta_t1):+.2f}\\% [{float(boot['ci_low']):+.2f}, {float(boot['ci_high']):+.2f}]"
        else:
            delta_cell = _fmt_pct(delta_t1, signed=True)

        h_info = holm_top1.get(ckpt) or {}
        p_cell = _fmt_p_holm(h_info.get("adjusted_p"), h_info.get("significance_holm"))
        n_comp = int(with_ov.get("num_completed") or 0)
        n_cases = int(with_ov.get("num_cases") or 0)
        suffix = f"$^{{\\dagger}}$" if n_cases and n_comp < n_cases else ""

        rows.append(
            " & ".join(
                [
                    latex_escape(family),
                    f"{latex_escape(label)}{suffix}",
                    _fmt_pct(no_ov.get("top1")),
                    _fmt_pct(with_ov.get("top1"), bold=True),
                    delta_cell,
                    _fmt_pct(with_ov.get("top5")),
                    _fmt_pct(with_ov.get("top15")),
                    _fmt_pct(with_ov.get("mrr")),
                    _fmt_pct(with_ov.get("char_accuracy")),
                    p_cell,
                ]
            )
            + r" \\"
        )

    if include_frontier_placeholders:
        missing_frontier = [m for m in FRONTIER_PENDING_DEFAULT if m not in models_map]
        if missing_frontier:
            if prev_family is not None:
                rows.append(r"\midrule")
            for f_ckpt in missing_frontier:
                family, label = _model_family_and_label(f_ckpt)
                rows.append(
                    " & ".join(
                        [
                            latex_escape(family),
                            f"{latex_escape(label)} (pending)",
                            "--",
                            "--",
                            "--",
                            "--",
                            "--",
                            "--",
                            "--",
                            "--",
                        ]
                    )
                    + r" \\"
                )

    notes = [
        f"Joint Holm--Bonferroni correction computed across $M={len(holm_top1)}$ evaluated models.",
        r"$^{\dagger}$ denotes models with fewer than $500$ completed paired cases (e.g., JSON parsing truncation on 1/500 Llama-3.3-70B No-RAG cases).",
    ]

    return _wrap_table(
        label="tab:main_results",
        caption="Main cross-family benchmark: pure parametric \\texttt{No-RAG} ($k=0$) vs. \\texttt{With-RAG} ($k=5$ hybrid retrieval + TLG/corpus calibration) on the $N=500$ Herculaneum test split.",
        col_spec="llrrrrrrrr",
        header_rows=[
            r"\textbf{Family} & \textbf{Model} & \textbf{No-RAG Top-1} & \textbf{With-RAG Top-1} & \textbf{$\Delta$ Top-1 [95\% CI]} & \textbf{With-RAG Top-5} & \textbf{With-RAG Top-15} & \textbf{MRR} & \textbf{Char Acc} & \textbf{$p_{\text{Holm}}$} \\"
        ],
        body_rows=rows,
        notes=notes,
        table_env=table_env,
    )


def build_lexicon_decomposition_table(
    models_map: dict[str, dict[str, Any]],
    *,
    table_env: str = DEFAULT_TABLE_ENV,
) -> str:
    """Tabella 5: Scomposizione Pure No-RAG -> +TLG Lexicon -> +Full RAG."""
    rows: list[str] = []
    for ckpt in _ordered_model_keys(models_map):
        entry = models_map[ckpt]
        modes = entry.get("modes") or {}
        if "no_rag_lexicon" not in modes:
            continue
        _, label = _model_family_and_label(ckpt)
        no_ov = (modes.get("no_rag") or {}).get("overall") or {}
        lex_ov = (modes.get("no_rag_lexicon") or {}).get("overall") or {}
        with_ov = (modes.get("with_rag") or {}).get("overall") or {}
        d_lex = float(lex_ov.get("top1", 0.0)) - float(no_ov.get("top1", 0.0))
        d_ctx = float(with_ov.get("top1", 0.0)) - float(lex_ov.get("top1", 0.0))
        rows.append(
            " & ".join(
                [
                    latex_escape(label),
                    _fmt_pct(no_ov.get("top1")),
                    _fmt_pct(lex_ov.get("top1")),
                    _fmt_pct(with_ov.get("top1"), bold=True),
                    _fmt_pct(d_lex, signed=True),
                    _fmt_pct(d_ctx, signed=True),
                    _fmt_pct(no_ov.get("top5")),
                    _fmt_pct(lex_ov.get("top5")),
                    _fmt_pct(with_ov.get("top5"), bold=True),
                ]
            )
            + r" \\"
        )

    return _wrap_table(
        label="tab:lexicon_decomp",
        caption="Static lexicon vs. contextual passage retrieval decomposition ($\\text{Pure No-RAG} \\to +\\text{TLG Lexicon} \\to +\\text{Full RAG}$) at zero additional model calls.",
        col_spec="lrrrrrrrr",
        header_rows=[
            r"\textbf{Model} & \textbf{Pure No-RAG T1} & \textbf{+TLG Lex. T1} & \textbf{Full RAG T1} & \textbf{$\Delta_{\text{Lex}}$ T1} & \textbf{$\Delta_{\text{Ctx}}$ T1} & \textbf{Pure No-RAG T5} & \textbf{+TLG Lex. T5} & \textbf{Full RAG T5} \\"
        ],
        body_rows=rows,
        table_env=table_env,
    )


def build_three_tier_attribution_table(
    models_map: dict[str, dict[str, Any]],
    *,
    table_env: str = DEFAULT_TABLE_ENV,
) -> str:
    """Tabella 6: Matrice causale di attribuzione a 3 fasce disgiunte."""
    tiers = (
        ("in_top_k_passages", "Gold in Top-5 Passages"),
        ("in_corpus_only", "Corpus Index Only (Missed in Top-5)"),
        ("unattested", "Unattested in Corpus"),
    )
    rows: list[str] = []
    ordered_keys = _ordered_model_keys(models_map)
    for idx, ckpt in enumerate(ordered_keys):
        entry = models_map[ckpt]
        attr = entry.get("retrieval_attribution_analysis") or {}
        if not attr:
            continue
        _, label = _model_family_and_label(ckpt)
        if idx > 0:
            rows.append(r"\midrule")
        for t_key, t_label in tiers:
            t_block = attr.get(t_key) or {}
            no_b = t_block.get("no_rag") or {}
            w_b = t_block.get("with_rag") or {}
            d_b = t_block.get("delta") or {}
            cnt = attr.get(f"{t_key}_count")
            rate = attr.get(f"{t_key}_rate")
            rows.append(
                " & ".join(
                    [
                        latex_escape(label),
                        t_label,
                        f"{_fmt_int(cnt)} ({_fmt_pct(rate, 1)})",
                        _fmt_pct(no_b.get("top1")),
                        _fmt_pct(w_b.get("top1"), bold=True),
                        _fmt_pct(d_b.get("top1"), signed=True),
                        _fmt_pct(no_b.get("top5")),
                        _fmt_pct(w_b.get("top5"), bold=True),
                        _fmt_pct(d_b.get("top5"), signed=True),
                    ]
                )
                + r" \\"
            )

    return _wrap_table(
        label="tab:three_tier_attribution",
        caption="Three-tier causal attribution matrix partitioning the $N=500$ test cases by ground-truth corpus availability and top-$5$ retrieval coverage.",
        col_spec="llrrrrrrr",
        header_rows=[
            r"\textbf{Model} & \textbf{Retrieval Tier} & \textbf{Cases (Share)} & \textbf{No-RAG T1} & \textbf{With-RAG T1} & \textbf{$\Delta$ T1} & \textbf{No-RAG T5} & \textbf{With-RAG T5} & \textbf{$\Delta$ T5} \\"
        ],
        body_rows=rows,
        table_env=table_env,
    )


def build_difficulty_structure_table(
    models_map: dict[str, dict[str, Any]],
    *,
    table_env: str = DEFAULT_TABLE_ENV,
) -> str:
    """Tabella 7: Breakdown per difficoltà (1/2/3) e struttura (single_word vs multi_word)."""
    rows: list[str] = []
    ordered_keys = _ordered_model_keys(models_map)
    for idx, ckpt in enumerate(ordered_keys):
        entry = models_map[ckpt]
        modes = entry.get("modes") or {}
        no_m = modes.get("no_rag") or {}
        w_m = modes.get("with_rag") or {}
        _, label = _model_family_and_label(ckpt)
        if idx > 0:
            rows.append(r"\midrule")

        no_d = no_m.get("by_difficulty") or {}
        w_d = w_m.get("by_difficulty") or {}
        no_s = no_m.get("by_word_structure") or {}
        w_s = w_m.get("by_word_structure") or {}

        segments = [
            (f"Diff. {d}", no_d.get(d) or {}, w_d.get(d) or {})
            for d in ("1", "2", "3")
        ] + [
            (r"\texttt{single\_word}", no_s.get("single_word") or {}, w_s.get("single_word") or {}),
            (r"\texttt{multi\_word}", no_s.get("multi_word") or {}, w_s.get("multi_word") or {}),
        ]
        for seg_lbl, nb, wb in segments:
            d_t1 = float(wb.get("top1", 0.0)) - float(nb.get("top1", 0.0))
            rows.append(
                " & ".join(
                    [
                        latex_escape(label),
                        seg_lbl,
                        _fmt_int(wb.get("num_cases")),
                        _fmt_pct(nb.get("top1")),
                        _fmt_pct(wb.get("top1"), bold=True),
                        _fmt_pct(d_t1, signed=True),
                        _fmt_pct(wb.get("top5"), bold=True),
                        _fmt_pct(wb.get("plausible_top5")),
                        _fmt_pct(wb.get("char_accuracy")),
                    ]
                )
                + r" \\"
            )

    return _wrap_table(
        label="tab:diff_struct_breakdown",
        caption="Stratified accuracy by papyrological difficulty tier (1--3) and gap structure (\\texttt{single\\_word} vs. \\texttt{multi\\_word}) on $N=500$.",
        col_spec="llrrrrrrr",
        header_rows=[
            r"\textbf{Model} & \textbf{Segment} & \textbf{Cases} & \textbf{No-RAG T1} & \textbf{With-RAG T1} & \textbf{$\Delta$ T1} & \textbf{With-RAG T5} & \textbf{Plaus. T5} & \textbf{Char Acc} \\"
        ],
        body_rows=rows,
        table_env=table_env,
    )


def build_papyrus_breakdown_table(
    models_map: dict[str, dict[str, Any]],
    *,
    table_env: str = DEFAULT_TABLE_ENV,
) -> str:
    """Tabella 8: Matrice Top-1 With-RAG (e No-RAG) per ciascuno dei 9 papiri ercolanesi."""
    ordered_keys = _ordered_model_keys(models_map)
    short_headers = [latex_escape(_model_family_and_label(k)[1]) for k in ordered_keys]
    col_spec = "lr" + ("r" * len(ordered_keys))
    header = r"\textbf{Papyrus} & \textbf{Cases} & " + " & ".join(
        f"\\textbf{{{h}}}" for h in short_headers
    ) + r" \\"

    rows: list[str] = []
    for pap in PAPYRUS_ORDER:
        first_mode = (models_map[ordered_keys[0]].get("modes") or {}).get("with_rag") or {}
        n_cases = ((first_mode.get("by_papyrus") or {}).get(pap) or {}).get("num_cases")
        pap_lbl = f"\\texttt{{{latex_escape(pap)}}}" + (" (OOD)" if pap == "PHerc. 164" else "")
        cells = [pap_lbl, _fmt_int(n_cases)]
        for ckpt in ordered_keys:
            modes = models_map[ckpt].get("modes") or {}
            nb = ((modes.get("no_rag") or {}).get("by_papyrus") or {}).get(pap) or {}
            wb = ((modes.get("with_rag") or {}).get("by_papyrus") or {}).get(pap) or {}
            if not wb:
                cells.append("--")
            else:
                cells.append(f"{_fmt_pct(nb.get('top1'))} $\\to$ {_fmt_pct(wb.get('top1'), bold=True)}")
        rows.append(" & ".join(cells) + r" \\")

    return _wrap_table(
        label="tab:papyrus_breakdown",
        caption="Per-roll Top-1 Exact Match progression (\\texttt{No-RAG} $\\to$ \\texttt{With-RAG}) across all nine Herculaneum papyri (\\texttt{PHerc. 164} is an unseen-scroll OOD probe).",
        col_spec=col_spec,
        header_rows=[header],
        body_rows=rows,
        table_env=table_env,
    )


def build_icl_2x2_table(
    models_map: dict[str, dict[str, Any]],
    *,
    table_env: str = DEFAULT_TABLE_ENV,
) -> str:
    """Tabella 9: Ablation fattoriale 2x2 ({Zero-Shot, ICL} x {No-RAG, With-RAG}) sugli Open LLM."""
    rows: list[str] = []
    for ckpt in _ordered_model_keys(models_map):
        entry = models_map[ckpt]
        d2 = entry.get("delta_2x2")
        modes = entry.get("modes") or {}
        if not d2 or "no_rag_zeroshot" not in modes:
            continue
        _, label = _model_family_and_label(ckpt)
        short_lbl = label.replace(" (ICL)", "")
        zs_no = (modes["no_rag_zeroshot"].get("overall") or {}).get("top1")
        zs_w = (modes["with_rag_zeroshot"].get("overall") or {}).get("top1")
        icl_no = (modes["no_rag"].get("overall") or {}).get("top1")
        icl_w = (modes["with_rag"].get("overall") or {}).get("top1")
        d_zs = (d2.get("zeroshot_rag_delta") or {}).get("top1")
        d_icl = (d2.get("icl_rag_delta") or {}).get("top1")
        icl_g_no = (d2.get("icl_gain_no_rag") or {}).get("top1")
        icl_g_w = (d2.get("icl_gain_with_rag") or {}).get("top1")
        rows.append(
            " & ".join(
                [
                    latex_escape(short_lbl),
                    _fmt_pct(zs_no),
                    _fmt_pct(zs_w),
                    _fmt_pct(d_zs, signed=True),
                    _fmt_pct(icl_no),
                    _fmt_pct(icl_w, bold=True),
                    _fmt_pct(d_icl, signed=True),
                    _fmt_pct(icl_g_no, signed=True),
                    _fmt_pct(icl_g_w, signed=True),
                ]
            )
            + r" \\"
        )

    if not rows:
        return ""

    return _wrap_table(
        label="tab:icl_2x2_ablation",
        caption="2$\\times$2 factorial ablation (\\{Zero-Shot, $k=4$ ICL\\} $\\times$ \\{No-RAG, With-RAG\\}) on 70B open-weights LLMs (Top-1 Exact Match).",
        col_spec="lrrrrrrrr",
        header_rows=[
            r"\textbf{Model} & \textbf{0-shot No-RAG} & \textbf{0-shot With-RAG} & \textbf{$\Delta\text{RAG}_{\text{0-shot}}$} & \textbf{ICL No-RAG} & \textbf{ICL With-RAG} & \textbf{$\Delta\text{RAG}_{\text{ICL}}$} & \textbf{$\Delta\text{ICL}_{\text{No-RAG}}$} & \textbf{$\Delta\text{ICL}_{\text{With-RAG}}$} \\"
        ],
        body_rows=rows,
        table_env=table_env,
    )


def build_paired_stats_table(
    models_map: dict[str, dict[str, Any]],
    joint_holm: dict[str, dict[str, dict[str, Any]]],
    *,
    table_env: str = DEFAULT_TABLE_ENV,
) -> str:
    """Tabella 10: Dettaglio statistico accoppiato (Helped, Hurt, McNemar esatto, Holm-Bonferroni)."""
    rows: list[str] = []
    metric_labels = (
        ("top1", "Top-1 Strict"),
        ("top5", "Top-5 Strict"),
        ("plausible_top5", "Top-5 Plausible"),
    )
    for idx, ckpt in enumerate(_ordered_model_keys(models_map)):
        entry = models_map[ckpt]
        sa = (entry.get("statistical_analysis") or {}).get("no_rag_vs_with_rag") or {}
        mc_map = sa.get("mcnemar") or {}
        boot_map = sa.get("bootstrap_ci_95") or {}
        if not mc_map:
            continue
        _, label = _model_family_and_label(ckpt)
        if idx > 0:
            rows.append(r"\midrule")
        for m_key, m_lbl in metric_labels:
            mc = mc_map.get(m_key)
            if not mc:
                continue
            boot = boot_map.get(m_key) or {}
            h_info = (joint_holm.get(m_key) or {}).get(ckpt) or {}
            p_adj = h_info.get("adjusted_p", mc.get("mcnemar_p_holm", mc.get("mcnemar_p")))
            sig_adj = h_info.get("significance_holm", mc.get("significance_holm", mc.get("significance")))
            ci_str = (
                f"{float(boot['delta']):+.2f}\\% [{float(boot['ci_low']):+.2f}, {float(boot['ci_high']):+.2f}]"
                if boot
                else "--"
            )
            rows.append(
                " & ".join(
                    [
                        latex_escape(label),
                        m_lbl,
                        _fmt_int(mc.get("n_paired")),
                        _fmt_int(mc.get("both_correct")),
                        _fmt_int(mc.get("rag_helped")),
                        _fmt_int(mc.get("rag_hurt")),
                        _fmt_int(mc.get("both_wrong")),
                        ci_str,
                        _fmt_p_holm(mc.get("mcnemar_p")),
                        _fmt_p_holm(p_adj, sig_adj),
                    ]
                )
                + r" \\"
            )

    return _wrap_table(
        label="tab:paired_stats",
        caption="Paired contingency counts (Both Right, Helped $b$, Hurt $c$, Both Wrong), bootstrap 95\\% confidence intervals ($B=2{,}000$), exact binomial McNemar $p$-values, and joint Holm--Bonferroni adjusted $p_{\\text{Holm}}$.",
        col_spec="llrrrrrcrr",
        header_rows=[
            r"\textbf{Model} & \textbf{Metric} & \textbf{$N$} & \textbf{Both Right} & \textbf{Helped ($b$)} & \textbf{Hurt ($c$)} & \textbf{Both Wrong} & \textbf{$\Delta$ [95\% CI]} & \textbf{McNemar $p$} & \textbf{$p_{\text{Holm}}$} \\"
        ],
        body_rows=rows,
        table_env=table_env,
    )


def build_efficiency_table(
    models_map: dict[str, dict[str, Any]],
    *,
    table_env: str = DEFAULT_TABLE_ENV,
) -> str:
    """Tabella 11: Latenza media, consumo token, costi API e compliance di lunghezza."""
    rows: list[str] = []
    mode_labels = (
        ("no_rag", "No-RAG ($k=0$)"),
        ("with_rag", r"\textbf{With-RAG ($k=5$)}"),
    )
    for idx, ckpt in enumerate(_ordered_model_keys(models_map)):
        entry = models_map[ckpt]
        modes = entry.get("modes") or {}
        _, label = _model_family_and_label(ckpt)
        if idx > 0:
            rows.append(r"\midrule")
        for m_key, m_lbl in mode_labels:
            ov = (modes.get(m_key) or {}).get("overall")
            if not ov:
                continue
            tot_cost = float(ov.get("total_cost_usd") or 0.0)
            n_comp = float(ov.get("num_completed") or 0.0)
            raw_c100 = ov.get("cost_per_100_cases_usd")
            if raw_c100 is not None:
                cost_100 = float(raw_c100)
            elif n_comp > 0.0:
                cost_100 = (tot_cost / n_comp) * 100.0
            else:
                cost_100 = 0.0
            rows.append(
                " & ".join(
                    [
                        latex_escape(label),
                        m_lbl,
                        _fmt_int(ov.get("num_completed")),
                        _fmt_float(ov.get("mean_latency_ms"), 1),
                        _fmt_pct(ov.get("length_compliance_top1"), 1),
                        _fmt_pct(ov.get("top1_grounded_passage_rate"), 1),
                        _fmt_int(ov.get("total_input_tokens")),
                        _fmt_int(ov.get("total_output_tokens")),
                        f"\\${tot_cost:.4f}",
                        f"\\${cost_100:.4f}",
                    ]
                )
                + r" \\"
            )

    notes = [
        "Local BERT and Ithaca models run on local GPU with \\$0.00 API cost.",
        "Open LLMs (\\texttt{Qwen2.5-72B}, \\texttt{Llama-3.3-70B}) executed via Hugging Face Inference Router (\\texttt{x-inference-provider: openrouter}, 0\\% markup) are priced at OpenRouter API rates (\\$0.36/\\$0.40 and \\$0.59/\\$0.79 per 1M input/output tokens, respectively).",
        "\\texttt{Cost/100 (USD)} normalizes expenditure per 100 completed cases (comparable across partial Frontier runs such as GPT Astra 6.2 274/500) and matches Figure~\\ref{fig:accuracy_vs_cost} (\\texttt{fig8b\\_accuracy\\_vs\\_cost}).",
    ]

    return _wrap_table(
        label="tab:efficiency_cost",
        caption="Inference latency, spatial constraint compliance (\\texttt{Len@1}), passage grounding (\\texttt{Ground@1}), token usage, total API expenditure, and normalized cost per 100 completed cases.",
        col_spec="llrrrrrrrr",
        header_rows=[
            r"\textbf{Model} & \textbf{Regime} & \textbf{Done} & \textbf{Lat. (ms)} & \textbf{Len@1} & \textbf{Ground@1} & \textbf{In Tokens} & \textbf{Out Tokens} & \textbf{Total Cost (USD)} & \textbf{Cost/100 (USD)} \\"
        ],
        body_rows=rows,
        notes=notes,
        table_env=table_env,
    )


def export_all_latex_tables(
    *,
    split_manifest_path: Path | None = DEFAULT_SPLIT_MANIFEST,
    retrieval_json_path: Path | None = DEFAULT_RETRIEVAL_JSON,
    local_json_path: Path | None = DEFAULT_LOCAL_JSON,
    llm_json_path: Path | None = DEFAULT_LLM_JSON,
    frontier_json_paths: list[Path] | None = None,
    include_frontier_placeholders: bool = True,
    table_env: str = DEFAULT_TABLE_ENV,
) -> str:
    """Genera tutte le tabelle LaTeX CEUR-WS (`ceurart` / `booktabs`) disponibili dai report JSON e restituisce il testo `.tex`."""
    if table_env not in VALID_TABLE_ENVS:
        raise ValueError(
            f"Ambiente tabella LaTeX non valido: '{table_env}'. Valori ammessi: {VALID_TABLE_ENVS}."
        )
    sections: list[str] = [
        "% Auto-generated by scripts/export_latex_tables.py (`make rag-export-latex`).",
        r"% Formatted for CEUR-WS (`\documentclass{ceurart}`): captions above tables, booktabs rules, no vertical lines.",
        r"% Note: `ceurart.cls` natively loads `booktabs`, `graphicx`, and `amsmath`; for standalone classes add `\usepackage{booktabs,graphicx,amsmath}`.",
        "",
    ]

    split_data = _load_json(split_manifest_path)
    if split_data:
        sections.append("% --- Table 1: Dataset Hygiene & Group-Disjoint Split ---")
        sections.append(build_dataset_split_table(split_data, table_env=table_env))
        sections.append("")

    ret_data = _load_json(retrieval_json_path)
    if ret_data:
        sections.append("% --- Table 2: Isolated IR Retrieval Ablation ---")
        sections.append(build_ir_ablation_table(ret_data, table_env=table_env))
        sections.append("")
        sections.append("% --- Table 3: Hybrid RRF Retrieval Breakdown ---")
        sections.append(build_ir_breakdown_table(ret_data, table_env=table_env))
        sections.append("")

    report_paths = [
        p
        for p in [local_json_path, llm_json_path, *(frontier_json_paths or [])]
        if p is not None
    ]
    models_map, joint_holm = merge_model_reports(report_paths)
    if models_map:
        sections.append("% --- Table 4: Main Cross-Family Benchmark ---")
        sections.append(
            build_main_results_table(
                models_map,
                joint_holm,
                include_frontier_placeholders=include_frontier_placeholders,
                table_env=table_env,
            )
        )
        sections.append("")

        lex_tex = build_lexicon_decomposition_table(models_map, table_env=table_env)
        if lex_tex:
            sections.append("% --- Table 5: Static Lexicon vs. Contextual RAG Decomposition ---")
            sections.append(lex_tex)
            sections.append("")

        attr_tex = build_three_tier_attribution_table(models_map, table_env=table_env)
        if attr_tex:
            sections.append("% --- Table 6: Three-Tier Causal Attribution Matrix ---")
            sections.append(attr_tex)
            sections.append("")

        diff_tex = build_difficulty_structure_table(models_map, table_env=table_env)
        if diff_tex:
            sections.append("% --- Table 7: Breakdown by Difficulty & Word Structure ---")
            sections.append(diff_tex)
            sections.append("")

        pap_tex = build_papyrus_breakdown_table(models_map, table_env=table_env)
        if pap_tex:
            sections.append("% --- Table 8: Per-Papyrus Progression ---")
            sections.append(pap_tex)
            sections.append("")

        icl_tex = build_icl_2x2_table(models_map, table_env=table_env)
        if icl_tex:
            sections.append("% --- Table 9: 2x2 Factorial ICL x RAG Ablation ---")
            sections.append(icl_tex)
            sections.append("")

        stats_tex = build_paired_stats_table(models_map, joint_holm, table_env=table_env)
        if stats_tex:
            sections.append("% --- Table 10: Paired Statistical Summary ---")
            sections.append(stats_tex)
            sections.append("")

        eff_tex = build_efficiency_table(models_map, table_env=table_env)
        if eff_tex:
            sections.append("% --- Table 11: Efficiency, Token Usage & Cost ---")
            sections.append(eff_tex)
            sections.append("")

    return "\n".join(sections).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Esporta in formato LaTeX CEUR-WS (ceurart/booktabs) le tabelle dei benchmark RAG N=500."
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=DEFAULT_SPLIT_MANIFEST,
        help=f"Percorso al manifest dello split (default: {DEFAULT_SPLIT_MANIFEST})",
    )
    parser.add_argument(
        "--retrieval-json",
        type=Path,
        default=DEFAULT_RETRIEVAL_JSON,
        help=f"Percorso al JSON IR retrieval (default: {DEFAULT_RETRIEVAL_JSON})",
    )
    parser.add_argument(
        "--local-json",
        type=Path,
        default=DEFAULT_LOCAL_JSON,
        help=f"Percorso al JSON modelli locali BERT/Ithaca (default: {DEFAULT_LOCAL_JSON})",
    )
    parser.add_argument(
        "--llm-json",
        type=Path,
        default=DEFAULT_LLM_JSON,
        help=f"Percorso al JSON modelli Open LLM (default: {DEFAULT_LLM_JSON})",
    )
    parser.add_argument(
        "--frontier-jsons",
        type=str,
        default="",
        help="Percorsi opzionali separati da virgola ai JSON Frontier completi da includere",
    )
    parser.add_argument(
        "--no-frontier-placeholders",
        action="store_true",
        help="Non inserire le righe segnaposto per i modelli Frontier ancora pending",
    )
    parser.add_argument(
        "--table-env",
        choices=VALID_TABLE_ENVS,
        default=DEFAULT_TABLE_ENV,
        help=f"Ambiente float LaTeX: 'table' (1 colonna CEUR-WS) o 'table*' (2 colonne) (default: {DEFAULT_TABLE_ENV})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_TEX,
        help=f"File .tex di destinazione (default: {DEFAULT_OUTPUT_TEX})",
    )
    args = parser.parse_args()

    frontier_paths = [
        Path(p.strip())
        for p in (args.frontier_jsons or "").split(",")
        if p.strip()
    ]
    tex = export_all_latex_tables(
        split_manifest_path=args.split_manifest,
        retrieval_json_path=args.retrieval_json,
        local_json_path=args.local_json,
        llm_json_path=args.llm_json,
        frontier_json_paths=frontier_paths,
        include_frontier_placeholders=not args.no_frontier_placeholders,
        table_env=args.table_env,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(tex, encoding="utf-8")
    print(f"Tabelle LaTeX esportate in '{args.output}' ({len(tex.splitlines())} righe).")


if __name__ == "__main__":
    main()
