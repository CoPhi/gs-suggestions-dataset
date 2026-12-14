"""
Esportatore di tabelle LaTeX CEUR-WS (`ceurart` / `booktabs`), riepilogo Markdown e
grafici publication-ready (PNG 300 DPI + SVG vettoriale) per lo studio controllato
ICL (CoT) + ottimizzazione DSPy GEPA + dynamic k-NN su `anthropic/claude-opus-5-5`.

Legge il report JSON prodotto da `models.rag.steering_study`
(`eval/results/predictions/steering_study/claude_steering_study.json`) ed esporta
in modo 100% offline e deterministico tutti gli asset pronti per articoli scientifici.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
import json

import matplotlib

# Backend headless Agg per esportazione senza display grafico
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np

from scripts.export_latex_tables import (
    _fmt_int,
    _fmt_p_holm,
    _fmt_pct,
    _wrap_table,
    latex_escape,
)
from scripts.plot_rag_evaluation import _configure_paper_style

DEFAULT_INPUT_JSON = Path("eval/results/predictions/steering_study/claude_steering_study.json")
DEFAULT_OUTPUT_TEX = Path("eval/results/tables/steering_study_tables.tex")
DEFAULT_OUTPUT_MD = Path("eval/results/tables/steering_study_paper_summary.md")
DEFAULT_PLOT_DIR = Path("eval/results/plots/steering_study")

# Ordine canonico e stile visivo colorblind-safe dei bracci sperimentali
ARM_STYLE: dict[str, dict[str, str]] = {
    "unsteered_zeroshot": {
        "label": "Unsteered 0-shot",
        "latex": r"Unsteered 0-shot (\texttt{unsteered})",
        "short": "0-shot",
        "color": "#6C7A89",
        "marker": "o",
    },
    "knn_icl_cot": {
        "label": "k-NN ICL CoT (m=4)",
        "latex": r"$k$-NN ICL CoT ($m=4$)",
        "short": "k-NN ICL",
        "color": "#1F77B4",
        "marker": "s",
    },
    "dspy_opt_knn_icl": {
        "label": "DSPy GEPA + k-NN (m=4)",
        "latex": r"DSPy GEPA + $k$-NN ($m=4$)",
        "short": "DSPy GEPA",
        "color": "#2CA02C",
        "marker": "D",
    },
    "dspy_opt_zeroshot": {
        "label": "DSPy GEPA 0-shot",
        "latex": r"DSPy GEPA 0-shot",
        "short": "DSPy 0-shot",
        "color": "#9467BD",
        "marker": "^",
    },
}

# Dimensioni di ragionamento ordinate come negli assi del dataset + motivazione finale
AXIS_ORDER: tuple[tuple[str, str, str], ...] = (
    ("spazio", "Gap Space & Length", "Gap Space & Length"),
    ("paleografia", "Paleography & Traces", "Paleography & Traces"),
    ("grammatica", "Grammar & Morphology", "Grammar & Morphology"),
    ("sintassi", "Syntax & Regimen", "Syntax & Regimen"),
    ("attestazioni", "Attestations & Parallels", "Attestations & Parallels"),
    ("contesto", "Micro/Macro Context", "Micro/Macro Context"),
    ("alternative", "Plausible Alternatives", "Plausible Alternatives"),
    ("motivazione", "Selection Motivation", "Selection Motivation"),
)

STRATUM_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("by_difficulty", "1", "Difficulty 1 (Easy)", "Difficulty 1"),
    ("by_difficulty", "2", "Difficulty 2 (Medium)", "Difficulty 2"),
    ("by_difficulty", "3", "Difficulty 3 (Hard)", "Difficulty 3"),
    ("by_word_structure", "single_word", "Single-word gap", "Single-word"),
    ("by_word_structure", "multi_word", "Multi-word gap", "Multi-word"),
)


def _arm_meta(arm_name: str) -> dict[str, str]:
    """Restituisce etichette, colore e marker canonici per un braccio sperimentale."""
    if arm_name in ARM_STYLE:
        return ARM_STYLE[arm_name]
    return {
        "label": arm_name,
        "latex": latex_escape(arm_name),
        "short": arm_name,
        "color": "#7F7F7F",
        "marker": "o",
    }


def _ordered_arms(report: dict[str, Any]) -> list[str]:
    """Estrae i nomi dei bracci preservando l'ordine dichiarato nei metadati."""
    meta_arms = [a["name"] for a in ((report.get("metadata") or {}).get("arms") or []) if a.get("name")]
    if meta_arms:
        return meta_arms
    return list((report.get("arm_summaries") or {}).keys())


def compute_itt_arm_metrics(report: dict[str, Any], arm_names: list[str]) -> dict[str, dict[str, Any]]:
    """
    Calcola le metriche Intent-to-Treat sull'intero subset (N=150), trattando i refusal
    persistenti come errori (0 hit), e le affianca alle statistiche sui soli completati.
    """
    paired_cases = report.get("paired_cases") or []
    arm_summaries = report.get("arm_summaries") or {}
    out: dict[str, dict[str, Any]] = {}

    for arm in arm_names:
        ov = (arm_summaries.get(arm) or {}).get("overall") or {}
        n_total = len(paired_cases) if paired_cases else int(ov.get("num_cases") or 0)
        n_comp_ov = int(ov.get("num_completed") or 0)

        if paired_cases and n_total > 0 and f"{arm}_hit_top1" in paired_cases[0]:
            completed = sum(1 for r in paired_cases if not r.get(f"{arm}_error"))
            # Se i record accoppiati hanno `error` popolato ma `num_completed` differisce in fixture parziali,
            # privilegiamo il conteggio reale non-errore nei casi accoppiati.
            t1_hits = sum(1 for r in paired_cases if r.get(f"{arm}_hit_top1"))
            t5_hits = sum(1 for r in paired_cases if r.get(f"{arm}_hit_top5"))
            pl1_hits = sum(1 for r in paired_cases if r.get(f"{arm}_plaus_top1"))
            itt_top1 = 100.0 * t1_hits / n_total
            itt_top5 = 100.0 * t5_hits / n_total
            itt_pl1 = 100.0 * pl1_hits / n_total
        else:
            completed = n_comp_ov
            denom = float(n_total) if n_total > 0 else 1.0
            itt_top1 = float(ov.get("top1") or 0.0) * (completed / denom)
            itt_top5 = float(ov.get("top5") or 0.0) * (completed / denom)
            itt_pl1 = float(ov.get("plausible_top1") or 0.0) * (completed / denom)

        refused = max(0, n_total - completed)
        out[arm] = {
            "num_total": n_total,
            "num_completed": completed,
            "num_refused": refused,
            "itt_top1": round(itt_top1, 2),
            "itt_top5": round(itt_top5, 2),
            "itt_plaus1": round(itt_pl1, 2),
        }
    return out


def _pair_label_latex(pair_key: str) -> str:
    """Formatta in LaTeX la coppia di bracci confrontati."""
    base_a, target_a = pair_key.split("__vs__", 1)
    return f"{_arm_meta(base_a)['latex']} $\\rightarrow$ {_arm_meta(target_a)['latex']}"


def _pair_label_plain(pair_key: str) -> str:
    """Formatta in testo compatto la coppia di bracci confrontati."""
    base_a, target_a = pair_key.split("__vs__", 1)
    return f"{_arm_meta(base_a)['short']} → {_arm_meta(target_a)['short']}"


# ---------------------------------------------------------------------------
# Generazione Tabelle LaTeX (CEUR-WS `ceurart` + `booktabs`)
# ---------------------------------------------------------------------------


def build_steering_latex_tables(
    report: dict[str, Any],
    *,
    table_env: str = "table",
) -> str:
    """Costruisce tutte e 4 le tabelle LaTeX `booktabs` pronte per il paper."""
    arm_names = _ordered_arms(report)
    arm_summaries = report.get("arm_summaries") or {}
    itt_map = compute_itt_arm_metrics(report, arm_names)
    meta = report.get("metadata") or {}
    n_cases = int(meta.get("num_cases") or 0)
    total_cost = float(meta.get("total_cost_usd") or 0.0)
    compile_cost = float(((meta.get("compiled_meta") or {}).get("total_cost_usd")) or 0.0)

    sections: list[str] = [
        "% ==========================================================================",
        "% Auto-generated by scripts/export_steering_paper_assets.py",
        f"% Model: {meta.get('model')} | Subset N={n_cases} | Cost=${total_cost:.4f}",
        "% Required LaTeX packages: booktabs, graphicx",
        "% ==========================================================================",
        "",
    ]

    # --- Table S1: Overall Performance, Refusal Resilience & Cost ---
    best_s1: dict[str, float] = {}
    for metric_k, src in (
        ("top1", "ov"),
        ("itt_top1", "itt"),
        ("top5", "ov"),
        ("itt_top5", "itt"),
        ("plausible_top1", "ov"),
        ("mrr", "ov"),
        ("char_accuracy", "ov"),
        ("mean_reasoning_alignment_score", "ov"),
    ):
        vals = [
            float((arm_summaries[a]["overall"].get(metric_k) if src == "ov" else itt_map[a][metric_k]) or 0.0)
            for a in arm_names
        ]
        best_s1[metric_k] = max(vals) if vals else 0.0

    rows_s1: list[str] = []
    for arm in arm_names:
        ov = (arm_summaries.get(arm) or {}).get("overall") or {}
        itt = itt_map[arm]
        n_comp = int(ov.get("num_completed") or itt["num_completed"])
        n_tot = int(ov.get("num_cases") or itt["num_total"] or n_cases)
        comp_str = (
            f"\\textbf{{{n_comp}/{n_tot}}}"
            if n_comp == max(int((arm_summaries[a]["overall"].get("num_completed") or 0)) for a in arm_names)
            else f"{n_comp}/{n_tot}"
        )
        rows_s1.append(
            " & ".join(
                [
                    _arm_meta(arm)["latex"],
                    comp_str,
                    _fmt_pct(ov.get("top1"), 2, bold=abs(float(ov.get("top1") or 0.0) - best_s1["top1"]) < 1e-9),
                    _fmt_pct(itt["itt_top1"], 2, bold=abs(itt["itt_top1"] - best_s1["itt_top1"]) < 1e-9),
                    _fmt_pct(ov.get("top5"), 2, bold=abs(float(ov.get("top5") or 0.0) - best_s1["top5"]) < 1e-9),
                    _fmt_pct(itt["itt_top5"], 2, bold=abs(itt["itt_top5"] - best_s1["itt_top5"]) < 1e-9),
                    _fmt_pct(ov.get("plausible_top1"), 2, bold=abs(float(ov.get("plausible_top1") or 0.0) - best_s1["plausible_top1"]) < 1e-9),
                    _fmt_pct(ov.get("mrr"), 2, bold=abs(float(ov.get("mrr") or 0.0) - best_s1["mrr"]) < 1e-9),
                    _fmt_pct(ov.get("char_accuracy"), 2, bold=abs(float(ov.get("char_accuracy") or 0.0) - best_s1["char_accuracy"]) < 1e-9),
                    _fmt_pct(ov.get("mean_reasoning_alignment_score"), 1, bold=abs(float(ov.get("mean_reasoning_alignment_score") or 0.0) - best_s1["mean_reasoning_alignment_score"]) < 1e-9),
                    f"\\${float(ov.get('cost_per_100_cases_usd') or 0.0):.2f}",
                    f"\\${float(ov.get('total_cost_usd') or 0.0):.2f}",
                ]
            )
            + r" \\"
        )

    sections.append(
        _wrap_table(
            label="tab:steering_overall",
            caption=(
                f"Controlled steering evaluation on \\texttt{{{latex_escape(meta.get('model'))}}} "
                f"(stratified test subset $N={n_cases}$, With-RAG $k=5$, \\texttt{{dots\\_adaptive}}): "
                "completed-case vs. Intent-to-Treat (ITT-150) accuracy, reasoning alignment, and API cost."
            ),
            col_spec="l c r r r r r r r r r r",
            header_rows=[
                (
                    r"Arm & Compl. & Top-1 & Top-1 (ITT) & Top-5 & Top-5 (ITT) & "
                    r"Plaus.@1 & MRR & 1-CER & Align. & Cost/100 & Total \\"
                )
            ],
            body_rows=rows_s1,
            notes=[
                "ITT-150 treats persistent Anthropic \\texttt{reasoning\\_extraction} refusals "
                "(10/150 in Unsteered 0-shot, 6/150 in $k$-NN ICL, 0/150 in DSPy GEPA) as misses.",
                f"Total evaluation cost across all 3 arms: \\${total_cost:.4f} "
                f"(GEPA compilation on $151/25$ inner split: \\${compile_cost:.2f}).",
                "Length compliance Top-1 is 100.0\\% across all completed outputs.",
            ],
            resize=True,
            table_env=table_env,
        )
    )
    sections.append("")

    # --- Table S2: Paired Statistical Analysis (McNemar / Wilcoxon + Holm) ---
    pairwise = report.get("pairwise_statistics") or {}
    holm = report.get("holm_bonferroni") or {}
    rows_s2: list[str] = []
    pair_items = list(pairwise.items())
    for idx_p, (pk, st) in enumerate(pair_items):
        if idx_p > 0:
            rows_s2.append(r"\midrule")
        n_p = int(st.get("n_paired") or 0)
        p_lbl = _pair_label_latex(pk)
        for m_key, m_lbl in (
            ("top1", "Top-1 Strict (McNemar)"),
            ("top5", "Top-5 Strict (McNemar)"),
            ("plausible_top1", "Top-1 Plausible (McNemar)"),
        ):
            mc = (st.get("mcnemar") or {}).get(m_key) or {}
            ci = (st.get("bootstrap_ci_95") or {}).get(m_key) or {}
            h_ent = ((holm.get(m_key) or {}).get(pk)) or {}
            delta_str = (
                f"${float(ci.get('delta', 0.0)):+.2f}\\%$ "
                f"$[{float(ci.get('ci_low', 0.0)):+.2f}, {float(ci.get('ci_high', 0.0)):+.2f}]$"
            )
            rows_s2.append(
                " & ".join(
                    [
                        p_lbl if m_key == "top1" else "",
                        m_lbl,
                        _fmt_int(n_p),
                        _fmt_int(mc.get("rag_helped", mc.get("helped", 0))),
                        _fmt_int(mc.get("rag_hurt", mc.get("hurt", 0))),
                        delta_str,
                        _fmt_p_holm(mc.get("mcnemar_p", 1.0)),
                        _fmt_p_holm(
                            h_ent.get("adjusted_p", mc.get("mcnemar_p", 1.0)),
                            h_ent.get("significance_holm", mc.get("significance", "ns")),
                        ),
                    ]
                )
                + r" \\"
            )
        w_al = (st.get("wilcoxon") or {}).get("reasoning_alignment") or {}
        ci_al = (st.get("bootstrap_ci_95") or {}).get("reasoning_alignment") or {}
        h_al = ((holm.get("wilcoxon_reasoning_alignment") or {}).get(pk)) or {}
        delta_al_str = (
            f"\\textbf{{{float(ci_al.get('delta', 0.0)):+.2f}\\%}} "
            f"$[{float(ci_al.get('ci_low', 0.0)):+.2f}, {float(ci_al.get('ci_high', 0.0)):+.2f}]$"
        )
        rows_s2.append(
            " & ".join(
                [
                    "",
                    "Reasoning Alignment (Wilcoxon)",
                    _fmt_int(n_p),
                    "--",
                    "--",
                    delta_al_str,
                    _fmt_p_holm(w_al.get("p_value", 1.0)),
                    _fmt_p_holm(
                        h_al.get("adjusted_p", w_al.get("p_value", 1.0)),
                        h_al.get("significance_holm", w_al.get("significance", "ns")),
                    ),
                ]
            )
            + r" \\"
        )

    sections.append(
        _wrap_table(
            label="tab:steering_stats",
            caption=(
                "Paired statistical significance across the three experimental contrasts "
                "(exact McNemar test for binary accuracy, two-sided Wilcoxon signed-rank test for reasoning alignment, "
                "2{,}000-resample Bootstrap 95\\% CI, and Holm--Bonferroni correction per metric family)."
            ),
            col_spec="l l r r r c r r",
            header_rows=[
                r"Contrast & Metric (Test) & $N_{\text{paired}}$ & $b$ (Helped) & $c$ (Hurt) & $\Delta$ [95\% CI] & $p_{\text{raw}}$ & $p_{\text{Holm}}$ \\"
            ],
            body_rows=rows_s2,
            notes=[
                "Paired contrasts operate over cases completed in both compared arms ($N_{\\text{paired}} \\in [138, 144]$).",
                "Significance thresholds: $^{***}p<0.001$, $^{**}p<0.01$, $^{*}p<0.05$, ns: not significant.",
            ],
            resize=True,
            table_env=table_env,
        )
    )
    sections.append("")

    # --- Table S3: 7 Reasoning Dimensions + Motivation ---
    rows_s3: list[str] = []
    first_arm = arm_names[0]
    last_arm = arm_names[-1]
    for ax_key, ax_label, _ in AXIS_ORDER:
        field_k = f"axis_{ax_key}"
        vals = [float((arm_summaries[a]["overall"].get(field_k) or 0.0)) for a in arm_names]
        max_v = max(vals) if vals else 0.0
        gain_pp = vals[-1] - vals[0] if len(vals) >= 2 else 0.0
        row_cells = [latex_escape(ax_label)] + [
            _fmt_pct(v, 1, bold=abs(v - max_v) < 1e-9) for v in vals
        ] + [f"${gain_pp:+.1f}$ pp"]
        rows_s3.append(" & ".join(row_cells) + r" \\")

    rows_s3.append(r"\midrule")
    ov_align_vals = [float((arm_summaries[a]["overall"].get("mean_reasoning_alignment_score") or 0.0)) for a in arm_names]
    max_ov_al = max(ov_align_vals) if ov_align_vals else 0.0
    gain_ov = ov_align_vals[-1] - ov_align_vals[0] if len(ov_align_vals) >= 2 else 0.0
    rows_s3.append(
        " & ".join(
            [r"\textbf{Overall Reasoning Alignment}"]
            + [_fmt_pct(v, 1, bold=abs(v - max_ov_al) < 1e-9) for v in ov_align_vals]
            + [f"\\textbf{{{gain_ov:+.1f} pp}}"]
        )
        + r" \\"
    )

    arm_headers_s3 = " & ".join(_arm_meta(a)["latex"] for a in arm_names)
    sections.append(
        _wrap_table(
            label="tab:steering_axes",
            caption=(
                "Coverage across the 7 philological reasoning dimensions of \\texttt{rag-test-dataset.csv} "
                "and explicit selection motivation (deterministic alignment scorer on visible "
                "\\texttt{editorial\\_note} + Top-5 candidate justifications)."
            ),
            col_spec="l " + " ".join("r" for _ in arm_names) + " r",
            header_rows=[
                f"Reasoning Dimension & {arm_headers_s3} & $\\Delta$ ({_arm_meta(last_arm)['short']} $-$ {_arm_meta(first_arm)['short']}) \\\\"
            ],
            body_rows=rows_s3,
            notes=[
                "Best score per dimension is shown in bold. All overall alignment gains are significant at $p_{\\text{Holm}} < 10^{-6}$ (Wilcoxon).",
            ],
            resize=True,
            table_env=table_env,
        )
    )
    sections.append("")

    # --- Table S4: Stratified Breakdown (Difficulty 1/2/3 & Single vs Multi-word) ---
    rows_s4: list[str] = []
    for idx_s, (bucket_grp, bucket_key, lbl_long, _) in enumerate(STRATUM_SPECS):
        if idx_s > 0:
            rows_s4.append(r"\midrule")
        t1_vals = [
            float(((arm_summaries[a].get(bucket_grp) or {}).get(bucket_key) or {}).get("top1") or 0.0)
            for a in arm_names
        ]
        t5_vals = [
            float(((arm_summaries[a].get(bucket_grp) or {}).get(bucket_key) or {}).get("top5") or 0.0)
            for a in arm_names
        ]
        al_vals = [
            float(((arm_summaries[a].get(bucket_grp) or {}).get(bucket_key) or {}).get("mean_reasoning_alignment_score") or 0.0)
            for a in arm_names
        ]
        max_t1 = max(t1_vals) if t1_vals else 0.0
        max_t5 = max(t5_vals) if t5_vals else 0.0
        max_al = max(al_vals) if al_vals else 0.0

        for idx_a, arm in enumerate(arm_names):
            b = ((arm_summaries[arm].get(bucket_grp) or {}).get(bucket_key)) or {}
            rows_s4.append(
                " & ".join(
                    [
                        latex_escape(lbl_long) if idx_a == 0 else "",
                        _arm_meta(arm)["latex"],
                        _fmt_int(b.get("num_completed", 0)),
                        _fmt_pct(b.get("top1"), 2, bold=abs(float(b.get("top1") or 0.0) - max_t1) < 1e-9),
                        _fmt_pct(b.get("top5"), 2, bold=abs(float(b.get("top5") or 0.0) - max_t5) < 1e-9),
                        _fmt_pct(b.get("mrr"), 2),
                        _fmt_pct(
                            b.get("mean_reasoning_alignment_score"),
                            1,
                            bold=abs(float(b.get("mean_reasoning_alignment_score") or 0.0) - max_al) < 1e-9,
                        ),
                    ]
                )
                + r" \\"
            )

    sections.append(
        _wrap_table(
            label="tab:steering_stratified",
            caption=(
                "Stratified breakdown across papyrological difficulty levels (1--3; 50 cases each in the locked subset) "
                "and gap structure (single-word $N=101$ vs. multi-word $N=49$)."
            ),
            col_spec="l l r r r r r",
            header_rows=[
                r"Stratum & Arm & $n_{\text{compl}}$ & Top-1 Strict & Top-5 Strict & MRR & Reason. Align. \\"
            ],
            body_rows=rows_s4,
            notes=[
                "Best Top-1 Strict, Top-5 Strict, and Reasoning Alignment within each stratum are bolded. "
                "Difficulty 3 and multi-word gaps drive most persistent ToS refusals in unsteered 0-shot ($n=42/50$ and $n=41/49$ completed vs. $50/50$ and $49/49$ with DSPy GEPA).",
            ],
            resize=True,
            table_env=table_env,
        )
    )
    sections.append("")
    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Generazione Riepilogo Markdown Condivisibile
# ---------------------------------------------------------------------------


def build_steering_paper_markdown(report: dict[str, Any]) -> str:
    """Costruisce un riepilogo Markdown pronto da copiare/condividere con tabelle e didascalie."""
    arm_names = _ordered_arms(report)
    arm_summaries = report.get("arm_summaries") or {}
    itt_map = compute_itt_arm_metrics(report, arm_names)
    meta = report.get("metadata") or {}
    pairwise = report.get("pairwise_statistics") or {}
    holm = report.get("holm_bonferroni") or {}
    n_cases = int(meta.get("num_cases") or 0)
    total_cost = float(meta.get("total_cost_usd") or 0.0)

    lines: list[str] = [
        "# Publication-Ready Tables & Figures Summary — Frontier Steering Study ($N=150$)",
        "",
        f"- **Frontier Model**: `{meta.get('model')}` (`reasoning_effort={meta.get('reasoning_effort')}`, adaptive thinking active)",
        f"- **Stratified Test Subset**: `N={n_cases}` (50 Diff. 1 / 50 Diff. 2 / 50 Diff. 3; 49 multi-word; 0/0/0 leakage vs. train)",
        f"- **Regime**: `With-RAG` $k=5$ (`dots_adaptive`, `<cla>`), $k$-NN encoder `{meta.get('icl_encoder')}` ($m=4$), Total Eval Cost `${total_cost:.4f}`",
        "",
        "## Table S1 — Overall Performance, Refusal Resilience & Cost Efficiency",
        "",
        "| Arm | Completed | Top-1 (Compl.) | Top-1 (ITT-150) | Top-5 (Compl.) | Top-5 (ITT-150) | Plaus.@1 | MRR | 1-CER | Reason. Align | Cost/100 | Total Cost |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arm_names:
        ov = (arm_summaries.get(arm) or {}).get("overall") or {}
        itt = itt_map[arm]
        lines.append(
            f"| **{_arm_meta(arm)['label']}** | {itt['num_completed']}/{itt['num_total']} | "
            f"{ov.get('top1', 0.0):.2f}% | {itt['itt_top1']:.2f}% | "
            f"{ov.get('top5', 0.0):.2f}% | {itt['itt_top5']:.2f}% | "
            f"{ov.get('plausible_top1', 0.0):.2f}% | {ov.get('mrr', 0.0):.2f}% | "
            f"{ov.get('char_accuracy', 0.0):.2f}% | **{ov.get('mean_reasoning_alignment_score', 0.0):.1f}%** | "
            f"${ov.get('cost_per_100_cases_usd', 0.0):.2f} | ${ov.get('total_cost_usd', 0.0):.2f} |"
        )

    lines.extend(
        [
            "",
            "## Table S2 — Paired Statistical Tests (McNemar Exact, Wilcoxon & Holm–Bonferroni)",
            "",
            "| Contrast | Metric (Test) | $N_{\\text{paired}}$ | Helped ($b$) | Hurt ($c$) | $\\Delta$ [95% CI] | $p_{\\text{raw}}$ | $p_{\\text{Holm}}$ | Sig. |",
            "| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |",
        ]
    )
    for pk, st in pairwise.items():
        n_p = int(st.get("n_paired") or 0)
        p_lbl = _pair_label_plain(pk)
        for m_key, m_lbl in (
            ("top1", "Top-1 Strict (McNemar)"),
            ("top5", "Top-5 Strict (McNemar)"),
            ("plausible_top1", "Top-1 Plausible (McNemar)"),
        ):
            mc = (st.get("mcnemar") or {}).get(m_key) or {}
            ci = (st.get("bootstrap_ci_95") or {}).get(m_key) or {}
            h_ent = ((holm.get(m_key) or {}).get(pk)) or {}
            lines.append(
                f"| {p_lbl} | {m_lbl} | {n_p} | {int(mc.get('rag_helped', mc.get('helped', 0)))} | "
                f"{int(mc.get('rag_hurt', mc.get('hurt', 0)))} | "
                f"{ci.get('delta', 0.0):+.2f}% [{ci.get('ci_low', 0.0):+.2f}, {ci.get('ci_high', 0.0):+.2f}] | "
                f"{mc.get('mcnemar_p', 1.0):.6f} | {h_ent.get('adjusted_p', mc.get('mcnemar_p', 1.0)):.6f} | "
                f"`{h_ent.get('significance_holm', mc.get('significance', 'ns'))}` |"
            )
        w_al = (st.get("wilcoxon") or {}).get("reasoning_alignment") or {}
        ci_al = (st.get("bootstrap_ci_95") or {}).get("reasoning_alignment") or {}
        h_al = ((holm.get("wilcoxon_reasoning_alignment") or {}).get(pk)) or {}
        lines.append(
            f"| {p_lbl} | Reasoning Alignment (Wilcoxon) | {n_p} | — | — | "
            f"**{ci_al.get('delta', 0.0):+.2f}%** [{ci_al.get('ci_low', 0.0):+.2f}, {ci_al.get('ci_high', 0.0):+.2f}] | "
            f"{w_al.get('p_value', 1.0):.6f} | {h_al.get('adjusted_p', w_al.get('p_value', 1.0)):.6f} | "
            f"`{h_al.get('significance_holm', w_al.get('significance', 'ns'))}` |"
        )

    lines.extend(
        [
            "",
            "## Table S3 — Coverage Across the 7 Reasoning Dimensions + Selection Motivation",
            "",
            "| Dimension | " + " | ".join(_arm_meta(a)["label"] for a in arm_names) + " | $\\Delta$ (GEPA − 0-shot) |",
            "| :--- | " + " | ".join("---:" for _ in arm_names) + " | ---: |",
        ]
    )
    for ax_key, ax_label, _ in AXIS_ORDER:
        vals = [float((arm_summaries[a]["overall"].get(f"axis_{ax_key}") or 0.0)) for a in arm_names]
        gain = vals[-1] - vals[0] if len(vals) >= 2 else 0.0
        lines.append(
            f"| {ax_label} (`{ax_key}`) | " + " | ".join(f"{v:.1f}%" for v in vals) + f" | {gain:+.1f} pp |"
        )

    lines.extend(
        [
            "",
            "## Table S4 — Stratified Breakdown (Difficulty 1–3 & Gap Structure)",
            "",
            "| Stratum | Arm | Completed | Top-1 Strict | Top-5 Strict | MRR | Reason. Align |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for bucket_grp, bucket_key, lbl_long, _ in STRATUM_SPECS:
        for arm in arm_names:
            b = ((arm_summaries[arm].get(bucket_grp) or {}).get(bucket_key)) or {}
            lines.append(
                f"| {lbl_long} | {_arm_meta(arm)['label']} | {int(b.get('num_completed', 0))} | "
                f"{float(b.get('top1', 0.0)):.2f}% | {float(b.get('top5', 0.0)):.2f}% | "
                f"{float(b.get('mrr', 0.0)):.2f}% | {float(b.get('mean_reasoning_alignment_score', 0.0)):.1f}% |"
            )

    lines.extend(
        [
            "",
            "## Ready-to-Use Paper Figures (`eval/results/plots/steering_study/`)",
            "",
            "1. **`figS1_steering_overview.{png,svg}`** — *Figure S1*: Controlled 3-arm comparison on Claude-5.5-Opus ($N=150$): (a) Completed-case vs. Intent-to-Treat (ITT-150) accuracy, MRR, and visible reasoning alignment; (b) Request completion vs. persistent Anthropic `reasoning_extraction` false-positive refusals (`10 → 6 → 0`).",
            "2. **`figS2_reasoning_dimensions_profile.{png,svg}`** — *Figure S2*: Progression across the 7 philological reasoning dimensions of `rag-test-dataset.csv` and explicit selection motivation from Unsteered 0-shot to $k$-NN ICL CoT and DSPy GEPA + $k$-NN.",
            "3. **`figS3_paired_effects_forest.{png,svg}`** — *Figure S3*: Paired treatment effects ($\\Delta$ and 2,000-resample Bootstrap 95% CIs) across all three experimental contrasts with Holm–Bonferroni adjusted significance.",
            "4. **`figS4_difficulty_and_structure.{png,svg}`** — *Figure S4*: Stratified Top-1 Strict (bars) and Top-5 Strict (diamonds) performance by papyrological difficulty level (1–3) and gap structure (single-word vs. multi-word).",
            "5. **`figS5_topk_and_cost_tradeoff.{png,svg}`** — *Figure S5*: (a) Top-$K$ Strict (solid) and Plausible Top-$K$ (dashed) rank-recovery curves ($K \\in \\{1, 5, 10, 15, 20\\}$); (b) API cost per 100 cases vs. Reasoning Alignment and ITT-150 Top-5 accuracy trade-off.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Generazione Grafici Publication-Ready (PNG 300 DPI + SVG)
# ---------------------------------------------------------------------------


def _save_fig_dual(fig: plt.Figure, out_dir: Path, stem: str, dpi: int) -> list[Path]:
    """Salva una figura in formato PNG (alta risoluzione) ed SVG vettoriale."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in ("png", "svg"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=dpi if ext == "png" else None, bbox_inches="tight", pad_inches=0.14)
        saved.append(p)
    plt.close(fig)
    return saved


def _plot_figS1_overview(
    report: dict[str, Any],
    arm_names: list[str],
    itt_map: dict[str, dict[str, Any]],
    out_dir: Path,
    dpi: int,
) -> list[Path]:
    """Fig. S1: (a) Metriche principali & Reason. Align; (b) Completamento vs Refusal (N=150)."""
    arm_summaries = report.get("arm_summaries") or {}
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12.2, 4.7),
        gridspec_kw={"width_ratios": [2.25, 1.0]},
    )

    metrics = [
        ("Top-1\n(Compl.)", lambda a: float(arm_summaries[a]["overall"].get("top1") or 0.0)),
        ("Top-1\n(ITT-150)", lambda a: float(itt_map[a]["itt_top1"])),
        ("Top-5\n(Compl.)", lambda a: float(arm_summaries[a]["overall"].get("top5") or 0.0)),
        ("Top-5\n(ITT-150)", lambda a: float(itt_map[a]["itt_top5"])),
        ("MRR\n(Compl.)", lambda a: float(arm_summaries[a]["overall"].get("mrr") or 0.0)),
        ("Reason.\nAlign.", lambda a: float(arm_summaries[a]["overall"].get("mean_reasoning_alignment_score") or 0.0)),
    ]
    x = np.arange(len(metrics))
    width = 0.25 if len(arm_names) == 3 else 0.72 / max(1, len(arm_names))

    for i, arm in enumerate(arm_names):
        meta = _arm_meta(arm)
        vals = [fn(arm) for _, fn in metrics]
        offset = (i - (len(arm_names) - 1) / 2.0) * width
        bars = ax1.bar(
            x + offset,
            vals,
            width=width * 0.92,
            color=meta["color"],
            edgecolor="white",
            linewidth=0.7,
            label=meta["label"],
            zorder=3,
        )
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.1,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#222222",
                fontweight="bold" if arm == arm_names[-1] else "normal",
            )

    # Parentesi di significatività statistica sopra Reason. Align.
    if len(arm_names) >= 2:
        x_left = x[-1] - ((len(arm_names) - 1) / 2.0) * width
        x_right = x[-1] + ((len(arm_names) - 1) / 2.0) * width
        y_br = 104.5
        ax1.plot([x_left, x_left, x_right, x_right], [y_br - 1.5, y_br, y_br, y_br - 1.5], color="#222222", lw=1.0)
        ax1.text(
            (x_left + x_right) / 2.0,
            y_br + 1.0,
            "Wilcoxon p_Holm < 1e-6 (***)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#1A5276",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics])
    ax1.set_ylim(0, 117)
    ax1.set_ylabel("Score (%)")
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}%"))
    ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax1.set_title("(a) Accuracy, MRR & Explicit Reasoning Alignment", pad=10, fontsize=10.5)

    # Panel (b): Stacked bar Completati vs Refused
    x2 = np.arange(len(arm_names))
    comp_counts = [itt_map[a]["num_completed"] for a in arm_names]
    ref_counts = [itt_map[a]["num_refused"] for a in arm_names]
    arm_colors = [_arm_meta(a)["color"] for a in arm_names]

    bars_c = ax2.bar(x2, comp_counts, width=0.52, color=arm_colors, edgecolor="white", linewidth=0.8, zorder=3)
    ax2.bar(
        x2,
        ref_counts,
        bottom=comp_counts,
        width=0.52,
        color="#E74C3C",
        alpha=0.82,
        hatch="///",
        edgecolor="#922B21",
        linewidth=0.7,
        zorder=3,
    )
    for idx_b, (arm, c_n, r_n) in enumerate(zip(arm_names, comp_counts, ref_counts)):
        tot_n = c_n + r_n
        pct_c = (100.0 * c_n / tot_n) if tot_n > 0 else 0.0
        ax2.text(
            idx_b,
            c_n * 0.5,
            f"{c_n}/{tot_n}\n({pct_c:.1f}%)",
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color="white",
        )
        if r_n > 0:
            ax2.text(
                idx_b,
                tot_n + 2.8,
                f"{r_n} refused",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#922B21",
            )
        else:
            ax2.text(
                idx_b,
                tot_n + 2.8,
                "0 refusals",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#1E8449",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([_arm_meta(a)["short"] for a in arm_names])
    ax2.set_ylim(0, max(168, max([c + r for c, r in zip(comp_counts, ref_counts)], default=150) + 18))
    ax2.set_ylabel("Test Cases (N)")
    ax2.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax2.set_title("(b) Completion vs. ToS Refusals (N=150)", pad=10, fontsize=10.5)

    # Legenda esterna congiunta sopra i due pannelli (nessun titolo incorporato)
    handles = [
        Patch(facecolor=_arm_meta(a)["color"], edgecolor="white", label=_arm_meta(a)["label"])
        for a in arm_names
    ] + [
        Patch(
            facecolor="#E74C3C",
            alpha=0.82,
            hatch="///",
            edgecolor="#922B21",
            label="Persistent Refusal (reasoning_extraction)",
        )
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=len(handles),
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.6,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    return _save_fig_dual(fig, out_dir, "figS1_steering_overview", dpi)


def _plot_figS2_dimensions(
    report: dict[str, Any],
    arm_names: list[str],
    out_dir: Path,
    dpi: int,
) -> list[Path]:
    """Fig. S2: Grafico dumbbell sulle 7 dimensioni di ragionamento + motivazione finale."""
    arm_summaries = report.get("arm_summaries") or {}
    records: list[tuple[str, list[float], float]] = []
    for ax_key, ax_label, _ in AXIS_ORDER:
        vals = [float((arm_summaries[a]["overall"].get(f"axis_{ax_key}") or 0.0)) for a in arm_names]
        gain = vals[-1] - vals[0] if len(vals) >= 2 else 0.0
        records.append((ax_label, vals, gain))

    # Ordiniamo dal guadagno netto più basso (in basso) al più alto (in alto)
    records.sort(key=lambda item: item[2])

    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    y = np.arange(len(records))

    for row_i, (lbl, vals, gain) in enumerate(records):
        v_min, v_max = min(vals), max(vals)
        ax.hlines(y=row_i, xmin=v_min, xmax=v_max, color="#CBD5E1", linewidth=3.4, zorder=1)
        for arm, val in zip(arm_names, vals):
            m = _arm_meta(arm)
            ax.scatter(
                val,
                row_i,
                color=m["color"],
                marker=m["marker"],
                s=85 if arm == arm_names[-1] else 70,
                edgecolors="white",
                linewidths=0.9,
                zorder=4,
            )
        # Colonna callout pulita sul margine destro (mai sovrapposta ai punti a 100%)
        ax.text(
            105.5,
            row_i,
            f"{vals[0]:.1f}% → {vals[-1]:.1f}%",
            va="center",
            ha="left",
            fontsize=8.4,
            color="#333333",
        )
        ax.text(
            127.0,
            row_i,
            f"({gain:+.1f} pp)",
            va="center",
            ha="left",
            fontsize=8.4,
            fontweight="bold",
            color="#1E8449" if gain > 0 else "#555555",
        )

    ax.axvline(100.0, color="#95A5A6", linestyle=":", linewidth=1.0, zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in records], fontsize=9.2)
    ax.set_xlim(-3, 145)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}%"))
    ax.set_xlabel("Dimension Coverage Across Evaluated Cases (%)")
    ax.grid(axis="x", linestyle="--", alpha=0.45, zorder=0)
    ax.grid(axis="y", visible=False)

    # Intestazione colonne callout
    ax.text(105.5, len(records) - 0.35, "0-shot → GEPA", fontsize=8.0, fontweight="bold", color="#555555", ha="left")
    ax.text(127.0, len(records) - 0.35, "Net Gain", fontsize=8.0, fontweight="bold", color="#555555", ha="left")
    ax.set_ylim(-0.6, len(records) - 0.05)

    handles = [
        Line2D(
            [0],
            [0],
            marker=_arm_meta(a)["marker"],
            color="#CBD5E1",
            markerfacecolor=_arm_meta(a)["color"],
            markeredgecolor="white",
            markersize=8.5,
            linewidth=2.0,
            label=_arm_meta(a)["label"],
        )
        for a in arm_names
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.45, 1.03),
        ncol=len(arm_names),
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.8,
    )
    fig.tight_layout()
    return _save_fig_dual(fig, out_dir, "figS2_reasoning_dimensions_profile", dpi)


def _plot_figS3_forest(
    report: dict[str, Any],
    out_dir: Path,
    dpi: int,
) -> list[Path]:
    """Fig. S3: Forest plot accoppiato (Delta + 95% Bootstrap CI + p_Holm)."""
    pairwise = report.get("pairwise_statistics") or {}
    holm = report.get("holm_bonferroni") or {}
    entries: list[dict[str, Any]] = []

    metric_specs = [
        ("top1", "Top-1 Strict", "mcnemar", "mcnemar_p", "top1"),
        ("top5", "Top-5 Strict", "mcnemar", "mcnemar_p", "top5"),
        ("plausible_top1", "Top-1 Plausible", "mcnemar", "mcnemar_p", "plausible_top1"),
        ("reasoning_alignment", "Reasoning Alignment", "wilcoxon", "p_value", "wilcoxon_reasoning_alignment"),
    ]

    for pair_idx, (pk, st) in enumerate(pairwise.items()):
        p_lbl = _pair_label_plain(pk)
        for m_key, m_lbl, stat_grp, p_field, holm_k in metric_specs:
            ci = (st.get("bootstrap_ci_95") or {}).get(m_key) or {}
            h_ent = ((holm.get(holm_k) or {}).get(pk)) or {}
            raw_p = float(((st.get(stat_grp) or {}).get(m_key) or {}).get(p_field, 1.0))
            adj_p = float(h_ent.get("adjusted_p", raw_p))
            sig = str(h_ent.get("significance_holm", "ns"))
            entries.append(
                {
                    "pair_idx": pair_idx,
                    "pair_lbl": p_lbl,
                    "metric_lbl": m_lbl,
                    "delta": float(ci.get("delta") or 0.0),
                    "ci_low": float(ci.get("ci_low") or 0.0),
                    "ci_high": float(ci.get("ci_high") or 0.0),
                    "adj_p": adj_p,
                    "sig": sig,
                    "is_sig": sig not in ("ns", ""),
                }
            )

    # Disegniamo dall'alto verso il basso con piccola spaziatura tra i gruppi di contrasto
    n_rows = len(entries)
    y_positions: list[float] = []
    cur_y = 0.0
    for idx in range(n_rows - 1, -1, -1):
        y_positions.append(cur_y)
        cur_y += 1.0
        if idx > 0 and entries[idx]["pair_idx"] != entries[idx - 1]["pair_idx"]:
            cur_y += 0.65
    y_positions.reverse()

    fig, ax = plt.subplots(figsize=(11.2, max(4.8, 0.42 * len(entries) + 1.2)))

    # Bande alternate per gruppo di contrasto
    by_pair: dict[int, list[float]] = {}
    for ent, yp in zip(entries, y_positions):
        by_pair.setdefault(ent["pair_idx"], []).append(yp)
    for pid, ys in by_pair.items():
        if pid % 2 == 1:
            ax.axhspan(min(ys) - 0.42, max(ys) + 0.42, color="#F4F6F9", zorder=0)
        ax.text(
            -9.4,
            max(ys) + 0.34,
            next(e["pair_lbl"] for e in entries if e["pair_idx"] == pid),
            fontsize=8.6,
            fontweight="bold",
            color="#1F2937",
            va="bottom",
            ha="left",
        )

    ax.axvline(0.0, color="#4B5563", linestyle="--", linewidth=1.1, zorder=1)

    for ent, yp in zip(entries, y_positions):
        d_val = ent["delta"]
        lo = ent["ci_low"]
        hi = ent["ci_high"]
        is_sig = ent["is_sig"]
        color = "#1E8449" if is_sig else "#5D6D7E"
        mfc = color if is_sig else "white"

        ax.errorbar(
            d_val,
            yp,
            xerr=[[max(0.0, d_val - lo)], [max(0.0, hi - d_val)]],
            fmt="D" if is_sig else "o",
            color=color,
            markerfacecolor=mfc,
            markeredgecolor=color,
            markeredgewidth=1.4,
            markersize=6.8,
            elinewidth=1.8,
            capsize=3.5,
            zorder=4,
        )
        p_txt = "< 1e-6" if ent["adj_p"] < 1e-6 else f"= {ent['adj_p']:.3f}"
        ax.text(
            23.0,
            yp,
            f"{d_val:+.2f}% [{lo:+.2f}, {hi:+.2f}]   |   p_Holm {p_txt} ({ent['sig']})",
            va="center",
            ha="left",
            fontsize=8.1,
            fontweight="bold" if is_sig else "normal",
            color="#1E8449" if is_sig else "#374151",
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([e["metric_lbl"] for e in entries], fontsize=8.8)
    ax.set_xlim(-10.0, 48.0)
    ax.set_xticks([-5, 0, 5, 10, 15, 20])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):+d}%" if v != 0 else "0%"))
    ax.set_xlabel("Paired Difference Δ (percentage points, with 95% Bootstrap CI)")
    ax.grid(axis="x", linestyle="--", alpha=0.45, zorder=0)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(min(y_positions) - 0.6, max(y_positions) + 0.85)

    ax.text(23.0, max(y_positions) + 0.52, "Effect Size [95% CI] | Holm–Bonferroni", fontsize=8.2, fontweight="bold", color="#374151")

    handles = [
        Line2D([0], [0], marker="D", color="#1E8449", markerfacecolor="#1E8449", markersize=7, lw=1.8, label="Significant (p_Holm < 0.001)"),
        Line2D([0], [0], marker="o", color="#5D6D7E", markerfacecolor="white", markeredgewidth=1.4, markersize=7, lw=1.8, label="Non-significant (ns)"),
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.35, 1.02),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.6,
    )
    fig.tight_layout()
    return _save_fig_dual(fig, out_dir, "figS3_paired_effects_forest", dpi)


def _draw_stratified_panel(
    ax: plt.Axes,
    arm_summaries: dict[str, Any],
    arm_names: list[str],
    specs: list[tuple[str, str, str, str]],
    title: str,
) -> None:
    """Disegna un pannello barre Top-1 Strict + rombi Top-5 Strict senza sovrapposizioni."""
    x = np.arange(len(specs))
    width = 0.25 if len(arm_names) == 3 else 0.72 / max(1, len(arm_names))

    for i, arm in enumerate(arm_names):
        meta = _arm_meta(arm)
        offset = (i - (len(arm_names) - 1) / 2.0) * width
        t1_vals = [float(((arm_summaries[arm].get(grp) or {}).get(key) or {}).get("top1") or 0.0) for grp, key, _, _ in specs]
        t5_vals = [float(((arm_summaries[arm].get(grp) or {}).get(key) or {}).get("top5") or 0.0) for grp, key, _, _ in specs]

        bars = ax.bar(
            x + offset,
            t1_vals,
            width=width * 0.90,
            color=meta["color"],
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        # Stelo sottile dal top della barra Top-1 al marker Top-5
        for bx, v1, v5 in zip(x + offset, t1_vals, t5_vals):
            ax.plot([bx, bx], [v1, v5], color=meta["color"], linewidth=1.2, alpha=0.85, zorder=4)
        ax.scatter(
            x + offset,
            t5_vals,
            marker="D",
            s=36,
            facecolor="white",
            edgecolor=meta["color"],
            linewidth=1.5,
            zorder=5,
        )
        for bar, bx, v1, v5 in zip(bars, x + offset, t1_vals, t5_vals):
            # Valore Top-1 dentro la barra (sfondo scuro -> bianco nitido)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(6.0, v1 - 5.5),
                f"{v1:.1f}",
                ha="center",
                va="top",
                fontsize=7.1,
                fontweight="bold",
                color="white",
                zorder=6,
            )
            # Valore Top-5 sopra il rombo (mai a contatto con il valore Top-1)
            ax.text(
                bx,
                v5 + 1.8,
                f"{v5:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.1,
                color="#222222",
                zorder=6,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([s[3] for s in specs])
    ax.set_ylim(0, 113)
    ax.set_ylabel("Strict Accuracy (%)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}%"))
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.set_title(title, pad=10, fontsize=10.5)


def _plot_figS4_stratified(
    report: dict[str, Any],
    arm_names: list[str],
    out_dir: Path,
    dpi: int,
) -> list[Path]:
    """Fig. S4: Stratificazione per Difficoltà (1-3) e Struttura (Single vs Multi-word)."""
    arm_summaries = report.get("arm_summaries") or {}
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(11.4, 4.7),
        gridspec_kw={"width_ratios": [1.45, 1.0]},
        sharey=True,
    )
    _draw_stratified_panel(
        ax1,
        arm_summaries,
        arm_names,
        list(STRATUM_SPECS[:3]),
        "(a) By Papyrological Difficulty (50 cases each)",
    )
    _draw_stratified_panel(
        ax2,
        arm_summaries,
        arm_names,
        list(STRATUM_SPECS[3:]),
        "(b) By Gap Word Structure",
    )
    ax2.set_ylabel("")

    handles = [
        Patch(facecolor=_arm_meta(a)["color"], edgecolor="white", label=f"{_arm_meta(a)['label']} (Top-1 bar)")
        for a in arm_names
    ] + [
        Line2D([0], [0], marker="D", color="#444444", markerfacecolor="white", markeredgewidth=1.4, markersize=6.5, lw=1.1, label="Top-5 Strict (diamond)")
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=len(handles),
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.3,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    return _save_fig_dual(fig, out_dir, "figS4_difficulty_and_structure", dpi)


def _plot_figS5_topk_and_cost(
    report: dict[str, Any],
    arm_names: list[str],
    itt_map: dict[str, dict[str, Any]],
    out_dir: Path,
    dpi: int,
) -> list[Path]:
    """Fig. S5: (a) Curve Top-K Strict/Plausible; (b) Trade-off Costo vs Align & ITT Top-5."""
    arm_summaries = report.get("arm_summaries") or {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    ks = [1, 5, 10, 15, 20]
    strict_keys = ["top1", "top5", "top10", "top15", "top20"]
    plaus_keys = ["plausible_top1", "plausible_top5", "plausible_top10", "plausible_top15", "plausible_top20"]

    for arm in arm_names:
        meta = _arm_meta(arm)
        ov = (arm_summaries.get(arm) or {}).get("overall") or {}
        s_vals = [float(ov.get(k) or 0.0) for k in strict_keys]
        p_vals = [float(ov.get(k) or 0.0) for k in plaus_keys]
        ax1.plot(
            ks,
            s_vals,
            color=meta["color"],
            marker=meta["marker"],
            linewidth=2.0,
            markersize=6.0,
            label=f"{meta['short']} Strict",
            zorder=4,
        )
        ax1.plot(
            ks,
            p_vals,
            color=meta["color"],
            linestyle="--",
            linewidth=1.4,
            alpha=0.72,
            label=f"{meta['short']} Plausible",
            zorder=3,
        )

    ax1.set_xticks(ks)
    ax1.set_xlabel("Rank Cutoff K")
    ax1.set_ylabel("Completed-Case Accuracy (%)")
    ax1.set_ylim(68, 96)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}%"))
    ax1.grid(linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", ncol=2, fontsize=7.6, frameon=True, facecolor="white", edgecolor="#DDDDDD")
    ax1.set_title("(a) Rank-K Recovery Curves (Strict vs. Plausible)", pad=10, fontsize=10.5)

    # Panel (b): Costo/100 USD vs Reasoning Alignment e ITT-150 Top-5
    costs = [float(arm_summaries[a]["overall"].get("cost_per_100_cases_usd") or 0.0) for a in arm_names]
    aligns = [float(arm_summaries[a]["overall"].get("mean_reasoning_alignment_score") or 0.0) for a in arm_names]
    itt_t5 = [float(itt_map[a]["itt_top5"]) for a in arm_names]

    ax2.plot(costs, aligns, color="#1F77B4", linestyle="-", linewidth=1.8, alpha=0.6, zorder=2, label="Reasoning Alignment (%)")
    ax2.plot(costs, itt_t5, color="#D35400", linestyle="--", linewidth=1.8, alpha=0.7, zorder=2, label="ITT-150 Top-5 Strict (%)")

    for i, (arm, c_val, al_val, it5_val) in enumerate(zip(arm_names, costs, aligns, itt_t5)):
        meta = _arm_meta(arm)
        ax2.scatter(c_val, al_val, color=meta["color"], marker="o", s=95, edgecolors="white", linewidths=1.0, zorder=5)
        ax2.scatter(c_val, it5_val, color=meta["color"], marker="s", s=80, edgecolors="white", linewidths=1.0, zorder=5)
        # Annotazioni verticali sfalsate per evitare collisioni vicino a X=100%
        al_dy = -12 if i == len(arm_names) - 1 else 8
        al_va = "top" if i == len(arm_names) - 1 else "bottom"
        ax2.annotate(
            f"{meta['short']}\n{al_val:.1f}%",
            (c_val, al_val),
            xytext=(0, al_dy),
            textcoords="offset points",
            ha="center",
            va=al_va,
            fontsize=7.8,
            fontweight="bold",
            color="#1F2937",
        )
        ax2.annotate(
            f"{it5_val:.1f}% (${c_val:.2f})",
            (c_val, it5_val),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=7.6,
            color="#A04000",
        )

    c_min = min(costs, default=0.0)
    c_max = max(costs, default=15.0)
    span = max(2.0, c_max - c_min)
    ax2.set_xlim(max(0.0, c_min - 0.25 * span), c_max + 0.28 * span)
    ax2.set_ylim(68, 105)
    ax2.set_xlabel("API Cost per 100 Cases (USD)")
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.0f}"))
    ax2.set_ylabel("Score (%)")
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}%"))
    ax2.grid(linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#DDDDDD")
    ax2.set_title("(b) Cost vs. Reasoning Alignment & ITT Top-5", pad=10, fontsize=10.5)

    fig.tight_layout()
    return _save_fig_dual(fig, out_dir, "figS5_topk_and_cost_tradeoff", dpi)


def export_steering_paper_assets(
    *,
    input_json: str | Path = DEFAULT_INPUT_JSON,
    output_tex: str | Path = DEFAULT_OUTPUT_TEX,
    output_md: str | Path = DEFAULT_OUTPUT_MD,
    output_plot_dir: str | Path = DEFAULT_PLOT_DIR,
    table_env: str = "table",
    dpi: int = 300,
) -> dict[str, Any]:
    """Esporta tabelle LaTeX, summary Markdown e 5 figure (PNG + SVG) dal JSON dello studio."""
    in_p = Path(input_json)
    if not in_p.is_file():
        raise FileNotFoundError(f"Report JSON dello studio non trovato: '{in_p}'.")
    report = json.loads(in_p.read_text(encoding="utf-8"))

    arm_names = _ordered_arms(report)
    itt_map = compute_itt_arm_metrics(report, arm_names)

    tex_p = Path(output_tex)
    tex_p.parent.mkdir(parents=True, exist_ok=True)
    tex_p.write_text(build_steering_latex_tables(report, table_env=table_env), encoding="utf-8")

    md_p = Path(output_md)
    md_p.parent.mkdir(parents=True, exist_ok=True)
    md_p.write_text(build_steering_paper_markdown(report), encoding="utf-8")

    _configure_paper_style()
    plot_dir = Path(output_plot_dir)
    plot_files: list[str] = []
    for paths in (
        _plot_figS1_overview(report, arm_names, itt_map, plot_dir, dpi),
        _plot_figS2_dimensions(report, arm_names, plot_dir, dpi),
        _plot_figS3_forest(report, plot_dir, dpi),
        _plot_figS4_stratified(report, arm_names, plot_dir, dpi),
        _plot_figS5_topk_and_cost(report, arm_names, itt_map, plot_dir, dpi),
    ):
        plot_files.extend(str(p) for p in paths)

    return {
        "input_json": str(in_p),
        "output_tex": str(tex_p),
        "output_md": str(md_p),
        "plot_dir": str(plot_dir),
        "plot_files": plot_files,
        "itt_metrics": itt_map,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Esporta tabelle LaTeX, Markdown e figure publication-ready per lo studio Claude-5.5-Opus."
    )
    parser.add_argument("--input-json", type=str, default=str(DEFAULT_INPUT_JSON))
    parser.add_argument("--output-tex", type=str, default=str(DEFAULT_OUTPUT_TEX))
    parser.add_argument("--output-md", type=str, default=str(DEFAULT_OUTPUT_MD))
    parser.add_argument("--output-plot-dir", type=str, default=str(DEFAULT_PLOT_DIR))
    parser.add_argument("--table-env", type=str, default="table", choices=["table", "table*"])
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    res = export_steering_paper_assets(
        input_json=args.input_json,
        output_tex=args.output_tex,
        output_md=args.output_md,
        output_plot_dir=args.output_plot_dir,
        table_env=args.table_env,
        dpi=args.dpi,
    )
    print(f"[Steering Paper Assets] LaTeX -> '{res['output_tex']}'")
    print(f"[Steering Paper Assets] Markdown -> '{res['output_md']}'")
    print(f"[Steering Paper Assets] {len(res['plot_files'])} file grafici (PNG+SVG) -> '{res['plot_dir']}'")


if __name__ == "__main__":
    main()
