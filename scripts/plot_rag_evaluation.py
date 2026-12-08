"""
Generatore di grafici publication-ready (PNG 300 DPI + SVG vettoriale) per il confronto
multi-modello No-RAG vs With-RAG (e With-RAG Compiled) sui risultati JSON prodotti da
`models.rag.evaluation` (`rag_test_evaluation.json`, `rag_test_llm_evaluation.json`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

# Usa il backend headless Agg per esportare su file senza richiedere un display grafico
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

DEFAULT_PLOT_INPUTS: tuple[str, ...] = (
    "eval/results/rag_test_evaluation.json",
    "eval/results/rag_test_llm_evaluation.json",
    "eval/results/rag_test_frontier_evaluation.json",
)
DEFAULT_RETRIEVAL_INPUT = Path("eval/results/rag_test_retrieval_evaluation.json")
DEFAULT_PLOT_DIR = Path("eval/results/plots")

# Palette colorblind-safe per distinguere No-RAG, With-RAG e With-RAG Compiled
_MODE_COLORS: dict[str, str] = {
    "no_rag": "#7f8c8d",
    "with_rag": "#1f77b4",
    "with_rag_compiled": "#2ca02c",
}
_MODE_LABELS: dict[str, str] = {
    "no_rag": "No-RAG (k=0)",
    "with_rag": "With-RAG (k=5)",
    "with_rag_compiled": "With-RAG Compiled",
}


_FRONTIER_PREFIXES: tuple[str, ...] = ("openai/", "anthropic/", "gemini/", "openrouter/")


def _is_frontier_model(checkpoint: str) -> bool:
    """Restituisce True se il checkpoint appartiene a un provider cloud di frontiera."""
    low = (checkpoint or "").strip().lower()
    return low.startswith(_FRONTIER_PREFIXES)


def _model_family(checkpoint: str) -> str:
    """Classifica il modello nella famiglia architetturale per legenda e bande Upper Bound."""
    if _is_frontier_model(checkpoint):
        return "Frontier API (Upper Bound)"
    low = (checkpoint or "").strip().lower()
    if "ithaca" in low:
        return "Local Ithaca + RAG"
    if any(kw in low for kw in ("qwen", "llama", "gemma", "deepseek", "mistral")):
        return "Open LLM (70B)"
    return "Local BERT + RAG"


def _short_model_name(checkpoint: str) -> str:
    """Riduce il nome modello (HF o provider/model) a un'etichetta compatta leggibile nei grafici."""
    cleaned = (checkpoint or "").strip()
    if cleaned.lower().startswith("openrouter/"):
        cleaned = cleaned.split("/", 1)[1]
    name = cleaned.split("/")[-1].strip()
    return name.replace("-Instruct", "")


def _configure_paper_style() -> None:
    """Imposta uno stile grafico pulito adatto a paper e presentazioni."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_and_merge_evaluation_reports(
    input_paths: Sequence[str | Path],
) -> dict[str, Any]:
    """
    Carica uno o più JSON di valutazione e fonde `models` preservando l'ordine di ingresso.
    I file opzionali non ancora esistenti vengono ignorati; solleva `FileNotFoundError` se
    nessuno dei file indicati è disponibile e `ValueError` se i report appartengono a
    split o dimensioni differenti (es. 250 vs 500 casi).
    """
    merged_models: dict[str, dict[str, Any]] = {}
    loaded_sources: list[str] = []
    meta_ref: dict[str, Any] = {}
    seen_sizes: dict[int, list[str]] = {}
    seen_splits: dict[str, list[str]] = {}

    for raw_p in input_paths:
        p = Path(raw_p)
        if not p.is_file():
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        loaded_sources.append(str(p))

        actual_sz = int((payload.get("subset_summary") or {}).get("actual_size") or 0)
        if actual_sz > 0:
            seen_sizes.setdefault(actual_sz, []).append(str(p))
        split_path = str(payload.get("split_manifest_path") or "").strip()
        if split_path:
            seen_splits.setdefault(split_path, []).append(str(p))

        if not meta_ref:
            meta_ref = {
                "dataset": payload.get("dataset", "rag-test-dataset.csv"),
                "top_k_passages": payload.get("top_k_passages", 5),
                "corpus_size": payload.get("corpus_size", 0),
                "subset_summary": payload.get("subset_summary", {}),
                "split_manifest_path": payload.get("split_manifest_path"),
            }
        for ckpt, res in (payload.get("models") or {}).items():
            merged_models[ckpt] = res

    if len(seen_sizes) > 1:
        details = ", ".join(f"{sz} casi in {paths}" for sz, paths in sorted(seen_sizes.items()))
        raise ValueError(
            f"Impossibile fondere report di valutazione con dimensioni diverse: {details}."
        )
    if len(seen_splits) > 1:
        details = ", ".join(f"'{sp}' in {paths}" for sp, paths in sorted(seen_splits.items()))
        raise ValueError(
            f"Impossibile fondere report di valutazione provenienti da split diversi: {details}."
        )

    if not loaded_sources or not merged_models:
        raise FileNotFoundError(
            "Nessun file JSON di valutazione valido trovato tra: "
            + ", ".join(str(p) for p in input_paths)
        )

    return {
        **meta_ref,
        "sources": loaded_sources,
        "models": merged_models,
    }


def _save_figure(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Salva la figura nei formati richiesti chiudendola per liberare memoria."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        ext = fmt.strip().lower().lstrip(".")
        if not ext:
            continue
        target = out_dir / f"{stem}.{ext}"
        fig.savefig(
            target,
            format=ext,
            dpi=dpi if ext == "png" else None,
            bbox_inches="tight",
        )
        saved.append(target)
    plt.close(fig)
    return saved


def _present_modes(models_map: dict[str, dict[str, Any]]) -> list[str]:
    """Determina le modalità presenti almeno in un modello nell'ordine canonico."""
    modes: list[str] = []
    for candidate in ("no_rag", "with_rag", "with_rag_compiled"):
        if any(candidate in (res.get("modes") or {}) for res in models_map.values()):
            modes.append(candidate)
    return modes


def _annotate_bars(ax: plt.Axes, bars: Any, fmt: str = "{:.1f}") -> None:
    """Aggiunge etichette numeriche compatte sopra ogni barra."""
    for bar in bars:
        h = bar.get_height()
        if np.isnan(h):
            continue
        ax.annotate(
            fmt.format(h),
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )


def plot_overall_rag_impact(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 1: Confronto globale No-RAG vs With-RAG (e Compiled) su Top-1, Top-5 e MRR."""
    models_map = merged["models"]
    model_names = list(models_map.keys())
    short_labels = [_short_model_name(m) for m in model_names]
    modes = _present_modes(models_map)

    metrics = [
        ("top1", "Top-1 Strict EM (%)"),
        ("top5", "Top-5 Strict EM (%)"),
        ("mrr", "MRR (%)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), sharey=False)
    x = np.arange(len(model_names))
    width = 0.72 / max(1, len(modes))
    frontier_indices = [idx for idx, m in enumerate(model_names) if _is_frontier_model(m)]
    has_mixed_frontier = bool(frontier_indices) and len(frontier_indices) < len(model_names)

    # Calcola gli intervalli contigui dei modelli di frontiera per evidenziare la banda Upper Bound
    frontier_spans: list[tuple[int, int]] = []
    for f_idx in frontier_indices:
        if frontier_spans and frontier_spans[-1][1] == f_idx - 1:
            frontier_spans[-1] = (frontier_spans[-1][0], f_idx)
        else:
            frontier_spans.append((f_idx, f_idx))

    for ax, (metric_key, title) in zip(axes, metrics):
        if has_mixed_frontier:
            for s_idx, (start_i, end_i) in enumerate(frontier_spans):
                ax.axvspan(
                    start_i - 0.45,
                    end_i + 0.45,
                    color="#fff8e1",
                    alpha=0.9,
                    zorder=0,
                )
                if s_idx == 0 and ax is axes[0]:
                    ax.text(
                        (start_i + end_i) / 2.0,
                        97.5,
                        "Frontier Upper Bound",
                        ha="center",
                        va="top",
                        fontsize=7.5,
                        fontweight="bold",
                        color="#92400e",
                    )

        for idx, mode_key in enumerate(modes):
            vals = [
                float(
                    (models_map[m].get("modes") or {})
                    .get(mode_key, {})
                    .get("overall", {})
                    .get(metric_key, 0.0)
                )
                for m in model_names
            ]
            offset = (idx - (len(modes) - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                color=_MODE_COLORS.get(mode_key, "#333333"),
                label=_MODE_LABELS.get(mode_key, mode_key),
                edgecolor="white",
                linewidth=0.6,
                zorder=2,
            )
            _annotate_bars(ax, bars)

        if has_mixed_frontier and "with_rag" in modes:
            frontier_best = max(
                float(
                    (models_map[model_names[fi]].get("modes") or {})
                    .get("with_rag", {})
                    .get("overall", {})
                    .get(metric_key, 0.0)
                )
                for fi in frontier_indices
            )
            if frontier_best > 0:
                ax.axhline(
                    frontier_best,
                    linestyle=":",
                    linewidth=1.1,
                    color="#b45309",
                    alpha=0.85,
                    zorder=1,
                )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, rotation=15, ha="right")
        ax.set_ylim(0, max(100.0, ax.get_ylim()[1] * 1.12))
        ax.set_ylabel("Score (%)" if ax is axes[0] else "")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(modes), frameon=False, bbox_to_anchor=(0.5, 1.05))
    n_cases = int((merged.get("subset_summary") or {}).get("actual_size", 250))
    fig.suptitle(
        f"Overall RAG Impact Across Models (n={n_cases} cases)",
        y=1.12,
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig1_overall_rag_impact", formats=formats, dpi=dpi)


def plot_topk_curves(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 2: Curve Top-K (@1, @5, @10, @20) No-RAG vs With-RAG per tutti i modelli."""
    models_map = merged["models"]
    model_names = list(models_map.keys())
    palette = sns.color_palette("colorblind", n_colors=max(3, len(model_names)))
    k_keys = ["top1", "top5", "top10", "top20"]
    k_labels = ["@1", "@5", "@10", "@20"]
    x = np.arange(len(k_keys))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)
    panels = [
        (axes[0], "Strict Gold Exact Match (%)", ["top1", "top5", "top10", "top20"]),
        (
            axes[1],
            "Plausible-Aware Match (%)",
            ["plausible_top1", "plausible_top5", "plausible_top10", "plausible_top20"],
        ),
    ]

    for ax, title, keys in panels:
        for m_idx, ckpt in enumerate(model_names):
            color = palette[m_idx]
            short = _short_model_name(ckpt)
            modes = models_map[ckpt].get("modes") or {}
            if "no_rag" in modes:
                y_no = [float(modes["no_rag"].get("overall", {}).get(k, 0.0)) for k in keys]
                ax.plot(x, y_no, linestyle="--", marker="o", markersize=5, color=color, alpha=0.65, label=f"{short} (No-RAG)")
            if "with_rag" in modes:
                y_with = [float(modes["with_rag"].get("overall", {}).get(k, 0.0)) for k in keys]
                ax.plot(x, y_with, linestyle="-", marker="s", markersize=5.5, linewidth=2.0, color=color, label=f"{short} (With-RAG)")
            if "with_rag_compiled" in modes:
                y_comp = [float(modes["with_rag_compiled"].get("overall", {}).get(k, 0.0)) for k in keys]
                ax.plot(x, y_comp, linestyle="-.", marker="^", markersize=5.5, linewidth=2.0, color=color, label=f"{short} (Compiled)")

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(k_labels)
        ax.set_xlabel("Cutoff K")
        ax.set_ylim(0, 100)
        if ax is axes[0]:
            ax.set_ylabel("Accuracy (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.suptitle("Top-K Accuracy Curves: No-RAG (dashed) vs With-RAG (solid)", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig2_topk_curves", formats=formats, dpi=dpi)


def plot_by_difficulty(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 3: Confronto per Difficoltà (1, 2, 3) su Top-1 e Top-5 Strict EM."""
    models_map = merged["models"]
    model_names = list(models_map.keys())
    diffs = ["1", "2", "3"]
    modes = _present_modes(models_map)

    fig, axes = plt.subplots(2, len(diffs), figsize=(13.5, 7.2), sharey="row")
    if len(diffs) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    x = np.arange(len(model_names))
    width = 0.72 / max(1, len(modes))
    short_labels = [_short_model_name(m) for m in model_names]

    for row_idx, (metric_key, row_label) in enumerate(
        (("top1", "Top-1 Strict EM (%)"), ("top5", "Top-5 Strict EM (%)"))
    ):
        for col_idx, d_key in enumerate(diffs):
            ax = axes[row_idx, col_idx]
            for m_idx, mode_key in enumerate(modes):
                vals = [
                    float(
                        (models_map[m].get("modes") or {})
                        .get(mode_key, {})
                        .get("by_difficulty", {})
                        .get(d_key, {})
                        .get(metric_key, 0.0)
                    )
                    for m in model_names
                ]
                offset = (m_idx - (len(modes) - 1) / 2.0) * width
                bars = ax.bar(
                    x + offset,
                    vals,
                    width=width * 0.92,
                    color=_MODE_COLORS.get(mode_key, "#333333"),
                    label=_MODE_LABELS.get(mode_key, mode_key),
                    edgecolor="white",
                    linewidth=0.6,
                )
                _annotate_bars(ax, bars)

            if row_idx == 0:
                ax.set_title(f"Difficulty {d_key}")
            ax.set_xticks(x)
            ax.set_xticklabels(short_labels, rotation=18, ha="right")
            ax.set_ylim(0, 105)
            if col_idx == 0:
                ax.set_ylabel(row_label)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(modes), frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("RAG Impact Stratified by Papyrological Difficulty", y=1.08, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig3_by_difficulty", formats=formats, dpi=dpi)


def plot_structure_and_attestation(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 4: Single-Word vs Multi-Word e Copertura Corpus (Attested vs Unattested)."""
    models_map = merged["models"]
    model_names = list(models_map.keys())
    short_labels = [_short_model_name(m) for m in model_names]
    x = np.arange(len(model_names))
    width = 0.20

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8), sharey=True)

    # Pannello sinistro: Single-Word vs Multi-Word (Top-1 Strict)
    ax_l = axes[0]
    struct_series = [
        ("single_word", "no_rag", "Single-Word (No-RAG)", "#95a5a6", "//"),
        ("single_word", "with_rag", "Single-Word (With-RAG)", "#1f77b4", None),
        ("multi_word", "no_rag", "Multi-Word (No-RAG)", "#bdc3c7", "//"),
        ("multi_word", "with_rag", "Multi-Word (With-RAG)", "#ff7f0e", None),
    ]
    for idx, (sk, mk, lbl, col, hatch) in enumerate(struct_series):
        vals = [
            float(
                (models_map[m].get("modes") or {})
                .get(mk, {})
                .get("by_word_structure", {})
                .get(sk, {})
                .get("top1", 0.0)
            )
            for m in model_names
        ]
        offset = (idx - 1.5) * width
        bars = ax_l.bar(
            x + offset,
            vals,
            width=width * 0.92,
            color=col,
            hatch=hatch,
            edgecolor="white",
            label=lbl,
        )
        _annotate_bars(ax_l, bars)
    ax_l.set_title("Single-Word vs Multi-Word (Top-1 Strict %)")
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(short_labels, rotation=15, ha="right")
    ax_l.set_ylabel("Top-1 Strict EM (%)")
    ax_l.set_ylim(0, 100)
    ax_l.legend(loc="upper right", frameon=True, fontsize=8)

    # Pannello destro: Attested vs Unattested nel Corpus RAG (Top-1 Strict)
    ax_r = axes[1]
    att_series = [
        ("attested", "no_rag", "Corpus-Attested (No-RAG)", "#95a5a6", "//"),
        ("attested", "with_rag", "Corpus-Attested (With-RAG)", "#2ca02c", None),
        ("unattested", "no_rag", "Unattested (No-RAG)", "#bdc3c7", "//"),
        ("unattested", "with_rag", "Unattested (With-RAG)", "#d62728", None),
    ]
    for idx, (ak, mk, lbl, col, hatch) in enumerate(att_series):
        vals = [
            float(
                (models_map[m].get("corpus_attestation_analysis") or {})
                .get(ak, {})
                .get(mk, {})
                .get("top1", 0.0)
            )
            for m in model_names
        ]
        offset = (idx - 1.5) * width
        bars = ax_r.bar(
            x + offset,
            vals,
            width=width * 0.92,
            color=col,
            hatch=hatch,
            edgecolor="white",
            label=lbl,
        )
        _annotate_bars(ax_r, bars)
    ax_r.set_title("Corpus Coverage Impact: Attested vs Unattested (Top-1 %)")
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(short_labels, rotation=15, ha="right")
    ax_r.legend(loc="upper right", frameon=True, fontsize=8)

    fig.suptitle("Structural & Retrieval Coverage Breakdown", y=1.03, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig4_structure_and_attestation", formats=formats, dpi=dpi)


def plot_by_papyrus(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 5: Confronto per Papiro Ercolanese (No-RAG vs With-RAG Top-1 e Top-5)."""
    models_map = merged["models"]
    model_names = list(models_map.keys())
    papyri = sorted(
        {
            pap
            for res in models_map.values()
            for pap in ((res.get("modes") or {}).get("with_rag", {}).get("by_papyrus") or {}).keys()
        }
    )
    if not papyri:
        return []

    palette = sns.color_palette("colorblind", n_colors=max(3, len(model_names)))
    # Scala dinamicamente la larghezza per accomodare i 9 papiri senza sovrapporre barre ed etichette
    fig_w = max(13.5, len(papyri) * 1.75)
    fig, axes = plt.subplots(1, 2, figsize=(fig_w, 5.0), sharey=True)
    x = np.arange(len(papyri))
    total_bars = len(model_names) * 2
    width = 0.78 / max(1, total_bars)

    for ax, metric_key, title in (
        (axes[0], "top1", "Top-1 Strict EM (%) by Papyrus"),
        (axes[1], "top5", "Top-5 Strict EM (%) by Papyrus"),
    ):
        bar_idx = 0
        for m_idx, ckpt in enumerate(model_names):
            col = palette[m_idx]
            short = _short_model_name(ckpt)
            modes = models_map[ckpt].get("modes") or {}
            for mode_key, alpha, hatch, suffix in (
                ("no_rag", 0.45, "//", "No-RAG"),
                ("with_rag", 0.95, None, "With-RAG"),
            ):
                vals = [
                    float(
                        modes.get(mode_key, {})
                        .get("by_papyrus", {})
                        .get(pap, {})
                        .get(metric_key, 0.0)
                    )
                    for pap in papyri
                ]
                offset = (bar_idx - (total_bars - 1) / 2.0) * width
                ax.bar(
                    x + offset,
                    vals,
                    width=width * 0.92,
                    color=col,
                    alpha=alpha,
                    hatch=hatch,
                    edgecolor="white",
                    label=f"{short} ({suffix})",
                )
                bar_idx += 1

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(papyri, rotation=25, ha="right")
        ax.set_ylim(0, 100)
        if ax is axes[0]:
            ax.set_ylabel("Accuracy (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    legend_cols = min(5, len(labels)) if len(model_names) > 6 else min(4, len(labels))
    title_y = 1.16 if len(model_names) > 6 else 1.14
    fig.legend(handles, labels, loc="upper center", ncol=legend_cols, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle("Performance Across Herculaneum Papyri", y=title_y, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig5_by_papyrus", formats=formats, dpi=dpi)


def plot_retrieval_ablation(
    retrieval_report: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 6: Valutazione isolata del retrieval e ablation BM25-only vs Dense-only vs Hybrid RRF."""
    cfgs = retrieval_report.get("configs") or {}
    if not cfgs:
        return []

    cfg_order = [c for c in ("bm25_only", "dense_only", "hybrid_rrf") if c in cfgs]
    for extra in cfgs:
        if extra not in cfg_order:
            cfg_order.append(extra)

    cfg_labels = {
        "bm25_only": "BM25-only",
        "dense_only": "Dense-only",
        "hybrid_rrf": "Hybrid RRF",
    }
    cfg_colors = {
        "bm25_only": "#e67e22",
        "dense_only": "#9b59b6",
        "hybrid_rrf": "#1f77b4",
    }
    ks = [int(k) for k in (retrieval_report.get("ks") or [1, 3, 5, 10, 20])]
    ceiling_rate = float(retrieval_report.get("corpus_ceiling_rate", 0.0) or 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    # Pannello A: Curve Hit@K vs Corpus Ceiling
    ax0 = axes[0]
    for cfg in cfg_order:
        ov = cfgs[cfg].get("overall") or {}
        ys = [float(ov.get(f"hit@{k}", 0.0)) for k in ks]
        ax0.plot(
            ks,
            ys,
            marker="o",
            linewidth=2.2 if cfg == "hybrid_rrf" else 1.8,
            color=cfg_colors.get(cfg, "#34495e"),
            label=cfg_labels.get(cfg, cfg),
        )
    if ceiling_rate > 0:
        ax0.axhline(
            ceiling_rate,
            color="#2c3e50",
            linestyle="--",
            linewidth=1.3,
            label=f"Corpus Ceiling ({ceiling_rate:.1f}%)",
        )
    ax0.set_title("Retrieval Recall Curve (Hit@K)")
    ax0.set_xlabel("Top-K Passages")
    ax0.set_ylabel("Hit Rate (%)")
    ax0.set_xticks(ks)
    ax0.set_ylim(0, min(100, max(ceiling_rate + 12.0, 60.0)))
    ax0.legend(frameon=False, loc="lower right")

    # Pannello B: Metriche IR chiave (Hit@5, MRR@20, nDCG@5, Cond. Recall@5)
    ax1 = axes[1]
    metric_specs = [
        ("overall", "hit@5", "Hit@5"),
        ("overall", "mrr@20", "MRR@20"),
        ("overall", "ndcg@5", "nDCG@5"),
        ("on_corpus_ceiling", "hit@5", "Cond. Recall@5"),
    ]
    x = np.arange(len(metric_specs))
    width = 0.72 / max(1, len(cfg_order))
    for idx, cfg in enumerate(cfg_order):
        vals = [float((cfgs[cfg].get(sec) or {}).get(m_k, 0.0)) for sec, m_k, _ in metric_specs]
        offset = (idx - (len(cfg_order) - 1) / 2.0) * width
        bars = ax1.bar(
            x + offset,
            vals,
            width=width * 0.92,
            color=cfg_colors.get(cfg, "#34495e"),
            label=cfg_labels.get(cfg, cfg),
        )
        _annotate_bars(ax1, bars, fmt="{:.1f}")

    # Annotazione sintetica dei p-value McNemar su Hit@5
    mc_comps = retrieval_report.get("mcnemar_comparisons") or {}
    mc_notes: list[str] = []
    for key, lbl in (("hybrid_rrf_vs_bm25_only_hit5", "vs BM25"), ("hybrid_rrf_vs_dense_only_hit5", "vs Dense")):
        if key in mc_comps:
            mc = mc_comps[key]
            mc_notes.append(f"Hit@5 {lbl}: {mc.get('significance', 'ns')} (p={mc.get('mcnemar_p', 1.0):.3f})")
    if mc_notes:
        ax1.text(
            0.02,
            0.96,
            "McNemar Hybrid " + " | ".join(mc_notes),
            transform=ax1.transAxes,
            va="top",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8f9fa", "edgecolor": "#dee2e6"},
        )

    ax1.set_title("IR Summary Metrics by Retriever Mode")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in metric_specs])
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 100)
    ax1.legend(frameon=False, loc="upper right")

    fig.suptitle("Isolated Hybrid Retriever Evaluation & Ablation", y=1.03, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig6_retrieval_ablation", formats=formats, dpi=dpi)


def plot_attribution_and_helped_hurt(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 7: Attribuzione Retrieval x Generazione (3 fasce) e RAG Helped vs Hurt con McNemar."""
    models_map = merged.get("models") or {}
    has_attr = any("retrieval_attribution_analysis" in res for res in models_map.values())
    has_stat = any("statistical_analysis" in res for res in models_map.values())
    if not (has_attr or has_stat):
        return []

    model_names = list(models_map.keys())
    short_labels = [_short_model_name(m) for m in model_names]
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.8))

    # Pannello A: Top-1 sulle 3 fasce disgiunte (Gold in Top-5, Solo Indice, Non Attestato)
    ax0 = axes[0]
    if has_attr:
        tiers = [
            ("in_top_k_passages", "Gold in Top-5"),
            ("in_corpus_only", "Index Only"),
            ("unattested", "Unattested"),
        ]
        palette = sns.color_palette("colorblind", n_colors=max(3, len(model_names)))
        x = np.arange(len(tiers))
        total_bars = len(model_names) * 2
        width = 0.76 / max(1, total_bars)
        b_idx = 0
        for m_idx, ckpt in enumerate(model_names):
            attr = models_map[ckpt].get("retrieval_attribution_analysis") or {}
            col = palette[m_idx]
            short = _short_model_name(ckpt)
            for mode_key, alpha, hatch, suffix in (
                ("no_rag", 0.42, "//", "No-RAG"),
                ("with_rag", 0.95, None, "With-RAG"),
            ):
                vals = [
                    float((attr.get(t_key) or {}).get(mode_key, {}).get("top1", 0.0))
                    for t_key, _ in tiers
                ]
                offset = (b_idx - (total_bars - 1) / 2.0) * width
                ax0.bar(
                    x + offset,
                    vals,
                    width=width * 0.92,
                    color=col,
                    alpha=alpha,
                    hatch=hatch,
                    edgecolor="white",
                    label=f"{short} ({suffix})",
                )
                b_idx += 1
        ax0.set_title("Top-1 by Retrieval Attribution Tier")
        ax0.set_xticks(x)
        ax0.set_xticklabels([lbl for _, lbl in tiers])
        ax0.set_ylabel("Top-1 Strict EM (%)")
        ax0.set_ylim(0, 100)
        ax0.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")

    # Pannello B: Barre divergenti RAG Helped (+) vs RAG Hurt (-) su Top-1
    ax1 = axes[1]
    if has_stat:
        y_pos = np.arange(len(model_names))
        helped_vals: list[int] = []
        hurt_vals: list[int] = []
        annotations: list[str] = []
        for ckpt in model_names:
            stat = (models_map[ckpt].get("statistical_analysis") or {}).get("no_rag_vs_with_rag") or {}
            mc = (stat.get("mcnemar") or {}).get("top1") or {}
            ci = (stat.get("bootstrap_ci_95") or {}).get("top1") or {}
            h = int(mc.get("rag_helped", 0))
            u = int(mc.get("rag_hurt", 0))
            helped_vals.append(h)
            hurt_vals.append(-u)
            sig = str(mc.get("significance_holm") or mc.get("significance", "ns"))
            annotations.append(
                f"+{h} / -{u} | Δ {ci.get('delta', 0.0):+.1f}% [{ci.get('ci_low', 0.0):+.1f}, {ci.get('ci_high', 0.0):+.1f}] ({sig})"
            )

        ax1.barh(y_pos, helped_vals, color="#2ecc71", height=0.52, label="RAG Helped (0 → 1)")
        ax1.barh(y_pos, hurt_vals, color="#e74c3c", height=0.52, label="RAG Hurt (1 → 0)")
        ax1.axvline(0, color="#2c3e50", linewidth=1.0)
        max_abs = max([abs(v) for v in helped_vals + hurt_vals] + [10])
        ax1.set_xlim(-max_abs * 0.45, max_abs * 2.05)
        for idx, (h_v, note) in enumerate(zip(helped_vals, annotations)):
            ax1.text(h_v + max(1.0, max_abs * 0.04), idx, note, va="center", ha="left", fontsize=8.0)

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(short_labels)
        ax1.invert_yaxis()
        ax1.set_xlabel("Number of Discordant Cases (Top-1)")
        ax1.set_title("Paired Case Transitions: RAG Helped vs Hurt")
        # Sposta la legenda sotto l'asse X per evitare collisioni con l'annotazione dell'ultima barra.
        ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    fig.suptitle("Retrieval-Generation Attribution & McNemar Significance", y=1.03, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig7_attribution_and_helped_hurt", formats=formats, dpi=dpi)


def plot_cost_latency_tradeoff(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """
    Figura 8: Trade-off Accuratezza (With-RAG) vs Latenza Media (ms) e Costo per 100 Casi (USD),
    evidenziando le famiglie architetturali e la frontiera di Pareto.
    """
    models_map = merged.get("models") or {}
    if not models_map:
        return []

    points: list[dict[str, Any]] = []
    for ckpt, res in models_map.items():
        modes = res.get("modes") or {}
        overall = (modes.get("with_rag") or next(iter(modes.values()), {})).get("overall") or {}
        if not overall:
            continue
        lat = float(overall.get("mean_latency_ms", 0.0) or 0.0)
        cost_100 = float(overall.get("cost_per_100_cases_usd", 0.0) or 0.0)
        if cost_100 <= 0.0:
            tot_cost = float(overall.get("total_cost_usd", 0.0) or 0.0)
            n_comp = float(overall.get("num_completed", 0.0) or 0.0)
            if tot_cost > 0.0 and n_comp > 0.0:
                cost_100 = (tot_cost / n_comp) * 100.0
        points.append(
            {
                "checkpoint": ckpt,
                "short": _short_model_name(ckpt),
                "family": _model_family(ckpt),
                "top1": float(overall.get("top1", 0.0) or 0.0),
                "top5": float(overall.get("top5", 0.0) or 0.0),
                "latency_ms": lat,
                "cost_per_100_usd": cost_100,
            }
        )

    if not points:
        return []
    if all(p["latency_ms"] <= 0.0 for p in points) and all(p["cost_per_100_usd"] <= 0.0 for p in points):
        return []

    family_styles: dict[str, tuple[str, str]] = {
        "Local BERT + RAG": ("#1f77b4", "o"),
        "Local Ithaca + RAG": ("#9467bd", "^"),
        "Open LLM (70B)": ("#2ca02c", "s"),
        "Frontier API (Upper Bound)": ("#d97706", "D"),
    }

    has_costs = any(p["cost_per_100_usd"] > 0.0 for p in points)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))

    def _compute_pareto_front(pts: list[dict[str, Any]], x_key: str, y_key: str) -> list[dict[str, Any]]:
        ordered = sorted(pts, key=lambda item: (item[x_key], -item[y_key]))
        front: list[dict[str, Any]] = []
        best_y = -1.0
        for item in ordered:
            if item[y_key] > best_y:
                front.append(item)
                best_y = item[y_key]
        return front

    def _annotate_scatter_points(
        ax: Any,
        pts: list[dict[str, Any]],
        x_key: str,
        y_key: str,
        label_fn: Any,
        log_x: bool = False,
        fontsize: float = 8.0,
    ) -> None:
        # Ordina i punti e sceglie un offset candidato che eviti sovrapposizioni tra etichette vicine
        # o fuoriuscite dal bordo destro su scala logaritmica (es. gs-Logion/gs-aristoBERTo e Qwen2.5-72B).
        if log_x:
            pos_vals = [float(p[x_key]) for p in pts if float(p[x_key]) > 0.0]
            if pos_vals:
                ax.set_xscale("log")
                ax.set_xlim(min(pos_vals) * 0.72, max(pos_vals) * 2.15)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax_bbox = ax.get_window_extent(renderer=renderer)
        placed_boxes: list[Any] = []
        candidates = [(6, 4), (6, -11), (6, 12), (-6, 4), (-6, -11)]
        for p in sorted(pts, key=lambda item: (float(item[y_key]), float(item[x_key]))):
            px, py = float(p[x_key]), float(p[y_key])
            lbl = label_fn(p)
            chosen_ann = None
            chosen_box = None
            for dx, dy in candidates:
                ha = "left" if dx >= 0 else "right"
                va = "bottom" if dy >= 0 else "top"
                ann = ax.annotate(
                    lbl,
                    xy=(px, py),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=fontsize,
                )
                box = ann.get_window_extent(renderer=renderer).expanded(1.04, 1.12)
                inside = box.x0 >= ax_bbox.x0 and box.x1 <= ax_bbox.x1 and box.y0 >= ax_bbox.y0 and box.y1 <= ax_bbox.y1
                overlaps = any(box.overlaps(prev) for prev in placed_boxes)
                if inside and not overlaps:
                    chosen_ann = ann
                    chosen_box = box
                    break
                ann.remove()
            if chosen_ann is None:
                dx, dy = candidates[0]
                chosen_ann = ax.annotate(
                    lbl,
                    xy=(px, py),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="left",
                    va="bottom",
                    fontsize=fontsize,
                )
                chosen_box = chosen_ann.get_window_extent(renderer=renderer).expanded(1.04, 1.12)
            placed_boxes.append(chosen_box)

    # Pannello A: Top-1 vs Latenza Media (ms)
    ax0 = axes[0]
    lat_points = [p for p in points if p["latency_ms"] > 0.0] or points
    for fam, (col, marker) in family_styles.items():
        sub = [p for p in lat_points if p["family"] == fam]
        if not sub:
            continue
        ax0.scatter(
            [p["latency_ms"] for p in sub],
            [p["top1"] for p in sub],
            color=col,
            marker=marker,
            s=80,
            edgecolor="white",
            linewidth=0.8,
            label=fam,
            zorder=3,
        )
    pareto_lat = _compute_pareto_front(lat_points, "latency_ms", "top1")
    if len(pareto_lat) >= 2:
        ax0.plot(
            [p["latency_ms"] for p in pareto_lat],
            [p["top1"] for p in pareto_lat],
            linestyle="--",
            color="#374151",
            linewidth=1.1,
            alpha=0.75,
            label="Pareto Frontier",
            zorder=2,
        )
    pos_lats = [p["latency_ms"] for p in lat_points if p["latency_ms"] > 0.0]
    use_log_x = bool(pos_lats and (max(pos_lats) / max(1e-6, min(pos_lats))) > 5.0)
    ax0.set_title("Accuracy vs Mean Latency (With-RAG)")
    ax0.set_xlabel("Mean Latency per Case (ms)")
    ax0.set_ylabel("Top-1 Strict EM (%)")
    ax0.set_ylim(0, max(100.0, max((p["top1"] for p in lat_points), default=50.0) * 1.15))
    ax0.legend(frameon=False, fontsize=8.0, loc="lower right")
    _annotate_scatter_points(ax0, lat_points, "latency_ms", "top1", lambda p: p["short"], log_x=use_log_x, fontsize=8.0)

    # Pannello B: Top-1 vs Costo per 100 Casi (USD), oppure Top-5 vs Latenza se tutti i costi sono 0
    ax1 = axes[1]
    if has_costs:
        for fam, (col, marker) in family_styles.items():
            sub = [p for p in points if p["family"] == fam]
            if not sub:
                continue
            ax1.scatter(
                [p["cost_per_100_usd"] for p in sub],
                [p["top1"] for p in sub],
                color=col,
                marker=marker,
                s=80,
                edgecolor="white",
                linewidth=0.8,
                label=fam,
                zorder=3,
            )
        pareto_cost = _compute_pareto_front(points, "cost_per_100_usd", "top1")
        if len(pareto_cost) >= 2:
            ax1.plot(
                [p["cost_per_100_usd"] for p in pareto_cost],
                [p["top1"] for p in pareto_cost],
                linestyle="--",
                color="#374151",
                linewidth=1.1,
                alpha=0.75,
                label="Pareto Frontier",
                zorder=2,
            )
        max_cost = max((p["cost_per_100_usd"] for p in points), default=1.0)
        ax1.set_xlim(-max(0.05, max_cost * 0.08), max(0.2, max_cost * 1.28))
        ax1.set_title("Accuracy vs API Cost (With-RAG)")
        ax1.set_xlabel("Estimated Cost per 100 Cases (USD)")
        ax1.set_ylabel("Top-1 Strict EM (%)")
        ax1.set_ylim(0, max(100.0, max((p["top1"] for p in points), default=50.0) * 1.15))
        ax1.legend(frameon=False, fontsize=8.0, loc="lower right")
        _annotate_scatter_points(
            ax1,
            points,
            "cost_per_100_usd",
            "top1",
            lambda p: f"{p['short']} (${p['cost_per_100_usd']:.2f})",
            log_x=False,
            fontsize=7.8,
        )
    else:
        for fam, (col, marker) in family_styles.items():
            sub = [p for p in lat_points if p["family"] == fam]
            if not sub:
                continue
            ax1.scatter(
                [p["latency_ms"] for p in sub],
                [p["top5"] for p in sub],
                color=col,
                marker=marker,
                s=80,
                edgecolor="white",
                linewidth=0.8,
                label=fam,
                zorder=3,
            )
        ax1.set_title("Top-5 Accuracy vs Mean Latency (With-RAG)")
        ax1.set_xlabel("Mean Latency per Case (ms)")
        ax1.set_ylabel("Top-5 Strict EM (%)")
        ax1.set_ylim(0, max(100.0, max((p["top5"] for p in lat_points), default=50.0) * 1.15))
        ax1.legend(frameon=False, fontsize=8.0, loc="lower right")
        _annotate_scatter_points(ax1, lat_points, "latency_ms", "top5", lambda p: p["short"], log_x=use_log_x, fontsize=8.0)

    has_frontier = any(p["family"] == "Frontier API (Upper Bound)" for p in points)
    suptitle = (
        "Accuracy–Efficiency Trade-Off: Local Models vs Frontier Upper Bound"
        if has_frontier
        else "Accuracy–Efficiency Trade-Off Across Model Families"
    )
    fig.suptitle(
        suptitle,
        y=1.03,
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig8_cost_latency_tradeoff", formats=formats, dpi=dpi)


def generate_all_rag_plots(
    input_paths: Sequence[str | Path] = DEFAULT_PLOT_INPUTS,
    output_dir: str | Path = DEFAULT_PLOT_DIR,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
    retrieval_input: str | Path | None = None,
) -> list[Path]:
    """Genera tutti i grafici publication-ready dai JSON di valutazione."""
    _configure_paper_style()
    merged = load_and_merge_evaluation_reports(input_paths)
    out_dir = Path(output_dir)

    generated: list[Path] = []
    generated.extend(plot_overall_rag_impact(merged, out_dir, formats=formats, dpi=dpi))
    generated.extend(plot_topk_curves(merged, out_dir, formats=formats, dpi=dpi))
    generated.extend(plot_by_difficulty(merged, out_dir, formats=formats, dpi=dpi))
    generated.extend(plot_structure_and_attestation(merged, out_dir, formats=formats, dpi=dpi))
    generated.extend(plot_by_papyrus(merged, out_dir, formats=formats, dpi=dpi))

    if retrieval_input:
        ret_path = Path(retrieval_input)
        if ret_path.is_file():
            ret_payload = json.loads(ret_path.read_text(encoding="utf-8"))
            generated.extend(plot_retrieval_ablation(ret_payload, out_dir, formats=formats, dpi=dpi))

    generated.extend(plot_attribution_and_helped_hurt(merged, out_dir, formats=formats, dpi=dpi))
    generated.extend(plot_cost_latency_tradeoff(merged, out_dir, formats=formats, dpi=dpi))
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera grafici publication-ready (PNG/SVG) dai JSON di valutazione RAG."
    )
    parser.add_argument(
        "--inputs",
        type=str,
        default=",".join(DEFAULT_PLOT_INPUTS),
        help="Lista separata da virgole di file JSON di valutazione da unire nei grafici",
    )
    parser.add_argument(
        "--retrieval-input",
        type=str,
        default=str(DEFAULT_RETRIEVAL_INPUT),
        help="Percorso opzionale al JSON di ablation del retrieval per generare fig6",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_PLOT_DIR),
        help=f"Directory di destinazione per i grafici (default: {DEFAULT_PLOT_DIR})",
    )
    parser.add_argument(
        "--formats",
        type=str,
        default="png,svg",
        help="Formati di esportazione separati da virgole (default: png,svg)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Risoluzione DPI per l'export PNG (default: 300)",
    )
    args = parser.parse_args()

    inputs = [p.strip() for p in args.inputs.split(",") if p.strip()]
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    saved = generate_all_rag_plots(
        input_paths=inputs,
        output_dir=args.output_dir,
        formats=formats,
        dpi=args.dpi,
        retrieval_input=args.retrieval_input or None,
    )
    print(f"Generati {len(saved)} file grafici in '{args.output_dir}':")
    for path in saved:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
