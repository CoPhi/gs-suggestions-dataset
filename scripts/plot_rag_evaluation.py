"""
Generatore di grafici publication-ready (PNG 300 DPI + SVG vettoriale) per il confronto
multi-modello No-RAG vs With-RAG (e With-RAG Compiled) sui risultati JSON prodotti da
`models.rag.evaluation` (`rag_test_evaluation.json`, `rag_test_llm_evaluation.json`,
`rag_test_frontier_*.json`) e `models.rag.retrieval_evaluation`.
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
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox
import numpy as np
import seaborn as sns

from models.rag.evaluation import compute_holm_bonferroni

DEFAULT_PLOT_INPUTS: tuple[str, ...] = (
    "eval/results/predictions/rag_test_evaluation.json",
    "eval/results/predictions/rag_test_llm_evaluation.json",
    "eval/results/predictions/rag_test_frontier_astra.json",
    "eval/results/predictions/rag_test_frontier_claude.json",
)
DEFAULT_RETRIEVAL_INPUT = Path("eval/results/predictions/rag_test_retrieval_evaluation.json")
DEFAULT_PLOT_DIR = Path("eval/results/plots")

# Ordine canonico allineato con `scripts/export_latex_tables.py`
CANONICAL_MODEL_ORDER: tuple[str, ...] = (
    "CNR-ILC/gs-GreBerta",
    "CNR-ILC/gs-aristoBERTo",
    "CNR-ILC/gs-Logion",
    "CNR-ILC/gs-ithaca-tlg",
    "Qwen/Qwen2.5-72B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct",
    "anthropic/claude-opus-5-5",
    "openai/gpt-6.2-astra",
    "gemini/gemini-4-neon",
)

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


def _ordered_model_keys(models_map: dict[str, Any]) -> list[str]:
    """Ordina i checkpoint secondo `CANONICAL_MODEL_ORDER` seguiti da eventuali extra."""
    ordered = [k for k in CANONICAL_MODEL_ORDER if k in models_map]
    extras = sorted(k for k in models_map if k not in CANONICAL_MODEL_ORDER)
    return ordered + extras


def _is_partial_model(model_entry: dict[str, Any]) -> tuple[bool, int, int]:
    """Verifica se la valutazione With-RAG del modello è parziale (`num_completed < num_cases`)."""
    modes = model_entry.get("modes") or {}
    ov = (modes.get("with_rag") or next(iter(modes.values()), {})).get("overall") or {}
    n_comp = int(ov.get("num_completed") or 0)
    n_cases = int(ov.get("num_cases") or 0)
    return bool(n_cases > 0 and n_comp < n_cases), n_comp, n_cases


def _display_model_name(checkpoint: str, models_map: dict[str, Any]) -> str:
    """Restituisce il nome compatto del modello con marcatore `†` se il run è parziale."""
    base = _short_model_name(checkpoint)
    entry = models_map.get(checkpoint) or {}
    is_partial, _, _ = _is_partial_model(entry)
    return f"{base}†" if is_partial else base


def _partial_footnote(models_map: dict[str, Any]) -> str:
    """Genera una nota a piè di figura per eventuali modelli con completamento parziale."""
    partials: list[str] = []
    for ckpt, entry in models_map.items():
        is_part, n_comp, n_cases = _is_partial_model(entry)
        if is_part:
            partials.append(f"{_short_model_name(ckpt)}: {n_comp}/{n_cases} With-RAG")
    if not partials:
        return ""
    return "† Partial completion (" + "; ".join(partials) + "); N/A marks slices with 0 completed cases."


def _has_metric_key(models_map: dict[str, Any], key: str) -> bool:
    """Restituisce True se almeno un modello espone `key` nelle metriche `overall`."""
    for entry in models_map.values():
        modes = entry.get("modes") or {}
        for mode_block in modes.values():
            ov = mode_block.get("overall") or {}
            if key in ov:
                return True
    return False


def _bucket_metric_or_nan(bucket: dict[str, Any] | None, key: str) -> float:
    """
    Restituisce `float(bucket[key])`, oppure `NaN` se il bucket è assente o ha
    `num_completed == 0` (evita di disegnare barre `0.0` fuorvianti su run parziali).
    """
    if not bucket:
        return float("nan")
    if "num_completed" in bucket and float(bucket.get("num_completed") or 0.0) <= 0.0:
        return float("nan")
    return float(bucket.get(key, 0.0))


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
    Carica uno o più JSON di valutazione e fonde `models` nell'ordine canonico.
    I file opzionali non ancora esistenti vengono ignorati; solleva `FileNotFoundError` se
    nessuno dei file indicati è disponibile e `ValueError` se i report appartengono a
    split o dimensioni differenti (es. 250 vs 500 casi). Ricalcola Holm-Bonferroni
    congiunto sull'intera coorte fusa.
    """
    raw_models: dict[str, dict[str, Any]] = {}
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
            raw_models[ckpt] = res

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

    if not loaded_sources or not raw_models:
        raise FileNotFoundError(
            "Nessun file JSON di valutazione valido trovato tra: "
            + ", ".join(str(p) for p in input_paths)
        )

    # Riordina i modelli secondo CANONICAL_MODEL_ORDER per coerenza con le tabelle LaTeX
    merged_models: dict[str, dict[str, Any]] = {
        k: raw_models[k] for k in _ordered_model_keys(raw_models)
    }

    # Ricalcola Holm-Bonferroni congiunto su tutta la coorte fusa
    joint_holm: dict[str, dict[str, dict[str, Any]]] = {}
    for metric_key in ("top1", "top5", "plausible_top1", "plausible_top5"):
        raw_p_map: dict[str, float] = {}
        for ckpt, entry in merged_models.items():
            mc = ((entry.get("statistical_analysis") or {}).get("no_rag_vs_with_rag") or {}).get("mcnemar") or {}
            if metric_key in mc and "mcnemar_p" in mc[metric_key]:
                raw_p_map[ckpt] = float(mc[metric_key]["mcnemar_p"])
        if raw_p_map:
            joint_holm[metric_key] = compute_holm_bonferroni(raw_p_map)

    return {
        **meta_ref,
        "sources": loaded_sources,
        "models": merged_models,
        "joint_holm": joint_holm,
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


def _annotate_bars(
    ax: plt.Axes,
    bars: Any,
    fmt: str = "{:.1f}",
    fontsize: float = 7.5,
    show_na: bool = False,
) -> None:
    """Aggiunge etichette numeriche compatte sopra ogni barra (o `N/A` su slice vuote)."""
    for bar in bars:
        h = bar.get_height()
        cx = bar.get_x() + bar.get_width() / 2.0
        if np.isnan(h):
            if show_na:
                ax.annotate(
                    "N/A",
                    xy=(cx, 1.5),
                    xytext=(0, 1),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=max(5.8, fontsize - 1.0),
                    color="#6b7280",
                    style="italic",
                )
            continue
        ax.annotate(
            fmt.format(h),
            xy=(cx, h),
            xytext=(0, 2.5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def plot_overall_rag_impact(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 1: Confronto globale No-RAG vs With-RAG (e Compiled) su Top-1, Top-5, Top-15 e MRR."""
    models_map = merged["models"]
    model_names = list(models_map.keys())
    short_labels = [_display_model_name(m, models_map) for m in model_names]
    modes = _present_modes(models_map)
    has_top15 = _has_metric_key(models_map, "top15")

    if has_top15:
        metrics = [
            ("top1", "Top-1 Strict EM (%)"),
            ("top5", "Top-5 Strict EM (%)"),
            ("top15", "Top-15 Strict EM (%)"),
            ("mrr", "MRR (%)"),
        ]
        fig, axes_grid = plt.subplots(2, 2, figsize=(14.5, 8.6), sharey=True)
        axes = list(axes_grid.flat)
        legend_y = 0.935
        title_y = 0.985
        rect_top = 0.895
    else:
        metrics = [
            ("top1", "Top-1 Strict EM (%)"),
            ("top5", "Top-5 Strict EM (%)"),
            ("mrr", "MRR (%)"),
        ]
        fig, axes_row = plt.subplots(1, 3, figsize=(14.5, 4.8), sharey=True)
        axes = list(axes_row)
        legend_y = 0.90
        title_y = 0.98
        rect_top = 0.84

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
                        104.5,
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
        ax.set_xticklabels(short_labels, rotation=16, ha="right")
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        if (has_top15 and ax in (axes[0], axes[2])) or (not has_top15 and ax is axes[0]):
            ax.set_ylabel("Score (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(modes), frameon=False, bbox_to_anchor=(0.5, legend_y))
    n_cases = int((merged.get("subset_summary") or {}).get("actual_size", 250))
    fig.suptitle(
        f"Overall RAG Impact Across Models (n={n_cases} cases)",
        y=title_y,
        fontsize=12.5,
        fontweight="bold",
    )
    footnote = _partial_footnote(models_map)
    if footnote:
        fig.text(0.5, 0.008, footnote, ha="center", va="bottom", fontsize=8.0, color="#4b5563")
    fig.tight_layout(rect=(0.0, 0.03 if footnote else 0.0, 1.0, rect_top))
    return _save_figure(fig, out_dir, "fig1_overall_rag_impact", formats=formats, dpi=dpi)


def plot_topk_curves(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 2: Curve Top-K (@1, @5, @10, @15, @20) No-RAG vs With-RAG per tutti i modelli."""
    models_map = merged["models"]
    model_names = list(models_map.keys())
    palette = sns.color_palette("colorblind", n_colors=max(3, len(model_names)))
    has_top15 = _has_metric_key(models_map, "top15")

    if has_top15:
        strict_keys = ["top1", "top5", "top10", "top15", "top20"]
        plaus_keys = ["plausible_top1", "plausible_top5", "plausible_top10", "plausible_top15", "plausible_top20"]
        k_labels = ["@1", "@5", "@10", "@15", "@20"]
    else:
        strict_keys = ["top1", "top5", "top10", "top20"]
        plaus_keys = ["plausible_top1", "plausible_top5", "plausible_top10", "plausible_top20"]
        k_labels = ["@1", "@5", "@10", "@20"]
    x = np.arange(len(k_labels))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), sharey=True)
    panels = [
        (axes[0], "Strict Gold Exact Match (%)", strict_keys),
        (axes[1], "Plausible-Aware Match (%)", plaus_keys),
    ]

    for ax, title, keys in panels:
        for m_idx, ckpt in enumerate(model_names):
            color = palette[m_idx]
            short = _display_model_name(ckpt, models_map)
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
        ax.set_ylim(0, 102)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        if ax is axes[0]:
            ax.set_ylabel("Accuracy (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8.5)
    fig.suptitle("Top-K Accuracy Curves: No-RAG (dashed) vs With-RAG (solid)", y=0.98, fontsize=12.5, fontweight="bold")
    footnote = _partial_footnote(models_map)
    if footnote:
        fig.text(0.45, 0.01, footnote, ha="center", va="bottom", fontsize=8.0, color="#4b5563")
    fig.tight_layout(rect=(0.0, 0.04 if footnote else 0.0, 1.0, 0.92))
    return _save_figure(fig, out_dir, "fig2_topk_curves", formats=formats, dpi=dpi)


def plot_by_difficulty(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 3: Confronto per Difficoltà (1, 2, 3) su Top-1, Top-5 e Top-15 Strict EM."""
    models_map = merged["models"]
    model_names = list(models_map.keys())
    diffs = ["1", "2", "3"]
    modes = _present_modes(models_map)
    has_top15 = _has_metric_key(models_map, "top15")

    metric_rows: list[tuple[str, str]] = [
        ("top1", "Top-1 Strict EM (%)"),
        ("top5", "Top-5 Strict EM (%)"),
    ]
    if has_top15:
        metric_rows.append(("top15", "Top-15 Strict EM (%)"))

    fig_h = 11.2 if len(metric_rows) == 3 else 7.4
    fig, axes = plt.subplots(len(metric_rows), len(diffs), figsize=(16.8, fig_h), sharey="row")
    if len(diffs) == 1:
        axes = np.array([[axes[r]] for r in range(len(metric_rows))])

    x = np.arange(len(model_names))
    width = 0.78 / max(1, len(modes))
    short_labels = [_display_model_name(m, models_map) for m in model_names]

    for row_idx, (metric_key, row_label) in enumerate(metric_rows):
        for col_idx, d_key in enumerate(diffs):
            ax = axes[row_idx, col_idx]
            for m_idx, mode_key in enumerate(modes):
                vals = [
                    _bucket_metric_or_nan(
                        ((models_map[m].get("modes") or {}).get(mode_key, {}).get("by_difficulty") or {}).get(d_key),
                        metric_key,
                    )
                    for m in model_names
                ]
                offset = (m_idx - (len(modes) - 1) / 2.0) * width
                bars = ax.bar(
                    x + offset,
                    vals,
                    width=width * 0.88,
                    color=_MODE_COLORS.get(mode_key, "#333333"),
                    label=_MODE_LABELS.get(mode_key, mode_key),
                    edgecolor="white",
                    linewidth=0.6,
                )
                _annotate_bars(ax, bars, fontsize=5.9, show_na=True)

            if row_idx == 0:
                ax.set_title(f"Difficulty {d_key}")
            ax.set_xticks(x)
            ax.set_xticklabels(short_labels, rotation=20, ha="right", fontsize=8.5)
            ax.set_ylim(0, 110)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            if col_idx == 0:
                ax.set_ylabel(row_label)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend_y = 0.945 if len(metric_rows) == 3 else 0.93
    rect_top = 0.91 if len(metric_rows) == 3 else 0.88
    fig.legend(handles, labels, loc="upper center", ncol=len(modes), frameon=False, bbox_to_anchor=(0.5, legend_y))
    fig.suptitle("RAG Impact Stratified by Papyrological Difficulty", y=0.985, fontsize=12.5, fontweight="bold")
    footnote = _partial_footnote(models_map)
    if footnote:
        fig.text(0.5, 0.006, footnote, ha="center", va="bottom", fontsize=8.0, color="#4b5563")
    fig.tight_layout(rect=(0.0, 0.025 if footnote else 0.0, 1.0, rect_top))
    return _save_figure(fig, out_dir, "fig3_by_difficulty", formats=formats, dpi=dpi)


def plot_single_vs_multi_word(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 4a: Breakdown strutturale Single-Word vs Multi-Word (Top-1 Strict EM %) con legenda esterna."""
    models_map = merged["models"]
    model_names = list(models_map.keys())
    short_labels = [_display_model_name(m, models_map) for m in model_names]
    x = np.arange(len(model_names))
    width = 0.19

    fig, ax = plt.subplots(figsize=(11.8, 5.6))
    struct_series = [
        ("single_word", "no_rag", "Single-Word (No-RAG)", "#95a5a6", "//"),
        ("single_word", "with_rag", "Single-Word (With-RAG)", "#1f77b4", None),
        ("multi_word", "no_rag", "Multi-Word (No-RAG)", "#bdc3c7", "//"),
        ("multi_word", "with_rag", "Multi-Word (With-RAG)", "#ff7f0e", None),
    ]
    for idx, (sk, mk, lbl, col, hatch) in enumerate(struct_series):
        vals = [
            _bucket_metric_or_nan(
                ((models_map[m].get("modes") or {}).get(mk, {}).get("by_word_structure") or {}).get(sk),
                "top1",
            )
            for m in model_names
        ]
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.90,
            color=col,
            hatch=hatch,
            edgecolor="white",
            label=lbl,
        )
        _annotate_bars(ax, bars, fontsize=7.5, show_na=True)

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=16, ha="right")
    ax.set_ylabel("Top-1 Strict EM (%)")
    ax.set_ylim(0, 106)
    ax.set_yticks([0, 20, 40, 60, 80, 100])

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=4, frameon=False)
    fig.suptitle(
        "Structural Breakdown: Single-Word vs Multi-Word (Top-1 Strict EM)",
        y=0.975,
        fontsize=12.5,
        fontweight="bold",
    )
    footnote = _partial_footnote(models_map)
    if footnote:
        fig.text(0.5, 0.01, footnote, ha="center", va="bottom", fontsize=8.0, color="#4b5563")
    fig.tight_layout(rect=(0.0, 0.045 if footnote else 0.0, 1.0, 0.85))
    return _save_figure(fig, out_dir, "fig4a_single_vs_multi_word", formats=formats, dpi=dpi)


def plot_corpus_coverage_impact(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 4b: Copertura nel Corpus RAG (Attested vs Unattested, Top-1 Strict EM %) con legenda esterna."""
    models_map = merged["models"]
    model_names = list(models_map.keys())
    short_labels = [_display_model_name(m, models_map) for m in model_names]
    x = np.arange(len(model_names))
    width = 0.19

    fig, ax = plt.subplots(figsize=(11.8, 5.6))
    att_series = [
        ("attested", "no_rag", "Corpus-Attested (No-RAG)", "#95a5a6", "//"),
        ("attested", "with_rag", "Corpus-Attested (With-RAG)", "#2ca02c", None),
        ("unattested", "no_rag", "Unattested (No-RAG)", "#bdc3c7", "//"),
        ("unattested", "with_rag", "Unattested (With-RAG)", "#d62728", None),
    ]
    for idx, (ak, mk, lbl, col, hatch) in enumerate(att_series):
        vals = [
            _bucket_metric_or_nan(
                ((models_map[m].get("corpus_attestation_analysis") or {}).get(ak, {}) or {}).get(mk),
                "top1",
            )
            for m in model_names
        ]
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.90,
            color=col,
            hatch=hatch,
            edgecolor="white",
            label=lbl,
        )
        _annotate_bars(ax, bars, fontsize=7.5, show_na=True)

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=16, ha="right")
    ax.set_ylabel("Top-1 Strict EM (%)")
    ax.set_ylim(0, 106)
    ax.set_yticks([0, 20, 40, 60, 80, 100])

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=4, frameon=False)
    fig.suptitle(
        "Corpus Coverage Impact: Attested vs Unattested (Top-1 Strict EM)",
        y=0.975,
        fontsize=12.5,
        fontweight="bold",
    )
    footnote = _partial_footnote(models_map)
    if footnote:
        fig.text(0.5, 0.01, footnote, ha="center", va="bottom", fontsize=8.0, color="#4b5563")
    fig.tight_layout(rect=(0.0, 0.045 if footnote else 0.0, 1.0, 0.85))
    return _save_figure(fig, out_dir, "fig4b_corpus_coverage_impact", formats=formats, dpi=dpi)


def plot_structure_and_attestation(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Wrapper retrocompatibile che genera le due figure separate `fig4a` e `fig4b`."""
    saved: list[Path] = []
    saved.extend(plot_single_vs_multi_word(merged, out_dir, formats=formats, dpi=dpi))
    saved.extend(plot_corpus_coverage_impact(merged, out_dir, formats=formats, dpi=dpi))
    return saved


def plot_by_papyrus(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 5: Confronto per Papiro Ercolanese (Top-1, Top-5 e Top-15 in pannelli verticali)."""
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

    has_top15 = _has_metric_key(models_map, "top15")
    metric_rows: list[tuple[str, str]] = [
        ("top1", "Top-1 Strict EM (%) by Papyrus"),
        ("top5", "Top-5 Strict EM (%) by Papyrus"),
    ]
    if has_top15:
        metric_rows.append(("top15", "Top-15 Strict EM (%) by Papyrus"))

    palette = sns.color_palette("colorblind", n_colors=max(3, len(model_names)))
    fig_w = max(14.5, len(papyri) * 1.65)
    fig_h = 3.5 * len(metric_rows) + 1.9
    fig, axes_col = plt.subplots(len(metric_rows), 1, figsize=(fig_w, fig_h), sharex=True, sharey=True)
    axes = list(axes_col) if len(metric_rows) > 1 else [axes_col]

    x = np.arange(len(papyri))
    total_bars = len(model_names) * 2
    width = 0.80 / max(1, total_bars)

    for ax, (metric_key, title) in zip(axes, metric_rows):
        bar_idx = 0
        for m_idx, ckpt in enumerate(model_names):
            col = palette[m_idx]
            short = _display_model_name(ckpt, models_map)
            modes = models_map[ckpt].get("modes") or {}
            for mode_key, alpha, hatch, suffix in (
                ("no_rag", 0.45, "//", "No-RAG"),
                ("with_rag", 0.95, None, "With-RAG"),
            ):
                vals = [
                    _bucket_metric_or_nan(
                        (modes.get(mode_key, {}).get("by_papyrus") or {}).get(pap),
                        metric_key,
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
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 104)
        ax.set_yticks([0, 20, 40, 60, 80, 100])

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(papyri, rotation=22, ha="right")

    handles, labels = axes[0].get_legend_handles_labels()
    legend_cols = 4
    n_legend_rows = int(np.ceil(len(labels) / legend_cols))
    legend_y = 0.955 if len(metric_rows) == 3 else 0.945
    rect_top = max(0.80, legend_y - 0.022 * n_legend_rows - 0.012)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=legend_cols,
        frameon=False,
        bbox_to_anchor=(0.5, legend_y),
        fontsize=8.5,
    )
    fig.suptitle("Performance Across Herculaneum Papyri", y=0.985, fontsize=12.5, fontweight="bold")
    footnote = _partial_footnote(models_map)
    if footnote:
        fig.text(0.5, 0.006, footnote, ha="center", va="bottom", fontsize=8.0, color="#4b5563")
    fig.tight_layout(rect=(0.0, 0.025 if footnote else 0.0, 1.0, rect_top))
    return _save_figure(fig, out_dir, "fig5_by_papyrus", formats=formats, dpi=dpi)


def _resolve_retrieval_configs(
    retrieval_report: dict[str, Any],
) -> tuple[dict[str, Any], list[str], dict[str, str], dict[str, str]]:
    """Normalizza ordine, etichette e palette dei retriever valutati nell'ablation."""
    cfgs = retrieval_report.get("configs") or {}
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
    return cfgs, cfg_order, cfg_labels, cfg_colors


def plot_retrieval_recall_curves(
    retrieval_report: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 6a: Curve Hit@K dei retriever isolati rispetto al Corpus Ceiling."""
    cfgs, cfg_order, cfg_labels, cfg_colors = _resolve_retrieval_configs(retrieval_report)
    if not cfgs:
        return []

    ks = [int(k) for k in (retrieval_report.get("ks") or [1, 3, 5, 10, 20])]
    ceiling_rate = float(retrieval_report.get("corpus_ceiling_rate", 0.0) or 0.0)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for cfg in cfg_order:
        ov = cfgs[cfg].get("overall") or {}
        ys = [float(ov.get(f"hit@{k}", 0.0)) for k in ks]
        ax.plot(
            ks,
            ys,
            marker="o",
            linewidth=2.2 if cfg == "hybrid_rrf" else 1.8,
            color=cfg_colors.get(cfg, "#34495e"),
            label=cfg_labels.get(cfg, cfg),
        )
    if ceiling_rate > 0:
        ax.axhline(
            ceiling_rate,
            color="#2c3e50",
            linestyle="--",
            linewidth=1.3,
            label=f"Corpus Ceiling ({ceiling_rate:.1f}%)",
        )
    ax.set_xlabel("Top-K Passages")
    ax.set_ylabel("Hit Rate (%)")
    ax.set_xticks(ks)
    ax.set_ylim(0, min(100, max(ceiling_rate + 14.0, 60.0)))

    handles, labels = ax.get_legend_handles_labels()
    # Legenda esterna sopra l'area dati per lasciare completamente libere le curve Hit@K
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=4 if ceiling_rate > 0 else len(cfg_order),
        frameon=False,
        fontsize=8.8,
    )
    fig.suptitle("Retrieval Recall Curve (Hit@K)", y=0.975, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.855))
    return _save_figure(fig, out_dir, "fig6a_retrieval_recall_curves", formats=formats, dpi=dpi)


def plot_retrieval_ir_metrics(
    retrieval_report: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 6b: Metriche IR chiave (Hit@5, Hit@15, MRR@20, nDCG@5, Cond. Recall@5) per modalità retriever."""
    cfgs, cfg_order, cfg_labels, cfg_colors = _resolve_retrieval_configs(retrieval_report)
    if not cfgs:
        return []

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    has_hit15 = any("hit@15" in ((cfgs[c].get("overall") or {})) for c in cfg_order)
    metric_specs: list[tuple[str, str, str]] = [
        ("overall", "hit@5", "Hit@5"),
    ]
    if has_hit15:
        metric_specs.append(("overall", "hit@15", "Hit@15"))
    metric_specs.extend(
        [
            ("overall", "mrr@20", "MRR@20"),
            ("overall", "ndcg@5", "nDCG@5"),
            ("on_corpus_ceiling", "hit@5", "Cond. Recall@5"),
        ]
    )
    x = np.arange(len(metric_specs))
    width = 0.72 / max(1, len(cfg_order))
    for idx, cfg in enumerate(cfg_order):
        vals = [float((cfgs[cfg].get(sec) or {}).get(m_k, 0.0)) for sec, m_k, _ in metric_specs]
        offset = (idx - (len(cfg_order) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            color=cfg_colors.get(cfg, "#34495e"),
            label=cfg_labels.get(cfg, cfg),
        )
        _annotate_bars(ax, bars, fmt="{:.1f}")

    # Annotazione sintetica dei p-value McNemar su Hit@5 nella fascia alta libera
    mc_comps = retrieval_report.get("mcnemar_comparisons") or {}
    mc_notes: list[str] = []
    for key, lbl in (("hybrid_rrf_vs_bm25_only_hit5", "vs BM25"), ("hybrid_rrf_vs_dense_only_hit5", "vs Dense")):
        if key in mc_comps:
            mc = mc_comps[key]
            mc_notes.append(f"Hit@5 {lbl}: {mc.get('significance', 'ns')} (p={mc.get('mcnemar_p', 1.0):.3f})")
    if mc_notes:
        ax.text(
            0.02,
            0.96,
            "McNemar Hybrid " + " | ".join(mc_notes),
            transform=ax.transAxes,
            va="top",
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8f9fa", "edgecolor": "#dee2e6"},
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in metric_specs])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 100)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=len(cfg_order),
        frameon=False,
        fontsize=8.8,
    )
    fig.suptitle("IR Summary Metrics by Retriever Mode", y=0.975, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.855))
    return _save_figure(fig, out_dir, "fig6b_retrieval_ir_metrics", formats=formats, dpi=dpi)


def plot_retrieval_ablation(
    retrieval_report: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Wrapper retrocompatibile che genera le due figure separate `fig6a` e `fig6b`."""
    saved: list[Path] = []
    saved.extend(plot_retrieval_recall_curves(retrieval_report, out_dir, formats=formats, dpi=dpi))
    saved.extend(plot_retrieval_ir_metrics(retrieval_report, out_dir, formats=formats, dpi=dpi))
    return saved


def plot_retrieval_attribution(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 7a: Top-1 Strict EM sulle 3 fasce disgiunte di attribuzione Retrieval x Generazione."""
    models_map = merged.get("models") or {}
    if not any("retrieval_attribution_analysis" in res for res in models_map.values()):
        return []

    model_names = list(models_map.keys())
    tiers = [
        ("in_top_k_passages", "Gold in Top-5"),
        ("in_corpus_only", "Index Only"),
        ("unattested", "Unattested"),
    ]
    palette = sns.color_palette("colorblind", n_colors=max(3, len(model_names)))
    x = np.arange(len(tiers))
    total_bars = len(model_names) * 2
    width = 0.78 / max(1, total_bars)

    fig, ax = plt.subplots(figsize=(11.2, 6.2))
    b_idx = 0
    for m_idx, ckpt in enumerate(model_names):
        attr = models_map[ckpt].get("retrieval_attribution_analysis") or {}
        col = palette[m_idx]
        short = _display_model_name(ckpt, models_map)
        for mode_key, alpha, hatch, suffix in (
            ("no_rag", 0.42, "//", "No-RAG"),
            ("with_rag", 0.95, None, "With-RAG"),
        ):
            vals = [
                float((attr.get(t_key) or {}).get(mode_key, {}).get("top1", 0.0))
                for t_key, _ in tiers
            ]
            offset = (b_idx - (total_bars - 1) / 2.0) * width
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
            b_idx += 1

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in tiers])
    ax.set_ylabel("Top-1 Strict EM (%)")
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    # Legenda esterna sotto l'asse X con margine calibrato rispetto alla eventuale nota a piè di figura
    ax.legend(
        frameon=False,
        fontsize=7.6,
        ncol=4 if len(model_names) > 4 else 2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
    )

    fig.suptitle("Top-1 Accuracy by Retrieval Attribution Tier", y=0.975, fontsize=12.5, fontweight="bold")
    footnote = _partial_footnote(models_map)
    if footnote:
        fig.text(0.5, 0.01, footnote, ha="center", va="bottom", fontsize=8.0, color="#4b5563")
    fig.tight_layout(rect=(0.0, 0.045 if footnote else 0.01, 1.0, 0.935))
    return _save_figure(fig, out_dir, "fig7a_retrieval_attribution", formats=formats, dpi=dpi)


def plot_helped_vs_hurt(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 7b: Transizioni accoppiate RAG Helped vs Hurt (Top-1) con McNemar, Holm-Bonferroni e Bootstrap CI 95%."""
    models_map = merged.get("models") or {}
    if not any("statistical_analysis" in res for res in models_map.values()):
        return []

    model_names = list(models_map.keys())
    short_labels = [_display_model_name(m, models_map) for m in model_names]
    joint_holm_top1 = (merged.get("joint_holm") or {}).get("top1") or {}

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
        sig = str(
            (joint_holm_top1.get(ckpt) or {}).get("significance_holm")
            or mc.get("significance_holm")
            or mc.get("significance", "ns")
        )
        annotations.append(
            f"+{h} / -{u} | Δ {ci.get('delta', 0.0):+.1f}% [{ci.get('ci_low', 0.0):+.1f}, {ci.get('ci_high', 0.0):+.1f}] ({sig})"
        )

    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    ax.barh(y_pos, helped_vals, color="#2ecc71", height=0.52, label="RAG Helped (0 → 1)")
    ax.barh(y_pos, hurt_vals, color="#e74c3c", height=0.52, label="RAG Hurt (1 → 0)")
    ax.axvline(0, color="#2c3e50", linewidth=1.0)
    max_abs = max([abs(v) for v in helped_vals + hurt_vals] + [10])
    # Margine destro ampio per contenere interamente le annotazioni CI/Holm senza clipping
    ax.set_xlim(-max_abs * 0.42, max_abs * 2.35)
    for idx, (h_v, note) in enumerate(zip(helped_vals, annotations)):
        ax.text(h_v + max(1.0, max_abs * 0.04), idx, note, va="center", ha="left", fontsize=8.2)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Discordant Cases (Top-1)")

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=2, frameon=False, fontsize=8.8)
    fig.suptitle(
        "Paired Case Transitions: RAG Helped vs Hurt (McNemar & Holm-Bonferroni)",
        y=0.975,
        fontsize=12.0,
        fontweight="bold",
    )
    footnote = _partial_footnote(models_map)
    if footnote:
        fig.text(0.5, 0.01, footnote, ha="center", va="bottom", fontsize=8.0, color="#4b5563")
    fig.tight_layout(rect=(0.0, 0.05 if footnote else 0.0, 1.0, 0.855))
    return _save_figure(fig, out_dir, "fig7b_helped_vs_hurt", formats=formats, dpi=dpi)


def plot_attribution_and_helped_hurt(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Wrapper retrocompatibile che genera le due figure separate `fig7a` e `fig7b`."""
    saved: list[Path] = []
    saved.extend(plot_retrieval_attribution(merged, out_dir, formats=formats, dpi=dpi))
    saved.extend(plot_helped_vs_hurt(merged, out_dir, formats=formats, dpi=dpi))
    return saved


def _extract_efficiency_points(models_map: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Estrae i punti `(latenza, costo/100 casi, Top-1, Top-5)` per ogni modello valutato."""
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
                "short": _display_model_name(ckpt, models_map),
                "family": _model_family(ckpt),
                "top1": float(overall.get("top1", 0.0) or 0.0),
                "top5": float(overall.get("top5", 0.0) or 0.0),
                "latency_ms": lat,
                "cost_per_100_usd": cost_100,
            }
        )
    return points


def _compute_pareto_front(pts: list[dict[str, Any]], x_key: str, y_key: str) -> list[dict[str, Any]]:
    """Calcola la frontiera di Pareto minimizzando `x_key` e massimizzando `y_key`."""
    ordered = sorted(pts, key=lambda item: (item[x_key], -item[y_key]))
    front: list[dict[str, Any]] = []
    best_y = -1.0
    for item in ordered:
        if item[y_key] > best_y:
            front.append(item)
            best_y = item[y_key]
    return front


def _annotate_scatter_points(
    fig: plt.Figure,
    ax: plt.Axes,
    pts: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    label_fn: Any,
    fontsize: float = 8.5,
    pareto_checkpoints: set[str] | None = None,
) -> None:
    """
    Posiziona le etichette dei punti scatter evitando collisioni tra etichette adiacenti,
    marker, linea di Pareto e bordi dell'area di plot.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(renderer=renderer)
    inner_bbox = Bbox.from_extents(
        ax_bbox.x0 + 4,
        ax_bbox.y0 + 4,
        ax_bbox.x1 - 4,
        ax_bbox.y1 - 4,
    )

    # Crea bounding box protetti attorno ai marker per non coprire mai i punti dati
    marker_boxes: list[Bbox] = []
    for p in pts:
        disp_x, disp_y = ax.transData.transform((float(p[x_key]), float(p[y_key])))
        marker_boxes.append(Bbox.from_bounds(disp_x - 6, disp_y - 6, 12, 12))

    placed_boxes: list[Bbox] = []
    # I punti sulla frontiera di Pareto hanno la linea tratteggiata che sale a destra:
    # privilegiamo offset sopra / in alto a sinistra per non intersecare la curva.
    pareto_candidates = [
        (-10, 12),
        (-6, 15),
        (0, 14),
        (10, -15),
        (-10, -15),
        (16, 16),
    ]
    default_candidates = [
        (14, 13),
        (24, 15),
        (24, 0),
        (24, -14),
        (24, -27),
        (24, 27),
        (8, 6),
        (8, -14),
        (-8, 6),
        (-8, -14),
        (0, 18),
        (0, -18),
        (38, 16),
        (38, -18),
    ]

    p_set = pareto_checkpoints or set()
    for p_idx, p in sorted(enumerate(pts), key=lambda pair: (-float(pair[1][y_key]), float(pair[1][x_key]))):
        px, py = float(p[x_key]), float(p[y_key])
        lbl = label_fn(p)
        chosen_ann = None
        chosen_box = None
        other_markers = [mb for j, mb in enumerate(marker_boxes) if j != p_idx]
        cand_list = pareto_candidates + default_candidates if p.get("checkpoint") in p_set else default_candidates

        for dx, dy in cand_list:
            ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
            va = "bottom" if dy > 0 else ("top" if dy < 0 else "center")
            # Calcola il bounding box del solo testo (senza arrowprops) per evitare che
            # la coda della freccia in `xy` inneschi falsi positivi sui marker adiacenti.
            probe = ax.annotate(
                lbl,
                xy=(px, py),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=fontsize,
            )
            box = probe.get_window_extent(renderer=renderer).expanded(1.08, 1.24)
            probe.remove()
            inside = (
                box.x0 >= inner_bbox.x0
                and box.x1 <= inner_bbox.x1
                and box.y0 >= inner_bbox.y0
                and box.y1 <= inner_bbox.y1
            )
            overlaps_label = any(box.overlaps(prev) for prev in placed_boxes)
            overlaps_marker = any(box.overlaps(mb) for mb in other_markers)
            if inside and not overlaps_label and not overlaps_marker:
                needs_arrow = abs(dx) > 10 or abs(dy) > 13
                ann_kwargs: dict[str, Any] = {
                    "xy": (px, py),
                    "xytext": (dx, dy),
                    "textcoords": "offset points",
                    "ha": ha,
                    "va": va,
                    "fontsize": fontsize,
                }
                if needs_arrow:
                    ann_kwargs["arrowprops"] = {
                        "arrowstyle": "-",
                        "color": "#9ca3af",
                        "lw": 0.75,
                        "shrinkA": 0,
                        "shrinkB": 4,
                    }
                chosen_ann = ax.annotate(lbl, **ann_kwargs)
                chosen_box = box
                break

        if chosen_ann is None:
            dx, dy = cand_list[0]
            chosen_ann = ax.annotate(
                lbl,
                xy=(px, py),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=fontsize,
            )
            chosen_box = chosen_ann.get_window_extent(renderer=renderer).expanded(1.08, 1.24)
        placed_boxes.append(chosen_box)


_FAMILY_STYLES: dict[str, tuple[str, str]] = {
    "Local BERT + RAG": ("#1f77b4", "o"),
    "Local Ithaca + RAG": ("#9467bd", "^"),
    "Open LLM (70B)": ("#2ca02c", "s"),
    "Frontier API (Upper Bound)": ("#d97706", "D"),
}


def plot_accuracy_vs_latency(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 8a: Trade-off Accuratezza (Top-1 With-RAG) vs Latenza Media per Caso (ms)."""
    models_map = merged.get("models") or {}
    if not models_map:
        return []
    points = _extract_efficiency_points(models_map)
    if not points or all(p["latency_ms"] <= 0.0 for p in points):
        return []

    lat_points = [p for p in points if p["latency_ms"] > 0.0] or points
    fig, ax = plt.subplots(figsize=(10.2, 6.0))

    for fam, (col, marker) in _FAMILY_STYLES.items():
        sub = [p for p in lat_points if p["family"] == fam]
        if not sub:
            continue
        ax.scatter(
            [p["latency_ms"] for p in sub],
            [p["top1"] for p in sub],
            color=col,
            marker=marker,
            s=95,
            edgecolor="white",
            linewidth=0.9,
            label=fam,
            zorder=3,
        )

    pareto_lat = _compute_pareto_front(lat_points, "latency_ms", "top1")
    if len(pareto_lat) >= 2:
        ax.plot(
            [p["latency_ms"] for p in pareto_lat],
            [p["top1"] for p in pareto_lat],
            linestyle="--",
            color="#374151",
            linewidth=1.2,
            alpha=0.8,
            label="Pareto Frontier",
            zorder=2,
        )

    pos_lats = [p["latency_ms"] for p in lat_points if p["latency_ms"] > 0.0]
    if pos_lats and (max(pos_lats) / max(1e-6, min(pos_lats))) > 5.0:
        ax.set_xscale("log")
        ax.set_xlim(min(pos_lats) * 0.65, max(pos_lats) * 2.2)

    ax.set_xlabel("Mean Latency per Case (ms)")
    ax.set_ylabel("Top-1 Strict EM (%)")
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80, 100])

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.915), ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("Accuracy vs Mean Latency (With-RAG)", y=0.975, fontsize=12.5, fontweight="bold")
    footnote = _partial_footnote(models_map)
    if footnote:
        fig.text(0.5, 0.01, footnote, ha="center", va="bottom", fontsize=8.0, color="#4b5563")
    fig.tight_layout(rect=(0.0, 0.045 if footnote else 0.0, 1.0, 0.855))
    _annotate_scatter_points(
        fig,
        ax,
        lat_points,
        "latency_ms",
        "top1",
        lambda p: p["short"],
        fontsize=8.5,
        pareto_checkpoints={p["checkpoint"] for p in pareto_lat},
    )
    return _save_figure(fig, out_dir, "fig8a_accuracy_vs_latency", formats=formats, dpi=dpi)


def plot_accuracy_vs_cost(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Figura 8b: Trade-off Accuratezza (Top-1 With-RAG) vs Costo API per 100 Casi (USD)."""
    models_map = merged.get("models") or {}
    if not models_map:
        return []
    points = _extract_efficiency_points(models_map)
    if not points:
        return []

    has_costs = any(p["cost_per_100_usd"] > 0.0 for p in points)
    lat_points = [p for p in points if p["latency_ms"] > 0.0] or points
    if not has_costs and all(p["latency_ms"] <= 0.0 for p in points):
        return []

    fig, ax = plt.subplots(figsize=(10.2, 6.0))

    pareto_ckpts: set[str] = set()
    if has_costs:
        for fam, (col, marker) in _FAMILY_STYLES.items():
            sub = [p for p in points if p["family"] == fam]
            if not sub:
                continue
            ax.scatter(
                [p["cost_per_100_usd"] for p in sub],
                [p["top1"] for p in sub],
                color=col,
                marker=marker,
                s=95,
                edgecolor="white",
                linewidth=0.9,
                label=fam,
                zorder=3,
            )
        pareto_cost = _compute_pareto_front(points, "cost_per_100_usd", "top1")
        pareto_ckpts = {p["checkpoint"] for p in pareto_cost}
        if len(pareto_cost) >= 2:
            ax.plot(
                [p["cost_per_100_usd"] for p in pareto_cost],
                [p["top1"] for p in pareto_cost],
                linestyle="--",
                color="#374151",
                linewidth=1.2,
                alpha=0.8,
                label="Pareto Frontier",
                zorder=2,
            )

        max_cost = max((p["cost_per_100_usd"] for p in points), default=1.0)
        if max_cost >= 2.0:
            # Scala symlog per separare chiaramente local ($0), Open LLM ($0.65-$0.87) e Frontier ($6.87-$13.37)
            ax.set_xscale("symlog", linthresh=0.5, linscale=0.75)
            ticks = [t for t in (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 25.0) if t <= max(16.0, max_cost * 1.25)]
            ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(
                FuncFormatter(lambda val, _pos: "$0" if val == 0 else (f"${val:.2f}" if val < 1 else f"${val:g}"))
            )
            ax.set_xlim(-0.12, max(16.5, max_cost * 1.6))
        else:
            ax.set_xlim(-max(0.05, max_cost * 0.12), max(0.3, max_cost * 1.35))

        ax.set_xlabel("Estimated Cost per 100 Completed Cases (USD)")
        ax.set_ylabel("Top-1 Strict EM (%)")
        ax.set_ylim(0, 102)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        title_str = "Accuracy vs API Cost per 100 Cases (With-RAG)"
        x_key, y_key = "cost_per_100_usd", "top1"
        label_fn = lambda p: f"{p['short']} (${p['cost_per_100_usd']:.2f})"
        plot_pts = points
    else:
        for fam, (col, marker) in _FAMILY_STYLES.items():
            sub = [p for p in lat_points if p["family"] == fam]
            if not sub:
                continue
            ax.scatter(
                [p["latency_ms"] for p in sub],
                [p["top5"] for p in sub],
                color=col,
                marker=marker,
                s=95,
                edgecolor="white",
                linewidth=0.9,
                label=fam,
                zorder=3,
            )
        pos_lats = [p["latency_ms"] for p in lat_points if p["latency_ms"] > 0.0]
        if pos_lats and (max(pos_lats) / max(1e-6, min(pos_lats))) > 5.0:
            ax.set_xscale("log")
            ax.set_xlim(min(pos_lats) * 0.65, max(pos_lats) * 2.2)
        ax.set_xlabel("Mean Latency per Case (ms)")
        ax.set_ylabel("Top-5 Strict EM (%)")
        ax.set_ylim(0, 102)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        title_str = "Top-5 Accuracy vs Mean Latency (With-RAG)"
        x_key, y_key = "latency_ms", "top5"
        label_fn = lambda p: p["short"]
        plot_pts = lat_points

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.915), ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle(title_str, y=0.975, fontsize=12.5, fontweight="bold")

    notes: list[str] = []
    if has_costs:
        notes.append("Local GPU: $0.00; Open LLM: HF Router / OpenRouter pricing (consistent with Table 11 Cost/100).")
    part_note = _partial_footnote(models_map)
    if part_note:
        notes.append(part_note)
    footer = "  ".join(notes)
    if footer:
        fig.text(0.5, 0.01, footer, ha="center", va="bottom", fontsize=7.8, color="#4b5563")

    fig.tight_layout(rect=(0.0, 0.048 if footer else 0.0, 1.0, 0.855))
    _annotate_scatter_points(
        fig,
        ax,
        plot_pts,
        x_key,
        y_key,
        label_fn,
        fontsize=8.3,
        pareto_checkpoints=pareto_ckpts,
    )
    return _save_figure(fig, out_dir, "fig8b_accuracy_vs_cost", formats=formats, dpi=dpi)


def plot_cost_latency_tradeoff(
    merged: dict[str, Any],
    out_dir: Path,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
) -> list[Path]:
    """Wrapper retrocompatibile che genera le due figure separate `fig8a` e `fig8b`."""
    saved: list[Path] = []
    saved.extend(plot_accuracy_vs_latency(merged, out_dir, formats=formats, dpi=dpi))
    saved.extend(plot_accuracy_vs_cost(merged, out_dir, formats=formats, dpi=dpi))
    return saved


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
    generated.extend(plot_single_vs_multi_word(merged, out_dir, formats=formats, dpi=dpi))
    generated.extend(plot_corpus_coverage_impact(merged, out_dir, formats=formats, dpi=dpi))
    generated.extend(plot_by_papyrus(merged, out_dir, formats=formats, dpi=dpi))

    if retrieval_input:
        ret_path = Path(retrieval_input)
        if ret_path.is_file():
            ret_payload = json.loads(ret_path.read_text(encoding="utf-8"))
            generated.extend(plot_retrieval_recall_curves(ret_payload, out_dir, formats=formats, dpi=dpi))
            generated.extend(plot_retrieval_ir_metrics(ret_payload, out_dir, formats=formats, dpi=dpi))

    generated.extend(plot_retrieval_attribution(merged, out_dir, formats=formats, dpi=dpi))
    generated.extend(plot_helped_vs_hurt(merged, out_dir, formats=formats, dpi=dpi))
    generated.extend(plot_accuracy_vs_latency(merged, out_dir, formats=formats, dpi=dpi))
    generated.extend(plot_accuracy_vs_cost(merged, out_dir, formats=formats, dpi=dpi))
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
        help="Percorso opzionale al JSON di ablation del retrieval per generare fig6a/fig6b",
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
