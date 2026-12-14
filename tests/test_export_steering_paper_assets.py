"""
Test unitari offline per `scripts/export_steering_paper_assets.py`.
Verifica la generazione delle 4 tabelle LaTeX CEUR-WS (`booktabs`), del riepilogo
Markdown condivisibile e dei 5 grafici (PNG + SVG) senza dipendere da chiamate API.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.export_steering_paper_assets import (
    build_steering_latex_tables,
    export_steering_paper_assets,
)


def _sample_report() -> dict:
    """Fixture sintetica fedele allo schema JSON prodotto da `models.rag.steering_study`."""
    def _ov(comp, t1, t5, pl1, mrr, cer, g1, align, c100, ctot, axes_base):
        return {
            "num_cases": 150,
            "num_completed": comp,
            "top1": t1,
            "top5": t5,
            "top10": min(99.0, t5 + 3.0),
            "top15": min(99.5, t5 + 5.0),
            "top20": min(100.0, t5 + 6.0),
            "plausible_top1": pl1,
            "plausible_top5": t5 + 1.5,
            "plausible_top10": min(99.5, t5 + 4.5),
            "plausible_top15": min(99.8, t5 + 6.0),
            "plausible_top20": min(100.0, t5 + 7.0),
            "mrr": mrr,
            "char_accuracy": cer,
            "top1_grounded_passage_rate": g1,
            "mean_reasoning_alignment_score": align,
            "cost_per_100_cases_usd": c100,
            "total_cost_usd": ctot,
            "axis_spazio": axes_base[0],
            "axis_paleografia": axes_base[1],
            "axis_grammatica": axes_base[2],
            "axis_sintassi": axes_base[3],
            "axis_attestazioni": axes_base[4],
            "axis_contesto": axes_base[5],
            "axis_alternative": axes_base[6],
            "axis_motivazione": axes_base[7],
        }

    def _stratum(comp, t1, t5, mrr, align):
        return {
            "num_completed": comp,
            "top1": t1,
            "top5": t5,
            "mrr": mrr,
            "mean_reasoning_alignment_score": align,
        }

    paired_cases = []
    for i in range(10):
        paired_cases.append(
            {
                "case_id": f"c-{i}",
                "unsteered_zeroshot_error": "refusal" if i == 9 else "",
                "unsteered_zeroshot_hit_top1": i < 7,
                "unsteered_zeroshot_hit_top5": i < 8,
                "unsteered_zeroshot_plaus_top1": i < 7,
                "knn_icl_cot_error": "",
                "knn_icl_cot_hit_top1": i < 7,
                "knn_icl_cot_hit_top5": i < 9,
                "knn_icl_cot_plaus_top1": i < 8,
                "dspy_opt_knn_icl_error": "",
                "dspy_opt_knn_icl_hit_top1": i < 8,
                "dspy_opt_knn_icl_hit_top5": i < 9,
                "dspy_opt_knn_icl_plaus_top1": i < 8,
            }
        )

    return {
        "metadata": {
            "model": "anthropic/claude-opus-5-5",
            "reasoning_effort": "none",
            "num_cases": 10,
            "icl_encoder": "dense_centered:CNR-ILC/gs-GreBerta",
            "total_cost_usd": 4.47,
            "compiled_meta": {"total_cost_usd": 15.23},
            "arms": [
                {"name": "unsteered_zeroshot"},
                {"name": "knn_icl_cot"},
                {"name": "dspy_opt_knn_icl"},
            ],
        },
        "arm_summaries": {
            "unsteered_zeroshot": {
                "overall": _ov(9, 72.14, 82.86, 73.57, 76.49, 78.49, 67.1, 82.5, 5.74, 8.04, [80.6, 54.1, 85.4, 49.1, 80.9, 70.1, 50.1, 8.3]),
                "by_difficulty": {
                    "1": _stratum(50, 92.0, 98.0, 94.5, 78.7),
                    "2": _stratum(48, 79.17, 89.58, 82.87, 83.5),
                    "3": _stratum(42, 40.48, 57.14, 47.76, 85.9),
                },
                "by_word_structure": {
                    "single_word": _stratum(99, 84.85, 92.93, 87.91, 80.9),
                    "multi_word": _stratum(41, 41.46, 58.54, 48.93, 86.3),
                },
            },
            "knn_icl_cot": {
                "overall": _ov(10, 72.92, 84.03, 73.61, 77.20, 78.98, 70.1, 91.2, 10.60, 15.26, [95.6, 84.7, 98.3, 83.6, 89.3, 87.4, 66.7, 13.6]),
                "by_difficulty": {
                    "1": _stratum(50, 92.0, 98.0, 94.07, 90.8),
                    "2": _stratum(50, 78.0, 86.0, 81.69, 91.1),
                    "3": _stratum(44, 45.45, 65.91, 52.95, 91.6),
                },
                "by_word_structure": {
                    "single_word": _stratum(101, 84.16, 91.09, 87.01, 91.0),
                    "multi_word": _stratum(43, 46.51, 67.44, 54.18, 91.6),
                },
            },
            "dspy_opt_knn_icl": {
                "overall": _ov(10, 70.00, 82.67, 72.00, 75.75, 77.51, 66.0, 97.5, 14.27, 21.40, [100.0, 93.2, 100.0, 100.0, 100.0, 86.8, 73.7, 100.0]),
                "by_difficulty": {
                    "1": _stratum(50, 92.0, 98.0, 94.67, 96.8),
                    "2": _stratum(50, 76.0, 88.0, 81.92, 97.7),
                    "3": _stratum(50, 42.0, 62.0, 50.67, 98.0),
                },
                "by_word_structure": {
                    "single_word": _stratum(101, 83.17, 92.08, 87.42, 97.3),
                    "multi_word": _stratum(49, 42.86, 63.27, 51.70, 98.0),
                },
            },
        },
        "pairwise_statistics": {
            "unsteered_zeroshot__vs__knn_icl_cot": {
                "n_paired": 9,
                "mcnemar": {
                    "top1": {"rag_helped": 5, "rag_hurt": 3, "mcnemar_p": 0.726562, "significance": "ns"},
                    "top5": {"rag_helped": 4, "rag_hurt": 2, "mcnemar_p": 0.6875, "significance": "ns"},
                    "plausible_top1": {"rag_helped": 5, "rag_hurt": 4, "mcnemar_p": 1.0, "significance": "ns"},
                },
                "wilcoxon": {"reasoning_alignment": {"p_value": 0.0, "significance": "***"}},
                "bootstrap_ci_95": {
                    "top1": {"delta": 1.45, "ci_low": -2.9, "ci_high": 5.8},
                    "top5": {"delta": 1.45, "ci_low": -2.17, "ci_high": 5.07},
                    "plausible_top1": {"delta": 0.72, "ci_low": -3.62, "ci_high": 5.07},
                    "reasoning_alignment": {"delta": 8.56, "ci_low": 7.02, "ci_high": 10.18},
                },
            },
            "unsteered_zeroshot__vs__dspy_opt_knn_icl": {
                "n_paired": 9,
                "mcnemar": {
                    "top1": {"rag_helped": 4, "rag_hurt": 3, "mcnemar_p": 1.0, "significance": "ns"},
                    "top5": {"rag_helped": 5, "rag_hurt": 2, "mcnemar_p": 0.453125, "significance": "ns"},
                    "plausible_top1": {"rag_helped": 4, "rag_hurt": 3, "mcnemar_p": 1.0, "significance": "ns"},
                },
                "wilcoxon": {"reasoning_alignment": {"p_value": 0.0, "significance": "***"}},
                "bootstrap_ci_95": {
                    "top1": {"delta": 0.71, "ci_low": -2.86, "ci_high": 4.29},
                    "top5": {"delta": 2.14, "ci_low": -1.43, "ci_high": 5.73},
                    "plausible_top1": {"delta": 0.71, "ci_low": -2.86, "ci_high": 4.29},
                    "reasoning_alignment": {"delta": 14.88, "ci_low": 13.56, "ci_high": 16.35},
                },
            },
            "knn_icl_cot__vs__dspy_opt_knn_icl": {
                "n_paired": 10,
                "mcnemar": {
                    "top1": {"rag_helped": 3, "rag_hurt": 5, "mcnemar_p": 0.726562, "significance": "ns"},
                    "top5": {"rag_helped": 3, "rag_hurt": 2, "mcnemar_p": 1.0, "significance": "ns"},
                    "plausible_top1": {"rag_helped": 4, "rag_hurt": 4, "mcnemar_p": 1.0, "significance": "ns"},
                },
                "wilcoxon": {"reasoning_alignment": {"p_value": 0.0, "significance": "***"}},
                "bootstrap_ci_95": {
                    "top1": {"delta": -1.39, "ci_low": -5.56, "ci_high": 2.08},
                    "top5": {"delta": 0.69, "ci_low": -2.78, "ci_high": 3.47},
                    "plausible_top1": {"delta": 0.0, "ci_low": -4.17, "ci_high": 4.17},
                    "reasoning_alignment": {"delta": 6.24, "ci_low": 5.48, "ci_high": 7.08},
                },
            },
        },
        "holm_bonferroni": {
            "top1": {
                "unsteered_zeroshot__vs__knn_icl_cot": {"adjusted_p": 1.0, "significance_holm": "ns"},
                "unsteered_zeroshot__vs__dspy_opt_knn_icl": {"adjusted_p": 1.0, "significance_holm": "ns"},
                "knn_icl_cot__vs__dspy_opt_knn_icl": {"adjusted_p": 1.0, "significance_holm": "ns"},
            },
            "wilcoxon_reasoning_alignment": {
                "unsteered_zeroshot__vs__knn_icl_cot": {"adjusted_p": 0.0, "significance_holm": "***"},
                "unsteered_zeroshot__vs__dspy_opt_knn_icl": {"adjusted_p": 0.0, "significance_holm": "***"},
                "knn_icl_cot__vs__dspy_opt_knn_icl": {"adjusted_p": 0.0, "significance_holm": "***"},
            },
        },
        "paired_cases": paired_cases,
    }


def test_export_steering_paper_assets_latex_markdown_and_plots(tmp_path: Path):
    """Verifica la generazione completa di tabelle LaTeX, Markdown e 5 grafici PNG+SVG."""
    in_json = tmp_path / "study.json"
    in_json.write_text(json.dumps(_sample_report()), encoding="utf-8")

    tex_p = tmp_path / "tables.tex"
    md_p = tmp_path / "summary.md"
    plot_dir = tmp_path / "plots"

    res = export_steering_paper_assets(
        input_json=in_json,
        output_tex=tex_p,
        output_md=md_p,
        output_plot_dir=plot_dir,
        table_env="table*",
        dpi=100,
    )
    assert tex_p.is_file()
    assert md_p.is_file()

    tex_txt = tex_p.read_text(encoding="utf-8")
    for lbl in (
        "tab:steering_overall",
        "tab:steering_stats",
        "tab:steering_axes",
        "tab:steering_stratified",
    ):
        assert f"\\label{{{lbl}}}" in tex_txt
    assert "\\begin{table*}" in tex_txt
    assert "\\toprule" in tex_txt and "\\bottomrule" in tex_txt
    assert "97.5\\%" in tex_txt

    md_txt = md_p.read_text(encoding="utf-8")
    assert "Table S1" in md_txt and "Table S4" in md_txt
    assert "figS5_topk_and_cost_tradeoff" in md_txt

    expected_stems = (
        "figS1_steering_overview",
        "figS2_reasoning_dimensions_profile",
        "figS3_paired_effects_forest",
        "figS4_difficulty_and_structure",
        "figS5_topk_and_cost_tradeoff",
    )
    assert len(res["plot_files"]) == 10
    for stem in expected_stems:
        for ext in ("png", "svg"):
            f = plot_dir / f"{stem}.{ext}"
            assert f.is_file() and f.stat().st_size > 1000


def test_latex_table_builder_preserves_single_column_default():
    """Verifica supporto al layout singolo `table` per CEUR-WS."""
    tex_txt = build_steering_latex_tables(_sample_report(), table_env="table")
    assert "\\begin{table}" in tex_txt
    assert "\\begin{table*}" not in tex_txt
