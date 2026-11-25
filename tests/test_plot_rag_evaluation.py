"""
Test unitari per `scripts/plot_rag_evaluation.py` (fusione multi-JSON e generazione grafici PNG/SVG).
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.plot_rag_evaluation import generate_all_rag_plots, load_and_merge_evaluation_reports


def _make_model_payload(base_top1: float, with_compiled: bool = False) -> dict:
    def _bucket(t1: float) -> dict:
        return {
            "num_cases": 10.0,
            "num_completed": 10.0,
            "top1": t1,
            "top5": min(100.0, t1 + 15.0),
            "top10": min(100.0, t1 + 22.0),
            "top20": min(100.0, t1 + 28.0),
            "plausible_top1": min(100.0, t1 + 3.0),
            "plausible_top5": min(100.0, t1 + 18.0),
            "plausible_top10": min(100.0, t1 + 25.0),
            "plausible_top20": min(100.0, t1 + 30.0),
            "mrr": min(100.0, t1 + 8.0),
            "char_accuracy": min(100.0, t1 + 10.0),
        }

    def _mode_block(t1: float) -> dict:
        return {
            "overall": _bucket(t1),
            "by_difficulty": {"1": _bucket(t1 + 20), "2": _bucket(t1), "3": _bucket(max(0.0, t1 - 10))},
            "by_word_structure": {"single_word": _bucket(t1 + 10), "multi_word": _bucket(max(0.0, t1 - 15))},
            "by_papyrus": {"PHerc. 1032": _bucket(t1), "PHerc. 1020": _bucket(t1 + 8)},
        }

    modes = {
        "no_rag": _mode_block(base_top1),
        "with_rag": _mode_block(base_top1 + 20.0),
    }
    if with_compiled:
        modes["with_rag_compiled"] = _mode_block(base_top1 + 25.0)

    return {
        "modes": modes,
        "corpus_attestation_analysis": {
            "attested": {"no_rag": _bucket(base_top1 + 5), "with_rag": _bucket(base_top1 + 30)},
            "unattested": {"no_rag": _bucket(base_top1 - 5), "with_rag": _bucket(base_top1 - 3)},
        },
    }


def test_generate_all_rag_plots_merges_multiple_jsons_and_writes_png_svg(tmp_path: Path):
    bert_json = tmp_path / "bert.json"
    llm_json = tmp_path / "llm.json"
    missing_json = tmp_path / "missing.json"

    bert_json.write_text(
        json.dumps(
            {
                "dataset": "rag-test-dataset.csv",
                "subset_summary": {"actual_size": 250},
                "models": {
                    "CNR-ILC/gs-GreBerta": _make_model_payload(22.0),
                    "CNR-ILC/gs-Logion": _make_model_payload(12.0),
                },
            }
        ),
        encoding="utf-8",
    )
    llm_json.write_text(
        json.dumps(
            {
                "dataset": "rag-test-dataset.csv",
                "subset_summary": {"actual_size": 250},
                "models": {
                    "Qwen/Qwen2.5-72B-Instruct": _make_model_payload(30.0, with_compiled=True),
                },
            }
        ),
        encoding="utf-8",
    )

    merged = load_and_merge_evaluation_reports([bert_json, llm_json, missing_json])
    assert list(merged["models"].keys()) == [
        "CNR-ILC/gs-GreBerta",
        "CNR-ILC/gs-Logion",
        "Qwen/Qwen2.5-72B-Instruct",
    ]

    plots_dir = tmp_path / "plots"
    saved = generate_all_rag_plots(
        input_paths=[bert_json, llm_json, missing_json],
        output_dir=plots_dir,
        formats=("png", "svg"),
        dpi=150,
    )
    assert len(saved) == 10
    expected_stems = {
        "fig1_overall_rag_impact",
        "fig2_topk_curves",
        "fig3_by_difficulty",
        "fig4_structure_and_attestation",
        "fig5_by_papyrus",
    }
    for stem in expected_stems:
        for ext in ("png", "svg"):
            fpath = plots_dir / f"{stem}.{ext}"
            assert fpath.is_file() and fpath.stat().st_size > 0
