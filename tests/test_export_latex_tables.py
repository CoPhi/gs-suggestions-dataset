"""
Test unitari per l'esportatore LaTeX `scripts/export_latex_tables.py`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts.export_latex_tables import (
    export_all_latex_tables,
    latex_escape,
)


def _assert_balanced_latex(tex: str, table_env: str = "table") -> None:
    begin_tok = f"\\begin{{{table_env}}}"
    end_tok = f"\\end{{{table_env}}}"
    assert tex.count(begin_tok) == tex.count(end_tok)
    assert tex.count(r"\begin{tabular}") == tex.count(r"\end{tabular}")
    assert tex.count(r"\toprule") == tex.count(r"\bottomrule")
    assert tex.count(begin_tok) > 0

    # Verifica convenzione CEUR-WS (ceurart): \caption e \label sopra \begin{tabular}, note sotto
    blocks = re.findall(
        re.escape(begin_tok) + r"(.*?)" + re.escape(end_tok),
        tex,
        flags=re.DOTALL,
    )
    assert len(blocks) == tex.count(begin_tok)
    for blk in blocks:
        cap_idx = blk.find(r"\caption{")
        lbl_idx = blk.find(r"\label{")
        tab_idx = blk.find(r"\begin{tabular}")
        end_tab_idx = blk.find(r"\end{tabular}")
        assert 0 <= cap_idx < lbl_idx < tab_idx < end_tab_idx
        note_idx = blk.find(r"\textit{Note:}")
        if note_idx != -1:
            assert note_idx > end_tab_idx


def test_latex_escape_and_synthetic_export(tmp_path: Path):
    assert latex_escape("50%_a&b") == r"50\%\_a\&b"

    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps(
            {
                "split_summary": {
                    "total_valid_cases": 12,
                    "num_clusters": 4,
                    "train_clusters": 1,
                    "test_clusters": 3,
                    "shared_locations_count": 0,
                    "context_substring_leak_count": 0,
                    "train_ratio": 0.25,
                    "train": {"size": 3, "counts_by_difficulty": {"1": 1, "2": 1, "3": 1}, "multi_word_count": 1},
                    "test": {"size": 9, "counts_by_difficulty": {"1": 3, "2": 3, "3": 3}, "multi_word_count": 2},
                }
            }
        ),
        encoding="utf-8",
    )

    ret_path = tmp_path / "ret.json"
    ret_path.write_text(
        json.dumps(
            {
                "corpus_size": 1000,
                "num_cases": 9,
                "corpus_ceiling_count": 6,
                "corpus_ceiling_rate": 66.67,
                "author_parallel_evaluable_count": 5,
                "configs": {
                    "bm25_only": {
                        "overall": {"hit@1": 22.22, "hit@3": 33.33, "hit@5": 44.44, "hit@10": 55.56, "hit@20": 66.67, "mrr@20": 31.0, "ndcg@5": 25.0, "mean_latency_ms": 10.5},
                        "on_corpus_ceiling": {"hit@5": 66.67},
                        "author_parallel": {"author_parallel_hit@5": 40.0},
                    },
                    "dense_only": {
                        "overall": {"hit@1": 11.11, "hit@3": 22.22, "hit@5": 22.22, "hit@10": 33.33, "hit@20": 44.44, "mrr@20": 18.0, "ndcg@5": 12.0, "mean_latency_ms": 20.1},
                        "on_corpus_ceiling": {"hit@5": 33.33},
                        "author_parallel": {"author_parallel_hit@5": 20.0},
                    },
                    "hybrid_rrf": {
                        "overall": {"hit@1": 33.33, "hit@3": 44.44, "hit@5": 55.56, "hit@10": 66.67, "hit@20": 77.78, "mrr@20": 42.0, "ndcg@5": 35.0, "mean_latency_ms": 25.3},
                        "on_corpus_ceiling": {"hit@5": 83.33},
                        "author_parallel": {"author_parallel_hit@5": 60.0},
                        "by_difficulty": {"1": {"num_cases": 3, "hit@1": 66.67, "hit@5": 100.0, "hit@20": 100.0, "mrr@20": 80.0, "ndcg@5": 70.0}},
                        "by_word_structure": {"single_word": {"num_cases": 7, "hit@1": 42.86, "hit@5": 71.43, "hit@20": 85.71, "mrr@20": 50.0, "ndcg@5": 40.0}},
                        "by_papyrus": {"PHerc. 164": {"num_cases": 2, "hit@1": 50.0, "hit@5": 50.0, "hit@20": 50.0, "mrr@20": 50.0, "ndcg@5": 40.0}},
                    },
                },
                "mcnemar_comparisons": {
                    "hybrid_rrf_vs_bm25_only_hit5": {"net_gain": 1, "rag_helped": 2, "rag_hurt": 1, "mcnemar_p": 1.0},
                    "hybrid_rrf_vs_dense_only_hit5": {"net_gain": 3, "rag_helped": 3, "rag_hurt": 0, "mcnemar_p": 0.25},
                },
            }
        ),
        encoding="utf-8",
    )

    def _bucket(t1: float) -> dict:
        return {
            "num_cases": 9,
            "num_completed": 9,
            "top1": t1,
            "top5": min(100.0, t1 + 20.0),
            "plausible_top5": min(100.0, t1 + 22.0),
            "mrr": min(100.0, t1 + 10.0),
            "char_accuracy": min(100.0, t1 + 12.0),
            "length_compliance_top1": 95.0,
            "top1_grounded_passage_rate": 60.0,
            "mean_latency_ms": 123.4,
            "total_input_tokens": 100,
            "total_output_tokens": 50,
            "total_cost_usd": 0.0,
        }

    local_path = tmp_path / "local.json"
    local_path.write_text(
        json.dumps(
            {
                "models": {
                    "CNR-ILC/gs-GreBerta": {
                        "modes": {
                            "no_rag": {"overall": _bucket(20.0), "by_difficulty": {"1": _bucket(30.0)}, "by_word_structure": {"single_word": _bucket(25.0)}, "by_papyrus": {"PHerc. 164": _bucket(0.0)}},
                            "no_rag_lexicon": {"overall": _bucket(25.0)},
                            "with_rag": {"overall": _bucket(50.0), "by_difficulty": {"1": _bucket(70.0)}, "by_word_structure": {"single_word": _bucket(60.0)}, "by_papyrus": {"PHerc. 164": _bucket(50.0)}},
                        },
                        "retrieval_attribution_analysis": {
                            "in_top_k_passages_count": 4,
                            "in_top_k_passages_rate": 44.4,
                            "in_top_k_passages": {"no_rag": _bucket(25.0), "with_rag": _bucket(75.0), "delta": {"top1": 50.0, "top5": 50.0}},
                            "in_corpus_only_count": 2,
                            "in_corpus_only_rate": 22.2,
                            "in_corpus_only": {"no_rag": _bucket(0.0), "with_rag": _bucket(50.0), "delta": {"top1": 50.0, "top5": 50.0}},
                            "unattested_count": 3,
                            "unattested_rate": 33.3,
                            "unattested": {"no_rag": _bucket(0.0), "with_rag": _bucket(0.0), "delta": {"top1": 0.0, "top5": 0.0}},
                        },
                        "statistical_analysis": {
                            "no_rag_vs_with_rag": {
                                "mcnemar": {
                                    "top1": {"n_paired": 9, "both_correct": 2, "rag_helped": 3, "rag_hurt": 0, "both_wrong": 4, "mcnemar_p": 0.25},
                                    "top5": {"n_paired": 9, "both_correct": 4, "rag_helped": 3, "rag_hurt": 0, "both_wrong": 2, "mcnemar_p": 0.25},
                                },
                                "bootstrap_ci_95": {
                                    "top1": {"delta": 30.0, "ci_low": 10.0, "ci_high": 50.0},
                                    "top5": {"delta": 30.0, "ci_low": 10.0, "ci_high": 50.0},
                                },
                            }
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    tex = export_all_latex_tables(
        split_manifest_path=split_path,
        retrieval_json_path=ret_path,
        local_json_path=local_path,
        llm_json_path=None,
        include_frontier_placeholders=True,
    )
    _assert_balanced_latex(tex)
    assert r"\label{tab:dataset_split}" in tex
    assert r"\label{tab:ir_ablation}" in tex
    assert r"\label{tab:main_results}" in tex
    assert r"\textbf{Hit@15}" in tex
    assert r"\textbf{With-RAG Top-15}" in tex
    assert r"\textbf{Cost/100 (USD)}" in tex
    assert r"Claude Opus 5.5 (pending)" in tex
    assert r"50.00\%" in tex


def test_export_real_n500_reports_if_present():
    local_json = Path("eval/results/predictions/rag_test_evaluation.json")
    llm_json = Path("eval/results/predictions/rag_test_llm_evaluation.json")
    if not (local_json.is_file() and llm_json.is_file()):
        return

    tex = export_all_latex_tables()
    _assert_balanced_latex(tex)
    for label in (
        "tab:dataset_split",
        "tab:ir_ablation",
        "tab:ir_breakdown",
        "tab:main_results",
        "tab:lexicon_decomp",
        "tab:three_tier_attribution",
        "tab:diff_struct_breakdown",
        "tab:papyrus_breakdown",
        "tab:icl_2x2_ablation",
        "tab:paired_stats",
        "tab:efficiency_cost",
    ):
        assert f"\\label{{{label}}}" in tex
    # Verifica numeri reali chiave dei modelli N=500, Hit@15, Top-15 e costi Qwen/Llama
    for snippet in (r"46.00\%", r"55.80\%", r"56.60\%", r"44.40\%", r"39.20\%", r"38.00\%", r"\$0.6546", r"\$0.8669"):
        assert snippet in tex


def test_table_env_two_col_and_validation(tmp_path: Path):
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps(
            {
                "split_summary": {
                    "total_valid_cases": 10,
                    "num_clusters": 2,
                    "train_clusters": 1,
                    "test_clusters": 1,
                    "shared_locations_count": 0,
                    "context_substring_leak_count": 0,
                    "train_ratio": 0.2,
                    "train": {"size": 2, "counts_by_difficulty": {"1": 2}, "multi_word_count": 0},
                    "test": {"size": 8, "counts_by_difficulty": {"1": 8}, "multi_word_count": 1},
                }
            }
        ),
        encoding="utf-8",
    )

    tex_2col = export_all_latex_tables(
        split_manifest_path=split_path,
        retrieval_json_path=None,
        local_json_path=None,
        llm_json_path=None,
        include_frontier_placeholders=False,
        table_env="table*",
    )
    _assert_balanced_latex(tex_2col, table_env="table*")

    with pytest.raises(ValueError, match="Ambiente tabella LaTeX non valido"):
        export_all_latex_tables(
            split_manifest_path=split_path,
            retrieval_json_path=None,
            local_json_path=None,
            llm_json_path=None,
            table_env="sidewaystable",
        )
