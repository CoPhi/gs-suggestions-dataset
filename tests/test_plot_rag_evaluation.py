"""
Test unitari e di validazione incrociata per `scripts/plot_rag_evaluation.py`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts.export_latex_tables import MODEL_DISPLAY_INFO
from scripts.plot_rag_evaluation import (
    _extract_efficiency_points,
    generate_all_rag_plots,
    load_and_merge_evaluation_reports,
    plot_by_papyrus,
)


def _make_model_payload(base_top1: float, with_compiled: bool = False) -> dict:
    def _bucket(t1: float) -> dict:
        return {
            "num_cases": 10.0,
            "num_completed": 10.0,
            "top1": t1,
            "top5": min(100.0, t1 + 15.0),
            "top10": min(100.0, t1 + 22.0),
            "top15": min(100.0, t1 + 25.0),
            "top20": min(100.0, t1 + 28.0),
            "plausible_top1": min(100.0, t1 + 3.0),
            "plausible_top5": min(100.0, t1 + 18.0),
            "plausible_top10": min(100.0, t1 + 25.0),
            "plausible_top15": min(100.0, t1 + 27.5),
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
    assert len(saved) == 12
    expected_stems = {
        "fig1_overall_rag_impact",
        "fig2_topk_curves",
        "fig3_by_difficulty",
        "fig4a_single_vs_multi_word",
        "fig4b_corpus_coverage_impact",
        "fig5_by_papyrus",
    }
    for stem in expected_stems:
        for ext in ("png", "svg"):
            fpath = plots_dir / f"{stem}.{ext}"
            assert fpath.is_file() and fpath.stat().st_size > 0


def test_load_and_merge_rejects_mismatched_sizes_or_splits_and_plots_9_papyri(tmp_path: Path):
    j_250 = tmp_path / "j250.json"
    j_500 = tmp_path / "j500.json"
    j_split_a = tmp_path / "ja.json"
    j_split_b = tmp_path / "jb.json"

    j_250.write_text(
        json.dumps({"subset_summary": {"actual_size": 250}, "models": {"M1": _make_model_payload(20.0)}}),
        encoding="utf-8",
    )
    j_500.write_text(
        json.dumps({"subset_summary": {"actual_size": 500}, "models": {"M2": _make_model_payload(30.0)}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dimensioni diverse"):
        load_and_merge_evaluation_reports([j_250, j_500])

    j_split_a.write_text(
        json.dumps(
            {
                "subset_summary": {"actual_size": 500},
                "split_manifest_path": "eval/results/manifests/rag_test_split_500.json",
                "models": {"M1": _make_model_payload(20.0)},
            }
        ),
        encoding="utf-8",
    )
    j_split_b.write_text(
        json.dumps(
            {
                "subset_summary": {"actual_size": 500},
                "split_manifest_path": "eval/results/manifests/other_split.json",
                "models": {"M2": _make_model_payload(30.0)},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="split diversi"):
        load_and_merge_evaluation_reports([j_split_a, j_split_b])

    # Verifica che plot_by_papyrus gestisca 9 papiri e >6 modelli senza errori
    nine_papyri = [f"PHerc. {p}" for p in ("1004", "1014", "1018", "1020", "1021", "1032", "1390", "1506", "164")]
    models_9: dict[str, dict] = {}
    for idx in range(9):
        p = _make_model_payload(15.0 + idx)
        for m_key in ("no_rag", "with_rag"):
            p["modes"][m_key]["by_papyrus"] = {
                pap: {"top1": 10.0 + idx, "top5": 25.0 + idx, "top15": 35.0 + idx} for pap in nine_papyri
            }
        models_9[f"org/Model-{idx}"] = p
    out_files = plot_by_papyrus({"models": models_9}, tmp_path / "plots_9", formats=("png", "svg"), dpi=120)
    assert len(out_files) == 2
    assert all(f.is_file() and f.stat().st_size > 0 for f in out_files)


def test_generate_all_rag_plots_with_retrieval_and_attribution_generates_fig6_fig7(tmp_path: Path):
    eval_json = tmp_path / "eval_ext.json"
    retrieval_json = tmp_path / "retrieval_ablation.json"

    payload_m = _make_model_payload(25.0)
    payload_m["retrieval_attribution_analysis"] = {
        "in_top_k_passages": {
            "no_rag": {"top1": 30.0},
            "with_rag": {"top1": 65.0},
        },
        "in_corpus_only": {
            "no_rag": {"top1": 15.0},
            "with_rag": {"top1": 35.0},
        },
        "unattested": {
            "no_rag": {"top1": 10.0},
            "with_rag": {"top1": 8.0},
        },
    }
    payload_m["statistical_analysis"] = {
        "no_rag_vs_with_rag": {
            "mcnemar": {
                "top1": {
                    "rag_helped": 45,
                    "rag_hurt": 3,
                    "significance": "***",
                }
            },
            "bootstrap_ci_95": {
                "top1": {"delta": 16.8, "ci_low": 11.2, "ci_high": 22.4}
            },
        }
    }

    eval_json.write_text(
        json.dumps(
            {
                "dataset": "rag-test-dataset.csv",
                "subset_summary": {"actual_size": 250},
                "models": {
                    "CNR-ILC/gs-GreBerta": payload_m,
                },
            }
        ),
        encoding="utf-8",
    )
    retrieval_json.write_text(
        json.dumps(
            {
                "ks": [1, 3, 5, 10, 15, 20],
                "corpus_ceiling_rate": 60.4,
                "configs": {
                    "bm25_only": {
                        "overall": {"hit@1": 12.0, "hit@3": 24.0, "hit@5": 30.0, "hit@10": 38.0, "hit@15": 41.0, "hit@20": 44.0, "mrr@20": 20.0, "ndcg@5": 18.0},
                        "on_corpus_ceiling": {"hit@5": 49.7},
                    },
                    "dense_only": {
                        "overall": {"hit@1": 10.0, "hit@3": 20.0, "hit@5": 26.0, "hit@10": 35.0, "hit@15": 38.0, "hit@20": 41.0, "mrr@20": 17.5, "ndcg@5": 15.5},
                        "on_corpus_ceiling": {"hit@5": 43.0},
                    },
                    "hybrid_rrf": {
                        "overall": {"hit@1": 18.0, "hit@3": 31.0, "hit@5": 38.8, "hit@10": 47.0, "hit@15": 50.0, "hit@20": 53.0, "mrr@20": 26.4, "ndcg@5": 23.8},
                        "on_corpus_ceiling": {"hit@5": 64.2},
                    },
                },
                "mcnemar_comparisons": {
                    "hybrid_rrf_vs_bm25_only_hit5": {"mcnemar_p": 0.002, "significance": "**"},
                    "hybrid_rrf_vs_dense_only_hit5": {"mcnemar_p": 0.0001, "significance": "***"},
                },
            }
        ),
        encoding="utf-8",
    )

    plots_dir = tmp_path / "plots_ext"
    saved = generate_all_rag_plots(
        input_paths=[eval_json],
        output_dir=plots_dir,
        formats=("png", "svg"),
        dpi=150,
        retrieval_input=retrieval_json,
    )
    assert len(saved) == 20
    for stem in (
        "fig6a_retrieval_recall_curves",
        "fig6b_retrieval_ir_metrics",
        "fig7a_retrieval_attribution",
        "fig7b_helped_vs_hurt",
    ):
        for ext in ("png", "svg"):
            fpath = plots_dir / f"{stem}.{ext}"
            assert fpath.is_file() and fpath.stat().st_size > 0


def test_real_n500_eval_structure_top15_costs_and_latex_congruence():
    pred_dir = Path("eval/results/predictions")
    plots_dir = Path("eval/results/plots")
    tex_path = Path("eval/results/tables/latex_tables.tex")
    split_path = Path("eval/results/manifests/rag_test_split_500.json")

    input_jsons = [
        pred_dir / "rag_test_evaluation.json",
        pred_dir / "rag_test_llm_evaluation.json",
        pred_dir / "rag_test_frontier_astra.json",
        pred_dir / "rag_test_frontier_claude.json",
    ]
    ret_json = pred_dir / "rag_test_retrieval_evaluation.json"
    if not (all(p.is_file() for p in input_jsons) and ret_json.is_file() and tex_path.is_file()):
        pytest.skip("Report reali N=500 non presenti nel workspace")

    # 1. Igiene directory eval/results/: zero file sparsi, separazione predictions vs plots vs tables vs manifests
    results_dir = Path("eval/results")
    assert [p for p in results_dir.iterdir() if p.is_file()] == []
    assert split_path.is_file()
    assert not any(p.suffix.lower() in (".png", ".svg") for p in pred_dir.rglob("*") if p.is_file())

    expected_stems = (
        "fig1_overall_rag_impact",
        "fig2_topk_curves",
        "fig3_by_difficulty",
        "fig4a_single_vs_multi_word",
        "fig4b_corpus_coverage_impact",
        "fig5_by_papyrus",
        "fig6a_retrieval_recall_curves",
        "fig6b_retrieval_ir_metrics",
        "fig7a_retrieval_attribution",
        "fig7b_helped_vs_hurt",
        "fig8a_accuracy_vs_latency",
        "fig8b_accuracy_vs_cost",
    )
    plot_files = {p.name for p in plots_dir.iterdir() if p.is_file()}
    for stem in expected_stems:
        for ext in ("png", "svg"):
            fname = f"{stem}.{ext}"
            assert fname in plot_files
            assert (plots_dir / fname).stat().st_size > 0
    for obsolete in (
        "fig4_structure_and_attestation.png",
        "fig4_structure_and_attestation.svg",
        "fig6_retrieval_ablation.png",
        "fig6_retrieval_ablation.svg",
        "fig7_attribution_and_helped_hurt.png",
        "fig7_attribution_and_helped_hurt.svg",
        "fig8_cost_latency_tradeoff.png",
        "fig8_cost_latency_tradeoff.svg",
    ):
        assert obsolete not in plot_files

    # 2. Validazione Top-15 e Hit@15 monotonicità
    merged = load_and_merge_evaluation_reports(input_jsons)
    for ckpt, entry in merged["models"].items():
        for mk in ("no_rag", "with_rag"):
            ov = (entry["modes"].get(mk) or {}).get("overall") or {}
            assert "top15" in ov and "plausible_top15" in ov
            assert ov["top1"] <= ov["top5"] <= ov["top10"] <= ov["top15"] <= ov["top20"], f"{ckpt} {mk}"
            assert ov["plausible_top1"] <= ov["plausible_top5"] <= ov["plausible_top10"] <= ov["plausible_top15"] <= ov["plausible_top20"]

    ret_data = json.loads(ret_json.read_text(encoding="utf-8"))
    for cfg_name, cfg_val in (ret_data.get("configs") or {}).items():
        ov = cfg_val.get("overall") or {}
        assert "hit@15" in ov, f"Missing hit@15 in {cfg_name}"
        assert ov["hit@1"] <= ov["hit@3"] <= ov["hit@5"] <= ov["hit@10"] <= ov["hit@15"] <= ov["hit@20"]

    # 3. Costi Qwen/Llama > 0 e congruenza esatta con Tabella 11 LaTeX e fig8b
    for open_ckpt in ("Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.3-70B-Instruct"):
        w_ov = merged["models"][open_ckpt]["modes"]["with_rag"]["overall"]
        assert w_ov["total_cost_usd"] > 0.0
        assert w_ov["cost_per_100_cases_usd"] > 0.0

    tex_text = tex_path.read_text(encoding="utf-8")
    tab11_match = re.search(
        r"\\begin\{table\*?\}.*?\\label\{tab:efficiency_cost\}.*?\\end\{table\*?\}",
        tex_text,
        flags=re.DOTALL,
    )
    assert tab11_match is not None
    tab11_text = tab11_match.group(0)
    assert r"\textbf{Cost/100 (USD)}" in tab11_text

    eff_pts = {p["checkpoint"]: p for p in _extract_efficiency_points(merged["models"])}
    for ckpt, entry in merged["models"].items():
        _, disp_label = MODEL_DISPLAY_INFO[ckpt]
        for mk, regime_tok in (("no_rag", "No-RAG"), ("with_rag", "With-RAG")):
            ov = entry["modes"][mk]["overall"]
            tot_str = f"\\${float(ov['total_cost_usd']):.4f}"
            c100_str = f"\\${float(ov['cost_per_100_cases_usd']):.4f}"
            row_re = re.compile(
                re.escape(disp_label)
                + r"\s*&.*?"
                + re.escape(regime_tok)
                + r".*?"
                + re.escape(tot_str)
                + r"\s*&\s*"
                + re.escape(c100_str)
            )
            assert row_re.search(tab11_text), f"Mismatch in Tabella 11 per {ckpt} {mk}: {tot_str} / {c100_str}"
        # Verifica che fig8b usi lo stesso identico Cost/100 della Tabella 11 With-RAG
        w_c100 = float(entry["modes"]["with_rag"]["overall"]["cost_per_100_cases_usd"])
        assert eff_pts[ckpt]["cost_per_100_usd"] == pytest.approx(w_c100, rel=1e-6, abs=1e-6)
