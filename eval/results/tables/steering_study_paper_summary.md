# Publication-Ready Tables & Figures Summary — Frontier Steering Study ($N=150$)

- **Frontier Model**: `anthropic/claude-opus-5-5` (`reasoning_effort=none`, adaptive thinking active)
- **Stratified Test Subset**: `N=150` (50 Diff. 1 / 50 Diff. 2 / 50 Diff. 3; 49 multi-word; 0/0/0 leakage vs. train)
- **Regime**: `With-RAG` $k=5$ (`dots_adaptive`, `<cla>`), $k$-NN encoder `dense_centered:CNR-ILC/gs-GreBerta` ($m=4$), Total Eval Cost `$44.7004`

## Table S1 — Overall Performance, Refusal Resilience & Cost Efficiency

| Arm | Completed | Top-1 (Compl.) | Top-1 (ITT-150) | Top-5 (Compl.) | Top-5 (ITT-150) | Plaus.@1 | MRR | 1-CER | Reason. Align | Cost/100 | Total Cost |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Unsteered 0-shot** | 140/150 | 72.14% | 67.33% | 82.86% | 77.33% | 73.57% | 76.49% | 78.49% | **82.5%** | $5.74 | $8.04 |
| **k-NN ICL CoT (m=4)** | 144/150 | 72.92% | 70.00% | 84.03% | 80.67% | 73.61% | 77.20% | 78.98% | **91.2%** | $10.60 | $15.26 |
| **DSPy GEPA + k-NN (m=4)** | 150/150 | 70.00% | 70.00% | 82.67% | 82.67% | 72.00% | 75.75% | 77.51% | **97.5%** | $14.27 | $21.40 |

## Table S2 — Paired Statistical Tests (McNemar Exact, Wilcoxon & Holm–Bonferroni)

| Contrast | Metric (Test) | $N_{\text{paired}}$ | Helped ($b$) | Hurt ($c$) | $\Delta$ [95% CI] | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig. |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| 0-shot → k-NN ICL | Top-1 Strict (McNemar) | 138 | 5 | 3 | +1.45% [-2.90, +5.80] | 0.726562 | 1.000000 | `ns` |
| 0-shot → k-NN ICL | Top-5 Strict (McNemar) | 138 | 4 | 2 | +1.45% [-2.17, +5.07] | 0.687500 | 1.000000 | `ns` |
| 0-shot → k-NN ICL | Top-1 Plausible (McNemar) | 138 | 5 | 4 | +0.72% [-3.62, +5.07] | 1.000000 | 1.000000 | `ns` |
| 0-shot → k-NN ICL | Reasoning Alignment (Wilcoxon) | 138 | — | — | **+8.56%** [+7.02, +10.18] | 0.000000 | 0.000000 | `***` |
| 0-shot → DSPy GEPA | Top-1 Strict (McNemar) | 140 | 4 | 3 | +0.71% [-2.86, +4.29] | 1.000000 | 1.000000 | `ns` |
| 0-shot → DSPy GEPA | Top-5 Strict (McNemar) | 140 | 5 | 2 | +2.14% [-1.43, +5.73] | 0.453125 | 1.000000 | `ns` |
| 0-shot → DSPy GEPA | Top-1 Plausible (McNemar) | 140 | 4 | 3 | +0.71% [-2.86, +4.29] | 1.000000 | 1.000000 | `ns` |
| 0-shot → DSPy GEPA | Reasoning Alignment (Wilcoxon) | 140 | — | — | **+14.88%** [+13.56, +16.35] | 0.000000 | 0.000000 | `***` |
| k-NN ICL → DSPy GEPA | Top-1 Strict (McNemar) | 144 | 3 | 5 | -1.39% [-5.56, +2.08] | 0.726562 | 1.000000 | `ns` |
| k-NN ICL → DSPy GEPA | Top-5 Strict (McNemar) | 144 | 3 | 2 | +0.69% [-2.78, +3.47] | 1.000000 | 1.000000 | `ns` |
| k-NN ICL → DSPy GEPA | Top-1 Plausible (McNemar) | 144 | 4 | 4 | +0.00% [-4.17, +4.17] | 1.000000 | 1.000000 | `ns` |
| k-NN ICL → DSPy GEPA | Reasoning Alignment (Wilcoxon) | 144 | — | — | **+6.24%** [+5.48, +7.08] | 0.000000 | 0.000000 | `***` |

## Table S3 — Coverage Across the 7 Reasoning Dimensions + Selection Motivation

| Dimension | Unsteered 0-shot | k-NN ICL CoT (m=4) | DSPy GEPA + k-NN (m=4) | $\Delta$ (GEPA − 0-shot) |
| :--- | ---: | ---: | ---: | ---: |
| Gap Space & Length (`spazio`) | 80.6% | 95.6% | 100.0% | +19.4 pp |
| Paleography & Traces (`paleografia`) | 54.1% | 84.7% | 93.2% | +39.1 pp |
| Grammar & Morphology (`grammatica`) | 85.4% | 98.3% | 100.0% | +14.6 pp |
| Syntax & Regimen (`sintassi`) | 49.1% | 83.6% | 100.0% | +50.9 pp |
| Attestations & Parallels (`attestazioni`) | 80.9% | 89.3% | 100.0% | +19.1 pp |
| Micro/Macro Context (`contesto`) | 70.1% | 87.4% | 86.8% | +16.7 pp |
| Plausible Alternatives (`alternative`) | 50.1% | 66.7% | 73.7% | +23.6 pp |
| Selection Motivation (`motivazione`) | 8.3% | 13.6% | 100.0% | +91.7 pp |

## Table S4 — Stratified Breakdown (Difficulty 1–3 & Gap Structure)

| Stratum | Arm | Completed | Top-1 Strict | Top-5 Strict | MRR | Reason. Align |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Difficulty 1 (Easy) | Unsteered 0-shot | 50 | 92.00% | 98.00% | 94.50% | 78.7% |
| Difficulty 1 (Easy) | k-NN ICL CoT (m=4) | 50 | 92.00% | 98.00% | 94.07% | 90.8% |
| Difficulty 1 (Easy) | DSPy GEPA + k-NN (m=4) | 50 | 92.00% | 98.00% | 94.67% | 96.8% |
| Difficulty 2 (Medium) | Unsteered 0-shot | 48 | 79.17% | 89.58% | 82.87% | 83.5% |
| Difficulty 2 (Medium) | k-NN ICL CoT (m=4) | 50 | 78.00% | 86.00% | 81.69% | 91.1% |
| Difficulty 2 (Medium) | DSPy GEPA + k-NN (m=4) | 50 | 76.00% | 88.00% | 81.92% | 97.7% |
| Difficulty 3 (Hard) | Unsteered 0-shot | 42 | 40.48% | 57.14% | 47.76% | 85.9% |
| Difficulty 3 (Hard) | k-NN ICL CoT (m=4) | 44 | 45.45% | 65.91% | 52.95% | 91.6% |
| Difficulty 3 (Hard) | DSPy GEPA + k-NN (m=4) | 50 | 42.00% | 62.00% | 50.67% | 98.0% |
| Single-word gap | Unsteered 0-shot | 99 | 84.85% | 92.93% | 87.91% | 80.9% |
| Single-word gap | k-NN ICL CoT (m=4) | 101 | 84.16% | 91.09% | 87.01% | 91.0% |
| Single-word gap | DSPy GEPA + k-NN (m=4) | 101 | 83.17% | 92.08% | 87.42% | 97.3% |
| Multi-word gap | Unsteered 0-shot | 41 | 41.46% | 58.54% | 48.93% | 86.3% |
| Multi-word gap | k-NN ICL CoT (m=4) | 43 | 46.51% | 67.44% | 54.18% | 91.6% |
| Multi-word gap | DSPy GEPA + k-NN (m=4) | 49 | 42.86% | 63.27% | 51.70% | 98.0% |

## Ready-to-Use Paper Figures (`eval/results/plots/steering_study/`)

1. **`figS1_steering_overview.{png,svg}`** — *Figure S1*: Controlled 3-arm comparison on Claude-5.5-Opus ($N=150$): (a) Completed-case vs. Intent-to-Treat (ITT-150) accuracy, MRR, and visible reasoning alignment; (b) Request completion vs. persistent Anthropic `reasoning_extraction` false-positive refusals (`10 → 6 → 0`).
2. **`figS2_reasoning_dimensions_profile.{png,svg}`** — *Figure S2*: Progression across the 7 philological reasoning dimensions of `rag-test-dataset.csv` and explicit selection motivation from Unsteered 0-shot to $k$-NN ICL CoT and DSPy GEPA + $k$-NN.
3. **`figS3_paired_effects_forest.{png,svg}`** — *Figure S3*: Paired treatment effects ($\Delta$ and 2,000-resample Bootstrap 95% CIs) across all three experimental contrasts with Holm–Bonferroni adjusted significance.
4. **`figS4_difficulty_and_structure.{png,svg}`** — *Figure S4*: Stratified Top-1 Strict (bars) and Top-5 Strict (diamonds) performance by papyrological difficulty level (1–3) and gap structure (single-word vs. multi-word).
5. **`figS5_topk_and_cost_tradeoff.{png,svg}`** — *Figure S5*: (a) Top-$K$ Strict (solid) and Plausible Top-$K$ (dashed) rank-recovery curves ($K \in \{1, 5, 10, 15, 20\}$); (b) API cost per 100 cases vs. Reasoning Alignment and ITT-150 Top-5 accuracy trade-off.
