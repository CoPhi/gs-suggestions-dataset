# Valutazione Isolata del Retrieval Ibrido & Ablation Study (0 Chiamate LLM)

- **Casi valutati**: `500` | **Corpus indicizzato**: `20000` passaggi
- **Corpus Ceiling (gold attestato nell'indice)**: `351/500` (`70.20%`)
- **Casi con `gold_parallels` valutabili**: `340`

## 1. Ablation Study: BM25-Only vs Dense-Only vs Hybrid RRF

| Configurazione | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | Hit@10 (%) | Hit@15 (%) | Hit@20 (%) | MRR@20 (%) | nDCG@5 (%) | Cond. Recall@5 (%) | Author/Parallel Hit@5 (%) | Latenza (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25-only (1.0 / 0.0) | 28.40% | 42.00% | **46.00%** | 53.20% | 55.80% | 58.60% | 36.92% | 27.34% | 65.53% | 28.82% | 58.5 |
| Dense-only (0.0 / 1.0) | 13.00% | 19.20% | **22.40%** | 27.00% | 30.20% | 32.00% | 17.52% | 11.38% | 31.91% | 15.59% | 73.8 |
| **Hybrid RRF (0.55 / 0.45)** | 19.60% | 34.00% | **42.20%** | 51.80% | 55.80% | 57.20% | 29.21% | 20.14% | 60.11% | 25.88% | 80.8 |

## 2. Significatività McNemar Esatta su Hit@5

| Confronto | Both Right | Hybrid Helped ($b$) | Hybrid Hurt ($c$) | Net Gain | McNemar $p$ | Sig. |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `hybrid_rrf_vs_bm25_only_hit5` | 188 | 23 | 42 | -19 | 0.024812 | `*` |
| `hybrid_rrf_vs_dense_only_hit5` | 97 | 114 | 15 | +99 | 0.000000 | `***` |

## 3. Breakdown Hybrid RRF per Difficoltà e Struttura

| Segmento | Valore | Casi | Hit@1 (%) | Hit@5 (%) | Hit@20 (%) | MRR@20 (%) | nDCG@5 (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Difficoltà | `1` | 173 | 28.32% | **53.76%** | 75.72% | 40.07% | 26.88% |
| Difficoltà | `2` | 186 | 22.58% | **51.08%** | 67.74% | 34.19% | 23.84% |
| Difficoltà | `3` | 141 | 4.96% | **16.31%** | 20.57% | 9.31% | 6.99% |
| Struttura | `single_word` | 361 | 25.21% | **52.08%** | 71.19% | 36.82% | 25.17% |
| Struttura | `multi_word` | 139 | 5.04% | **16.55%** | 20.86% | 9.44% | 7.09% |
| Papiro | `PHerc. 1004` | 105 | 22.86% | **49.52%** | 66.67% | 34.02% | 23.01% |
| Papiro | `PHerc. 1014` | 21 | 4.76% | **33.33%** | 33.33% | 14.84% | 10.77% |
| Papiro | `PHerc. 1018` | 14 | 0.00% | **28.57%** | 35.71% | 8.77% | 9.44% |
| Papiro | `PHerc. 1020` | 59 | 38.98% | **55.93%** | 69.49% | 46.00% | 31.32% |
| Papiro | `PHerc. 1021` | 115 | 17.39% | **41.74%** | 62.61% | 28.70% | 20.22% |
| Papiro | `PHerc. 1032` | 116 | 18.97% | **43.97%** | 62.07% | 29.83% | 18.99% |
| Papiro | `PHerc. 1390` | 23 | 21.74% | **43.48%** | 43.48% | 30.58% | 24.74% |
| Papiro | `PHerc. 1506` | 43 | 4.65% | **11.63%** | 18.60% | 7.45% | 6.60% |
| Papiro | `PHerc. 164` | 4 | 25.00% | **25.00%** | 25.00% | 25.00% | 17.11% |