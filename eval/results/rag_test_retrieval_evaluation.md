# Valutazione Isolata del Retrieval Ibrido & Ablation Study (0 Chiamate LLM)

- **Casi valutati**: `250` | **Corpus indicizzato**: `20000` passaggi
- **Corpus Ceiling (gold attestato nell'indice)**: `182/250` (`72.80%`)
- **Casi con `gold_parallels` valutabili**: `140`

## 1. Ablation Study: BM25-Only vs Dense-Only vs Hybrid RRF

| Configurazione | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | Hit@10 (%) | Hit@20 (%) | MRR@20 (%) | nDCG@5 (%) | Cond. Recall@5 (%) | Author/Parallel Hit@5 (%) | Latenza (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25-only (1.0 / 0.0) | 25.60% | 37.20% | **41.60%** | 48.80% | 55.60% | 33.31% | 22.04% | 57.14% | 41.43% | 32.0 |
| Dense-only (0.0 / 1.0) | 12.40% | 20.40% | **22.80%** | 28.00% | 34.40% | 17.54% | 10.44% | 31.32% | 29.29% | 41.5 |
| **Hybrid RRF (0.55 / 0.45)** | 20.80% | 33.60% | **39.60%** | 47.20% | 52.40% | 28.99% | 19.86% | 54.40% | 37.86% | 59.2 |

## 2. Significatività McNemar Esatta su Hit@5

| Confronto | Both Right | Hybrid Helped ($b$) | Hybrid Hurt ($c$) | Net Gain | McNemar $p$ | Sig. |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `hybrid_rrf_vs_bm25_only_hit5` | 89 | 10 | 15 | -5 | 0.424356 | `ns` |
| `hybrid_rrf_vs_dense_only_hit5` | 51 | 48 | 6 | +42 | 0.000000 | `***` |

## 3. Breakdown Hybrid RRF per Difficoltà e Struttura

| Segmento | Valore | Casi | Hit@1 (%) | Hit@5 (%) | Hit@20 (%) | MRR@20 (%) | nDCG@5 (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Difficoltà | `1` | 92 | 27.17% | **52.17%** | 71.74% | 38.38% | 25.83% |
| Difficoltà | `2` | 92 | 22.83% | **42.39%** | 53.26% | 31.50% | 22.41% |
| Difficoltà | `3` | 66 | 9.09% | **18.18%** | 24.24% | 12.41% | 7.98% |
| Struttura | `single_word` | 188 | 25.00% | **47.87%** | 62.77% | 35.13% | 24.34% |
| Struttura | `multi_word` | 62 | 8.06% | **14.52%** | 20.97% | 10.39% | 6.27% |
| Papiro | `PHerc. 1004` | 31 | 12.90% | **32.26%** | 48.39% | 21.86% | 14.04% |
| Papiro | `PHerc. 1018` | 19 | 10.53% | **26.32%** | 42.11% | 15.99% | 12.83% |
| Papiro | `PHerc. 1020` | 74 | 31.08% | **50.00%** | 62.16% | 39.85% | 28.02% |
| Papiro | `PHerc. 1032` | 126 | 18.25% | **37.30%** | 49.21% | 26.33% | 17.56% |