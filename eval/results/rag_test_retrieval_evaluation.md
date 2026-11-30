# Valutazione Isolata del Retrieval Ibrido & Ablation Study (0 Chiamate LLM)

- **Casi valutati**: `250` | **Corpus indicizzato**: `20000` passaggi
- **Corpus Ceiling (gold attestato nell'indice)**: `182/250` (`72.80%`)
- **Casi con `gold_parallels` valutabili**: `140`

## 1. Ablation Study: BM25-Only vs Dense-Only vs Hybrid RRF

| Configurazione | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | Hit@10 (%) | Hit@20 (%) | MRR@20 (%) | nDCG@5 (%) | Cond. Recall@5 (%) | Author/Parallel Hit@5 (%) | Latenza (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25-only (1.0 / 0.0) | 27.20% | 39.20% | **44.40%** | 50.80% | 57.60% | 35.21% | 23.65% | 60.99% | 39.29% | 43.5 |
| Dense-only (0.0 / 1.0) | 12.80% | 20.80% | **24.40%** | 30.00% | 36.40% | 18.53% | 11.44% | 33.52% | 33.57% | 67.0 |
| **Hybrid RRF (0.55 / 0.45)** | 22.00% | 34.80% | **43.20%** | 50.00% | 54.00% | 30.36% | 20.34% | 59.34% | 37.86% | 71.2 |

## 2. Significatività McNemar Esatta su Hit@5

| Confronto | Both Right | Hybrid Helped ($b$) | Hybrid Hurt ($c$) | Net Gain | McNemar $p$ | Sig. |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `hybrid_rrf_vs_bm25_only_hit5` | 97 | 11 | 14 | -3 | 0.690038 | `ns` |
| `hybrid_rrf_vs_dense_only_hit5` | 51 | 57 | 10 | +47 | 0.000000 | `***` |

## 3. Breakdown Hybrid RRF per Difficoltà e Struttura

| Segmento | Valore | Casi | Hit@1 (%) | Hit@5 (%) | Hit@20 (%) | MRR@20 (%) | nDCG@5 (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Difficoltà | `1` | 92 | 29.35% | **55.43%** | 71.74% | 39.34% | 24.97% |
| Difficoltà | `2` | 92 | 22.83% | **43.48%** | 54.35% | 31.76% | 21.85% |
| Difficoltà | `3` | 66 | 10.61% | **25.76%** | 28.79% | 15.90% | 11.77% |
| Struttura | `single_word` | 188 | 26.06% | **50.00%** | 63.30% | 35.70% | 23.64% |
| Struttura | `multi_word` | 62 | 9.68% | **22.58%** | 25.81% | 14.18% | 10.32% |
| Papiro | `PHerc. 1004` | 31 | 12.90% | **38.71%** | 51.61% | 23.84% | 15.92% |
| Papiro | `PHerc. 1018` | 19 | 10.53% | **31.58%** | 47.37% | 17.65% | 14.77% |
| Papiro | `PHerc. 1020` | 74 | 33.78% | **54.05%** | 62.16% | 41.60% | 28.33% |
| Papiro | `PHerc. 1032` | 126 | 19.05% | **39.68%** | 50.79% | 27.29% | 17.57% |