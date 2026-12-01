# Valutazione Isolata del Retrieval Ibrido & Ablation Study (0 Chiamate LLM)

- **Casi valutati**: `401` | **Corpus indicizzato**: `20000` passaggi
- **Corpus Ceiling (gold attestato nell'indice)**: `298/401` (`74.31%`)
- **Casi con `gold_parallels` valutabili**: `252`

## 1. Ablation Study: BM25-Only vs Dense-Only vs Hybrid RRF

| Configurazione | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | Hit@10 (%) | Hit@20 (%) | MRR@20 (%) | nDCG@5 (%) | Cond. Recall@5 (%) | Author/Parallel Hit@5 (%) | Latenza (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25-only (1.0 / 0.0) | 27.68% | 42.39% | **48.63%** | 56.86% | 62.59% | 37.12% | 26.85% | 65.44% | 40.08% | 41.2 |
| Dense-only (0.0 / 1.0) | 12.22% | 17.71% | **21.70%** | 26.93% | 32.42% | 16.76% | 10.48% | 29.19% | 28.17% | 127.3 |
| **Hybrid RRF (0.55 / 0.45)** | 20.45% | 33.42% | **42.64%** | 53.87% | 59.60% | 29.78% | 19.99% | 57.38% | 35.32% | 132.0 |

## 2. Significatività McNemar Esatta su Hit@5

| Confronto | Both Right | Hybrid Helped ($b$) | Hybrid Hurt ($c$) | Net Gain | McNemar $p$ | Sig. |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `hybrid_rrf_vs_bm25_only_hit5` | 156 | 15 | 39 | -24 | 0.001496 | `**` |
| `hybrid_rrf_vs_dense_only_hit5` | 74 | 97 | 13 | +84 | 0.000000 | `***` |

## 3. Breakdown Hybrid RRF per Difficoltà e Struttura

| Segmento | Valore | Casi | Hit@1 (%) | Hit@5 (%) | Hit@20 (%) | MRR@20 (%) | nDCG@5 (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Difficoltà | `1` | 165 | 25.45% | **52.73%** | 76.97% | 37.22% | 24.32% |
| Difficoltà | `2` | 154 | 21.43% | **42.86%** | 59.09% | 30.66% | 21.07% |
| Difficoltà | `3` | 82 | 8.54% | **21.95%** | 25.61% | 13.14% | 9.27% |
| Struttura | `single_word` | 323 | 23.53% | **48.61%** | 68.73% | 34.22% | 22.93% |
| Struttura | `multi_word` | 78 | 7.69% | **17.95%** | 21.79% | 11.37% | 7.82% |
| Papiro | `PHerc. 1004` | 145 | 17.93% | **39.31%** | 59.31% | 27.22% | 17.56% |
| Papiro | `PHerc. 1018` | 19 | 5.26% | **26.32%** | 42.11% | 12.39% | 12.22% |
| Papiro | `PHerc. 1020` | 77 | 27.27% | **50.65%** | 61.04% | 36.52% | 25.00% |
| Papiro | `PHerc. 1021` | 4 | 0.00% | **25.00%** | 75.00% | 14.24% | 7.89% |
| Papiro | `PHerc. 1032` | 156 | 21.79% | **44.23%** | 60.90% | 31.35% | 21.05% |