# Valutazione Impatto RAG su `rag-test-dataset.csv`

- **Casi valutati**: `500` (difficoltà: `{'1': 173, '2': 186, '3': 141}`) | **Split**: `test` (`eval/results/rag_test_split_500.json`)
- **Corpus RAG indicizzato**: `20000` passaggi (`top_k=5`)
- **Vincolo lunghezza**: `dots_adaptive` | **Categorie TLG**: `True` | **ICL**: `k=4` (`dense_centered:CNR-ILC/gs-GreBerta`)

## 1. Confronto Comparativo Multi-Modello (No-RAG vs With-RAG / Compiled)

| Modello | Configurazione | Casi | Top-1 Strict (%) | Top-5 Strict (%) | Top-15 Strict (%) | Top-20 Strict (%) | Top-1 Plaus. (%) | Top-5 Plaus. (%) | Char Acc (%) | MRR (%) | Len@1 (%) | Ground@1 (%) | Reason. Align (%) | Fallback (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-72B-Instruct` | No-RAG 0-shot ($k=0$) | 497 | 20.93% | 35.01% | 39.03% | 39.44% | 21.73% | 35.41% | 27.73% | 26.95% | 90.5% | 0.0% | 68.5% | 0.0% |
| `Qwen/Qwen2.5-72B-Instruct` | No-RAG ($k=0$) | 500 | 22.60% | 30.40% | 34.20% | 34.40% | 23.80% | 31.20% | 31.78% | 26.16% | 93.8% | 0.0% | 77.5% | 0.0% |
| `Qwen/Qwen2.5-72B-Instruct` | No-RAG + TLG Lexicon [offline] | 500 | 24.20% | 31.60% | 34.40% | 34.40% | 25.40% | 32.40% | 33.47% | 27.61% | 93.8% | 0.0% | 77.5% | 0.0% |
| `Qwen/Qwen2.5-72B-Instruct` | With-RAG 0-shot ($k=5$) | 500 | 40.40% | 62.00% | 66.00% | 67.20% | 41.40% | 63.00% | 46.90% | 49.46% | 95.6% | 65.4% | 71.2% | 0.0% |
| `Qwen/Qwen2.5-72B-Instruct` | **With-RAG ($k=5$)** | 500 | 39.20% | 59.40% | 63.40% | 64.60% | 40.40% | 60.20% | 47.52% | 47.45% | 96.4% | 63.8% | 78.9% | 0.0% |
| `Qwen/Qwen2.5-72B-Instruct` | *Delta ($\Delta$ RAG)* | 500 | +16.60% (***) | +29.00% (***) | +29.20% | +30.20% | +16.60% (***) | +29.00% (***) | +15.74% | +21.29% | +2.6% | +63.8% | +1.4% | — |
| `meta-llama/Llama-3.3-70B-Instruct` | No-RAG 0-shot ($k=0$) | 498 | 18.47% | 27.91% | 30.32% | 30.32% | 18.88% | 28.31% | 28.48% | 22.55% | 86.3% | 0.0% | 70.8% | 0.0% |
| `meta-llama/Llama-3.3-70B-Instruct` | No-RAG ($k=0$) | 499 | 22.24% | 27.05% | 27.05% | 27.05% | 22.65% | 27.86% | 32.56% | 24.33% | 88.6% | 0.0% | 76.9% | 0.0% |
| `meta-llama/Llama-3.3-70B-Instruct` | No-RAG + TLG Lexicon [offline] | 499 | 22.65% | 27.05% | 27.05% | 27.05% | 23.25% | 27.86% | 32.90% | 24.70% | 88.6% | 0.0% | 76.9% | 0.0% |
| `meta-llama/Llama-3.3-70B-Instruct` | With-RAG 0-shot ($k=5$) | 499 | 42.08% | 59.52% | 62.93% | 64.53% | 43.09% | 60.52% | 49.98% | 49.13% | 96.0% | 69.9% | 71.1% | 0.0% |
| `meta-llama/Llama-3.3-70B-Instruct` | **With-RAG ($k=5$)** | 500 | 38.00% | 58.00% | 61.60% | 63.40% | 39.00% | 58.80% | 46.20% | 46.80% | 94.0% | 65.8% | 78.3% | 0.0% |
| `meta-llama/Llama-3.3-70B-Instruct` | *Delta ($\Delta$ RAG)* | 499 | +15.76% (***) | +30.95% (***) | +34.55% | +36.35% | +16.35% (***) | +30.94% (***) | +13.64% | +22.47% | +5.4% | +65.8% | +1.4% | — |

## 2. Breakdown per Difficoltà (`1`, `2`, `3`)

| Modello | Diff. | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | With-RAG Plaus. Top-5 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-72B-Instruct` | 1 | 173 | 42.77% | **65.90%** | — | +23.13% | **86.71%** | — | 86.71% |
| `Qwen/Qwen2.5-72B-Instruct` | 2 | 186 | 20.97% | **37.10%** | — | +16.13% | **67.20%** | — | 68.82% |
| `Qwen/Qwen2.5-72B-Instruct` | 3 | 141 | 0.00% | **9.22%** | — | +9.22% | **15.60%** | — | 16.31% |
| `meta-llama/Llama-3.3-70B-Instruct` | 1 | 173 | 42.77% | **64.16%** | — | +21.39% | **84.97%** | — | 84.97% |
| `meta-llama/Llama-3.3-70B-Instruct` | 2 | 186 | 20.00% | **35.48%** | — | +15.48% | **65.05%** | — | 66.67% |
| `meta-llama/Llama-3.3-70B-Instruct` | 3 | 141 | 0.00% | **9.22%** | — | +9.22% | **15.60%** | — | 16.31% |

## 3. Breakdown Single-Word vs Multi-Word

| Modello | Struttura | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 | With-RAG Char Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-72B-Instruct` | `single_word` | 361 | 31.30% | **50.69%** | — | 76.18% | 55.47% |
| `Qwen/Qwen2.5-72B-Instruct` | `multi_word` | 139 | 0.00% | **9.35%** | — | 15.83% | 26.88% |
| `meta-llama/Llama-3.3-70B-Instruct` | `single_word` | 361 | 30.83% | **49.03%** | — | 74.24% | 54.74% |
| `meta-llama/Llama-3.3-70B-Instruct` | `multi_word` | 139 | 0.00% | **9.35%** | — | 15.83% | 24.00% |

## 4. Breakdown per Papiro e Copertura nel Corpus RAG

| Modello | Papiro | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-72B-Instruct` | **PHerc. 1004** | 105 | 25.71% | **46.67%** | — | 65.71% |
| `Qwen/Qwen2.5-72B-Instruct` | **PHerc. 1014** | 21 | 4.76% | **19.05%** | — | 28.57% |
| `Qwen/Qwen2.5-72B-Instruct` | **PHerc. 1018** | 14 | 0.00% | **7.14%** | — | 35.71% |
| `Qwen/Qwen2.5-72B-Instruct` | **PHerc. 1020** | 59 | 33.90% | **59.32%** | — | 79.66% |
| `Qwen/Qwen2.5-72B-Instruct` | **PHerc. 1021** | 115 | 26.96% | **39.13%** | — | 67.83% |
| `Qwen/Qwen2.5-72B-Instruct` | **PHerc. 1032** | 116 | 25.00% | **41.38%** | — | 62.07% |
| `Qwen/Qwen2.5-72B-Instruct` | **PHerc. 1390** | 23 | 17.39% | **34.78%** | — | 52.17% |
| `Qwen/Qwen2.5-72B-Instruct` | **PHerc. 1506** | 43 | 0.00% | **11.63%** | — | 16.28% |
| `Qwen/Qwen2.5-72B-Instruct` | **PHerc. 164** | 4 | 25.00% | **25.00%** | — | 25.00% |
| `meta-llama/Llama-3.3-70B-Instruct` | **PHerc. 1004** | 105 | 22.12% | **42.86%** | — | 62.86% |
| `meta-llama/Llama-3.3-70B-Instruct` | **PHerc. 1014** | 21 | 9.52% | **23.81%** | — | 28.57% |
| `meta-llama/Llama-3.3-70B-Instruct` | **PHerc. 1018** | 14 | 7.14% | **35.71%** | — | 42.86% |
| `meta-llama/Llama-3.3-70B-Instruct` | **PHerc. 1020** | 59 | 35.59% | **59.32%** | — | 79.66% |
| `meta-llama/Llama-3.3-70B-Instruct` | **PHerc. 1021** | 115 | 26.09% | **37.39%** | — | 64.35% |
| `meta-llama/Llama-3.3-70B-Instruct` | **PHerc. 1032** | 116 | 24.14% | **38.79%** | — | 62.07% |
| `meta-llama/Llama-3.3-70B-Instruct` | **PHerc. 1390** | 23 | 26.09% | **34.78%** | — | 52.17% |
| `meta-llama/Llama-3.3-70B-Instruct` | **PHerc. 1506** | 43 | 0.00% | **6.98%** | — | 13.95% |
| `meta-llama/Llama-3.3-70B-Instruct` | **PHerc. 164** | 4 | 0.00% | **25.00%** | — | 25.00% |

### Copertura Lessicale del Gold nel Corpus (`Attested` vs `Unattested`)

| Modello | Copertura Gold | Sottoinsieme | Casi | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | With-RAG Top-5 |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-72B-Instruct` | 58.8% | Attestato nel Corpus | 294 | 34.69% | **56.12%** | +21.43% | 86.39% |
| `Qwen/Qwen2.5-72B-Instruct` | 58.8% | Non Attestato | 206 | 5.34% | **15.05%** | +9.71% | 20.87% |
| `meta-llama/Llama-3.3-70B-Instruct` | 58.8% | Attestato nel Corpus | 294 | 33.11% | **56.12%** | +23.01% | 85.71% |
| `meta-llama/Llama-3.3-70B-Instruct` | 58.8% | Non Attestato | 206 | 6.80% | **12.14%** | +5.34% | 18.45% |

## 5. Attribuzione Retrieval × Generazione (3 Fasce Disgiunte)

| Modello | Fascia Retrieval | Casi | Quota (%) | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | No-RAG Top-5 | With-RAG Top-5 | $\Delta$ Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-72B-Instruct` | Gold in Top-5 Passages | 210 | 42.0% | 40.48% | **69.05%** | +28.57% | 50.48% | **94.76%** | +44.28% |
| `Qwen/Qwen2.5-72B-Instruct` | Solo Indice Globale (Mancato in Top-K) | 84 | 16.8% | 20.24% | **23.81%** | +3.57% | 30.95% | **65.48%** | +34.53% |
| `Qwen/Qwen2.5-72B-Instruct` | Non Attestato nel Corpus | 206 | 41.2% | 5.34% | **15.05%** | +9.71% | 9.71% | **20.87%** | +11.16% |
| `meta-llama/Llama-3.3-70B-Instruct` | Gold in Top-5 Passages | 210 | 42.0% | 38.76% | **71.90%** | +33.14% | 46.89% | **94.29%** | +47.40% |
| `meta-llama/Llama-3.3-70B-Instruct` | Solo Indice Globale (Mancato in Top-K) | 84 | 16.8% | 19.05% | **16.67%** | -2.38% | 25.00% | **64.29%** | +39.29% |
| `meta-llama/Llama-3.3-70B-Instruct` | Non Attestato nel Corpus | 206 | 41.2% | 6.80% | **12.14%** | +5.34% | 7.77% | **18.45%** | +10.68% |

## 6. Analisi Statistica Accoppiata (Helped/Hurt, McNemar Esatto + Holm-Bonferroni & Bootstrap CI 95%)

| Modello | Confronto | Metrica | Casi | Both Right | Helped ($b$) | Hurt ($c$) | Both Wrong | $\Delta$ [CI 95%] | McNemar $p$ | $p_{\text{Holm}}$ | Sig. |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `Qwen/Qwen2.5-72B-Instruct` | No-RAG vs With-RAG | Top-1 Strict | 500 | 101 | 95 | 12 | 292 | +16.60% [+13.00, +20.40] | 0.000000 | 0.000000 | `***` |
| `Qwen/Qwen2.5-72B-Instruct` | No-RAG vs With-RAG | Top-5 Strict | 500 | 144 | 153 | 8 | 195 | +29.00% [+24.80, +33.20] | 0.000000 | 0.000000 | `***` |
| `Qwen/Qwen2.5-72B-Instruct` | No-RAG vs With-RAG | Top-5 Plaus. | 500 | 149 | 152 | 7 | 192 | +29.00% [+24.80, +33.20] | 0.000000 | 0.000000 | `***` |
| `Qwen/Qwen2.5-72B-Instruct` | No-RAG vs +TLG Lexicon | Top-1 Strict | 500 | 113 | 8 | 0 | 379 | +1.60% [+0.60, +2.80] | 0.007813 | — | `**` |
| `Qwen/Qwen2.5-72B-Instruct` | No-RAG vs +TLG Lexicon | Top-5 Strict | 500 | 152 | 6 | 0 | 342 | +1.20% [+0.40, +2.20] | 0.031250 | — | `*` |
| `Qwen/Qwen2.5-72B-Instruct` | No-RAG vs +TLG Lexicon | Top-5 Plaus. | 500 | 156 | 6 | 0 | 338 | +1.20% [+0.40, +2.20] | 0.031250 | — | `*` |
| `Qwen/Qwen2.5-72B-Instruct` | +TLG Lexicon vs With-RAG | Top-1 Strict | 500 | 106 | 90 | 15 | 289 | +15.00% [+11.20, +19.00] | 0.000000 | — | `***` |
| `Qwen/Qwen2.5-72B-Instruct` | +TLG Lexicon vs With-RAG | Top-5 Strict | 500 | 147 | 150 | 11 | 192 | +27.80% [+23.60, +32.00] | 0.000000 | — | `***` |
| `Qwen/Qwen2.5-72B-Instruct` | +TLG Lexicon vs With-RAG | Top-5 Plaus. | 500 | 152 | 149 | 10 | 189 | +27.80% [+23.60, +32.00] | 0.000000 | — | `***` |
| `Qwen/Qwen2.5-72B-Instruct` | 0-shot: No-RAG vs With-RAG | Top-1 Strict | 497 | 78 | 122 | 26 | 271 | +19.32% [+14.49, +23.94] | 0.000000 | — | `***` |
| `Qwen/Qwen2.5-72B-Instruct` | 0-shot: No-RAG vs With-RAG | Top-5 Strict | 497 | 165 | 142 | 9 | 181 | +26.76% [+22.33, +30.78] | 0.000000 | — | `***` |
| `Qwen/Qwen2.5-72B-Instruct` | 0-shot: No-RAG vs With-RAG | Top-5 Plaus. | 497 | 167 | 145 | 9 | 176 | +27.36% [+22.94, +31.59] | 0.000000 | — | `***` |
| `meta-llama/Llama-3.3-70B-Instruct` | No-RAG vs With-RAG | Top-1 Strict | 499 | 83 | 106 | 28 | 282 | +15.63% [+11.42, +20.04] | 0.000000 | 0.000000 | `***` |
| `meta-llama/Llama-3.3-70B-Instruct` | No-RAG vs With-RAG | Top-5 Strict | 499 | 122 | 167 | 13 | 197 | +30.86% [+26.25, +35.27] | 0.000000 | 0.000000 | `***` |
| `meta-llama/Llama-3.3-70B-Instruct` | No-RAG vs With-RAG | Top-5 Plaus. | 499 | 126 | 167 | 13 | 193 | +30.86% [+26.45, +35.47] | 0.000000 | 0.000000 | `***` |
| `meta-llama/Llama-3.3-70B-Instruct` | No-RAG vs +TLG Lexicon | Top-1 Strict | 499 | 111 | 2 | 0 | 386 | +0.40% [+0.00, +1.00] | 0.500000 | — | `ns` |
| `meta-llama/Llama-3.3-70B-Instruct` | No-RAG vs +TLG Lexicon | Top-5 Strict | 499 | 135 | 0 | 0 | 364 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `meta-llama/Llama-3.3-70B-Instruct` | No-RAG vs +TLG Lexicon | Top-5 Plaus. | 499 | 139 | 0 | 0 | 360 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `meta-llama/Llama-3.3-70B-Instruct` | +TLG Lexicon vs With-RAG | Top-1 Strict | 499 | 85 | 104 | 28 | 282 | +15.23% [+11.02, +19.64] | 0.000000 | — | `***` |
| `meta-llama/Llama-3.3-70B-Instruct` | +TLG Lexicon vs With-RAG | Top-5 Strict | 499 | 122 | 167 | 13 | 197 | +30.86% [+26.25, +35.27] | 0.000000 | — | `***` |
| `meta-llama/Llama-3.3-70B-Instruct` | +TLG Lexicon vs With-RAG | Top-5 Plaus. | 499 | 126 | 167 | 13 | 193 | +30.86% [+26.45, +35.47] | 0.000000 | — | `***` |
| `meta-llama/Llama-3.3-70B-Instruct` | 0-shot: No-RAG vs With-RAG | Top-1 Strict | 497 | 77 | 131 | 14 | 275 | +23.54% [+19.32, +27.77] | 0.000000 | — | `***` |
| `meta-llama/Llama-3.3-70B-Instruct` | 0-shot: No-RAG vs With-RAG | Top-5 Strict | 497 | 127 | 168 | 11 | 191 | +31.59% [+27.16, +35.81] | 0.000000 | — | `***` |
| `meta-llama/Llama-3.3-70B-Instruct` | 0-shot: No-RAG vs With-RAG | Top-5 Plaus. | 497 | 129 | 171 | 11 | 186 | +32.19% [+27.77, +36.62] | 0.000000 | — | `***` |

## 7. Breakdown per Categoria/Tag di Ragionamento (`by_motivation`)

| Modello | Tag Ragionamento | Casi | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | Reason. Align Base (%) | Reason. Align Comp (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-72B-Instruct` | `spazio` | 492 | 39.02% | — | — | 59.15% | — | 78.9% | — |
| `Qwen/Qwen2.5-72B-Instruct` | `grammatica` | 429 | 35.90% | — | — | 56.64% | — | 79.5% | — |
| `Qwen/Qwen2.5-72B-Instruct` | `sintassi` | 437 | 35.24% | — | — | 56.29% | — | 79.5% | — |
| `Qwen/Qwen2.5-72B-Instruct` | `paleografia` | 163 | 46.01% | — | — | 64.42% | — | 78.7% | — |
| `Qwen/Qwen2.5-72B-Instruct` | `attestazioni` | 338 | 36.09% | — | — | 55.03% | — | 79.4% | — |
| `Qwen/Qwen2.5-72B-Instruct` | `contesto` | 155 | 32.26% | — | — | 50.32% | — | 79.2% | — |
| `meta-llama/Llama-3.3-70B-Instruct` | `spazio` | 492 | 38.01% | — | — | 57.72% | — | 78.3% | — |
| `meta-llama/Llama-3.3-70B-Instruct` | `grammatica` | 429 | 34.27% | — | — | 55.01% | — | 79.0% | — |
| `meta-llama/Llama-3.3-70B-Instruct` | `sintassi` | 437 | 34.10% | — | — | 54.69% | — | 78.9% | — |
| `meta-llama/Llama-3.3-70B-Instruct` | `paleografia` | 163 | 47.85% | — | — | 63.19% | — | 78.3% | — |
| `meta-llama/Llama-3.3-70B-Instruct` | `attestazioni` | 338 | 33.43% | — | — | 52.96% | — | 78.7% | — |
| `meta-llama/Llama-3.3-70B-Instruct` | `contesto` | 155 | 29.03% | — | — | 47.10% | — | 78.1% | — |

## 8. Efficienza, Token e Costi API

| Modello | Configurazione | Completati | Latenza Media (ms) | Input Token | Output Token | Costo Totale (USD) | Costo / 100 Casi (USD) | Cache Hit (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-72B-Instruct` | No-RAG 0-shot ($k=0$) | 497 | 49179.6 | 1,548,392 | 935,739 | $0.9317 | $0.1875 | 0.0% |
| `Qwen/Qwen2.5-72B-Instruct` | No-RAG ($k=0$) | 500 | 73383.8 | 3,350,594 | 866,170 | $1.5527 | $0.3105 | 0.0% |
| `Qwen/Qwen2.5-72B-Instruct` | With-RAG 0-shot ($k=5$) | 500 | 55445.4 | 2,875,624 | 1,000,962 | $1.4356 | $0.2871 | 0.0% |
| `Qwen/Qwen2.5-72B-Instruct` | **With-RAG ($k=5$)** | 500 | 88151.2 | 8,327,728 | 687,798 | $3.2731 | $0.6546 | 0.0% |
| `meta-llama/Llama-3.3-70B-Instruct` | No-RAG 0-shot ($k=0$) | 498 | 22597.7 | 1,598,726 | 739,009 | $1.5271 | $0.3066 | 0.1% |
| `meta-llama/Llama-3.3-70B-Instruct` | No-RAG ($k=0$) | 499 | 13206.0 | 3,220,446 | 533,042 | $2.3212 | $0.4652 | 0.0% |
| `meta-llama/Llama-3.3-70B-Instruct` | With-RAG 0-shot ($k=5$) | 499 | 19932.7 | 2,363,686 | 720,510 | $1.9638 | $0.3935 | 0.5% |
| `meta-llama/Llama-3.3-70B-Instruct` | **With-RAG ($k=5$)** | 500 | 16656.8 | 6,615,330 | 545,883 | $4.3343 | $0.8669 | 0.0% |

## 9. Scomposizione Lessico Statico vs Retrieval Contestuale (`No-RAG → +TLG Lexicon → +Full RAG`)

| Modello | Pure No-RAG Top-1 | +TLG Lexicon Top-1 | Full RAG Top-1 | $\Delta$ Lexicon (Top-1) | $\Delta$ Context RAG (Top-1) | Pure No-RAG Top-5 | +TLG Lexicon Top-5 | Full RAG Top-5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-72B-Instruct` | 22.60% | 24.20% | **39.20%** | +1.60% | +15.00% | 30.40% | 31.60% | **59.40%** |
| `meta-llama/Llama-3.3-70B-Instruct` | 22.24% | 22.65% | **38.00%** | +0.41% | +15.35% | 27.05% | 27.05% | **58.00%** |

## 10. Ablation Fattoriale 2×2 (`{Zero-Shot, ICL} × {No-RAG, With-RAG}`)

| Modello | 0-shot No-RAG Top-1 | 0-shot With-RAG Top-1 | $\Delta\text{RAG}_{0\text{-shot}}$ | ICL No-RAG Top-1 | ICL With-RAG Top-1 | $\Delta\text{RAG}_{\text{ICL}}$ | $\Delta\text{ICL}_{\text{No-RAG}}$ | $\Delta\text{ICL}_{\text{With-RAG}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-72B-Instruct` | 20.93% | 40.40% | +19.47% | 22.60% | **39.20%** | +16.60% | +1.67% | -1.20% |
| `meta-llama/Llama-3.3-70B-Instruct` | 18.47% | 42.08% | +23.61% | 22.24% | **38.00%** | +15.76% | +3.77% | -4.08% |