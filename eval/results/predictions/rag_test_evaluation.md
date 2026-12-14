# Valutazione Impatto RAG su `rag-test-dataset.csv`

- **Casi valutati**: `500` (difficoltà: `{'1': 173, '2': 186, '3': 141}`) | **Split**: `test` (`eval/results/rag_test_split_500.json`)
- **Corpus RAG indicizzato**: `20000` passaggi (`top_k=5`)
- **Vincolo lunghezza**: `dots_adaptive` | **Categorie TLG**: `True` | **ICL**: `k=4` (`char_3gram`)

## 1. Confronto Comparativo Multi-Modello (No-RAG vs With-RAG / Compiled)

| Modello | Configurazione | Casi | Top-1 Strict (%) | Top-5 Strict (%) | Top-15 Strict (%) | Top-20 Strict (%) | Top-1 Plaus. (%) | Top-5 Plaus. (%) | Char Acc (%) | MRR (%) | Len@1 (%) | Ground@1 (%) | Reason. Align (%) | Fallback (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | No-RAG ($k=0$) | 500 | 17.40% | 33.60% | 44.20% | 45.80% | 17.80% | 34.60% | 14.74% | 24.92% | 94.0% | 0.0% | 47.8% | 0.0% |
| `CNR-ILC/gs-GreBerta` | No-RAG + TLG Lexicon [offline] | 500 | 24.60% | 37.20% | 46.00% | 47.00% | 25.20% | 38.40% | 22.69% | 30.22% | 94.0% | 0.0% | 47.8% | 0.0% |
| `CNR-ILC/gs-GreBerta` | **With-RAG ($k=5$)** | 500 | 44.40% | 65.40% | 70.20% | 70.60% | 46.00% | 66.60% | 49.27% | 53.08% | 97.2% | 68.0% | 52.6% | 0.0% |
| `CNR-ILC/gs-GreBerta` | *Delta ($\Delta$ RAG)* | 500 | +27.00% (***) | +31.80% (***) | +26.00% | +24.80% | +28.20% (***) | +32.00% (***) | +34.53% | +28.16% | +3.2% | +68.0% | +4.8% | — |
| `CNR-ILC/gs-aristoBERTo` | No-RAG ($k=0$) | 500 | 7.00% | 17.40% | 28.80% | 30.40% | 7.40% | 18.20% | 5.95% | 12.07% | 97.6% | 0.0% | 47.9% | 0.0% |
| `CNR-ILC/gs-aristoBERTo` | No-RAG + TLG Lexicon [offline] | 500 | 11.60% | 20.20% | 30.20% | 30.40% | 12.00% | 21.20% | 11.57% | 16.01% | 97.6% | 0.0% | 47.9% | 0.0% |
| `CNR-ILC/gs-aristoBERTo` | **With-RAG ($k=5$)** | 500 | 40.40% | 60.60% | 66.40% | 67.40% | 41.60% | 62.20% | 45.64% | 48.50% | 98.6% | 69.6% | 52.9% | 0.0% |
| `CNR-ILC/gs-aristoBERTo` | *Delta ($\Delta$ RAG)* | 500 | +33.40% (***) | +43.20% (***) | +37.60% | +37.00% | +34.20% (***) | +44.00% (***) | +39.69% | +36.43% | +1.0% | +69.6% | +5.0% | — |
| `CNR-ILC/gs-Logion` | No-RAG ($k=0$) | 500 | 8.40% | 21.40% | 30.40% | 31.20% | 8.60% | 22.80% | 3.48% | 14.12% | 94.6% | 0.0% | 47.4% | 0.0% |
| `CNR-ILC/gs-Logion` | No-RAG + TLG Lexicon [offline] | 500 | 14.20% | 23.80% | 31.40% | 31.80% | 15.20% | 25.00% | 11.63% | 18.61% | 94.6% | 0.0% | 47.4% | 0.0% |
| `CNR-ILC/gs-Logion` | **With-RAG ($k=5$)** | 500 | 43.60% | 60.00% | 66.20% | 66.80% | 45.00% | 62.20% | 49.57% | 50.72% | 98.2% | 70.0% | 52.7% | 0.0% |
| `CNR-ILC/gs-Logion` | *Delta ($\Delta$ RAG)* | 500 | +35.20% (***) | +38.60% (***) | +35.80% | +35.60% | +36.40% (***) | +39.40% (***) | +46.09% | +36.60% | +3.6% | +70.0% | +5.3% | — |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG ($k=0$) | 500 | 49.80% | 61.60% | 67.20% | 69.40% | 50.80% | 62.00% | 59.67% | 55.42% | 99.2% | 0.0% | 50.3% | 0.0% |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG + TLG Lexicon [offline] | 500 | 52.20% | 62.20% | 68.00% | 69.40% | 53.40% | 62.60% | 62.06% | 56.98% | 99.2% | 0.0% | 50.3% | 0.0% |
| `CNR-ILC/gs-ithaca-tlg` | **With-RAG ($k=5$)** | 500 | 56.60% | 69.20% | 75.00% | 76.80% | 58.00% | 69.80% | 65.12% | 62.58% | 99.2% | 71.0% | 53.2% | 0.0% |
| `CNR-ILC/gs-ithaca-tlg` | *Delta ($\Delta$ RAG)* | 500 | +6.80% (***) | +7.60% (***) | +7.80% | +7.40% | +7.20% (***) | +7.80% (***) | +5.45% | +7.16% | +0.0% | +71.0% | +2.9% | — |

## 2. Breakdown per Difficoltà (`1`, `2`, `3`)

| Modello | Diff. | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | With-RAG Plaus. Top-5 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | 1 | 173 | 31.79% | **72.25%** | — | +40.46% | **91.91%** | — | 92.49% |
| `CNR-ILC/gs-GreBerta` | 2 | 186 | 15.59% | **41.94%** | — | +26.35% | **75.27%** | — | 76.88% |
| `CNR-ILC/gs-GreBerta` | 3 | 141 | 2.13% | **13.48%** | — | +11.35% | **19.86%** | — | 21.28% |
| `CNR-ILC/gs-aristoBERTo` | 1 | 173 | 12.72% | **68.21%** | — | +55.49% | **87.28%** | — | 87.28% |
| `CNR-ILC/gs-aristoBERTo` | 2 | 186 | 6.99% | **37.10%** | — | +30.11% | **68.82%** | — | 72.04% |
| `CNR-ILC/gs-aristoBERTo` | 3 | 141 | 0.00% | **10.64%** | — | +10.64% | **17.02%** | — | 18.44% |
| `CNR-ILC/gs-Logion` | 1 | 173 | 13.29% | **69.36%** | — | +56.07% | **85.55%** | — | 85.55% |
| `CNR-ILC/gs-Logion` | 2 | 186 | 10.22% | **44.62%** | — | +34.40% | **69.35%** | — | 73.12% |
| `CNR-ILC/gs-Logion` | 3 | 141 | 0.00% | **10.64%** | — | +10.64% | **16.31%** | — | 19.15% |
| `CNR-ILC/gs-ithaca-tlg` | 1 | 173 | 83.24% | **90.17%** | — | +6.93% | **96.53%** | — | 96.53% |
| `CNR-ILC/gs-ithaca-tlg` | 2 | 186 | 55.38% | **59.68%** | — | +4.30% | **81.72%** | — | 82.26% |
| `CNR-ILC/gs-ithaca-tlg` | 3 | 141 | 1.42% | **11.35%** | — | +9.93% | **19.15%** | — | 20.57% |

## 3. Breakdown Single-Word vs Multi-Word

| Modello | Struttura | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 | With-RAG Char Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | `single_word` | 361 | 23.27% | **56.23%** | — | 82.83% | 57.96% |
| `CNR-ILC/gs-GreBerta` | `multi_word` | 139 | 2.16% | **13.67%** | — | 20.14% | 26.69% |
| `CNR-ILC/gs-aristoBERTo` | `single_word` | 361 | 9.70% | **51.80%** | — | 77.29% | 54.75% |
| `CNR-ILC/gs-aristoBERTo` | `multi_word` | 139 | 0.00% | **10.79%** | — | 17.27% | 21.96% |
| `CNR-ILC/gs-Logion` | `single_word` | 361 | 11.63% | **56.23%** | — | 76.73% | 59.51% |
| `CNR-ILC/gs-Logion` | `multi_word` | 139 | 0.00% | **10.79%** | — | 16.55% | 23.75% |
| `CNR-ILC/gs-ithaca-tlg` | `single_word` | 361 | 68.42% | **73.96%** | — | 88.37% | 78.23% |
| `CNR-ILC/gs-ithaca-tlg` | `multi_word` | 139 | 1.44% | **11.51%** | — | 19.42% | 31.05% |

## 4. Breakdown per Papiro e Copertura nel Corpus RAG

| Modello | Papiro | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1004** | 105 | 20.00% | **51.43%** | — | 74.29% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1014** | 21 | 9.52% | **23.81%** | — | 28.57% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1018** | 14 | 7.14% | **21.43%** | — | 50.00% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1020** | 59 | 30.51% | **71.19%** | — | 83.05% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1021** | 115 | 21.74% | **47.83%** | — | 73.91% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1032** | 116 | 12.93% | **41.38%** | — | 69.83% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1390** | 23 | 17.39% | **34.78%** | — | 52.17% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1506** | 43 | 2.33% | **13.95%** | — | 18.60% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 164** | 4 | 0.00% | **25.00%** | — | 25.00% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1004** | 105 | 9.52% | **45.71%** | — | 64.76% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1014** | 21 | 0.00% | **23.81%** | — | 33.33% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1018** | 14 | 0.00% | **14.29%** | — | 50.00% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1020** | 59 | 13.56% | **64.41%** | — | 76.27% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1021** | 115 | 2.61% | **42.61%** | — | 69.57% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1032** | 116 | 10.34% | **40.52%** | — | 63.79% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1390** | 23 | 8.70% | **39.13%** | — | 56.52% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1506** | 43 | 0.00% | **6.98%** | — | 18.60% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 164** | 4 | 0.00% | **25.00%** | — | 25.00% |
| `CNR-ILC/gs-Logion` | **PHerc. 1004** | 105 | 7.62% | **48.57%** | — | 68.57% |
| `CNR-ILC/gs-Logion` | **PHerc. 1014** | 21 | 4.76% | **19.05%** | — | 28.57% |
| `CNR-ILC/gs-Logion` | **PHerc. 1018** | 14 | 0.00% | **14.29%** | — | 28.57% |
| `CNR-ILC/gs-Logion` | **PHerc. 1020** | 59 | 16.95% | **61.02%** | — | 77.97% |
| `CNR-ILC/gs-Logion` | **PHerc. 1021** | 115 | 6.96% | **52.17%** | — | 66.09% |
| `CNR-ILC/gs-Logion` | **PHerc. 1032** | 116 | 8.62% | **43.97%** | — | 63.79% |
| `CNR-ILC/gs-Logion` | **PHerc. 1390** | 23 | 21.74% | **39.13%** | — | 60.87% |
| `CNR-ILC/gs-Logion` | **PHerc. 1506** | 43 | 0.00% | **9.30%** | — | 16.28% |
| `CNR-ILC/gs-Logion` | **PHerc. 164** | 4 | 0.00% | **25.00%** | — | 25.00% |
| `CNR-ILC/gs-ithaca-tlg` | **PHerc. 1004** | 105 | 58.10% | **62.86%** | — | 77.14% |
| `CNR-ILC/gs-ithaca-tlg` | **PHerc. 1014** | 21 | 19.05% | **28.57%** | — | 38.10% |
| `CNR-ILC/gs-ithaca-tlg` | **PHerc. 1018** | 14 | 14.29% | **28.57%** | — | 42.86% |
| `CNR-ILC/gs-ithaca-tlg` | **PHerc. 1020** | 59 | 61.02% | **76.27%** | — | 84.75% |
| `CNR-ILC/gs-ithaca-tlg` | **PHerc. 1021** | 115 | 63.48% | **67.83%** | — | 80.00% |
| `CNR-ILC/gs-ithaca-tlg` | **PHerc. 1032** | 116 | 51.72% | **58.62%** | — | 74.14% |
| `CNR-ILC/gs-ithaca-tlg` | **PHerc. 1390** | 23 | 52.17% | **47.83%** | — | 73.91% |
| `CNR-ILC/gs-ithaca-tlg` | **PHerc. 1506** | 43 | 0.00% | **9.30%** | — | 11.63% |
| `CNR-ILC/gs-ithaca-tlg` | **PHerc. 164** | 4 | 25.00% | **25.00%** | — | 25.00% |

### Copertura Lessicale del Gold nel Corpus (`Attested` vs `Unattested`)

| Modello | Copertura Gold | Sottoinsieme | Casi | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | With-RAG Top-5 |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | 58.8% | Attestato nel Corpus | 294 | 24.15% | **62.93%** | +38.78% | 91.16% |
| `CNR-ILC/gs-GreBerta` | 58.8% | Non Attestato | 206 | 7.77% | **17.96%** | +10.19% | 28.64% |
| `CNR-ILC/gs-aristoBERTo` | 58.8% | Attestato nel Corpus | 294 | 10.20% | **59.52%** | +49.32% | 88.44% |
| `CNR-ILC/gs-aristoBERTo` | 58.8% | Non Attestato | 206 | 2.43% | **13.11%** | +10.68% | 20.87% |
| `CNR-ILC/gs-Logion` | 58.8% | Attestato nel Corpus | 294 | 11.90% | **64.97%** | +53.07% | 88.44% |
| `CNR-ILC/gs-Logion` | 58.8% | Non Attestato | 206 | 3.40% | **13.11%** | +9.71% | 19.42% |
| `CNR-ILC/gs-ithaca-tlg` | 58.8% | Attestato nel Corpus | 294 | 72.79% | **80.27%** | +7.48% | 92.52% |
| `CNR-ILC/gs-ithaca-tlg` | 58.8% | Non Attestato | 206 | 16.99% | **22.82%** | +5.83% | 35.92% |

## 5. Attribuzione Retrieval × Generazione (3 Fasce Disgiunte)

| Modello | Fascia Retrieval | Casi | Quota (%) | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | No-RAG Top-5 | With-RAG Top-5 | $\Delta$ Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | Gold in Top-5 Passages | 210 | 42.0% | 25.71% | **73.33%** | +47.62% | 48.10% | **98.10%** | +50.00% |
| `CNR-ILC/gs-GreBerta` | Solo Indice Globale (Mancato in Top-K) | 84 | 16.8% | 20.24% | **36.90%** | +16.66% | 38.10% | **73.81%** | +35.71% |
| `CNR-ILC/gs-GreBerta` | Non Attestato nel Corpus | 206 | 41.2% | 7.77% | **17.96%** | +10.19% | 16.99% | **28.64%** | +11.65% |
| `CNR-ILC/gs-aristoBERTo` | Gold in Top-5 Passages | 210 | 42.0% | 12.38% | **73.81%** | +61.43% | 28.10% | **95.71%** | +67.61% |
| `CNR-ILC/gs-aristoBERTo` | Solo Indice Globale (Mancato in Top-K) | 84 | 16.8% | 4.76% | **23.81%** | +19.05% | 15.48% | **70.24%** | +54.76% |
| `CNR-ILC/gs-aristoBERTo` | Non Attestato nel Corpus | 206 | 41.2% | 2.43% | **13.11%** | +10.68% | 7.28% | **20.87%** | +13.59% |
| `CNR-ILC/gs-Logion` | Gold in Top-5 Passages | 210 | 42.0% | 13.33% | **78.10%** | +64.77% | 34.76% | **96.67%** | +61.91% |
| `CNR-ILC/gs-Logion` | Solo Indice Globale (Mancato in Top-K) | 84 | 16.8% | 8.33% | **32.14%** | +23.81% | 19.05% | **67.86%** | +48.81% |
| `CNR-ILC/gs-Logion` | Non Attestato nel Corpus | 206 | 41.2% | 3.40% | **13.11%** | +9.71% | 8.74% | **19.42%** | +10.68% |
| `CNR-ILC/gs-ithaca-tlg` | Gold in Top-5 Passages | 210 | 42.0% | 80.95% | **90.00%** | +9.05% | 91.43% | **97.62%** | +6.19% |
| `CNR-ILC/gs-ithaca-tlg` | Solo Indice Globale (Mancato in Top-K) | 84 | 16.8% | 52.38% | **55.95%** | +3.57% | 72.62% | **79.76%** | +7.14% |
| `CNR-ILC/gs-ithaca-tlg` | Non Attestato nel Corpus | 206 | 41.2% | 16.99% | **22.82%** | +5.83% | 26.70% | **35.92%** | +9.22% |

## 6. Analisi Statistica Accoppiata (Helped/Hurt, McNemar Esatto + Holm-Bonferroni & Bootstrap CI 95%)

| Modello | Confronto | Metrica | Casi | Both Right | Helped ($b$) | Hurt ($c$) | Both Wrong | $\Delta$ [CI 95%] | McNemar $p$ | $p_{\text{Holm}}$ | Sig. |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `CNR-ILC/gs-GreBerta` | No-RAG vs With-RAG | Top-1 Strict | 500 | 80 | 142 | 7 | 271 | +27.00% [+22.80, +31.00] | 0.000000 | 0.000000 | `***` |
| `CNR-ILC/gs-GreBerta` | No-RAG vs With-RAG | Top-5 Strict | 500 | 166 | 161 | 2 | 171 | +31.80% [+27.60, +36.00] | 0.000000 | 0.000000 | `***` |
| `CNR-ILC/gs-GreBerta` | No-RAG vs With-RAG | Top-5 Plaus. | 500 | 171 | 162 | 2 | 165 | +32.00% [+27.80, +36.20] | 0.000000 | 0.000000 | `***` |
| `CNR-ILC/gs-GreBerta` | No-RAG vs +TLG Lexicon | Top-1 Strict | 500 | 87 | 36 | 0 | 377 | +7.20% [+5.00, +9.40] | 0.000000 | — | `***` |
| `CNR-ILC/gs-GreBerta` | No-RAG vs +TLG Lexicon | Top-5 Strict | 500 | 168 | 18 | 0 | 314 | +3.60% [+2.20, +5.40] | 0.000008 | — | `***` |
| `CNR-ILC/gs-GreBerta` | No-RAG vs +TLG Lexicon | Top-5 Plaus. | 500 | 173 | 19 | 0 | 308 | +3.80% [+2.20, +5.60] | 0.000004 | — | `***` |
| `CNR-ILC/gs-GreBerta` | +TLG Lexicon vs With-RAG | Top-1 Strict | 500 | 113 | 109 | 10 | 268 | +19.80% [+16.00, +23.60] | 0.000000 | — | `***` |
| `CNR-ILC/gs-GreBerta` | +TLG Lexicon vs With-RAG | Top-5 Strict | 500 | 184 | 143 | 2 | 171 | +28.20% [+24.20, +32.20] | 0.000000 | — | `***` |
| `CNR-ILC/gs-GreBerta` | +TLG Lexicon vs With-RAG | Top-5 Plaus. | 500 | 190 | 143 | 2 | 165 | +28.20% [+24.20, +32.40] | 0.000000 | — | `***` |
| `CNR-ILC/gs-aristoBERTo` | No-RAG vs With-RAG | Top-1 Strict | 500 | 35 | 167 | 0 | 298 | +33.40% [+29.20, +37.60] | 0.000000 | 0.000000 | `***` |
| `CNR-ILC/gs-aristoBERTo` | No-RAG vs With-RAG | Top-5 Strict | 500 | 87 | 216 | 0 | 197 | +43.20% [+38.80, +47.60] | 0.000000 | 0.000000 | `***` |
| `CNR-ILC/gs-aristoBERTo` | No-RAG vs With-RAG | Top-5 Plaus. | 500 | 91 | 220 | 0 | 189 | +44.00% [+39.80, +48.40] | 0.000000 | 0.000000 | `***` |
| `CNR-ILC/gs-aristoBERTo` | No-RAG vs +TLG Lexicon | Top-1 Strict | 500 | 35 | 23 | 0 | 442 | +4.60% [+2.80, +6.40] | 0.000000 | — | `***` |
| `CNR-ILC/gs-aristoBERTo` | No-RAG vs +TLG Lexicon | Top-5 Strict | 500 | 87 | 14 | 0 | 399 | +2.80% [+1.40, +4.40] | 0.000122 | — | `***` |
| `CNR-ILC/gs-aristoBERTo` | No-RAG vs +TLG Lexicon | Top-5 Plaus. | 500 | 91 | 15 | 0 | 394 | +3.00% [+1.60, +4.60] | 0.000061 | — | `***` |
| `CNR-ILC/gs-aristoBERTo` | +TLG Lexicon vs With-RAG | Top-1 Strict | 500 | 57 | 145 | 1 | 297 | +28.80% [+24.80, +32.80] | 0.000000 | — | `***` |
| `CNR-ILC/gs-aristoBERTo` | +TLG Lexicon vs With-RAG | Top-5 Strict | 500 | 100 | 203 | 1 | 196 | +40.40% [+36.00, +44.80] | 0.000000 | — | `***` |
| `CNR-ILC/gs-aristoBERTo` | +TLG Lexicon vs With-RAG | Top-5 Plaus. | 500 | 105 | 206 | 1 | 188 | +41.00% [+36.80, +45.40] | 0.000000 | — | `***` |
| `CNR-ILC/gs-Logion` | No-RAG vs With-RAG | Top-1 Strict | 500 | 41 | 177 | 1 | 281 | +35.20% [+31.00, +39.40] | 0.000000 | 0.000000 | `***` |
| `CNR-ILC/gs-Logion` | No-RAG vs With-RAG | Top-5 Strict | 500 | 107 | 193 | 0 | 200 | +38.60% [+34.40, +43.00] | 0.000000 | 0.000000 | `***` |
| `CNR-ILC/gs-Logion` | No-RAG vs With-RAG | Top-5 Plaus. | 500 | 114 | 197 | 0 | 189 | +39.40% [+35.20, +43.60] | 0.000000 | 0.000000 | `***` |
| `CNR-ILC/gs-Logion` | No-RAG vs +TLG Lexicon | Top-1 Strict | 500 | 42 | 29 | 0 | 429 | +5.80% [+3.80, +8.00] | 0.000000 | — | `***` |
| `CNR-ILC/gs-Logion` | No-RAG vs +TLG Lexicon | Top-5 Strict | 500 | 107 | 12 | 0 | 381 | +2.40% [+1.20, +3.80] | 0.000488 | — | `***` |
| `CNR-ILC/gs-Logion` | No-RAG vs +TLG Lexicon | Top-5 Plaus. | 500 | 114 | 11 | 0 | 375 | +2.20% [+1.00, +3.60] | 0.000977 | — | `***` |
| `CNR-ILC/gs-Logion` | +TLG Lexicon vs With-RAG | Top-1 Strict | 500 | 69 | 149 | 2 | 280 | +29.40% [+25.40, +33.60] | 0.000000 | — | `***` |
| `CNR-ILC/gs-Logion` | +TLG Lexicon vs With-RAG | Top-5 Strict | 500 | 118 | 182 | 1 | 199 | +36.20% [+32.20, +40.40] | 0.000000 | — | `***` |
| `CNR-ILC/gs-Logion` | +TLG Lexicon vs With-RAG | Top-5 Plaus. | 500 | 124 | 187 | 1 | 188 | +37.20% [+33.20, +41.60] | 0.000000 | — | `***` |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG vs With-RAG | Top-1 Strict | 500 | 238 | 45 | 11 | 206 | +6.80% [+3.80, +9.60] | 0.000005 | 0.000005 | `***` |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG vs With-RAG | Top-5 Strict | 500 | 306 | 40 | 2 | 152 | +7.60% [+5.20, +10.00] | 0.000000 | 0.000000 | `***` |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG vs With-RAG | Top-5 Plaus. | 500 | 308 | 41 | 2 | 149 | +7.80% [+5.40, +10.20] | 0.000000 | 0.000000 | `***` |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG vs +TLG Lexicon | Top-1 Strict | 500 | 247 | 14 | 2 | 237 | +2.40% [+1.00, +4.00] | 0.004181 | — | `**` |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG vs +TLG Lexicon | Top-5 Strict | 500 | 308 | 3 | 0 | 189 | +0.60% [+0.00, +1.40] | 0.250000 | — | `ns` |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG vs +TLG Lexicon | Top-5 Plaus. | 500 | 310 | 3 | 0 | 187 | +0.60% [+0.00, +1.40] | 0.250000 | — | `ns` |
| `CNR-ILC/gs-ithaca-tlg` | +TLG Lexicon vs With-RAG | Top-1 Strict | 500 | 251 | 32 | 10 | 207 | +4.40% [+1.80, +6.80] | 0.000941 | — | `***` |
| `CNR-ILC/gs-ithaca-tlg` | +TLG Lexicon vs With-RAG | Top-5 Strict | 500 | 309 | 37 | 2 | 152 | +7.00% [+4.60, +9.20] | 0.000000 | — | `***` |
| `CNR-ILC/gs-ithaca-tlg` | +TLG Lexicon vs With-RAG | Top-5 Plaus. | 500 | 311 | 38 | 2 | 149 | +7.20% [+4.80, +9.40] | 0.000000 | — | `***` |

## 7. Breakdown per Categoria/Tag di Ragionamento (`by_motivation`)

| Modello | Tag Ragionamento | Casi | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | Reason. Align Base (%) | Reason. Align Comp (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | `spazio` | 492 | 44.51% | — | — | 65.04% | — | 52.7% | — |
| `CNR-ILC/gs-GreBerta` | `grammatica` | 429 | 41.72% | — | — | 62.47% | — | 53.4% | — |
| `CNR-ILC/gs-GreBerta` | `sintassi` | 437 | 41.65% | — | — | 62.47% | — | 53.3% | — |
| `CNR-ILC/gs-GreBerta` | `paleografia` | 163 | 50.92% | — | — | 71.17% | — | 51.8% | — |
| `CNR-ILC/gs-GreBerta` | `attestazioni` | 338 | 41.72% | — | — | 61.83% | — | 54.5% | — |
| `CNR-ILC/gs-GreBerta` | `contesto` | 155 | 36.13% | — | — | 54.19% | — | 53.9% | — |
| `CNR-ILC/gs-aristoBERTo` | `spazio` | 492 | 40.65% | — | — | 60.37% | — | 53.0% | — |
| `CNR-ILC/gs-aristoBERTo` | `grammatica` | 429 | 37.30% | — | — | 57.34% | — | 53.6% | — |
| `CNR-ILC/gs-aristoBERTo` | `sintassi` | 437 | 37.30% | — | — | 56.98% | — | 53.5% | — |
| `CNR-ILC/gs-aristoBERTo` | `paleografia` | 163 | 48.47% | — | — | 63.80% | — | 52.2% | — |
| `CNR-ILC/gs-aristoBERTo` | `attestazioni` | 338 | 37.28% | — | — | 56.51% | — | 54.8% | — |
| `CNR-ILC/gs-aristoBERTo` | `contesto` | 155 | 30.97% | — | — | 49.68% | — | 54.2% | — |
| `CNR-ILC/gs-Logion` | `spazio` | 492 | 43.70% | — | — | 59.76% | — | 52.8% | — |
| `CNR-ILC/gs-Logion` | `grammatica` | 429 | 40.09% | — | — | 57.34% | — | 53.5% | — |
| `CNR-ILC/gs-Logion` | `sintassi` | 437 | 39.82% | — | — | 56.75% | — | 53.4% | — |
| `CNR-ILC/gs-Logion` | `paleografia` | 163 | 50.92% | — | — | 64.42% | — | 52.0% | — |
| `CNR-ILC/gs-Logion` | `attestazioni` | 338 | 39.94% | — | — | 56.80% | — | 54.6% | — |
| `CNR-ILC/gs-Logion` | `contesto` | 155 | 36.77% | — | — | 49.03% | — | 54.0% | — |
| `CNR-ILC/gs-ithaca-tlg` | `spazio` | 492 | 56.71% | — | — | 68.90% | — | 53.3% | — |
| `CNR-ILC/gs-ithaca-tlg` | `grammatica` | 429 | 52.68% | — | — | 66.20% | — | 54.1% | — |
| `CNR-ILC/gs-ithaca-tlg` | `sintassi` | 437 | 52.40% | — | — | 65.90% | — | 54.0% | — |
| `CNR-ILC/gs-ithaca-tlg` | `paleografia` | 163 | 62.58% | — | — | 76.07% | — | 52.3% | — |
| `CNR-ILC/gs-ithaca-tlg` | `attestazioni` | 338 | 50.59% | — | — | 65.98% | — | 55.2% | — |
| `CNR-ILC/gs-ithaca-tlg` | `contesto` | 155 | 44.52% | — | — | 57.42% | — | 54.0% | — |

## 8. Efficienza, Token e Costi API

| Modello | Configurazione | Completati | Latenza Media (ms) | Input Token | Output Token | Costo Totale (USD) | Costo / 100 Casi (USD) | Cache Hit (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | No-RAG ($k=0$) | 500 | 2098.2 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-GreBerta` | **With-RAG ($k=5$)** | 500 | 2476.5 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-aristoBERTo` | No-RAG ($k=0$) | 500 | 1455.6 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-aristoBERTo` | **With-RAG ($k=5$)** | 500 | 1749.9 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-Logion` | No-RAG ($k=0$) | 500 | 1256.2 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-Logion` | **With-RAG ($k=5$)** | 500 | 1531.6 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG ($k=0$) | 500 | 1222.5 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-ithaca-tlg` | **With-RAG ($k=5$)** | 500 | 1472.6 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |

## 9. Scomposizione Lessico Statico vs Retrieval Contestuale (`No-RAG → +TLG Lexicon → +Full RAG`)

| Modello | Pure No-RAG Top-1 | +TLG Lexicon Top-1 | Full RAG Top-1 | $\Delta$ Lexicon (Top-1) | $\Delta$ Context RAG (Top-1) | Pure No-RAG Top-5 | +TLG Lexicon Top-5 | Full RAG Top-5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | 17.40% | 24.60% | **44.40%** | +7.20% | +19.80% | 33.60% | 37.20% | **65.40%** |
| `CNR-ILC/gs-aristoBERTo` | 7.00% | 11.60% | **40.40%** | +4.60% | +28.80% | 17.40% | 20.20% | **60.60%** |
| `CNR-ILC/gs-Logion` | 8.40% | 14.20% | **43.60%** | +5.80% | +29.40% | 21.40% | 23.80% | **60.00%** |
| `CNR-ILC/gs-ithaca-tlg` | 49.80% | 52.20% | **56.60%** | +2.40% | +4.40% | 61.60% | 62.20% | **69.20%** |