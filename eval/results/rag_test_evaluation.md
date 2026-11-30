# Valutazione Impatto RAG su `rag-test-dataset.csv`

- **Casi valutati**: `250` (difficoltà: `{'1': 92, '2': 92, '3': 66}`)
- **Corpus RAG indicizzato**: `20000` passaggi (`top_k=5`)
- **Vincolo lunghezza**: `dots_adaptive` | **Categorie TLG**: `True`

## 1. Confronto Comparativo Multi-Modello (No-RAG vs With-RAG / Compiled)

| Modello | Configurazione | Casi | Top-1 Strict (%) | Top-5 Strict (%) | Top-20 Strict (%) | Top-1 Plaus. (%) | Top-5 Plaus. (%) | Char Acc (%) | MRR (%) | Len@1 (%) | Ground@1 (%) | Reason. Align (%) | Fallback (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | No-RAG ($k=0$) | 250 | 22.80% | 36.80% | 45.60% | 24.00% | 38.80% | 23.29% | 28.81% | 96.8% | 0.0% | 52.3% | 0.0% |
| `CNR-ILC/gs-GreBerta` | **With-RAG ($k=5$)** | 250 | 40.80% | 64.00% | 71.20% | 43.60% | 66.00% | 47.92% | 50.95% | 98.8% | 73.2% | 56.7% | 0.0% |
| `CNR-ILC/gs-GreBerta` | *Delta ($\Delta$ RAG)* | 250 | +18.00% (***) | +27.20% (***) | +25.60% | +19.60% (***) | +27.20% (***) | +24.63% | +22.14% | +2.0% | +73.2% | +4.4% | — |
| `CNR-ILC/gs-aristoBERTo` | No-RAG ($k=0$) | 250 | 11.20% | 18.80% | 29.60% | 12.40% | 21.20% | 15.93% | 15.37% | 100.0% | 0.0% | 52.3% | 0.0% |
| `CNR-ILC/gs-aristoBERTo` | **With-RAG ($k=5$)** | 250 | 35.60% | 56.40% | 66.00% | 38.80% | 60.00% | 42.53% | 44.20% | 100.0% | 76.4% | 56.7% | 0.0% |
| `CNR-ILC/gs-aristoBERTo` | *Delta ($\Delta$ RAG)* | 250 | +24.40% (***) | +37.60% (***) | +36.40% | +26.40% (***) | +38.80% (***) | +26.60% | +28.83% | +0.0% | +76.4% | +4.5% | — |
| `CNR-ILC/gs-Logion` | No-RAG ($k=0$) | 250 | 12.40% | 20.00% | 30.80% | 14.40% | 21.60% | 8.41% | 16.25% | 95.2% | 0.0% | 51.9% | 0.0% |
| `CNR-ILC/gs-Logion` | **With-RAG ($k=5$)** | 250 | 39.20% | 57.20% | 65.60% | 42.00% | 61.20% | 43.75% | 46.88% | 98.8% | 74.4% | 56.9% | 0.0% |
| `CNR-ILC/gs-Logion` | *Delta ($\Delta$ RAG)* | 250 | +26.80% (***) | +37.20% (***) | +34.80% | +27.60% (***) | +39.60% (***) | +35.34% | +30.63% | +3.6% | +74.4% | +5.0% | — |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG ($k=0$) | 250 | 48.00% | 58.00% | 67.20% | 50.80% | 59.60% | 59.22% | 52.72% | 100.0% | 0.0% | 53.8% | 0.0% |
| `CNR-ILC/gs-ithaca-tlg` | **With-RAG ($k=5$)** | 250 | 53.60% | 66.00% | 75.60% | 56.80% | 68.00% | 62.96% | 59.47% | 100.0% | 76.4% | 57.0% | 0.0% |
| `CNR-ILC/gs-ithaca-tlg` | *Delta ($\Delta$ RAG)* | 250 | +5.60% (*) | +8.00% (***) | +8.40% | +6.00% (**) | +8.40% (***) | +3.74% | +6.75% | +0.0% | +76.4% | +3.2% | — |

## 2. Breakdown per Difficoltà (`1`, `2`, `3`)

| Modello | Diff. | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | With-RAG Plaus. Top-5 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | 1 | 92 | 38.04% | **67.39%** | — | +29.35% | **90.22%** | — | 91.30% |
| `CNR-ILC/gs-GreBerta` | 2 | 92 | 20.65% | **33.70%** | — | +13.05% | **64.13%** | — | 67.39% |
| `CNR-ILC/gs-GreBerta` | 3 | 66 | 4.55% | **13.64%** | — | +9.09% | **27.27%** | — | 28.79% |
| `CNR-ILC/gs-aristoBERTo` | 1 | 92 | 18.48% | **57.61%** | — | +39.13% | **81.52%** | — | 82.61% |
| `CNR-ILC/gs-aristoBERTo` | 2 | 92 | 10.87% | **30.43%** | — | +19.56% | **55.43%** | — | 61.96% |
| `CNR-ILC/gs-aristoBERTo` | 3 | 66 | 1.52% | **12.12%** | — | +10.60% | **22.73%** | — | 25.76% |
| `CNR-ILC/gs-Logion` | 1 | 92 | 21.74% | **58.70%** | — | +36.96% | **83.70%** | — | 83.70% |
| `CNR-ILC/gs-Logion` | 2 | 92 | 9.78% | **35.87%** | — | +26.09% | **54.35%** | — | 61.96% |
| `CNR-ILC/gs-Logion` | 3 | 66 | 3.03% | **16.67%** | — | +13.64% | **24.24%** | — | 28.79% |
| `CNR-ILC/gs-ithaca-tlg` | 1 | 92 | 85.87% | **88.04%** | — | +2.17% | **95.65%** | — | 95.65% |
| `CNR-ILC/gs-ithaca-tlg` | 2 | 92 | 41.30% | **47.83%** | — | +6.53% | **65.22%** | — | 68.48% |
| `CNR-ILC/gs-ithaca-tlg` | 3 | 66 | 4.55% | **13.64%** | — | +9.09% | **25.76%** | — | 28.79% |

## 3. Breakdown Single-Word vs Multi-Word

| Modello | Struttura | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 | With-RAG Char Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | `single_word` | 188 | 29.79% | **50.53%** | — | 77.13% | 55.69% |
| `CNR-ILC/gs-GreBerta` | `multi_word` | 62 | 1.61% | **11.29%** | — | 24.19% | 24.37% |
| `CNR-ILC/gs-aristoBERTo` | `single_word` | 188 | 14.89% | **43.62%** | — | 68.09% | 49.37% |
| `CNR-ILC/gs-aristoBERTo` | `multi_word` | 62 | 0.00% | **11.29%** | — | 20.97% | 21.81% |
| `CNR-ILC/gs-Logion` | `single_word` | 188 | 16.49% | **47.87%** | — | 69.15% | 50.55% |
| `CNR-ILC/gs-Logion` | `multi_word` | 62 | 0.00% | **12.90%** | — | 20.97% | 23.14% |
| `CNR-ILC/gs-ithaca-tlg` | `single_word` | 188 | 63.83% | **67.02%** | — | 79.26% | 73.73% |
| `CNR-ILC/gs-ithaca-tlg` | `multi_word` | 62 | 0.00% | **12.90%** | — | 25.81% | 30.32% |

## 4. Breakdown per Papiro e Copertura nel Corpus RAG

| Modello | Papiro | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1004** | 31 | 12.90% | **35.48%** | — | 58.06% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1018** | 19 | 15.79% | **26.32%** | — | 52.63% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1020** | 74 | 35.14% | **58.11%** | — | 79.73% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1032** | 126 | 19.05% | **34.13%** | — | 57.94% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1004** | 31 | 16.13% | **35.48%** | — | 51.61% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1018** | 19 | 0.00% | **21.05%** | — | 47.37% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1020** | 74 | 18.92% | **55.41%** | — | 70.27% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1032** | 126 | 7.14% | **26.19%** | — | 50.79% |
| `CNR-ILC/gs-Logion` | **PHerc. 1004** | 31 | 3.23% | **41.94%** | — | 51.61% |
| `CNR-ILC/gs-Logion` | **PHerc. 1018** | 19 | 0.00% | **21.05%** | — | 36.84% |
| `CNR-ILC/gs-Logion` | **PHerc. 1020** | 74 | 24.32% | **51.35%** | — | 72.97% |
| `CNR-ILC/gs-Logion` | **PHerc. 1032** | 126 | 9.52% | **34.13%** | — | 52.38% |
| `CNR-ILC/gs-ithaca-tlg` | **PHerc. 1004** | 31 | 45.16% | **51.61%** | — | 61.29% |
| `CNR-ILC/gs-ithaca-tlg` | **PHerc. 1018** | 19 | 26.32% | **36.84%** | — | 47.37% |
| `CNR-ILC/gs-ithaca-tlg` | **PHerc. 1020** | 74 | 60.81% | **68.92%** | — | 78.38% |
| `CNR-ILC/gs-ithaca-tlg` | **PHerc. 1032** | 126 | 44.44% | **47.62%** | — | 62.70% |

### Copertura Lessicale del Gold nel Corpus (`Attested` vs `Unattested`)

| Modello | Copertura Gold | Sottoinsieme | Casi | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | With-RAG Top-5 |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | 60.4% | Attestato nel Corpus | 151 | 28.48% | **57.62%** | +29.14% | 83.44% |
| `CNR-ILC/gs-GreBerta` | 60.4% | Non Attestato | 99 | 14.14% | **15.15%** | +1.01% | 34.34% |
| `CNR-ILC/gs-aristoBERTo` | 60.4% | Attestato nel Corpus | 151 | 15.23% | **50.99%** | +35.76% | 81.46% |
| `CNR-ILC/gs-aristoBERTo` | 60.4% | Non Attestato | 99 | 5.05% | **12.12%** | +7.07% | 18.18% |
| `CNR-ILC/gs-Logion` | 60.4% | Attestato nel Corpus | 151 | 18.54% | **58.28%** | +39.74% | 82.78% |
| `CNR-ILC/gs-Logion` | 60.4% | Non Attestato | 99 | 3.03% | **10.10%** | +7.07% | 18.18% |
| `CNR-ILC/gs-ithaca-tlg` | 60.4% | Attestato nel Corpus | 151 | 67.55% | **72.85%** | +5.30% | 85.43% |
| `CNR-ILC/gs-ithaca-tlg` | 60.4% | Non Attestato | 99 | 18.18% | **24.24%** | +6.06% | 36.36% |

## 5. Attribuzione Retrieval × Generazione (3 Fasce Disgiunte)

| Modello | Fascia Retrieval | Casi | Quota (%) | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | No-RAG Top-5 | With-RAG Top-5 | $\Delta$ Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | Gold in Top-5 Passages | 98 | 39.2% | 31.63% | **73.47%** | +41.84% | 55.10% | **97.96%** | +42.86% |
| `CNR-ILC/gs-GreBerta` | Solo Indice Globale (Mancato in Top-K) | 53 | 21.2% | 22.64% | **28.30%** | +5.66% | 32.08% | **56.60%** | +24.52% |
| `CNR-ILC/gs-GreBerta` | Non Attestato nel Corpus | 99 | 39.6% | 14.14% | **15.15%** | +1.01% | 21.21% | **34.34%** | +13.13% |
| `CNR-ILC/gs-aristoBERTo` | Gold in Top-5 Passages | 98 | 39.2% | 19.39% | **69.39%** | +50.00% | 32.65% | **95.92%** | +63.27% |
| `CNR-ILC/gs-aristoBERTo` | Solo Indice Globale (Mancato in Top-K) | 53 | 21.2% | 7.55% | **16.98%** | +9.43% | 16.98% | **54.72%** | +37.74% |
| `CNR-ILC/gs-aristoBERTo` | Non Attestato nel Corpus | 99 | 39.6% | 5.05% | **12.12%** | +7.07% | 6.06% | **18.18%** | +12.12% |
| `CNR-ILC/gs-Logion` | Gold in Top-5 Passages | 98 | 39.2% | 21.43% | **76.53%** | +55.10% | 35.71% | **97.96%** | +62.25% |
| `CNR-ILC/gs-Logion` | Solo Indice Globale (Mancato in Top-K) | 53 | 21.2% | 13.21% | **24.53%** | +11.32% | 15.09% | **54.72%** | +39.63% |
| `CNR-ILC/gs-Logion` | Non Attestato nel Corpus | 99 | 39.6% | 3.03% | **10.10%** | +7.07% | 7.07% | **18.18%** | +11.11% |
| `CNR-ILC/gs-ithaca-tlg` | Gold in Top-5 Passages | 98 | 39.2% | 78.57% | **89.80%** | +11.23% | 88.78% | **97.96%** | +9.18% |
| `CNR-ILC/gs-ithaca-tlg` | Solo Indice Globale (Mancato in Top-K) | 53 | 21.2% | 47.17% | **41.51%** | -5.66% | 60.38% | **62.26%** | +1.88% |
| `CNR-ILC/gs-ithaca-tlg` | Non Attestato nel Corpus | 99 | 39.6% | 18.18% | **24.24%** | +6.06% | 26.26% | **36.36%** | +10.10% |

## 6. Analisi Statistica Accoppiata (Helped/Hurt, McNemar Esatto & Bootstrap CI 95%)

| Modello | Confronto | Metrica | Casi | Both Right | Helped ($b$) | Hurt ($c$) | Both Wrong | $\Delta$ [CI 95%] | McNemar $p$ | Sig. |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `CNR-ILC/gs-GreBerta` | No-RAG vs With-RAG | Top-1 Strict | 250 | 50 | 52 | 7 | 141 | +18.00% [+12.40, +23.60] | 0.000000 | `***` |
| `CNR-ILC/gs-GreBerta` | No-RAG vs With-RAG | Top-5 Strict | 250 | 92 | 68 | 0 | 90 | +27.20% [+22.00, +32.80] | 0.000000 | `***` |
| `CNR-ILC/gs-GreBerta` | No-RAG vs With-RAG | Top-5 Plaus. | 250 | 97 | 68 | 0 | 85 | +27.20% [+22.00, +32.80] | 0.000000 | `***` |
| `CNR-ILC/gs-aristoBERTo` | No-RAG vs With-RAG | Top-1 Strict | 250 | 27 | 62 | 1 | 160 | +24.40% [+19.60, +30.00] | 0.000000 | `***` |
| `CNR-ILC/gs-aristoBERTo` | No-RAG vs With-RAG | Top-5 Strict | 250 | 47 | 94 | 0 | 109 | +37.60% [+32.00, +43.60] | 0.000000 | `***` |
| `CNR-ILC/gs-aristoBERTo` | No-RAG vs With-RAG | Top-5 Plaus. | 250 | 53 | 97 | 0 | 100 | +38.80% [+32.80, +44.80] | 0.000000 | `***` |
| `CNR-ILC/gs-Logion` | No-RAG vs With-RAG | Top-1 Strict | 250 | 29 | 69 | 2 | 150 | +26.80% [+21.20, +32.80] | 0.000000 | `***` |
| `CNR-ILC/gs-Logion` | No-RAG vs With-RAG | Top-5 Strict | 250 | 49 | 94 | 1 | 106 | +37.20% [+31.60, +43.21] | 0.000000 | `***` |
| `CNR-ILC/gs-Logion` | No-RAG vs With-RAG | Top-5 Plaus. | 250 | 53 | 100 | 1 | 96 | +39.60% [+33.60, +45.60] | 0.000000 | `***` |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG vs With-RAG | Top-1 Strict | 250 | 113 | 21 | 7 | 109 | +5.60% [+1.20, +9.60] | 0.012541 | `*` |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG vs With-RAG | Top-5 Strict | 250 | 142 | 23 | 3 | 82 | +8.00% [+4.39, +12.00] | 0.000088 | `***` |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG vs With-RAG | Top-5 Plaus. | 250 | 147 | 23 | 2 | 78 | +8.40% [+4.80, +12.40] | 0.000019 | `***` |

## 7. Breakdown per Categoria/Tag di Ragionamento (`by_motivation`)

| Modello | Tag Ragionamento | Casi | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | Reason. Align Base (%) | Reason. Align Comp (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | `spazio` | 237 | 41.35% | — | — | 64.14% | — | 56.9% | — |
| `CNR-ILC/gs-GreBerta` | `grammatica` | 203 | 40.39% | — | — | 63.55% | — | 56.5% | — |
| `CNR-ILC/gs-GreBerta` | `sintassi` | 218 | 39.45% | — | — | 62.84% | — | 56.1% | — |
| `CNR-ILC/gs-GreBerta` | `paleografia` | 85 | 34.12% | — | — | 54.12% | — | 55.2% | — |
| `CNR-ILC/gs-GreBerta` | `attestazioni` | 117 | 40.17% | — | — | 64.96% | — | 61.0% | — |
| `CNR-ILC/gs-GreBerta` | `contesto` | 59 | 28.81% | — | — | 49.15% | — | 53.4% | — |
| `CNR-ILC/gs-aristoBERTo` | `spazio` | 237 | 36.29% | — | — | 56.54% | — | 56.9% | — |
| `CNR-ILC/gs-aristoBERTo` | `grammatica` | 203 | 35.47% | — | — | 54.68% | — | 56.4% | — |
| `CNR-ILC/gs-aristoBERTo` | `sintassi` | 218 | 34.40% | — | — | 55.05% | — | 56.1% | — |
| `CNR-ILC/gs-aristoBERTo` | `paleografia` | 85 | 31.76% | — | — | 44.71% | — | 55.7% | — |
| `CNR-ILC/gs-aristoBERTo` | `attestazioni` | 117 | 36.75% | — | — | 53.85% | — | 61.3% | — |
| `CNR-ILC/gs-aristoBERTo` | `contesto` | 59 | 27.12% | — | — | 45.76% | — | 53.4% | — |
| `CNR-ILC/gs-Logion` | `spazio` | 237 | 39.66% | — | — | 57.38% | — | 57.1% | — |
| `CNR-ILC/gs-Logion` | `grammatica` | 203 | 37.93% | — | — | 55.67% | — | 56.6% | — |
| `CNR-ILC/gs-Logion` | `sintassi` | 218 | 38.07% | — | — | 55.50% | — | 56.3% | — |
| `CNR-ILC/gs-Logion` | `paleografia` | 85 | 35.29% | — | — | 47.06% | — | 55.3% | — |
| `CNR-ILC/gs-Logion` | `attestazioni` | 117 | 41.88% | — | — | 56.41% | — | 61.2% | — |
| `CNR-ILC/gs-Logion` | `contesto` | 59 | 30.51% | — | — | 45.76% | — | 53.6% | — |
| `CNR-ILC/gs-ithaca-tlg` | `spazio` | 237 | 54.43% | — | — | 66.24% | — | 57.2% | — |
| `CNR-ILC/gs-ithaca-tlg` | `grammatica` | 203 | 53.20% | — | — | 66.01% | — | 56.9% | — |
| `CNR-ILC/gs-ithaca-tlg` | `sintassi` | 218 | 51.83% | — | — | 65.14% | — | 56.4% | — |
| `CNR-ILC/gs-ithaca-tlg` | `paleografia` | 85 | 48.24% | — | — | 60.00% | — | 55.5% | — |
| `CNR-ILC/gs-ithaca-tlg` | `attestazioni` | 117 | 49.57% | — | — | 65.81% | — | 61.1% | — |
| `CNR-ILC/gs-ithaca-tlg` | `contesto` | 59 | 37.29% | — | — | 54.24% | — | 53.3% | — |

## 8. Efficienza, Token e Costi API

| Modello | Configurazione | Completati | Latenza Media (ms) | Input Token | Output Token | Costo Totale (USD) | Costo / 100 Casi (USD) | Cache Hit (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | No-RAG ($k=0$) | 250 | 1618.6 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-GreBerta` | **With-RAG ($k=5$)** | 250 | 1120.8 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-aristoBERTo` | No-RAG ($k=0$) | 250 | 1167.9 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-aristoBERTo` | **With-RAG ($k=5$)** | 250 | 1999.3 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-Logion` | No-RAG ($k=0$) | 250 | 1031.9 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-Logion` | **With-RAG ($k=5$)** | 250 | 1813.5 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-ithaca-tlg` | No-RAG ($k=0$) | 250 | 2704.0 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |
| `CNR-ILC/gs-ithaca-tlg` | **With-RAG ($k=5$)** | 250 | 3466.3 | 0 | 0 | $0.0000 | $0.0000 | 0.0% |