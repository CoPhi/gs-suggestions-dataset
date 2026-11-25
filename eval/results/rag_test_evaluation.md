# Valutazione Impatto RAG su `rag-test-dataset.csv`

- **Casi valutati**: `250` (difficoltà: `{'1': 92, '2': 92, '3': 66}`)
- **Corpus RAG indicizzato**: `20000` passaggi (`top_k=5`)
- **Vincolo lunghezza**: `dots_adaptive` | **Categorie TLG**: `True`

## 1. Confronto Comparativo Multi-Modello (No-RAG vs With-RAG)

| Modello | Configurazione | Casi | Top-1 Strict (%) | Top-5 Strict (%) | Top-20 Strict (%) | Top-1 Plaus. (%) | Top-5 Plaus. (%) | Char Acc (%) | MRR (%) | Fallback (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | No-RAG ($k=0$) | 250 | 22.80% | 36.80% | 45.60% | 24.00% | 38.80% | 23.29% | 28.81% | 0.0% |
| `CNR-ILC/gs-GreBerta` | **With-RAG ($k=5$)** | 250 | 39.60% | 58.00% | 65.20% | 42.00% | 60.00% | 46.99% | 47.87% | 0.0% |
| `CNR-ILC/gs-GreBerta` | *Delta ($\Delta$ RAG)* | 250 | +16.80% | +21.20% | +19.60% | +18.00% | +21.20% | +23.70% | +19.06% | — |
| `CNR-ILC/gs-aristoBERTo` | No-RAG ($k=0$) | 250 | 11.20% | 18.80% | 29.60% | 12.40% | 21.20% | 15.93% | 15.37% | 0.0% |
| `CNR-ILC/gs-aristoBERTo` | **With-RAG ($k=5$)** | 250 | 33.60% | 51.60% | 59.60% | 36.80% | 54.80% | 40.64% | 41.04% | 0.0% |
| `CNR-ILC/gs-aristoBERTo` | *Delta ($\Delta$ RAG)* | 250 | +22.40% | +32.80% | +30.00% | +24.40% | +33.60% | +24.71% | +25.67% | — |
| `CNR-ILC/gs-Logion` | No-RAG ($k=0$) | 250 | 12.40% | 20.00% | 30.80% | 14.40% | 21.60% | 8.41% | 16.25% | 0.0% |
| `CNR-ILC/gs-Logion` | **With-RAG ($k=5$)** | 250 | 36.80% | 52.00% | 58.80% | 39.20% | 56.00% | 41.21% | 43.41% | 0.0% |
| `CNR-ILC/gs-Logion` | *Delta ($\Delta$ RAG)* | 250 | +24.40% | +32.00% | +28.00% | +24.80% | +34.40% | +32.80% | +27.16% | — |

## 2. Breakdown per Difficoltà (`1`, `2`, `3`)

| Modello | Diff. | Casi | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | No-RAG Top-5 | With-RAG Top-5 | $\Delta$ Top-5 | With-RAG Plaus. Top-5 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | 1 | 92 | 38.04% | **67.39%** | +29.35% | 58.70% | **90.22%** | +31.52% | 91.30% |
| `CNR-ILC/gs-GreBerta` | 2 | 92 | 20.65% | **35.87%** | +15.22% | 38.04% | **60.87%** | +22.83% | 64.13% |
| `CNR-ILC/gs-GreBerta` | 3 | 66 | 4.55% | **6.06%** | +1.51% | 4.55% | **9.09%** | +4.54% | 10.61% |
| `CNR-ILC/gs-aristoBERTo` | 1 | 92 | 18.48% | **57.61%** | +39.13% | 33.70% | **82.61%** | +48.91% | 82.61% |
| `CNR-ILC/gs-aristoBERTo` | 2 | 92 | 10.87% | **31.52%** | +20.65% | 16.30% | **54.35%** | +38.05% | 60.87% |
| `CNR-ILC/gs-aristoBERTo` | 3 | 66 | 1.52% | **3.03%** | +1.51% | 1.52% | **4.55%** | +3.03% | 7.58% |
| `CNR-ILC/gs-Logion` | 1 | 92 | 21.74% | **59.78%** | +38.04% | 30.43% | **83.70%** | +53.27% | 83.70% |
| `CNR-ILC/gs-Logion` | 2 | 92 | 9.78% | **36.96%** | +27.18% | 20.65% | **53.26%** | +32.61% | 60.87% |
| `CNR-ILC/gs-Logion` | 3 | 66 | 3.03% | **4.55%** | +1.52% | 4.55% | **6.06%** | +1.51% | 10.61% |

## 3. Breakdown Single-Word vs Multi-Word

| Modello | Struttura | Casi | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | With-RAG Char Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | `single_word` | 188 | 29.79% | **52.13%** | +22.34% | 76.60% | 57.41% |
| `CNR-ILC/gs-GreBerta` | `multi_word` | 62 | 1.61% | **1.61%** | +0.00% | 1.61% | 15.38% |
| `CNR-ILC/gs-aristoBERTo` | `single_word` | 188 | 14.89% | **44.68%** | +29.79% | 68.62% | 50.40% |
| `CNR-ILC/gs-aristoBERTo` | `multi_word` | 62 | 0.00% | **0.00%** | +0.00% | 0.00% | 11.06% |
| `CNR-ILC/gs-Logion` | `single_word` | 188 | 16.49% | **48.94%** | +32.45% | 69.15% | 51.62% |
| `CNR-ILC/gs-Logion` | `multi_word` | 62 | 0.00% | **0.00%** | +0.00% | 0.00% | 9.62% |

## 4. Breakdown per Papiro e Copertura nel Corpus RAG

| Modello | Papiro | Casi | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | With-RAG Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1004** | 31 | 12.90% | **32.26%** | +19.36% | 51.61% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1018** | 19 | 15.79% | **36.84%** | +21.05% | 47.37% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1020** | 74 | 35.14% | **55.41%** | +20.27% | 71.62% |
| `CNR-ILC/gs-GreBerta` | **PHerc. 1032** | 126 | 19.05% | **32.54%** | +13.49% | 53.17% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1004** | 31 | 16.13% | **32.26%** | +16.13% | 45.16% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1018** | 19 | 0.00% | **21.05%** | +21.05% | 42.11% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1020** | 74 | 18.92% | **52.70%** | +33.78% | 63.51% |
| `CNR-ILC/gs-aristoBERTo` | **PHerc. 1032** | 126 | 7.14% | **24.60%** | +17.46% | 47.62% |
| `CNR-ILC/gs-Logion` | **PHerc. 1004** | 31 | 3.23% | **35.48%** | +32.25% | 45.16% |
| `CNR-ILC/gs-Logion` | **PHerc. 1018** | 19 | 0.00% | **21.05%** | +21.05% | 31.58% |
| `CNR-ILC/gs-Logion` | **PHerc. 1020** | 74 | 24.32% | **51.35%** | +27.03% | 66.22% |
| `CNR-ILC/gs-Logion` | **PHerc. 1032** | 126 | 9.52% | **30.95%** | +21.43% | 48.41% |

### Copertura Lessicale del Gold nel Corpus (`Attested` vs `Unattested`)

| Modello | Copertura Gold | Sottoinsieme | Casi | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | With-RAG Top-5 |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `CNR-ILC/gs-GreBerta` | 60.4% | Attestato nel Corpus | 151 | 28.48% | **58.28%** | +29.80% | 82.78% |
| `CNR-ILC/gs-GreBerta` | 60.4% | Non Attestato | 99 | 14.14% | **11.11%** | -3.03% | 20.20% |
| `CNR-ILC/gs-aristoBERTo` | 60.4% | Attestato nel Corpus | 151 | 15.23% | **52.32%** | +37.09% | 81.46% |
| `CNR-ILC/gs-aristoBERTo` | 60.4% | Non Attestato | 99 | 5.05% | **5.05%** | +0.00% | 6.06% |
| `CNR-ILC/gs-Logion` | 60.4% | Attestato nel Corpus | 151 | 18.54% | **59.60%** | +41.06% | 82.12% |
| `CNR-ILC/gs-Logion` | 60.4% | Non Attestato | 99 | 3.03% | **2.02%** | -1.01% | 6.06% |