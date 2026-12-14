# Valutazione Impatto RAG su `rag-test-dataset.csv`

- **Casi valutati**: `500` (difficoltà: `{'1': 173, '2': 186, '3': 141}`) | **Split**: `test` (`eval/results/rag_test_split_500.json`)
- **Corpus RAG indicizzato**: `20000` passaggi (`top_k=5`)
- **Vincolo lunghezza**: `dots_adaptive` | **Categorie TLG**: `True` | **ICL**: `k=4` (`dense_centered:CNR-ILC/gs-GreBerta`)

## 1. Confronto Comparativo Multi-Modello (No-RAG vs With-RAG / Compiled)

| Modello | Configurazione | Casi | Top-1 Strict (%) | Top-5 Strict (%) | Top-15 Strict (%) | Top-20 Strict (%) | Top-1 Plaus. (%) | Top-5 Plaus. (%) | Char Acc (%) | MRR (%) | Len@1 (%) | Ground@1 (%) | Reason. Align (%) | Fallback (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `openai/gpt-6.2-astra` | No-RAG ($k=0$) | 458 | 80.35% | 86.03% | 87.12% | 87.34% | 81.22% | 87.12% | 84.54% | 82.92% | 100.0% | 0.0% | 63.9% | 0.0% |
| `openai/gpt-6.2-astra` | No-RAG + TLG Lexicon [offline] | 458 | 80.35% | 86.03% | 86.90% | 87.34% | 81.22% | 87.12% | 84.25% | 82.92% | 100.0% | 0.0% | 63.9% | 0.0% |
| `openai/gpt-6.2-astra` | **With-RAG ($k=5$)** | 274 | 86.86% | 93.07% | 95.99% | 95.99% | 88.32% | 94.16% | 88.93% | 89.49% | 100.0% | 78.1% | 64.6% | 0.0% |
| `openai/gpt-6.2-astra` | *Delta ($\Delta$ RAG)* | 274 | +6.51% (ns) | +7.04% (ns) | +8.87% | +8.65% | +7.10% | +7.04% | +4.39% | +6.57% | +0.0% | +78.1% | +0.7% | — |

## 2. Breakdown per Difficoltà (`1`, `2`, `3`)

| Modello | Diff. | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | With-RAG Plaus. Top-5 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `openai/gpt-6.2-astra` | 1 | 173 | 94.80% | **96.53%** | — | +1.73% | **98.84%** | — | 98.84% |
| `openai/gpt-6.2-astra` | 2 | 101 | 83.33% | **70.30%** | — | -13.03% | **83.17%** | — | 86.14% |
| `openai/gpt-6.2-astra` | 3 | 0 | 49.49% | **0.00%** | — | -49.49% | **0.00%** | — | 0.00% |

## 3. Breakdown Single-Word vs Multi-Word

| Modello | Struttura | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 | With-RAG Char Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `openai/gpt-6.2-astra` | `single_word` | 274 | 88.37% | **86.86%** | — | 93.07% | 88.93% |
| `openai/gpt-6.2-astra` | `multi_word` | 0 | 50.52% | **0.00%** | — | 0.00% | 0.00% |

## 4. Breakdown per Papiro e Copertura nel Corpus RAG

| Modello | Papiro | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `openai/gpt-6.2-astra` | **PHerc. 1004** | 77 | 81.19% | **85.71%** | — | 93.51% |
| `openai/gpt-6.2-astra` | **PHerc. 1014** | 4 | 64.71% | **100.00%** | — | 100.00% |
| `openai/gpt-6.2-astra` | **PHerc. 1018** | 11 | 57.14% | **45.45%** | — | 63.64% |
| `openai/gpt-6.2-astra` | **PHerc. 1020** | 53 | 94.74% | **96.23%** | — | 96.23% |
| `openai/gpt-6.2-astra` | **PHerc. 1021** | 27 | 93.46% | **100.00%** | — | 100.00% |
| `openai/gpt-6.2-astra` | **PHerc. 1032** | 91 | 74.04% | **82.42%** | — | 92.31% |
| `openai/gpt-6.2-astra` | **PHerc. 1390** | 10 | 81.82% | **90.00%** | — | 90.00% |
| `openai/gpt-6.2-astra` | **PHerc. 1506** | 0 | 53.12% | **0.00%** | — | 0.00% |
| `openai/gpt-6.2-astra` | **PHerc. 164** | 1 | 25.00% | **100.00%** | — | 100.00% |

### Copertura Lessicale del Gold nel Corpus (`Attested` vs `Unattested`)

| Modello | Copertura Gold | Sottoinsieme | Casi | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | With-RAG Top-5 |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `openai/gpt-6.2-astra` | 44.2% | Attestato nel Corpus | 221 | 89.59% | **90.50%** | +0.91% | 95.93% |
| `openai/gpt-6.2-astra` | 44.2% | Non Attestato | 53 | 71.73% | **71.70%** | -0.03% | 81.13% |

## 5. Attribuzione Retrieval × Generazione (3 Fasce Disgiunte)

| Modello | Fascia Retrieval | Casi | Quota (%) | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | No-RAG Top-5 | With-RAG Top-5 | $\Delta$ Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `openai/gpt-6.2-astra` | Gold in Top-5 Passages | 162 | 32.4% | 95.68% | **98.15%** | +2.47% | 97.53% | **100.00%** | +2.47% |
| `openai/gpt-6.2-astra` | Solo Indice Globale (Mancato in Top-K) | 59 | 11.8% | 72.88% | **69.49%** | -3.39% | 91.53% | **84.75%** | -6.78% |
| `openai/gpt-6.2-astra` | Non Attestato nel Corpus | 53 | 55.8% | 71.73% | **71.70%** | -0.03% | 76.79% | **81.13%** | +4.34% |

## 6. Analisi Statistica Accoppiata (Helped/Hurt, McNemar Esatto + Holm-Bonferroni & Bootstrap CI 95%)

| Modello | Confronto | Metrica | Casi | Both Right | Helped ($b$) | Hurt ($c$) | Both Wrong | $\Delta$ [CI 95%] | McNemar $p$ | $p_{\text{Holm}}$ | Sig. |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `openai/gpt-6.2-astra` | No-RAG vs With-RAG | Top-1 Strict | 274 | 231 | 7 | 8 | 28 | -0.36% [-3.28, +2.55] | 1.000000 | 1.000000 | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs With-RAG | Top-5 Strict | 274 | 251 | 4 | 8 | 11 | -1.46% [-4.01, +0.73] | 0.387695 | 0.387695 | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs With-RAG | Top-5 Plaus. | 274 | 255 | 3 | 6 | 10 | -1.09% [-3.28, +1.09] | 0.507812 | 0.507812 | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs +TLG Lexicon | Top-1 Strict | 458 | 368 | 0 | 0 | 90 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs +TLG Lexicon | Top-5 Strict | 458 | 394 | 0 | 0 | 64 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs +TLG Lexicon | Top-5 Plaus. | 458 | 399 | 0 | 0 | 59 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | +TLG Lexicon vs With-RAG | Top-1 Strict | 274 | 231 | 7 | 8 | 28 | -0.36% [-3.28, +2.55] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | +TLG Lexicon vs With-RAG | Top-5 Strict | 274 | 251 | 4 | 8 | 11 | -1.46% [-4.01, +0.73] | 0.387695 | — | `ns` |
| `openai/gpt-6.2-astra` | +TLG Lexicon vs With-RAG | Top-5 Plaus. | 274 | 255 | 3 | 6 | 10 | -1.09% [-3.28, +1.09] | 0.507812 | — | `ns` |

## 7. Breakdown per Categoria/Tag di Ragionamento (`by_motivation`)

| Modello | Tag Ragionamento | Casi | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | Reason. Align Base (%) | Reason. Align Comp (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `openai/gpt-6.2-astra` | `spazio` | 267 | 86.89% | — | — | 92.88% | — | 64.7% | — |
| `openai/gpt-6.2-astra` | `grammatica` | 211 | 86.73% | — | — | 92.42% | — | 66.5% | — |
| `openai/gpt-6.2-astra` | `sintassi` | 219 | 85.84% | — | — | 92.24% | — | 66.2% | — |
| `openai/gpt-6.2-astra` | `paleografia` | 102 | 86.27% | — | — | 93.14% | — | 63.2% | — |
| `openai/gpt-6.2-astra` | `attestazioni` | 158 | 83.54% | — | — | 90.51% | — | 65.8% | — |
| `openai/gpt-6.2-astra` | `contesto` | 57 | 85.96% | — | — | 91.23% | — | 66.0% | — |

## 8. Efficienza, Token e Costi API

| Modello | Configurazione | Completati | Latenza Media (ms) | Input Token | Output Token | Costo Totale (USD) | Costo / 100 Casi (USD) | Cache Hit (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `openai/gpt-6.2-astra` | No-RAG ($k=0$) | 458 | 29850.6 | 2,462,376 | 354,057 | $30.1708 | $6.5875 | 0.0% |
| `openai/gpt-6.2-astra` | **With-RAG ($k=5$)** | 274 | 22538.7 | 3,321,932 | 213,629 | $36.6398 | $13.3722 | 0.0% |

## 9. Scomposizione Lessico Statico vs Retrieval Contestuale (`No-RAG → +TLG Lexicon → +Full RAG`)

| Modello | Pure No-RAG Top-1 | +TLG Lexicon Top-1 | Full RAG Top-1 | $\Delta$ Lexicon (Top-1) | $\Delta$ Context RAG (Top-1) | Pure No-RAG Top-5 | +TLG Lexicon Top-5 | Full RAG Top-5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `openai/gpt-6.2-astra` | 80.35% | 80.35% | **86.86%** | +0.00% | +6.51% | 86.03% | 86.03% | **93.07%** |