# Valutazione Impatto RAG su `rag-test-dataset.csv`

- **Casi valutati**: `500` (difficoltà: `{'1': 173, '2': 186, '3': 141}`) | **Split**: `test` (`eval/results/rag_test_split_500.json`)
- **Corpus RAG indicizzato**: `20000` passaggi (`top_k=5`)
- **Vincolo lunghezza**: `dots_adaptive` | **Categorie TLG**: `True` | **ICL**: `k=4` (`dense_centered:CNR-ILC/gs-GreBerta`)

## 1. Confronto Comparativo Multi-Modello (No-RAG vs With-RAG / Compiled)

| Modello | Configurazione | Casi | Top-1 Strict (%) | Top-5 Strict (%) | Top-15 Strict (%) | Top-20 Strict (%) | Top-1 Plaus. (%) | Top-5 Plaus. (%) | Char Acc (%) | MRR (%) | Len@1 (%) | Ground@1 (%) | Reason. Align (%) | Fallback (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | No-RAG ($k=0$) | 500 | 78.40% | 85.80% | 88.20% | 88.40% | 79.20% | 86.80% | 82.88% | 81.94% | 100.0% | 0.0% | 0.0% | 0.0% |
| `anthropic/claude-opus-5-5` | No-RAG + TLG Lexicon [offline] | 500 | 78.40% | 86.20% | 88.20% | 88.40% | 79.20% | 87.20% | 83.08% | 82.00% | 100.0% | 0.0% | 0.0% | 0.0% |
| `anthropic/claude-opus-5-5` | **With-RAG ($k=5$)** | 500 | 73.00% | 84.00% | 88.20% | 88.80% | 74.60% | 85.40% | 79.56% | 77.94% | 99.8% | 68.0% | 0.0% | 0.0% |
| `anthropic/claude-opus-5-5` | *Delta ($\Delta$ RAG)* | 500 | -5.40% (**) | -1.80% (ns) | +0.00% | +0.40% | -4.60% (**) | -1.40% | -3.32% | -4.00% | -0.2% | +68.0% | +0.0% | — |

## 2. Breakdown per Difficoltà (`1`, `2`, `3`)

| Modello | Diff. | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | With-RAG Plaus. Top-5 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | 1 | 173 | 94.80% | **94.22%** | — | -0.58% | **98.27%** | — | 98.27% |
| `anthropic/claude-opus-5-5` | 2 | 186 | 81.18% | **74.73%** | — | -6.45% | **89.25%** | — | 91.40% |
| `anthropic/claude-opus-5-5` | 3 | 141 | 54.61% | **44.68%** | — | -9.93% | **59.57%** | — | 61.70% |

## 3. Breakdown Single-Word vs Multi-Word

| Modello | Struttura | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 | With-RAG Char Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | `single_word` | 361 | 87.53% | **83.66%** | — | 93.07% | 86.68% |
| `anthropic/claude-opus-5-5` | `multi_word` | 139 | 54.68% | **45.32%** | — | 60.43% | 61.07% |

## 4. Breakdown per Papiro e Copertura nel Corpus RAG

| Modello | Papiro | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | **PHerc. 1004** | 105 | 79.05% | **79.05%** | — | 85.71% |
| `anthropic/claude-opus-5-5` | **PHerc. 1014** | 21 | 71.43% | **61.90%** | — | 66.67% |
| `anthropic/claude-opus-5-5` | **PHerc. 1018** | 14 | 64.29% | **42.86%** | — | 64.29% |
| `anthropic/claude-opus-5-5` | **PHerc. 1020** | 59 | 94.92% | **89.83%** | — | 93.22% |
| `anthropic/claude-opus-5-5` | **PHerc. 1021** | 115 | 90.43% | **87.83%** | — | 94.78% |
| `anthropic/claude-opus-5-5` | **PHerc. 1032** | 116 | 72.41% | **61.21%** | — | 82.76% |
| `anthropic/claude-opus-5-5` | **PHerc. 1390** | 23 | 82.61% | **69.57%** | — | 86.96% |
| `anthropic/claude-opus-5-5` | **PHerc. 1506** | 43 | 48.84% | **48.84%** | — | 60.47% |
| `anthropic/claude-opus-5-5` | **PHerc. 164** | 4 | 25.00% | **25.00%** | — | 25.00% |

### Copertura Lessicale del Gold nel Corpus (`Attested` vs `Unattested`)

| Modello | Copertura Gold | Sottoinsieme | Casi | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | With-RAG Top-5 |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | 58.8% | Attestato nel Corpus | 294 | 87.41% | **87.41%** | +0.00% | 94.90% |
| `anthropic/claude-opus-5-5` | 58.8% | Non Attestato | 206 | 65.53% | **52.43%** | -13.10% | 68.45% |

## 5. Attribuzione Retrieval × Generazione (3 Fasce Disgiunte)

| Modello | Fascia Retrieval | Casi | Quota (%) | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | No-RAG Top-5 | With-RAG Top-5 | $\Delta$ Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | Gold in Top-5 Passages | 210 | 42.0% | 90.95% | **95.24%** | +4.29% | 96.19% | **98.10%** | +1.91% |
| `anthropic/claude-opus-5-5` | Solo Indice Globale (Mancato in Top-K) | 84 | 16.8% | 78.57% | **67.86%** | -10.71% | 86.90% | **86.90%** | +0.00% |
| `anthropic/claude-opus-5-5` | Non Attestato nel Corpus | 206 | 41.2% | 65.53% | **52.43%** | -13.10% | 74.76% | **68.45%** | -6.31% |

## 6. Analisi Statistica Accoppiata (Helped/Hurt, McNemar Esatto + Holm-Bonferroni & Bootstrap CI 95%)

| Modello | Confronto | Metrica | Casi | Both Right | Helped ($b$) | Hurt ($c$) | Both Wrong | $\Delta$ [CI 95%] | McNemar $p$ | $p_{\text{Holm}}$ | Sig. |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `anthropic/claude-opus-5-5` | No-RAG vs With-RAG | Top-1 Strict | 500 | 346 | 19 | 46 | 89 | -5.40% [-8.40, -2.40] | 0.001090 | 0.001090 | `**` |
| `anthropic/claude-opus-5-5` | No-RAG vs With-RAG | Top-5 Strict | 500 | 404 | 16 | 25 | 55 | -1.80% [-4.20, +0.80] | 0.211024 | 0.211024 | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs With-RAG | Top-5 Plaus. | 500 | 410 | 17 | 24 | 49 | -1.40% [-4.00, +1.20] | 0.348889 | 0.348889 | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs +TLG Lexicon | Top-1 Strict | 500 | 392 | 0 | 0 | 108 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs +TLG Lexicon | Top-5 Strict | 500 | 429 | 2 | 0 | 69 | +0.40% [+0.00, +1.00] | 0.500000 | — | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs +TLG Lexicon | Top-5 Plaus. | 500 | 434 | 2 | 0 | 64 | +0.40% [+0.00, +1.00] | 0.500000 | — | `ns` |
| `anthropic/claude-opus-5-5` | +TLG Lexicon vs With-RAG | Top-1 Strict | 500 | 346 | 19 | 46 | 89 | -5.40% [-8.40, -2.40] | 0.001090 | — | `**` |
| `anthropic/claude-opus-5-5` | +TLG Lexicon vs With-RAG | Top-5 Strict | 500 | 405 | 15 | 26 | 54 | -2.20% [-4.60, +0.40] | 0.117275 | — | `ns` |
| `anthropic/claude-opus-5-5` | +TLG Lexicon vs With-RAG | Top-5 Plaus. | 500 | 411 | 16 | 25 | 48 | -1.80% [-4.40, +0.60] | 0.211024 | — | `ns` |

## 7. Breakdown per Categoria/Tag di Ragionamento (`by_motivation`)

| Modello | Tag Ragionamento | Casi | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | Reason. Align Base (%) | Reason. Align Comp (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | `spazio` | 492 | 73.17% | — | — | 83.94% | — | 0.0% | — |
| `anthropic/claude-opus-5-5` | `grammatica` | 429 | 71.10% | — | — | 82.52% | — | 0.0% | — |
| `anthropic/claude-opus-5-5` | `sintassi` | 437 | 70.71% | — | — | 82.38% | — | 0.0% | — |
| `anthropic/claude-opus-5-5` | `paleografia` | 163 | 76.07% | — | — | 87.12% | — | 0.0% | — |
| `anthropic/claude-opus-5-5` | `attestazioni` | 338 | 71.30% | — | — | 81.66% | — | 0.0% | — |
| `anthropic/claude-opus-5-5` | `contesto` | 155 | 69.03% | — | — | 81.29% | — | 0.0% | — |

## 8. Efficienza, Token e Costi API

| Modello | Configurazione | Completati | Latenza Media (ms) | Input Token | Output Token | Costo Totale (USD) | Costo / 100 Casi (USD) | Cache Hit (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | No-RAG ($k=0$) | 500 | 7117.8 | 2,247,016 | 313,225 | $15.2526 | $3.0505 | 0.0% |
| `anthropic/claude-opus-5-5` | **With-RAG ($k=5$)** | 500 | 7104.5 | 7,099,904 | 296,928 | $34.3382 | $6.8676 | 0.0% |

## 9. Scomposizione Lessico Statico vs Retrieval Contestuale (`No-RAG → +TLG Lexicon → +Full RAG`)

| Modello | Pure No-RAG Top-1 | +TLG Lexicon Top-1 | Full RAG Top-1 | $\Delta$ Lexicon (Top-1) | $\Delta$ Context RAG (Top-1) | Pure No-RAG Top-5 | +TLG Lexicon Top-5 | Full RAG Top-5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | 78.40% | 78.40% | **73.00%** | +0.00% | -5.40% | 85.80% | 86.20% | **84.00%** |