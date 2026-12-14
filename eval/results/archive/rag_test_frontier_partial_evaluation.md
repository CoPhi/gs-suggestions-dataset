# Valutazione Impatto RAG su `rag-test-dataset.csv`

- **Casi valutati**: `500` (difficoltà: `{'1': 173, '2': 186, '3': 141}`) | **Split**: `test` (`eval/results/rag_test_split_500.json`)
- **Corpus RAG indicizzato**: `20000` passaggi (`top_k=5`)
- **Vincolo lunghezza**: `dots_adaptive` | **Categorie TLG**: `True` | **ICL**: `k=4` (`dense_centered:CNR-ILC/gs-GreBerta`)

## 1. Confronto Comparativo Multi-Modello (No-RAG vs With-RAG / Compiled)

| Modello | Configurazione | Casi | Top-1 Strict (%) | Top-5 Strict (%) | Top-20 Strict (%) | Top-1 Plaus. (%) | Top-5 Plaus. (%) | Char Acc (%) | MRR (%) | Len@1 (%) | Ground@1 (%) | Reason. Align (%) | Fallback (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | No-RAG ($k=0$) | 15 | 93.33% | 100.00% | 100.00% | 93.33% | 100.00% | 93.33% | 96.67% | 100.0% | 0.0% | 76.5% | 0.0% |
| `anthropic/claude-opus-5-5` | No-RAG + TLG Lexicon [offline] | 15 | 93.33% | 100.00% | 100.00% | 93.33% | 100.00% | 93.33% | 96.67% | 100.0% | 0.0% | 76.5% | 0.0% |
| `anthropic/claude-opus-5-5` | **With-RAG ($k=5$)** | 9 | 77.78% | 100.00% | 100.00% | 77.78% | 100.00% | 83.33% | 85.19% | 100.0% | 77.8% | 77.8% | 0.0% |
| `anthropic/claude-opus-5-5` | *Delta ($\Delta$ RAG)* | 500 | -15.55% (ns) | +0.00% (ns) | +0.00% | -15.55% | +0.00% | -10.00% | -11.48% | +0.0% | +77.8% | +1.3% | — |
| `openai/gpt-6.2-astra` | No-RAG ($k=0$) | 299 | 87.63% | 94.98% | 96.32% | 88.29% | 95.65% | 90.10% | 90.91% | 100.0% | 0.0% | 63.1% | 0.0% |
| `openai/gpt-6.2-astra` | No-RAG + TLG Lexicon [offline] | 299 | 87.63% | 94.98% | 96.32% | 88.29% | 95.65% | 89.85% | 90.91% | 100.0% | 0.0% | 63.1% | 0.0% |
| `openai/gpt-6.2-astra` | **With-RAG ($k=5$)** | 10 | 90.00% | 100.00% | 100.00% | 90.00% | 100.00% | 95.00% | 93.33% | 100.0% | 80.0% | 60.3% | 0.0% |
| `openai/gpt-6.2-astra` | *Delta ($\Delta$ RAG)* | 500 | +2.37% (ns) | +5.02% (ns) | +3.68% | +1.71% | +4.35% | +4.90% | +2.42% | +0.0% | +80.0% | -2.7% | — |

## 2. Breakdown per Difficoltà (`1`, `2`, `3`)

| Modello | Diff. | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | With-RAG Plaus. Top-5 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | 1 | 9 | 93.33% | **77.78%** | — | -15.55% | **100.00%** | — | 100.00% |
| `anthropic/claude-opus-5-5` | 2 | 0 | 0.00% | **0.00%** | — | +0.00% | **0.00%** | — | 0.00% |
| `anthropic/claude-opus-5-5` | 3 | 0 | 0.00% | **0.00%** | — | +0.00% | **0.00%** | — | 0.00% |
| `openai/gpt-6.2-astra` | 1 | 10 | 94.80% | **90.00%** | — | -4.80% | **100.00%** | — | 100.00% |
| `openai/gpt-6.2-astra` | 2 | 0 | 77.78% | **0.00%** | — | -77.78% | **0.00%** | — | 0.00% |
| `openai/gpt-6.2-astra` | 3 | 0 | 0.00% | **0.00%** | — | +0.00% | **0.00%** | — | 0.00% |

## 3. Breakdown Single-Word vs Multi-Word

| Modello | Struttura | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 | With-RAG Char Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | `single_word` | 9 | 93.33% | **77.78%** | — | 100.00% | 83.33% |
| `anthropic/claude-opus-5-5` | `multi_word` | 0 | 0.00% | **0.00%** | — | 0.00% | 0.00% |
| `openai/gpt-6.2-astra` | `single_word` | 10 | 87.63% | **90.00%** | — | 100.00% | 95.00% |
| `openai/gpt-6.2-astra` | `multi_word` | 0 | 0.00% | **0.00%** | — | 0.00% | 0.00% |

## 4. Breakdown per Papiro e Copertura nel Corpus RAG

| Modello | Papiro | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | **PHerc. 1004** | 0 | 0.00% | **0.00%** | — | 0.00% |
| `anthropic/claude-opus-5-5` | **PHerc. 1014** | 0 | 0.00% | **0.00%** | — | 0.00% |
| `anthropic/claude-opus-5-5` | **PHerc. 1018** | 0 | 0.00% | **0.00%** | — | 0.00% |
| `anthropic/claude-opus-5-5` | **PHerc. 1020** | 0 | 0.00% | **0.00%** | — | 0.00% |
| `anthropic/claude-opus-5-5` | **PHerc. 1021** | 0 | 0.00% | **0.00%** | — | 0.00% |
| `anthropic/claude-opus-5-5` | **PHerc. 1032** | 9 | 93.33% | **77.78%** | — | 100.00% |
| `anthropic/claude-opus-5-5` | **PHerc. 1390** | 0 | 0.00% | **0.00%** | — | 0.00% |
| `anthropic/claude-opus-5-5` | **PHerc. 1506** | 0 | 0.00% | **0.00%** | — | 0.00% |
| `anthropic/claude-opus-5-5` | **PHerc. 164** | 0 | 0.00% | **0.00%** | — | 0.00% |
| `openai/gpt-6.2-astra` | **PHerc. 1004** | 0 | 85.39% | **0.00%** | — | 0.00% |
| `openai/gpt-6.2-astra` | **PHerc. 1014** | 0 | 100.00% | **0.00%** | — | 0.00% |
| `openai/gpt-6.2-astra` | **PHerc. 1018** | 0 | 63.64% | **0.00%** | — | 0.00% |
| `openai/gpt-6.2-astra` | **PHerc. 1020** | 0 | 96.23% | **0.00%** | — | 0.00% |
| `openai/gpt-6.2-astra` | **PHerc. 1021** | 0 | 95.00% | **0.00%** | — | 0.00% |
| `openai/gpt-6.2-astra` | **PHerc. 1032** | 10 | 83.52% | **90.00%** | — | 100.00% |
| `openai/gpt-6.2-astra` | **PHerc. 1390** | 0 | 90.00% | **0.00%** | — | 0.00% |
| `openai/gpt-6.2-astra` | **PHerc. 1506** | 0 | 0.00% | **0.00%** | — | 0.00% |
| `openai/gpt-6.2-astra` | **PHerc. 164** | 0 | 100.00% | **0.00%** | — | 0.00% |

### Copertura Lessicale del Gold nel Corpus (`Attested` vs `Unattested`)

| Modello | Copertura Gold | Sottoinsieme | Casi | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | With-RAG Top-5 |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | 1.2% | Attestato nel Corpus | 6 | 83.33% | **83.33%** | +0.00% | 100.00% |
| `anthropic/claude-opus-5-5` | 1.2% | Non Attestato | 3 | 100.00% | **66.67%** | -33.33% | 100.00% |
| `openai/gpt-6.2-astra` | 1.4% | Attestato nel Corpus | 7 | 100.00% | **100.00%** | +0.00% | 100.00% |
| `openai/gpt-6.2-astra` | 1.4% | Non Attestato | 3 | 87.33% | **66.67%** | -20.66% | 100.00% |

## 5. Attribuzione Retrieval × Generazione (3 Fasce Disgiunte)

| Modello | Fascia Retrieval | Casi | Quota (%) | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | No-RAG Top-5 | With-RAG Top-5 | $\Delta$ Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | Gold in Top-5 Passages | 3 | 0.6% | 66.67% | **66.67%** | +0.00% | 100.00% | **100.00%** | +0.00% |
| `anthropic/claude-opus-5-5` | Solo Indice Globale (Mancato in Top-K) | 3 | 0.6% | 100.00% | **100.00%** | +0.00% | 100.00% | **100.00%** | +0.00% |
| `anthropic/claude-opus-5-5` | Non Attestato nel Corpus | 3 | 98.8% | 100.00% | **66.67%** | -33.33% | 100.00% | **100.00%** | +0.00% |
| `openai/gpt-6.2-astra` | Gold in Top-5 Passages | 4 | 0.8% | 100.00% | **100.00%** | +0.00% | 100.00% | **100.00%** | +0.00% |
| `openai/gpt-6.2-astra` | Solo Indice Globale (Mancato in Top-K) | 3 | 0.6% | 100.00% | **100.00%** | +0.00% | 100.00% | **100.00%** | +0.00% |
| `openai/gpt-6.2-astra` | Non Attestato nel Corpus | 3 | 98.6% | 87.33% | **66.67%** | -20.66% | 94.86% | **100.00%** | +5.14% |

## 6. Analisi Statistica Accoppiata (Helped/Hurt, McNemar Esatto + Holm-Bonferroni & Bootstrap CI 95%)

| Modello | Confronto | Metrica | Casi | Both Right | Helped ($b$) | Hurt ($c$) | Both Wrong | $\Delta$ [CI 95%] | McNemar $p$ | $p_{\text{Holm}}$ | Sig. |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `anthropic/claude-opus-5-5` | No-RAG vs With-RAG | Top-1 Strict | 9 | 7 | 0 | 1 | 1 | -11.11% [-33.33, +0.00] | 1.000000 | 1.000000 | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs With-RAG | Top-5 Strict | 9 | 9 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | 1.000000 | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs With-RAG | Top-5 Plaus. | 9 | 9 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | 1.000000 | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs +TLG Lexicon | Top-1 Strict | 15 | 14 | 0 | 0 | 1 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs +TLG Lexicon | Top-5 Strict | 15 | 15 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs +TLG Lexicon | Top-5 Plaus. | 15 | 15 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `anthropic/claude-opus-5-5` | +TLG Lexicon vs With-RAG | Top-1 Strict | 9 | 7 | 0 | 1 | 1 | -11.11% [-33.33, +0.00] | 1.000000 | — | `ns` |
| `anthropic/claude-opus-5-5` | +TLG Lexicon vs With-RAG | Top-5 Strict | 9 | 9 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `anthropic/claude-opus-5-5` | +TLG Lexicon vs With-RAG | Top-5 Plaus. | 9 | 9 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs With-RAG | Top-1 Strict | 10 | 9 | 0 | 0 | 1 | +0.00% [+0.00, +0.00] | 1.000000 | 1.000000 | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs With-RAG | Top-5 Strict | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | 1.000000 | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs With-RAG | Top-5 Plaus. | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | 1.000000 | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs +TLG Lexicon | Top-1 Strict | 299 | 262 | 0 | 0 | 37 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs +TLG Lexicon | Top-5 Strict | 299 | 284 | 0 | 0 | 15 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs +TLG Lexicon | Top-5 Plaus. | 299 | 286 | 0 | 0 | 13 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | +TLG Lexicon vs With-RAG | Top-1 Strict | 10 | 9 | 0 | 0 | 1 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | +TLG Lexicon vs With-RAG | Top-5 Strict | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | +TLG Lexicon vs With-RAG | Top-5 Plaus. | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |

## 7. Breakdown per Categoria/Tag di Ragionamento (`by_motivation`)

| Modello | Tag Ragionamento | Casi | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | Reason. Align Base (%) | Reason. Align Comp (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | `spazio` | 7 | 71.43% | — | — | 100.00% | — | 77.7% | — |
| `anthropic/claude-opus-5-5` | `grammatica` | 3 | 66.67% | — | — | 100.00% | — | 77.5% | — |
| `anthropic/claude-opus-5-5` | `sintassi` | 7 | 71.43% | — | — | 100.00% | — | 77.7% | — |
| `anthropic/claude-opus-5-5` | `paleografia` | 4 | 75.00% | — | — | 100.00% | — | 77.8% | — |
| `anthropic/claude-opus-5-5` | `attestazioni` | 2 | 50.00% | — | — | 100.00% | — | 78.4% | — |
| `anthropic/claude-opus-5-5` | `contesto` | 0 | 0.00% | — | — | 0.00% | — | 0.0% | — |
| `openai/gpt-6.2-astra` | `spazio` | 8 | 87.50% | — | — | 100.00% | — | 61.5% | — |
| `openai/gpt-6.2-astra` | `grammatica` | 4 | 100.00% | — | — | 100.00% | — | 65.1% | — |
| `openai/gpt-6.2-astra` | `sintassi` | 7 | 85.71% | — | — | 100.00% | — | 60.6% | — |
| `openai/gpt-6.2-astra` | `paleografia` | 4 | 75.00% | — | — | 100.00% | — | 58.0% | — |
| `openai/gpt-6.2-astra` | `attestazioni` | 2 | 50.00% | — | — | 100.00% | — | 57.2% | — |
| `openai/gpt-6.2-astra` | `contesto` | 0 | 0.00% | — | — | 0.00% | — | 0.0% | — |

## 8. Efficienza, Token e Costi API

| Modello | Configurazione | Completati | Latenza Media (ms) | Input Token | Output Token | Costo Totale (USD) | Costo / 100 Casi (USD) | Cache Hit (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | No-RAG ($k=0$) | 15 | 18538.5 | 131,053 | 23,508 | $0.9944 | $6.6291 | 0.0% |
| `anthropic/claude-opus-5-5` | **With-RAG ($k=5$)** | 9 | 23144.2 | 163,097 | 18,241 | $1.0172 | $11.3023 | 0.0% |
| `openai/gpt-6.2-astra` | No-RAG ($k=0$) | 299 | 29434.6 | 1,592,825 | 214,959 | $18.8469 | $6.3033 | 0.0% |
| `openai/gpt-6.2-astra` | **With-RAG ($k=5$)** | 10 | 11046.9 | 119,144 | 4,452 | $1.1808 | $11.8082 | 0.0% |

## 9. Scomposizione Lessico Statico vs Retrieval Contestuale (`No-RAG → +TLG Lexicon → +Full RAG`)

| Modello | Pure No-RAG Top-1 | +TLG Lexicon Top-1 | Full RAG Top-1 | $\Delta$ Lexicon (Top-1) | $\Delta$ Context RAG (Top-1) | Pure No-RAG Top-5 | +TLG Lexicon Top-5 | Full RAG Top-5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | 93.33% | 93.33% | **77.78%** | +0.00% | -15.55% | 100.00% | 100.00% | **100.00%** |
| `openai/gpt-6.2-astra` | 87.63% | 87.63% | **90.00%** | +0.00% | +2.37% | 94.98% | 94.98% | **100.00%** |