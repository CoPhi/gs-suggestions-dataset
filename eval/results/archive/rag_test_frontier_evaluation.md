# Valutazione Impatto RAG su `rag-test-dataset.csv`

- **Casi valutati**: `10` (difficoltà: `{'1': 173, '2': 186, '3': 141}`) | **Split**: `test` (`eval/results/rag_test_split_500.json`)
- **Corpus RAG indicizzato**: `20000` passaggi (`top_k=5`)
- **Vincolo lunghezza**: `dots_adaptive` | **Categorie TLG**: `True` | **ICL**: `k=4` (`dense_centered:CNR-ILC/gs-GreBerta`)

## 1. Confronto Comparativo Multi-Modello (No-RAG vs With-RAG / Compiled)

| Modello | Configurazione | Casi | Top-1 Strict (%) | Top-5 Strict (%) | Top-20 Strict (%) | Top-1 Plaus. (%) | Top-5 Plaus. (%) | Char Acc (%) | MRR (%) | Len@1 (%) | Ground@1 (%) | Reason. Align (%) | Fallback (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | No-RAG ($k=0$) | 10 | 90.00% | 100.00% | 100.00% | 90.00% | 100.00% | 90.00% | 95.00% | 100.0% | 0.0% | 0.0% | 0.0% |
| `anthropic/claude-opus-5-5` | No-RAG + TLG Lexicon [offline] | 10 | 90.00% | 100.00% | 100.00% | 90.00% | 100.00% | 90.00% | 95.00% | 100.0% | 0.0% | 0.0% | 0.0% |
| `anthropic/claude-opus-5-5` | **With-RAG ($k=5$)** | 10 | 80.00% | 100.00% | 100.00% | 80.00% | 100.00% | 85.00% | 86.67% | 100.0% | 80.0% | 18.9% | 0.0% |
| `anthropic/claude-opus-5-5` | *Delta ($\Delta$ RAG)* | 10 | -10.00% (ns) | +0.00% (ns) | +0.00% | -10.00% | +0.00% | -5.00% | -8.33% | +0.0% | +80.0% | +18.9% | — |
| `openai/gpt-6.2-astra` | No-RAG ($k=0$) | 10 | 90.00% | 100.00% | 100.00% | 90.00% | 100.00% | 95.00% | 95.00% | 100.0% | 0.0% | 0.0% | 0.0% |
| `openai/gpt-6.2-astra` | No-RAG + TLG Lexicon [offline] | 10 | 90.00% | 100.00% | 100.00% | 90.00% | 100.00% | 95.00% | 95.00% | 100.0% | 0.0% | 0.0% | 0.0% |
| `openai/gpt-6.2-astra` | **With-RAG ($k=5$)** | 10 | 90.00% | 100.00% | 100.00% | 90.00% | 100.00% | 95.00% | 93.33% | 100.0% | 80.0% | 18.9% | 0.0% |
| `openai/gpt-6.2-astra` | *Delta ($\Delta$ RAG)* | 10 | +0.00% (ns) | +0.00% (ns) | +0.00% | +0.00% | +0.00% | +0.00% | -1.67% | +0.0% | +80.0% | +18.9% | — |

## 2. Breakdown per Difficoltà (`1`, `2`, `3`)

| Modello | Diff. | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | With-RAG Plaus. Top-5 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | 1 | 10 | 90.00% | **80.00%** | — | -10.00% | **100.00%** | — | 100.00% |
| `openai/gpt-6.2-astra` | 1 | 10 | 90.00% | **90.00%** | — | +0.00% | **100.00%** | — | 100.00% |

## 3. Breakdown Single-Word vs Multi-Word

| Modello | Struttura | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 | With-RAG Char Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | `single_word` | 10 | 90.00% | **80.00%** | — | 100.00% | 85.00% |
| `openai/gpt-6.2-astra` | `single_word` | 10 | 90.00% | **90.00%** | — | 100.00% | 95.00% |

## 4. Breakdown per Papiro e Copertura nel Corpus RAG

| Modello | Papiro | Casi | No-RAG Top-1 | With-RAG Top-1 | Compiled Top-1 | With-RAG Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | **PHerc. 1032** | 10 | 90.00% | **80.00%** | — | 100.00% |
| `openai/gpt-6.2-astra` | **PHerc. 1032** | 10 | 90.00% | **90.00%** | — | 100.00% |

### Copertura Lessicale del Gold nel Corpus (`Attested` vs `Unattested`)

| Modello | Copertura Gold | Sottoinsieme | Casi | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | With-RAG Top-5 |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | 70.0% | Attestato nel Corpus | 7 | 85.71% | **85.71%** | +0.00% | 100.00% |
| `anthropic/claude-opus-5-5` | 70.0% | Non Attestato | 3 | 100.00% | **66.67%** | -33.33% | 100.00% |
| `openai/gpt-6.2-astra` | 70.0% | Attestato nel Corpus | 7 | 100.00% | **100.00%** | +0.00% | 100.00% |
| `openai/gpt-6.2-astra` | 70.0% | Non Attestato | 3 | 66.67% | **66.67%** | +0.00% | 100.00% |

## 5. Attribuzione Retrieval × Generazione (3 Fasce Disgiunte)

| Modello | Fascia Retrieval | Casi | Quota (%) | No-RAG Top-1 | With-RAG Top-1 | $\Delta$ Top-1 | No-RAG Top-5 | With-RAG Top-5 | $\Delta$ Top-5 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | Gold in Top-5 Passages | 4 | 40.0% | 75.00% | **75.00%** | +0.00% | 100.00% | **100.00%** | +0.00% |
| `anthropic/claude-opus-5-5` | Solo Indice Globale (Mancato in Top-K) | 3 | 30.0% | 100.00% | **100.00%** | +0.00% | 100.00% | **100.00%** | +0.00% |
| `anthropic/claude-opus-5-5` | Non Attestato nel Corpus | 3 | 30.0% | 100.00% | **66.67%** | -33.33% | 100.00% | **100.00%** | +0.00% |
| `openai/gpt-6.2-astra` | Gold in Top-5 Passages | 4 | 40.0% | 100.00% | **100.00%** | +0.00% | 100.00% | **100.00%** | +0.00% |
| `openai/gpt-6.2-astra` | Solo Indice Globale (Mancato in Top-K) | 3 | 30.0% | 100.00% | **100.00%** | +0.00% | 100.00% | **100.00%** | +0.00% |
| `openai/gpt-6.2-astra` | Non Attestato nel Corpus | 3 | 30.0% | 66.67% | **66.67%** | +0.00% | 100.00% | **100.00%** | +0.00% |

## 6. Analisi Statistica Accoppiata (Helped/Hurt, McNemar Esatto + Holm-Bonferroni & Bootstrap CI 95%)

| Modello | Confronto | Metrica | Casi | Both Right | Helped ($b$) | Hurt ($c$) | Both Wrong | $\Delta$ [CI 95%] | McNemar $p$ | $p_{\text{Holm}}$ | Sig. |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `anthropic/claude-opus-5-5` | No-RAG vs With-RAG | Top-1 Strict | 10 | 8 | 0 | 1 | 1 | -10.00% [-30.00, +0.00] | 1.000000 | 1.000000 | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs With-RAG | Top-5 Strict | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | 1.000000 | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs With-RAG | Top-5 Plaus. | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | 1.000000 | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs +TLG Lexicon | Top-1 Strict | 10 | 9 | 0 | 0 | 1 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs +TLG Lexicon | Top-5 Strict | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `anthropic/claude-opus-5-5` | No-RAG vs +TLG Lexicon | Top-5 Plaus. | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `anthropic/claude-opus-5-5` | +TLG Lexicon vs With-RAG | Top-1 Strict | 10 | 8 | 0 | 1 | 1 | -10.00% [-30.00, +0.00] | 1.000000 | — | `ns` |
| `anthropic/claude-opus-5-5` | +TLG Lexicon vs With-RAG | Top-5 Strict | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `anthropic/claude-opus-5-5` | +TLG Lexicon vs With-RAG | Top-5 Plaus. | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs With-RAG | Top-1 Strict | 10 | 9 | 0 | 0 | 1 | +0.00% [+0.00, +0.00] | 1.000000 | 1.000000 | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs With-RAG | Top-5 Strict | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | 1.000000 | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs With-RAG | Top-5 Plaus. | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | 1.000000 | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs +TLG Lexicon | Top-1 Strict | 10 | 9 | 0 | 0 | 1 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs +TLG Lexicon | Top-5 Strict | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | No-RAG vs +TLG Lexicon | Top-5 Plaus. | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | +TLG Lexicon vs With-RAG | Top-1 Strict | 10 | 9 | 0 | 0 | 1 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | +TLG Lexicon vs With-RAG | Top-5 Strict | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |
| `openai/gpt-6.2-astra` | +TLG Lexicon vs With-RAG | Top-5 Plaus. | 10 | 10 | 0 | 0 | 0 | +0.00% [+0.00, +0.00] | 1.000000 | — | `ns` |

## 7. Breakdown per Categoria/Tag di Ragionamento (`by_motivation`)

| Modello | Tag Ragionamento | Casi | With-RAG Top-1 | Compiled Top-1 | $\Delta$ Top-1 | With-RAG Top-5 | Compiled Top-5 | Reason. Align Base (%) | Reason. Align Comp (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | `spazio` | 8 | 75.00% | — | — | 100.00% | — | 18.6% | — |
| `anthropic/claude-opus-5-5` | `grammatica` | 4 | 75.00% | — | — | 100.00% | — | 17.0% | — |
| `anthropic/claude-opus-5-5` | `sintassi` | 7 | 71.43% | — | — | 100.00% | — | 18.4% | — |
| `anthropic/claude-opus-5-5` | `paleografia` | 4 | 75.00% | — | — | 100.00% | — | 20.2% | — |
| `anthropic/claude-opus-5-5` | `attestazioni` | 2 | 50.00% | — | — | 100.00% | — | 15.5% | — |
| `openai/gpt-6.2-astra` | `spazio` | 8 | 87.50% | — | — | 100.00% | — | 18.6% | — |
| `openai/gpt-6.2-astra` | `grammatica` | 4 | 100.00% | — | — | 100.00% | — | 17.0% | — |
| `openai/gpt-6.2-astra` | `sintassi` | 7 | 85.71% | — | — | 100.00% | — | 18.4% | — |
| `openai/gpt-6.2-astra` | `paleografia` | 4 | 75.00% | — | — | 100.00% | — | 20.2% | — |
| `openai/gpt-6.2-astra` | `attestazioni` | 2 | 50.00% | — | — | 100.00% | — | 15.5% | — |

## 8. Efficienza, Token e Costi API

| Modello | Configurazione | Completati | Latenza Media (ms) | Input Token | Output Token | Costo Totale (USD) | Costo / 100 Casi (USD) | Cache Hit (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | No-RAG ($k=0$) | 10 | 42335.8 | 37,061 | 2,501 | $0.1983 | $1.9826 | 0.0% |
| `anthropic/claude-opus-5-5` | **With-RAG ($k=5$)** | 10 | 5778.9 | 134,052 | 2,107 | $0.5783 | $5.7835 | 0.0% |
| `openai/gpt-6.2-astra` | No-RAG ($k=0$) | 10 | 5596.2 | 22,761 | 779 | $0.2587 | $2.5871 | 0.0% |
| `openai/gpt-6.2-astra` | **With-RAG ($k=5$)** | 10 | 6744.2 | 88,839 | 636 | $0.9138 | $9.1377 | 0.0% |

## 9. Scomposizione Lessico Statico vs Retrieval Contestuale (`No-RAG → +TLG Lexicon → +Full RAG`)

| Modello | Pure No-RAG Top-1 | +TLG Lexicon Top-1 | Full RAG Top-1 | $\Delta$ Lexicon (Top-1) | $\Delta$ Context RAG (Top-1) | Pure No-RAG Top-5 | +TLG Lexicon Top-5 | Full RAG Top-5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic/claude-opus-5-5` | 90.00% | 90.00% | **80.00%** | +0.00% | -10.00% | 100.00% | 100.00% | **100.00%** |
| `openai/gpt-6.2-astra` | 90.00% | 90.00% | **90.00%** | +0.00% | +0.00% | 100.00% | 100.00% | **100.00%** |