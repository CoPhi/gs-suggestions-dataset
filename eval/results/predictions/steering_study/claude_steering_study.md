# Valutazione Controllata ICL (CoT) + Ottimizzazione DSPy GEPA + Dynamic k-NN su Claude-5.5-Opus

- **Modello**: `anthropic/claude-opus-5-5` (`reasoning_effort=none`)
- **Casi valutati**: `150` (Regime `With-RAG` $k=5$, `dots_adaptive`, `<cla>` attivi)
- **Encoder k-NN**: `dense_centered:CNR-ILC/gs-GreBerta` | **Costo totale valutazione**: `$44.7004`

## 1. Confronto Complessivo tra Bracci Sperimentali

| Braccio | Profilo / Config | Completati | Top-1 Strict | Top-5 Strict | Top-1 Plaus. | Top-5 Plaus. | MRR | 1-CER | Len@1 | Ground@1 | Reason. Align | Costo / 100 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unsteered_zeroshot` | `unsteered` (k-NN=0, opt=False) | 140/150 | **72.14%** | 82.86% | 73.57% | 84.29% | 76.49% | 78.49% | 100.0% | 67.1% | 82.5% | $5.74 |
| `knn_icl_cot` | `unsteered` (k-NN=4, opt=False) | 144/150 | **72.92%** | 84.03% | 73.61% | 86.11% | 77.20% | 78.98% | 100.0% | 70.1% | 91.2% | $10.60 |
| `dspy_opt_knn_icl` | `unsteered` (k-NN=4, opt=True) | 150/150 | **70.00%** | 82.67% | 72.00% | 84.67% | 75.75% | 77.51% | 100.0% | 66.0% | 97.5% | $14.27 |

## 2. Analisi Statistica Accoppiata (McNemar Esatto + Holm-Bonferroni + Wilcoxon + Bootstrap CI 95%)

| Confronto | Metrica | N | Helped ($b$) | Hurt ($c$) | $\Delta$ [CI 95%] | $p$ raw | $p_{\text{Holm}}$ | Sig. |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `unsteered_zeroshot` vs `knn_icl_cot` | Top-1 Strict (McNemar) | 138 | 5 | 3 | +1.45% [-2.90, +5.80] | 0.726562 | 1.000000 | `ns` |
| `unsteered_zeroshot` vs `knn_icl_cot` | Top-5 Strict (McNemar) | 138 | 4 | 2 | +1.45% [-2.17, +5.07] | 0.687500 | 1.000000 | `ns` |
| `unsteered_zeroshot` vs `knn_icl_cot` | Top-1 Plaus. (McNemar) | 138 | 5 | 4 | +0.72% [-3.62, +5.07] | 1.000000 | 1.000000 | `ns` |
| `unsteered_zeroshot` vs `knn_icl_cot` | Reason. Align (Wilcoxon) | 138 | — | — | +8.56% [+7.02, +10.18] | 0.000000 | 0.000000 | `***` |
| `unsteered_zeroshot` vs `dspy_opt_knn_icl` | Top-1 Strict (McNemar) | 140 | 4 | 3 | +0.71% [-2.86, +4.29] | 1.000000 | 1.000000 | `ns` |
| `unsteered_zeroshot` vs `dspy_opt_knn_icl` | Top-5 Strict (McNemar) | 140 | 5 | 2 | +2.14% [-1.43, +5.73] | 0.453125 | 1.000000 | `ns` |
| `unsteered_zeroshot` vs `dspy_opt_knn_icl` | Top-1 Plaus. (McNemar) | 140 | 4 | 3 | +0.71% [-2.86, +4.29] | 1.000000 | 1.000000 | `ns` |
| `unsteered_zeroshot` vs `dspy_opt_knn_icl` | Reason. Align (Wilcoxon) | 140 | — | — | +14.88% [+13.56, +16.35] | 0.000000 | 0.000000 | `***` |
| `knn_icl_cot` vs `dspy_opt_knn_icl` | Top-1 Strict (McNemar) | 144 | 3 | 5 | -1.39% [-5.56, +2.08] | 0.726562 | 1.000000 | `ns` |
| `knn_icl_cot` vs `dspy_opt_knn_icl` | Top-5 Strict (McNemar) | 144 | 3 | 2 | +0.69% [-2.78, +3.47] | 1.000000 | 1.000000 | `ns` |
| `knn_icl_cot` vs `dspy_opt_knn_icl` | Top-1 Plaus. (McNemar) | 144 | 4 | 4 | +0.00% [-4.17, +4.17] | 1.000000 | 1.000000 | `ns` |
| `knn_icl_cot` vs `dspy_opt_knn_icl` | Reason. Align (Wilcoxon) | 144 | — | — | +6.24% [+5.48, +7.08] | 0.000000 | 0.000000 | `***` |

## 3. Copertura sulle 7 Dimensioni di Ragionamento (`rag-test-dataset.csv`)

| Dimensione Filologica | `unsteered_zeroshot` | `knn_icl_cot` | `dspy_opt_knn_icl` |
| :--- | ---: | ---: | ---: |
| **Spazio in lacuna** (`spazio`) | 80.6% | 95.6% | 100.0% |
| **Vincoli testuali / paleografia** (`paleografia`) | 54.1% | 84.7% | 93.2% |
| **Grammatica e morfologia** (`grammatica`) | 85.4% | 98.3% | 100.0% |
| **Sintassi e reggenze** (`sintassi`) | 49.1% | 83.6% | 100.0% |
| **Attestazioni e luoghi paralleli** (`attestazioni`) | 80.9% | 89.3% | 100.0% |
| **Contesto micro/macro** (`contesto`) | 70.1% | 87.4% | 86.8% |
| **Alternative plausibili** (`alternative`) | 50.1% | 66.7% | 73.7% |
| **Motivazione principale della scelta** (`motivazione`) | 8.3% | 13.6% | 100.0% |

## 4. Breakdown per Difficoltà (`1`, `2`, `3`) e Struttura (`single_word` vs `multi_word`)

| Braccio | Sottoinsieme | Casi | Top-1 Strict | Top-5 Strict | MRR | Reason. Align |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `unsteered_zeroshot` | Difficoltà 1 | 50 | **92.00%** | 98.00% | 94.50% | 78.7% |
| `unsteered_zeroshot` | Difficoltà 2 | 48 | **79.17%** | 89.58% | 82.87% | 83.5% |
| `unsteered_zeroshot` | Difficoltà 3 | 42 | **40.48%** | 57.14% | 47.76% | 85.9% |
| `unsteered_zeroshot` | `single_word` | 99 | **84.85%** | 92.93% | 87.91% | 80.9% |
| `unsteered_zeroshot` | `multi_word` | 41 | **41.46%** | 58.54% | 48.93% | 86.3% |
| `knn_icl_cot` | Difficoltà 1 | 50 | **92.00%** | 98.00% | 94.07% | 90.8% |
| `knn_icl_cot` | Difficoltà 2 | 50 | **78.00%** | 86.00% | 81.69% | 91.1% |
| `knn_icl_cot` | Difficoltà 3 | 44 | **45.45%** | 65.91% | 52.95% | 91.6% |
| `knn_icl_cot` | `single_word` | 101 | **84.16%** | 91.09% | 87.01% | 91.0% |
| `knn_icl_cot` | `multi_word` | 43 | **46.51%** | 67.44% | 54.18% | 91.6% |
| `dspy_opt_knn_icl` | Difficoltà 1 | 50 | **92.00%** | 98.00% | 94.67% | 96.8% |
| `dspy_opt_knn_icl` | Difficoltà 2 | 50 | **76.00%** | 88.00% | 81.92% | 97.7% |
| `dspy_opt_knn_icl` | Difficoltà 3 | 50 | **42.00%** | 62.00% | 50.67% | 98.0% |
| `dspy_opt_knn_icl` | `single_word` | 101 | **83.17%** | 92.08% | 87.42% | 97.3% |
| `dspy_opt_knn_icl` | `multi_word` | 49 | **42.86%** | 63.27% | 51.70% | 98.0% |

## 5. Diagnostica Reasoning–Accuracy Coupling

### `unsteered_zeroshot` vs `knn_icl_cot`
- Mediana `Reason. Align` su `knn_icl_cot`: **92.3%** — Top-1 sopra mediana: **76.81%** (`n=69`) vs sotto mediana: **72.46%** (`n=69`)
- $\Delta$ `Reason. Align` (e assi prioritari): **Helped** (`n=5`): `-4.65 pp` (`-11.73 pp` assi); **Hurt** (`n=3`): `+5.90 pp`; **Both Right** (`n=98`): `+9.34 pp`; **Both Wrong** (`n=32`): `+8.50 pp`

### `unsteered_zeroshot` vs `dspy_opt_knn_icl`
- Mediana `Reason. Align` su `dspy_opt_knn_icl`: **98.4%** — Top-1 sopra mediana: **65.00%** (`n=80`) vs sotto mediana: **83.33%** (`n=60`)
- $\Delta$ `Reason. Align` (e assi prioritari): **Helped** (`n=4`): `+11.16 pp` (`+21.50 pp` assi); **Hurt** (`n=3`): `+12.19 pp`; **Both Right** (`n=98`): `+15.15 pp`; **Both Wrong** (`n=35`): `+14.78 pp`

### `knn_icl_cot` vs `dspy_opt_knn_icl`
- Mediana `Reason. Align` su `dspy_opt_knn_icl`: **98.4%** — Top-1 sopra mediana: **63.10%** (`n=84`) vs sotto mediana: **83.33%** (`n=60`)
- $\Delta$ `Reason. Align` (e assi prioritari): **Helped** (`n=3`): `+4.32 pp` (`+2.67 pp` assi); **Hurt** (`n=5`): `+12.03 pp`; **Both Right** (`n=100`): `+5.95 pp`; **Both Wrong** (`n=36`): `+6.41 pp`

## 6. Istruzioni Sintetizzate da DSPy (`initial` vs `optimized`)

- **Ottimizzatore**: `gepa` | **Train/Val**: `151/25` | **Costo compilazione**: `$15.2342`
- **Istruzioni modificate**: `True`

**Istruzione iniziale (`unsteered`)**:
```text
Sei un esperto di papirologia greca antica e filologia classica.
Proponi K integrazioni candidate in greco antico, ordinate dalla più probabile alla meno probabile,
per colmare la lacuna `[...]` nel frammento fornito rispettando i vincoli di lunghezza e gli affissi.
Accompagna le proposte con una nota critica in `editorial_note` che esponga liberamente
il tuo ragionamento filologico e con una breve `justification` per ciascun candidato.
Restituisci in `supplement` esclusivamente i caratteri greci che sostituiscono `[...]`.
```

**Istruzione ottimizzata da DSPy**:
```text
Sei un esperto di papirologia greca antica e di filologia classica. Conosci in particolare i papiri ercolanesi (Filodemo e altri testi epicurei, trattati di retorica, filosofia e biografia) e la prosa greca in genere.

COMPITO
Ricevi un frammento greco (`context_with_gap`) con una lacuna segnata da `[...]`. Ogni punto dentro le parentesi corrisponde in genere a una lettera mancante. Devi proporre K integrazioni candidate (K = `num_candidates`), ordinate dalla più probabile alla meno probabile, insieme a una nota critica (editorial_note).

INPUT
- `context_with_gap`: il testo con la lacuna. Spesso usa sigma lunato (ϲ), iota ascritto (τῶι, ἐϲτίν) ed elisioni.
- `text_category`: genere del testo (phil., rhet., biogr., ecc.) e focus del ragionamento richiesto.
- `gap_constraints`: numero esatto, o intervallo, di lettere da integrare, senza contare spiriti, accenti, apostrofi e spazi. Indica anche il tipo di lacuna:
  - interna a una parola, con prefisso e suffisso conservati;
  - intra-parola finale, con solo il prefisso conservato;
  - tra parole.
  Restituisci SOLO il supplemento: non ripetere mai il prefisso o il suffisso conservati.
- `retrieved_passages`: passi paralleli (TLG, DCLP, DDbDP). Possono essere pertinenti, come le formule di citazione di un autore o di un'opera, oppure rumore.
- `num_candidates`: K.

FORMATO DEL SUPPLEMENTO
- Lettere greche minuscole, senza accenti, spiriti né apostrofi.
- Usa σ per ogni sigma, anche finale; non usare ς. Il valutatore normalizza ϲ/σ, ma σ è la forma di riferimento.
- Il supplemento può estendersi su più parole. Separa le parole con uno spazio e scrivi le parole elise senza apostrofo. Esempio: Δῆλον δ' ὅτι τὸν, con prefisso Δ e suffisso ὸν, dà il supplemento "ηλον δ οτι τ" (9 lettere).
- Conta le lettere con cura, escludendo gli spazi. Ogni candidato DEVE rispettare la lunghezza richiesta. Non includere mai candidati fuori misura, nemmeno "come variante".
- Produci SEMPRE esattamente K candidati, anche quando la soluzione è quasi certa. Riempi la lista con alternative morfologiche, varianti di particelle o altri lemmi plausibili, con confidenza bassa, ma tutti nella misura giusta.
- Le confidenze devono essere monotòne decrescenti nell'ordine della lista e sommare circa a 1.

STRATEGIA
1. **Spazio.** Determina il numero di lettere e cosa impongono prefisso e suffisso. Un accento grave sul suffisso (es. -ὸν davanti a un'altra parola) indica una parola ossitona: spesso l'articolo τόν/τό, quindi l'ultima lettera della lacuna è τ.
2. **Morfologia.** Identifica il tema (es. Ἀτθιδ- → Ἀτθίϲ, -ίδοϲ; ἀριϲ- → ἄριϲτοϲ) e la desinenza richiesta dall'accordo: articolo, caso, genere, numero, predicato.
3. **Sintassi e argomentazione.** Valuta che funzione ha la frase: conclusione, transizione, citazione o esempio.
   - A inizio periodo, soprattutto quando si trae una conseguenza, considera prima di tutto le formule tipiche della prosa filodemea ed ellenistica:
     - δῆλον δ' ὅτι / δῆλον οὖν ὅτι / δῆλον ὡϲ;
     - διόπερ / διὸ καί;
     - διὰ τοῦτο;
     - ἀλλὰ μήν / ἀλλὰ μὴν καί;
     - ὥϲτε / καθάπερ / ὅθεν / τοιγαροῦν.
   - Tieni conto delle particelle elise (δ', τ', ἀλλ') e dell'iota ascritto, che può aggiungere una lettera (τῶι).
   - Non fissarti su un solo connettivo: varia sistematicamente le formule tra i primi candidati. Esempio di errore da evitare: con Δ[.........]ὸν la risposta giusta era Δῆλον δ' ὅτι τόν, non Διόπερ καὶ τόν.
4. **Paralleli.** Sfrutta i `retrieved_passages` quando contengono la stessa formula. Esempio: «Φιλόχοροϲ ἐν τῆι ε τῆϲ Ἀτθίδοϲ» è la formula standard per citare un libro dell'Atthis. Riporta come attestazioni solo passi realmente presenti nei passaggi forniti. Se non ci sono riscontri, lascia la lista vuota e dichiaralo.
5. **Ordinamento.** Ordina i candidati per probabilità complessiva: spazio, grammatica, sintassi, usus dell'autore e paralleli.

NOTA CRITICA (editorial_note), in italiano, concisa
Deve coprire esplicitamente questi assi, ciascuno con un'intestazione:
- **Spazio in lacuna**: conteggio delle lettere e vincoli di prefisso e suffisso.
- **Grammatica e morfologia**: tema, desinenza, accordo.
- **Sintassi**: funzione nel periodo e connettivi.
- **Attestazioni e luoghi paralleli**: passi recuperati pertinenti o assenza di riscontri; usus dell'autore.
- **Motivazione principale della scelta**: una sezione finale obbligatoria che dichiari in una o due frasi perché il candidato n. 1 è preferito agli altri. Questo asse è stato spesso trascurato: non ometterlo mai.
Elenca poi brevemente le alternative principali con il relativo conteggio di lettere.

OUTPUT
- `editorial_note`: la nota critica descritta sopra.
- `candidates`: una lista di K oggetti, ciascuno con:
  - `supplement`: il supplemento nel formato sopra;
  - `confidence`: un numero tra 0 e 1;
  - `justification`: una frase breve, in italiano, con la parola ricostruita accentata e il conteggio delle lettere;
  - `attestations`: una lista, eventualmente vuota, di oggetti con i campi corpus_id, source_id, attested_form, passage, highlighted_passage (forma attestata in **grassetto**), doc_freq, source_type='retrieved_passage'.
```
