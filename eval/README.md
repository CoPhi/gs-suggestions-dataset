# Struttura della Directory `eval/`

Questa directory raccoglie i report di valutazione, le predizioni per-caso, i grafici publication-ready, le tabelle LaTeX, i manifest di split bloccati, i checkpoint di ripresa (`--resume`) e gli script storici di analisi del progetto.

## Struttura della cartella 

```text
eval/
├── __init__.py
├── README.md
├── legacy/                                # Script e notebook esplorativi iniziali
│   ├── topk_bert_models.ipynb
│   └── topk_ngrams.py
└── results/
    ├── plots/                             # Grafici publication-ready (PNG 300 DPI + SVG)
    ├── tables/                            # Tabelle LaTeX booktabs (latex_tables.tex)
    ├── manifests/                         # Split group-disjoint, subset e audit igiene dataset
    ├── predictions/                       # Report JSON/MD e predizioni CSV attive (N=500 + IR)
    │   └── steering_study/                # Report e casi dello studio controllato su Claude Opus 5.5
    ├── checkpoints/                       # Checkpoint JSONL per-caso per resume offline (gitignored)
    │   ├── rag_test_500/
    │   ├── steering_study/
    │   └── legacy_250/
    ├── logs/                              # Log wire-level delle chiamate LLM (gitignored)
    └── archive/                           # Output storici, smoke-test e snapshot parziali superati
```

## Rigenerazione Offline (Zero Chiamate API)

- **Ricalcolo metriche dai checkpoint JSONL** (incluse Top-15 e stime costi OpenRouter):
  - Modelli locali BERT/Ithaca: `make rag-recompute-dataset`
  - Open LLM (`Qwen2.5-72B`, `Llama-3.3-70B`): `uv run --no-sync python -m models.rag.evaluation --rag-test-csv rag-test-dataset.csv --models "Qwen/Qwen2.5-72B-Instruct,meta-llama/Llama-3.3-70B-Instruct" --top-k-passages 5 --split-manifest eval/results/manifests/rag_test_split_500.json --eval-split test --icl-demos 4 --ablate-zero-shot --gap-len-mode dots_adaptive --skip-compiled --recompute-only --checkpoint-dir eval/results/checkpoints/rag_test_500 --output-md eval/results/predictions/rag_test_llm_evaluation.md --output-csv eval/results/predictions/rag_test_llm_predictions.csv --output-json eval/results/predictions/rag_test_llm_evaluation.json`
  - Modelli Frontier: `make rag-recompute-dataset-frontier` (specificando i target dedicati)
- **Valutazione IR isolata (BM25 vs Dense vs Hybrid RRF)**:
  - `make rag-eval-retrieval`
- **Esportazione tabelle LaTeX (`eval/results/tables/latex_tables.tex`)**:
  - `make rag-export-latex`
- **Generazione grafici (`eval/results/plots/`)**:
  - `make rag-plot-dataset`
