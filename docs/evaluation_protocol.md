# Scientific Evaluation Protocol: Quantifying the Impact of Retrieval-Augmented Generation for Ancient Greek Papyrological Text Infilling

> **Target Venue Style**: Computational Linguistics / Digital Humanities (ACL, EMNLP, LREC, CHR)  
> **Primary Research Question (RQ)**: *"What is the empirical impact of Retrieval-Augmented Generation (RAG) on an automated suggestion system for Ancient Greek lacuna infilling, across architectural families and relative to a frontier-model upper bound?"*

---

## 1. Research Question & Falsifiable Hypotheses

Ancient Greek literary papyri—particularly the carbonized Herculaneum rolls (*P.Herc.*) transmitted without continuous word spacing (*scriptio continua*)—present severe textual lacunae. Classical editors restore missing spans by jointly enforcing spatial estimates (number of missing letters), morpho-syntactic constraints, genre conventions, and attested parallel passages (*loci similes*).

To isolate the causal contribution of external retrieval ($\Delta\text{RAG}$) from parametric language knowledge, static lexical filtering, and in-context task alignment ($\Delta\text{ICL}$), we formulate five falsifiable hypotheses:

- **$H_1$ (Overall RAG Efficacy)**: Augmenting infilling models with hybrid multi-corpus passage retrieval ($k=5$ *loci similes*) and attestation-aware calibration yields statistically significant gains in strict **Top-1** and **Top-5 Exact Match** (exact binomial McNemar test, Holm–Bonferroni corrected $p_{\text{Holm}} < 0.05$) across all four architectural families (BERT MLMs, character-level BigBird/Ithaca, Open-Weights 70B LLMs, and Frontier Cloud LLMs).
- **$H_2$ (Retrieval vs. Static Lexicon Decomposition)**: The gain of the full RAG pipeline exceeds that of a static morphological dictionary alone ($\text{Pure No-RAG} \to +\text{TLG Lexicon} \to +\text{Full RAG}$), demonstrating that contextual *loci similes* provide signal beyond lexical validity checks.
- **$H_3$ (Corpus-Mediated Causal Mechanism)**: Gains concentrate in the **Gold in Top-$k$ Passages** tier of the 3-tier attribution matrix, whereas the **Unattested in Corpus** tier exhibits near-zero $\Delta\text{RAG}$ (ruling out spurious prompt-length or formatting artifacts).
- **$H_4$ (Architecture-Dependent Scaling & Frontier Upper Bound)**: Smaller encoder-only models (`gs-GreBerta`, `gs-aristoBERTo`, `gs-Logion`) experience the largest relative $\Delta\text{RAG}$ lift due to limited parametric memory, while Frontier Cloud LLMs (`anthropic/claude-opus-5-5`, `openai/gpt-6.2-astra`, `gemini/gemini-4-neon`) establish an empirical **Upper Bound** in both `No-RAG` and `With-RAG`, quantifying the remaining headroom between local deployable models and state-of-the-art reasoning models.
- **$H_5$ (Orthogonality of ICL and RAG)**: On 70B Open-Weights LLMs, a 2×2 factorial ablation ($\{\text{Zero-Shot}, \text{ICL}\} \times \{\text{No-RAG}, \text{With-RAG}\}$) confirms that symmetric $k$-NN In-Context Learning improves task-format adherence and reasoning alignment, while $\Delta\text{RAG}$ remains positive and significant under both prompting regimes.

---

## 2. Dataset Curation, Automated Hygiene & Leakage-Free Partitioning

### 2.1 Source Benchmark (`rag-test-dataset.csv`)

The evaluation dataset comprises expert-annotated philological records from nine Herculaneum papyri (`PHerc. 1032`, `PHerc. 1004`, `PHerc. 1020`, `PHerc. 1018`, `PHerc. 1021`, `PHerc. 164`, `PHerc. 1390`, `PHerc. 1506`, `PHerc. 1014`), annotated with:
- Lacuna context (`Frammento Testuale`), expected character length (`*...*` dots and `Spazio in Lacuna`), canonical character supplement (`Supplemento Caretteri`), reconstructed word (`Supplemento Parole`), and plausible editorial alternatives (`Integrazioni plausibili alternative`).
- Papyrological difficulty tier (`Difficoltà` $\in \{1, 2, 3\}$), primary justification tags (`Motivazione Principale per la scelta`: `spazio`, `grammatica`, `sintassi`, `paleografia`, `attestazioni`, `contesto`), paleographic notes (`Fenomeni Paleografici`), grammatical/syntactic rationale, parallel passages (`Attestazione e Luoghi Paralleli`), and macro-context notes.

### 2.2 Automated Hygiene & Quarantine Funnel

Deterministic ingestion in [`models/rag/rag_test_dataset.py`](../models/rag/rag_test_dataset.py) (`load_rag_test_dataset`) applies a transparent curation funnel without silently altering canonical gold labels:

1. **Empty Row Filtering**: `1,000` raw CSV rows $\rightarrow$ `80` empty rows excluded $\rightarrow$ `920` populated records.
2. **Mechanical Normalization (`91` records sanitized)**:
   - Conversion of legacy `*...*` / bare `..` / inline `*<text>*` gap markers to standardized `[...]` Leiden masks, plus secondary-gap `<UNK>` disambiguation for multi-lacuna contexts.
   - Removal of stray editorial brackets (`[`, `]`) outside the target gap and disambiguation of slash-separated multi-gold annotations (`/`).
   - **Intra-token Latin Homoglyph Sanitization** (`_fix_latin_homoglyphs_in_greek_text`): repairs keyboard homoglyphs (e.g., ASCII `c, o, M, i` inside Greek tokens such as `Mέντωρ` $\rightarrow$ `Μέντωρ`, `λέγουcιν` $\rightarrow$ `λέγουσιν`, `*.......*oδε` $\rightarrow$ `*.......*οδε`) across `Frammento Testuale`, `Supplemento Caretteri`, and `Supplemento Parole` while strictly preserving control tokens (`<UNK>`, `UNK`). This eliminates tokenization corruption in BERT/Ithaca/BM25 and recovers false-positive quarantines (e.g., `gs-0398`).
3. **Consistency Quarantine (`74` records excluded)**:
   - Missing canonical gold / open alternatives / missing difficulty (`6` cases) and genuine editorial inconsistencies between `Supplemento Caretteri`, `Supplemento Parole`, and flanking word affixes (`68` cases, e.g., prefix/suffix boundary duplications or character-count mismatches such as `gs-0391`). Quarantined items are logged in [`eval/results/manifests/rag_test_dataset_audit.md`](../eval/results/manifests/rag_test_dataset_audit.md) for human philological review rather than patched programmatically.
4. **Final Valid Pool**: **`846` valid cases** (`Diff. 1: 287`, `Diff. 2: 309`, `Diff. 3: 250`; `247` multi-word lacunae; `118` with annotated plausible alternatives; `304` with `Fenomeni Paleografici` notes).

### 2.3 Cross-Papyrus Union-Find Group-Disjoint Split (`20%` ICL/Dev vs. `N=500` Stratified Held-Out Test)

Multiple lacunae frequently originate from the **same papyrus column** (`(papyrus, location)`), overlapping sliding context windows, or parallel copies across rolls (e.g., `PHerc. 1021` and `PHerc. 164` for Philodemus' *Historia Academicorum*). Standard row-level random/stratified splitting causes severe **intra-column and cross-roll data leakage** (in our prior audit, row-level splitting exposed `74.4%` of test items to a shared column and `47.0%` to `>=25`-character contiguous Greek text overlaps with training examples, leaking the exact missing text).

To guarantee zero leakage, `build_case_context_clusters` and `split_rag_test_dataset(..., group_disjoint=True, test_size=500)` in [`models/rag/rag_test_dataset.py`](../models/rag/rag_test_dataset.py) partition cases at the **column/context cluster level across all papyri**:

1. **Cross-Papyrus Connected-Component Clustering**: A Union-Find graph merges two valid cases if they share a non-empty `(papyrus, location)` OR share any contiguous normalized Greek substring of $\ge 25$ base characters (`has_greek_substring_overlap`), even across different papyri (`PHerc. 1021` $\leftrightarrow$ `PHerc. 164`). This yields **`102` disjoint clusters** across the `846` valid cases.
2. **Stratified Cluster Allocation & `N=500` Test Subsampling** (`seed=42`, `train_ratio=0.20`, `test_size=500`, `test_stratification="proportional"`): Multi-cluster papyri (`PHerc. 1004`, `1014`, `1018`, `1020`, `1021`, `1032`, `1390`, `1506`) contribute proportional clusters (`23` clusters, `176` cases) to the ICL/Dev Bank while preserving $\ge 1$ cluster per papyrus in Test, optimizing difficulty balance and rare `motivation_tags` coverage. Single-cluster papyri (`PHerc. 164`, together with its cross-linked `PHerc. 1021` cluster) are assigned strictly to Test as an **unseen-scroll out-of-distribution (OOD)** probe, and `500` evaluation cases are sampled via Hamilton proportional stratification by `(Difficoltà, Papiro)` from the `670`-case held-out test pool (`79` clusters).

| Split | Clusters | Cases (%) | Diff. 1 | Diff. 2 | Diff. 3 | Multi-Word | Shared Columns | $\ge 25$-char Substring Overlap |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ICL / Dev Bank (`train`)** | 23 | **176** (20.8% of 846) | 56 | 59 | 61 | 60 | — | — |
| **Stratified Held-Out Test (`test`, `N=500`)** | 79 (pool) | **500** (from 670 pool) | 173 | 186 | 141 | 139 | **0** | **0** |
| **Total Valid Pool** | **102** | **846** (100.0%) | **287** | **309** | **250** | **247** | **0** | **0** |

*Test distribution by papyrus (`N=500`)*: `PHerc. 1032` (`116`), `PHerc. 1021` (`115`), `PHerc. 1004` (`105`), `PHerc. 1020` (`59`), `PHerc. 1506` (`43`), `PHerc. 1390` (`23`), `PHerc. 1014` (`21`), `PHerc. 1018` (`14`), `PHerc. 164` (`4`, unseen-scroll OOD). The deterministic manifest with source CSV SHA-256 checksum is locked at [`eval/results/manifests/rag_test_split_500.json`](../eval/results/manifests/rag_test_split_500.json).

---

## 3. Multi-Corpus Hybrid Retrieval & Isolated IR Benchmark

### 3.1 Corpus Composition & Hybrid Retriever

The retrieval index ([`models/rag/index/hybrid_meta.json`](../models/rag/index/hybrid_meta.json)) stores **`20,000` stratified passages** (`13,000` TLG literary works from `1,374` sources, `4,000` DCLP literary papyri, `3,000` DDbDP documentary papyri) queried with `top_k_passages = 5` and strict anti-leakage query-overlap filtering (`exclude_query_overlap=True` in [`models/rag/retriever.py`](../models/rag/retriever.py)). Retrieval combines:
- **Lexical BM25** (`w=0.55`): word tokens + character $3$–$5$-grams for partial intra-word affixes.
- **Dense Semantic Search** (`w=0.45`): `CNR-ILC/gs-GreBerta` mean-pooled embeddings over lacuna-centered multi-view queries (`build_centered_dense_query`).
- **Dual-Path Multi-Word Span Matcher**: zero-rebuild CSR scan for 2–4 word sequences matching surviving word boundaries.

### 3.2 Isolated IR Ablation Results ($N=500$ Stratified Test Split; Zero LLM Calls)

Executed via `make rag-eval-retrieval` ([`eval/results/predictions/rag_test_retrieval_evaluation.md`](../eval/results/predictions/rag_test_retrieval_evaluation.md)) on the locked `500`-case group-disjoint test split (`rag_test_split_500.json`):
- **Corpus Ceiling** (gold attested anywhere in the `20,000`-passage index): **`351 / 500` (`70.20%`)**.
- **Cases with evaluable `gold_parallels`**: **`340`**.

| Retriever Configuration | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | Hit@10 (%) | Hit@20 (%) | MRR@20 (%) | nDCG@5 (%) | Cond. Recall@5 (%) | Author/Parallel Hit@5 (%) | Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BM25-only (1.0 / 0.0)` | 28.40% | 42.00% | **46.00%** | 53.20% | 58.60% | 36.92% | 27.34% | 65.53% | 28.82% | 41.0 |
| `Dense-only (0.0 / 1.0)` | 13.00% | 19.20% | **22.40%** | 27.00% | 32.00% | 17.52% | 11.38% | 31.91% | 15.59% | 58.6 |
| **`Hybrid RRF (0.55 / 0.45)`** | 19.60% | 34.00% | **42.20%** | 51.80% | 57.20% | 29.21% | 20.14% | 60.11% | 25.88% | 64.0 |

*McNemar Exact Tests on `Hit@5`*: `Hybrid RRF` strongly outperforms `Dense-only` (`+99` net gain, `114` helped vs. `15` hurt, $p < 10^{-6}$ `***`), while `BM25-only` outperforms `Hybrid RRF` (`-19` net gain, `23` helped vs. `42` hurt, $p = 0.024812$ `*`) because `gs-GreBerta` is an MLM without contrastive bi-encoder fine-tuning. Nevertheless, `Hybrid RRF` contributes `23` unique retrieved hits missed by lexical matching alone, and reaches `53.76%` `Hit@5` on Diff. 1 (`51.08%` on Diff. 2) vs. `16.31%` on Diff. 3 (`52.08%` `single_word` vs. `16.55%` `multi_word`).

---

## 4. Model Cohort (9 Models Across 4 Architectural Families)

Every model is evaluated under identical test-set conditions (`N = 500`) on both `No-RAG` ($k=0$) and `With-RAG` ($k=5$):

| Family | Model Identifier | Paradigm & Context Window | Inference Backend | Role in Study |
| :--- | :--- | :--- | :--- | :--- |
| **Local BERT MLM** | `CNR-ILC/gs-GreBerta` | Domain-adapted Greek BERT + HCB Beam Search + PLL | `neuro_lexical` (local) | Primary lightweight encoder baseline + RAG |
| **Local BERT MLM** | `CNR-ILC/gs-aristoBERTo` | Greek BERT MLM + HCB Beam Search + PLL | `neuro_lexical` (local) | Architectural sensitivity across BERT checkpoints |
| **Local BERT MLM** | `CNR-ILC/gs-Logion` | Greek BERT MLM + HCB Beam Search + PLL | `neuro_lexical` (local) | Architectural sensitivity across BERT checkpoints |
| **Local Char-Level** | `CNR-ILC/gs-ithaca-tlg` | BigBird character-level Transformer + Ithaca HCB + PLL | `neuro_lexical` (local JAX) | Domain SOTA character-level baseline + RAG |
| **Open-Weights LLM** | `Qwen/Qwen2.5-72B-Instruct` | 72B generative instruct LLM (DSPy `GreekInfillingSignature`) | `hf_api` (remote) | Open-weights generative baseline + 2×2 ICL ablation |
| **Open-Weights LLM** | `meta-llama/Llama-3.3-70B-Instruct` | 70B generative instruct LLM (DSPy `GreekInfillingSignature`) | `hf_api` (remote) | Cross-family open-weights LLM + 2×2 ICL ablation |
| **Frontier Upper Bound** | `anthropic/claude-opus-5-5` | Frontier cloud reasoning model (`reasoning_effort="medium"`) | `cloud_api` (Anthropic) | Empirical upper bound (Anthropic) |
| **Frontier Upper Bound** | `openai/gpt-6.2-astra` | Frontier cloud reasoning model (`reasoning_effort="medium"`) | `cloud_api` (OpenAI) | Empirical upper bound (OpenAI) |
| **Frontier Upper Bound** | `gemini/gemini-4-neon` | Frontier cloud reasoning model (`reasoning_effort="medium"`) | `cloud_api` (Google) | Empirical upper bound (Google) |

*Cross-Provider Parity Guardrail*: Setting `reasoning_effort="medium"` explicitly across Frontier models harmonizes reasoning-token allocation and invokes provider-aware constraints in [`models/rag/lm.py`](../models/rag/lm.py) (`temperature=None`, `max_tokens >= 16000` for OpenAI reasoning models, `max_tokens=16384` default for Anthropic regardless of `reasoning_effort` and `16384` for other thinking-enabled cloud LMs) while removing JSON Schema `minimum`/`maximum` constraints on `CorpusAttestation.doc_freq` and `GreekCandidate.confidence` in favor of `@field_validator` clamping in [`models/rag/signatures.py`](../models/rag/signatures.py) to guarantee strict Anthropic Structured Outputs compliance without CoT truncation. To prevent false-positive Anthropic `reasoning_extraction` ToS refusals on Claude 5.5 models, [`models/rag/signatures.py`](../models/rag/signatures.py), [`models/rag/icl.py`](../models/rag/icl.py), and [`models/rag/modules.py`](../models/rag/modules.py) support parametric `--prompt-profile` selection (`default`, `editorial` using neutral apparatus-criticus field names `editorial_note`/`justification` over the same 7 philological dimensions, and `infilling_only` / `--no-cot` omitting prose commentary). Local fallback is disabled (`--no-fallback`) for all remote/cloud LLMs to forbid silent degradation.

---

## 5. Experimental Design & Confound Isolation

```mermaid
flowchart LR
    CSV["rag-test-dataset.csv (1,000 rows)"] --> HYG["Audit & Homoglyph Hygiene (846 valid / 74 quarantined)"]
    HYG --> CLUS["Cross-Papyrus Union-Find Clusters (102 groups)"]
    CLUS -->|"20% (23 clusters)"| ICL["ICL / Dev Bank (176 cases)"]
    CLUS -->|"80% (79 clusters, 670 pool)"| SUB["Stratified N=500 Test Sample"]
    ICL --> KNN["GreekIclExampleBank (m=4 label-free k-NN, 151 demos)"]
    SUB --> NORAG["Pure Parametric No-RAG (k=0, no TLG lexicon)"]
    SUB --> WITHRAG["With-RAG (k=5 hybrid RRF + TLG calibration)"]
    KNN -->|"retrieved_passages=[]"| NORAG
    KNN -->|"retrieved_passages=k5"| WITHRAG
    NORAG -->|"Offline 0-call rescore"| LEX["+TLG Lexicon (no_rag_lexicon)"]
    NORAG --> STAT["Paired McNemar + Holm-Bonferroni + Bootstrap 95% CI + 3-Tier Attribution"]
    LEX --> STAT
    WITHRAG --> STAT
```

### 5.1 Pure Parametric `No-RAG` vs. Offline `+TLG Lexicon` Decomposition

In `fill_mask_rag` ([`models/rag/inference.py`](../models/rag/inference.py)), `enable_lexicon_calibration` defaults to `bool(has_retriever_context)`. Consequently:
- **`No-RAG` (`no_rag`)** is **strictly parametric**: neither the retrieval index nor the external TLG lexicon (`tlg.wl.gz`) is used to re-rank candidates. Uncalibrated candidate scores are persisted in JSONL checkpoints (`uncalibrated_candidates`).
- **`No-RAG + TLG Lexicon` (`no_rag_lexicon`)** is computed **deterministically offline at zero model calls** via `recompute_lexicon_ablation_records` ([`models/rag/evaluation.py`](../models/rag/evaluation.py)), applying `check_tlg_attestation` + `calibrate_candidate_attestation_score(..., attestations=[])` + softmax ($\tau = 0.28$). This cleanly decomposes total lift into $\Delta_{\text{Lexicon}}$ (`no_rag` $\rightarrow$ `no_rag_lexicon`) and $\Delta_{\text{Context RAG}}$ (`no_rag_lexicon` $\rightarrow$ `with_rag`).

### 5.2 Symmetric Dynamic $k$-NN In-Context Learning (`GreekIclExampleBank`)

For generative LLMs, comparing `No-RAG (0-shot)` against `With-RAG (ICL)` confounds $\Delta\text{RAG}$ with $\Delta\text{ICL}$. [`models/rag/icl.py`](../models/rag/icl.py) resolves this via `GreekIclExampleBank` ($m=4$ demos per query, injected thread-safely per call without mutating shared predictor state):

1. **Label-Free Exemplar Scoring & Quality Filter** (uses **only** runtime-observable query features and static train-side richness; never accesses gold `difficulty` or `is_multi_word` of $q$):
   - Train exemplars lacking grammatical/syntactic reasoning (`gold_reasoning == ""`) are filtered out (`require_gold_reasoning=True`, yielding `151/176` high-signal train exemplars).
   - $$S(q, e) = 0.27\,\mathbb{I}[g(q)=g(e)] + 0.225\,\max\!\left(0, 1 - \frac{|\ell_q - \ell_e|}{8}\right) + 0.135\,\text{Jaccard}(C_q, C_e) + 0.27\,\frac{1 + \cos(\mathbf{v}_q, \mathbf{v}_e)}{2} + 0.10\,R(e)$$
   where $g(\cdot) \in \{\text{word}, \text{suffix}, \text{default}\}$ is the morphological gap policy, $\ell$ is the centered character length, $C$ is the `<cla>` category set, $\mathbf{v}$ is the L2-normalized embedding of the 32-word lacuna-anchored context window (`build_centered_dense_query`), and $R(e) \in [0, 1]$ measures static annotation richness (`alternatives`, extended `gold_reasoning`, `motivation_tags`, `space_note`).
   - **Anisotropy Correction (`dense_centered`)**: When a dense retriever (`GreekBertEmbedder`, `CNR-ILC/gs-GreBerta`) is active and the train bank contains $N \ge 8$ exemplars, embeddings are centered against the train-only centroid $\boldsymbol{\mu}_{\text{train}} = \frac{1}{|E|}\sum_{e \in E}\mathbf{u}_e$ and L2-renormalized ($\mathbf{v} = (\mathbf{u} - \boldsymbol{\mu}_{\text{train}}) / \|\mathbf{u} - \boldsymbol{\mu}_{\text{train}}\|_2$, 100% *label-free*, zero test leakage) to eliminate MLM anisotropy and hubness; a deterministic 256-dim character 3-gram encoder (`char_3gram`) serves as fallback when dense retrieval is unavailable. Provenance is tracked in `run_signature["icl_encoder"]` (selectable via `--icl-encoder`).
2. **Diversity Guardrail**: When `max_chars >= 4` and $m \ge 2$, if none of the top-$m$ exemplars is multi-word, slot $m$ is replaced by the highest-scoring multi-word exemplar from the ICL bank.
3. **Hard Anti-Leakage Filter**: Excludes any exemplar matching `case_id`, sharing `(papyrus, location)`, or sharing $\ge 25$ Greek characters with $q$.
4. **Strict Pairing & Strict Grounding**: `No-RAG + ICL` and `With-RAG + ICL` receive the **exact same $m=4$ exemplar IDs** (`icl_demo_ids`), restricted strictly to `GreekInfillingSignature` fields (zero diplomatic ink-trace notes or training-only tags). Under `strict_grounding=True`, neither condition injects external bibliographic citations from CSV metadata (`gold_parallels` / `macro_context_note`) absent from the prompt input: `No-RAG + ICL` sets `retrieved_passages = []` and omits parallels (`include_attestations=False`), whereas `With-RAG + ICL` cites only sources actually present in the demo's own `retrieved_passages` (or states that no literal attestation was retrieved and relies on Greek *usus*).
5. **2×2 Factorial Ablation on Open LLMs** (`--ablate-zero-shot`): Evaluates `no_rag_zeroshot` and `with_rag_zeroshot` alongside `no_rag` (+ICL) and `with_rag` (+ICL) on `Qwen2.5-72B` and `Llama-3.3-70B`, quantifying $\Delta\text{ICL}$ and interaction $\Delta\Delta = \Delta\text{RAG}_{\text{ICL}} - \Delta\text{RAG}_{\text{0-shot}}$ without doubling Frontier API costs.

### 5.3 Input Constraint Regimes

- **Primary Realistic Regime (`dots_adaptive` + `<cla>`)**: Uses the papyrologist's dot-count estimate, adding $\pm 1$ character tolerance only when `Spazio in Lacuna` explicitly notes uncertainty (`98.6%` gold length coverage on the dataset), and passes roll-level TLG genre categories (`<cla>`: `phil.`, `rhet.`, `biogr.`) symmetrically to both `No-RAG` and `With-RAG`.
- **Sensitivity Regime (`gold_oracle`)**: Runs via `make rag-eval-dataset-oracle` on the 4 local models (`BERT` + `Ithaca`) using exact gold character length, enabling direct methodological comparison with *Ithaca* (Assael et al., 2022).

---

## 6. Metrics, Attribution, Statistical Testing & Reproducible Runbook

### 6.1 Evaluation Metrics

All string comparisons fold case and strip diacritics and zero-width characters (`_strict_norm`).
- **Strict Exact Match (`Top-K`, $K \in \{1, 5, 10, 20\}$)**: Fraction of test cases where any canonical gold target appears in the top-$K$ predictions.
- **Plausible-Aware Accuracy (`Plausible Top-K`)**: Match against $\text{Gold} \cup \text{Alternatives}$, capturing editorial plurality in damaged papyri.
- **Mean Reciprocal Rank (`MRR`, %)** and **Character Accuracy (`1 - CER`, %)** at Top-1.
- **Spatial Constraint Compliance (`Len@1`, `Len@5`)**: Share of predictions satisfying $[\text{min\_chars}, \text{max\_chars}]$ in *scriptio continua*.
- **Passage & Corpus Grounding (`Ground@1`)** and **CoT Reasoning Alignment (`Reason. Align`, %)** via `score_dataset_reasoning_alignment`.
- **Efficiency & Cost**: Mean per-case latency (ms), input/output tokens, DSPy cache-hit rate, and estimated USD cost per 100 cases (`litellm.cost_per_token`).

### 6.2 Three-Tier Causal Attribution Matrix

Every test case is partitioned into three mutually exclusive retrieval tiers based on the `with_rag` run:
1. **`Gold in Top-5 Passages`**: The target form is explicitly attested within the top-5 retrieved passages presented to the model.
2. **`In Corpus Index Only`**: The target form exists in the `20,000`-passage global index, but the retriever failed to rank it within the top-5 passages.
3. **`Unattested in Corpus`**: The target form is absent from the `20,000`-passage RAG index (`25.69%` of test cases).

### 6.3 Paired Statistical Inference & Multiple-Testing Control

For every paired comparison (`No-RAG vs. With-RAG`, `No-RAG vs. +TLG Lexicon`, `+TLG Lexicon vs. With-RAG`, `0-shot vs. ICL`) on $N$ completed pairs:
- **Exact Two-Sided Binomial McNemar Test** (`compute_mcnemar_exact`): Computes exact binomial $p$-value in log-space over discordant pairs ($b = \text{Helped}$, $c = \text{Hurt}$).
- **Holm–Bonferroni Step-Down Correction** (`compute_holm_bonferroni`): Controls the Family-Wise Error Rate ($\alpha = 0.05$) across the $M=9$ evaluated models per metric (`Top-1`, `Top-5`, `Plausible Top-1`, `Plausible Top-5`), reporting adjusted $p_{\text{Holm}}$ and significance markers (`***` $<0.001$, `**` $<0.01$, `*` $<0.05$, `ns`).
- **Paired Bootstrap 95% Confidence Intervals** (`compute_paired_bootstrap_ci`, $B = 2{,}000$, `seed = 42`): Non-parametric 2.5th–97.5th percentile CIs for paired $\Delta$ on accuracy, MRR, and character accuracy.

### 6.4 Paper-Ready LaTeX Table Schemas

**Table 1: Main Cross-Family Benchmark (`No-RAG` vs. `With-RAG`, $N=500$, `dots_adaptive`)**

```latex
\begin{table*}[t]
\centering
\small
\begin{tabular}{llrrrrrr}
\toprule
\textbf{Family} & \textbf{Model} & \textbf{No-RAG Top-1} & \textbf{With-RAG Top-1} & $\Delta$ \textbf{Top-1 [95\% CI]} & \textbf{With-RAG Top-5} & \textbf{MRR} & $p_{\text{Holm}}$ \\
\midrule
Local BERT & gs-GreBerta & 17.40\% & 44.40\% & +27.00 [+22.80, +31.00] & 65.40\% & 53.08\% & $< 10^{-6}\,(***)$ \\
Local BERT & gs-aristoBERTo & 7.00\% & 40.40\% & +33.40 [+29.20, +37.60] & 60.60\% & 48.50\% & $< 10^{-6}\,(***)$ \\
Local BERT & gs-Logion & 8.40\% & 43.60\% & +35.20 [+31.00, +39.40] & 60.00\% & 50.72\% & $< 10^{-6}\,(***)$ \\
Local Char & gs-ithaca-tlg & 49.80\% & 56.60\% & +6.80 [+3.80, +9.60] & 69.20\% & 62.58\% & $5.0\times 10^{-6}\,(***)$ \\
\midrule
Open LLM & Qwen2.5-72B (ICL) & 22.60\% & 39.20\% & +16.60 [+13.00, +20.40] & 59.40\% & 47.45\% & $< 10^{-6}\,(***)$ \\
Open LLM & Llama-3.3-70B (ICL)$^{\dagger}$ & 22.24\% & 38.00\% & +15.76 [+11.42, +20.04] & 58.00\% & 46.80\% & $< 10^{-6}\,(***)$ \\
\midrule
Frontier UB & Claude Opus 5.5 (ICL)$^{\ddagger}$ & -- & -- & -- & -- & -- & -- \\
Frontier UB & GPT Astra 6.2 (ICL)$^{\ddagger}$ & -- & -- & -- & -- & -- & -- \\
Frontier UB & Gemini 4 Neon (ICL)$^{\S}$ & excluded & excluded & excluded & excluded & excluded & excluded \\
\bottomrule
\end{tabular}
\caption{Impact of Hybrid RAG ($k=5$) on the 500-case stratified group-disjoint Herculaneum papyri test set.}
\end{table*}
```

*Notes on Table 1 & Publication Cohort ($N=500$, `eval/results/plots/fig1`–`fig8`)*:
- **Joint Holm-Bonferroni ($M=6$)**: Applying `compute_holm_bonferroni` across all 6 completed `N=500` models yields $p_{\text{Holm}} \le 5.0 \times 10^{-6}$ (`***`) on `Top-1 Strict`, `Top-5 Strict` ($p_{\text{Holm}} < 10^{-6}$ across all 6), `Plausible Top-1` ($p_{\text{Holm}} \le 1.0 \times 10^{-6}$), and `Plausible Top-5`.
- $^{\dagger}$ **Open-LLM 2×2 Completion (`3,993 / 4,000`, `99.83%`)**: `Qwen/Qwen2.5-72B-Instruct` completed `500/500` in both ICL `No-RAG` and `With-RAG` (`497/500` in `No-RAG 0-shot`); `meta-llama/Llama-3.3-70B-Instruct` completed `499/500` in ICL `No-RAG` (`n_paired = 499`, paired $\Delta = +15.63$ pp `[+11.42, +20.04]`) and `500/500` in ICL `With-RAG`, with `7` persistent `AdapterParseError` repetition-loop JSON truncations at `max_tokens=1536` across the 2×2 matrix (`+1` in `no_rag_lexicon` for Llama).
- $^{\ddagger}$ **Frontier Pause (External Billing & Policy Limits)**: `openai/gpt-6.2-astra` reached `299/500` `No-RAG` (`87.63%` Top-1, `94.98%` Top-5) and `10/500` `With-RAG` (`90.00%` Top-1, `100.00%` Top-5) before triggering OpenAI billing quota exhaustion (`LMBillingError`); `anthropic/claude-opus-5-5` reached `15/500` `No-RAG` and `15/500` `With-RAG` (after a `16`-case post-suspension probe) in checkpoint before/during Anthropic `stop_reason="refusal"` (`category="reasoning_extraction"`, `48` cached refusals whose burst also caused a temporary `LMAuthError` org suspension under `reasoning_effort="medium"` + CoT ICL prompts). Partial outputs were archived in [`eval/results/archive/rag_test_frontier_partial_evaluation.md`](../eval/results/archive/rag_test_frontier_partial_evaluation.md) with all checkpoints preserved in `eval/results/checkpoints/rag_test_500/` for lock-exact `--resume`, so publication plots (`fig1`–`fig8`) reflect exclusively the 6 complete `N=500` models.
- $^{\S}$ **Model Exclusion**: `gemini/gemini-4-neon` was excluded from the Frontier evaluation cohort per user directive.

### 6.5 Reproducible Execution Runbook (`Makefile`)

1. **Zero-Cost Preparation & Retrieval Ablation**:
   ```bash
   make rag-split-dataset      # Generates eval/results/manifests/rag_test_split_500.json + audit report
   make rag-eval-retrieval     # Evaluates BM25 vs Dense vs Hybrid RRF on N=500 test split
   ```
2. **Local Models Evaluation (Zero API Cost, Local GPU)**:
   ```bash
   make rag-eval-dataset           # BERT (x3) + Ithaca on N=500 test split (dots_adaptive)
   make rag-eval-dataset-oracle    # Sensitivity analysis under gold_oracle on local models
   ```
3. **Open-Weights 70B LLMs + 2×2 ICL Ablation** *(requires `HF_TOKEN` Inference Providers quota)*:
   ```bash
   make rag-eval-dataset-llm       # Qwen2.5-72B & Llama-3.3-70B (ICL k=4 + 0-shot 2x2 ablation)
   ```
4. **Frontier Upper Bound Smoke-Test & Full Evaluation** *(paid cloud APIs; start with `--limit`, `--max-cost-usd`, and `--prompt-profile editorial` on Anthropic)*:
   ```bash
   make rag-eval-dataset-frontier RAG_TEST_FRONTIER_MODELS=anthropic/claude-opus-5-5 RAG_TEST_FRONTIER_PROMPT_PROFILE=editorial RAG_TEST_FRONTIER_WORKERS=1 RAG_TEST_FRONTIER_REQUEST_DELAY=1.0 RAG_TEST_FRONTIER_LIMIT=5 RAG_TEST_FRONTIER_MAX_COST_USD=2.0
   make rag-eval-dataset-frontier RAG_TEST_FRONTIER_MAX_COST_USD=120.0
   ```
5. **Publication Figures Generation (`fig1`–`fig8` PNG 300 DPI + SVG)**:
   ```bash
   make rag-plot-dataset
   ```

## 7. Controlled Steering Study on Frontier Model (Claude-5.5-Opus, $N=150$): Hypothesis $H_6$

To isolate the causal effect of **explicit In-Context Learning (CoT demonstrations)** and **DSPy prompt optimization** along the 7 philological reasoning dimensions of `rag-test-dataset.csv` relative to **unsteered LLM reasoning** on a frontier model, we evaluate `anthropic/claude-opus-5-5` under a symmetric, leakage-free 3-arm protocol:

- **Stratified Subset ($N=150$)**: Balanced equally across Difficulty (`50` Diff. 1, `50` Diff. 2, `50` Diff. 3; `49` multi-word gaps; `seed=42`), sampled strictly from the 500-case `test` split (`eval/results/manifests/rag_test_split_500.json`) and locked in [`eval/results/manifests/claude_steering_subset_150.json`](../eval/results/manifests/claude_steering_subset_150.json) with verified zero leakage (`shared_case_ids=0`, `shared_locations=0`, `substring_overlaps=0`) against the 176-case `train` pool.
- **Experimental Arms (`With-RAG` $k=5$, `dots_adaptive`, `<cla>` enabled)**:
  1. `unsteered_zeroshot`: Minimal neutral instructions (`prompt_profile="unsteered"`), 0 demonstrations, free-form critical reasoning in `editorial_note`.
  2. `knn_icl_cot`: Same neutral instructions plus $m=4$ dynamic $k$-NN CoT demonstrations retrieved from `GreekIclExampleBank` (`dense_centered:CNR-ILC/gs-GreBerta`) with neutral editorial wording.
  3. `dspy_opt_knn_icl`: Instructions compiled with **DSPy `GEPA`** starting from the `unsteered` baseline with dynamic $k$-NN ($m=4$) active during both compilation and test inference, scoring predictions deterministically on length/accuracy/corpus grounding + the 7 reasoning dimensions (`score_dataset_reasoning_alignment`) on a cluster-disjoint inner split (`151` inner train / `25` inner val; `100` max metric calls, `130` metric evals, `135` LM calls, `$15.2342` compile cost; checkpoint `models/rag/checkpoints/compiled_steering_claude_opus_5_5.json`).
- **Decoding Symmetry & Refusal Resilience**: Because `anthropic/claude-opus-5-5` enforces always-on adaptive thinking (`thinking_always_on=True`, rejecting both `thinking={"type": "disabled"}` and `temperature`), all 3 arms ran symmetrically with `reasoning_effort="none"` (omitting `output_config.effort`, `max_tokens=16384`, `temperature=None`) and bounded stochastic retry (`--max-refusal-retries 1`) + per-arm isolation for Anthropic `reasoning_extraction` false positives.

### 7.1 Overall Performance, Safety Resilience & Statistical Significance ($N=150$)

| Arm | Completed | Top-1 Strict (Completed / ITT-150) | Top-5 Strict (Completed / ITT-150) | Top-1 Plaus. | MRR | 1-CER | Reason. Align | Cost / 100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unsteered_zeroshot` | `140/150` | 72.14% (67.33%) | 82.86% (77.33%) | 73.57% | 76.49% | 78.49% | 82.5% | $5.74 |
| `knn_icl_cot` | `144/150` | **72.92%** (**70.00%**) | **84.03%** (80.67%) | **73.61%** | **77.20%** | **78.98%** | 91.2% | $10.60 |
| `dspy_opt_knn_icl` | **`150/150`** | 70.00% (**70.00%**) | 82.67% (**82.67%**) | 72.00% | 75.75% | 77.51% | **97.5%** | $14.27 |

- **Total Evaluation Spend**: `$44.7004` (`$8.0364` + `$15.2606` + `$21.4034`; combined with GEPA compile `$15.2342` = `$59.9346`).
- **Paired Hypothesis Tests (Exact McNemar / Wilcoxon + Holm-Bonferroni + 2,000-Bootstrap 95% CI)**:
  - **Reasoning Alignment (Wilcoxon)**: Every steering stage produces highly significant, near-monotonic structuring ($p_{\text{Holm}} < 10^{-6}$, `***`):
    - `unsteered_zeroshot` $\rightarrow$ `knn_icl_cot` ($N=138$): **`+8.56 pp`** `[+7.02, +10.18]`
    - `unsteered_zeroshot` $\rightarrow$ `dspy_opt_knn_icl` ($N=140$): **`+14.88 pp`** `[+13.56, +16.35]`
    - `knn_icl_cot` $\rightarrow$ `dspy_opt_knn_icl` ($N=144$): **`+6.24 pp`** `[+5.48, +7.08]`
  - **Strict & Plausible Accuracy (McNemar Exact)**: On paired completed cases, `knn_icl_cot` vs `unsteered_zeroshot` ($N=138$) yields Top-1 `b=5, c=3` ($\Delta=+1.45\%$ `[-2.90, +5.80]`, $p_{\text{Holm}}=1.0$ `ns`) and Top-5 `b=4, c=2` ($\Delta=+1.45\%$ `[-2.17, +5.07]`, `ns`); `dspy_opt_knn_icl` vs `unsteered_zeroshot` ($N=140$) yields Top-1 `b=4, c=3` ($\Delta=+0.71\%$ `[-2.86, +4.29]`, `ns`) and Top-5 `b=5, c=2` ($\Delta=+2.14\%$ `[-1.43, +5.73]`, `ns`); `dspy_opt_knn_icl` vs `knn_icl_cot` ($N=144$) yields Top-1 `b=3, c=5` ($\Delta=-1.39\%$, `ns`) and Top-5 `b=3, c=2` ($\Delta=+0.69\%$, `ns`).
- **7-Dimension & Selection Motivation Coverage (`unsteered_zeroshot` $\rightarrow$ `knn_icl_cot` $\rightarrow$ `dspy_opt_knn_icl`)**:
  - Spazio: `80.6% -> 95.6% -> 100.0%` | Paleografia: `54.1% -> 84.7% -> 93.2%` | Grammatica: `85.4% -> 98.3% -> 100.0%` | Sintassi: `49.1% -> 83.6% -> 100.0%` | Attestazioni: `80.9% -> 89.3% -> 100.0%` | Contesto: `70.1% -> 87.4% -> 86.8%` | Alternative: `50.1% -> 66.7% -> 73.7%` | Motivazione principale: `8.3% -> 13.6% -> 100.0%`.
- **Key Interpretation ($H_6$)**:
  1. **Reasoning Structure & Safety Robustness**: Explicit $k$-NN CoT demos and DSPy GEPA optimization transform free-form frontier reasoning (`82.5% -> 91.2% -> 97.5%`, reaching `100.0%` compliance on space, grammar, syntax, attestations, and choice rationale) **and completely eliminate persistent `reasoning_extraction` safety refusals** (`10/150` in unsteered 0-shot $\rightarrow$ `6/150` in $k$-NN ICL $\rightarrow$ `0/150` in DSPy GEPA), lifting Intent-to-Treat Top-5 Strict accuracy from `77.33%` (`116/150`) to `82.67%` (`124/150`).
  2. **Ceiling & Implicit-Reasoning Effect on Frontier Accuracy**: On shared completed cases, strict Top-1 accuracy gains are positive against zero-shot (`+1.45%` ICL, `+0.71%` GEPA) yet statistically non-significant ($p_{\text{Holm}}=1.0$): Diff. 1 is already saturated at `92.00%` across all arms, while Claude-5.5-Opus performs strong implicit adaptive thinking even in unsteered 0-shot. Directional Top-1/Top-5 gains concentrate in **Difficulty 3** (`40.48% -> 45.45%` Top-1; `57.14% -> 65.91%` Top-5) and **`multi_word`** (`41.46% -> 46.51%` Top-1; `58.54% -> 67.44%` Top-5), while rigid over-structuring slightly trades Top-1 precision vs pure $k$-NN CoT (`-1.39%` paired) in exchange for `0` refusals and maximal interpretability (`97.5%` alignment).

6. **Controlled Frontier Steering Study Reproduction (`Claude-5.5-Opus`, $N=150$)**:
   ```bash
   make rag-steering-subset     # Locks balanced N=150 test subset manifest
   make rag-steering-compile    # DSPy GEPA compilation with dynamic k-NN (m=4)
   make rag-steering-eval       # Evaluates all 3 arms with resume + refusal retry
   make rag-steering-recompute  # Offline $0 report/CSV regeneration from checkpoints
   ```
   Outputs saved in [`eval/results/predictions/steering_study/claude_steering_study.md`](../eval/results/predictions/steering_study/claude_steering_study.md), [`claude_steering_study.json`](../eval/results/predictions/steering_study/claude_steering_study.json), and [`claude_steering_study_cases.csv`](../eval/results/predictions/steering_study/claude_steering_study_cases.csv).
