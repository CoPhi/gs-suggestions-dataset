VERSION ?= $(shell python3 -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])" 2>/dev/null || .venv/bin/python -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])" 2>/dev/null || echo "0.7.0")
API_IMAGE ?= gabrielegiannessi/gs-api
FRONTEND_IMAGE ?= gabrielegiannessi/gs-frontend
API_CONTAINER_NAME ?= $(API_IMAGE)
FRONTEND_CONTAINER_NAME ?= $(FRONTEND_IMAGE)

# Parametri Docker & Pubblicazione Docker Hub
DOCKER_PLATFORMS ?= linux/amd64,linux/arm64
DOCKER_BUILDER ?= gs-builder
DOCKER_PUSH ?= true
DOCKER_NO_CACHE ?= false
SKIP_TESTS ?= false

comma := ,
BUILDX_ACTION = $(if $(filter true,$(DOCKER_PUSH)),--push,$(if $(findstring $(comma),$(DOCKER_PLATFORMS)),,--load))

# ---------------------------------------------------------
# Parametri per Training & HPO (personalizzabili da CLI)
# ---------------------------------------------------------
# Checkpoint target (es. CNR-ILC/gs-GreBerta, CNR-ILC/gs-aristoBERTo, CNR-ILC/gs-Logion, oppure 'all')
CHECKPOINT ?= CNR-ILC/gs-GreBerta
ifdef MODEL
    ifeq ($(MODEL),all)
        CHECKPOINT := all
    else
        CHECKPOINT := $(if $(findstring /,$(MODEL)),$(MODEL),CNR-ILC/$(MODEL))
    endif
endif

DATASET ?= CNR-ILC/gs-dataset-tlg-uncased
EPOCHS ?=
BATCH_SIZE ?=
LR ?=
NO_PUSH ?= false

TRAIN_ARGS := --checkpoint "$(CHECKPOINT)" --dataset_name "$(DATASET)"
ifneq ($(strip $(EPOCHS)),)
    TRAIN_ARGS += --epochs $(EPOCHS)
endif
ifneq ($(strip $(BATCH_SIZE)),)
    TRAIN_ARGS += --batch_size $(BATCH_SIZE)
endif
ifneq ($(strip $(LR)),)
    TRAIN_ARGS += --lr $(LR)
endif
ifeq ($(NO_PUSH),true)
    TRAIN_ARGS += --no_push_to_hub
endif

# Parametri HPO Optuna NSGA-II
TRIALS ?= 25
POPULATION ?= 8
OBJECTIVES ?= 2d
MAX_EVAL_CASES ?= 300
STORAGE ?= sqlite:///optuna_nsga_studies.db
STUDY_SLUG := $(shell echo "$(CHECKPOINT)" | sed 's|.*/||' | tr '[:upper:]' '[:lower:]' | tr '-' '_')
STUDY_NAME ?= nsga_$(STUDY_SLUG)_$(OBJECTIVES)
SELECTION ?= knee

# Parametri W&B Sweep
SWEEP_YAML ?= models/bert/finetuning/sweep_greBERTa.yaml
SWEEP_ID ?=

# Parametri Valutazione & Confronto Pre-FT vs Post-FT
EVAL_DATASET ?= CNR-ILC/gs-dataset-eval
SPLIT ?= test
BASE_MODEL ?=
OUTPUT_JSON ?=
OUTPUT_CSV ?=
OUTPUT_PLOT ?=
OUTPUT_MD ?=
POLICY ?= default
WANDB ?= false
WANDB_GROUP ?=
WANDB_RUN_NAME ?=
UPDATE_CARD ?= false
PUSH_CARD ?= false
OUTPUT_CARD ?=
FROM_JSON ?=
WINDOWS ?= 2,5,10,25,50,100,-1
MODELS ?= all

# Parametri Gestione & Pubblicazione Dataset
DATASET_TARGET ?= herc
MIN_GAP ?= 1
MAX_GAP ?= 6
DATASET_TEST_SIZE ?= 0.2
DATASET_REPO ?=
PUSH_DATASET ?= true

DATASET_ARGS := --min-gap $(MIN_GAP) --max-gap $(MAX_GAP) --test-size $(DATASET_TEST_SIZE)
ifneq ($(strip $(DATASET_REPO)),)
    DATASET_ARGS += --repo-id "$(DATASET_REPO)"
endif

.PHONY: help data requirements requirements-api \
        run-api run-frontend \
        run stop restart \
        test-api test-frontend \
        docker-builder docker-login docker-check docker-binfmt \
        set-version verify-release \
        build-api build-frontend \
        tag-api tag-frontend push-api push-frontend \
        publish-api publish-frontend publish publish-all \
        release-api release-frontend release \
        train train-test \
        hpo-nsga2 pareto pareto-train \
        compare model-card eval-context-ablation \
        sweep sweep-agent sweep-best \
        dataset-herc dataset-eval dataset-train dataset-tlg dataset-all dataset-dry-run \
        ithaca ithaca-setup ithaca-data ithaca-train ithaca-hpo-nsga2 ithaca-pareto ithaca-pareto-train ithaca-compare ithaca-publish \
        rag rag-import-selection rag-index rag-compile rag-compile-dataset rag-eval rag-eval-abs rag-audit-dataset rag-eval-retrieval rag-eval-dataset rag-recompute-dataset rag-eval-dataset-llm rag-eval-dataset-frontier rag-recompute-dataset-frontier rag-eval-dataset-frontier-astra rag-eval-dataset-frontier-claude rag-eval-dataset-frontier-all rag-remote-update rag-frontier-pull rag-frontier-expose rag-frontier-remote-run rag-frontier-remote-wait rag-frontier-remote-status rag-eval-split rag-plot-dataset rag-export-latex rag-steering-subset rag-steering-smoke rag-steering-compile rag-steering-eval rag-steering-recompute rag-predict rag-logs \
        export-ngrams tlg-wordlist

# ---------------------------------------------------------
# 0. Help / Riepilogo Comandi
# ---------------------------------------------------------

help:
	@echo "=========================================================================="
	@echo "                        GS-SUGGESTIONS-DATASET"
	@echo "=========================================================================="
	@echo "Addestramento Modelli BERT:"
	@echo "  make train                 Addestra il modello con configurazione di default o CLI"
	@echo "                             (es. make train MODEL=gs-GreBerta EPOCHS=3 LR=2e-5)"
	@echo "  make train-test            Smoke-test rapido (1 epoca, bs 32, no push)"
	@echo ""
	@echo "Pipeline Ithaca (Fine-Tuning, NSGA-II & Valutazione JAX/Flax):"
	@echo "  make ithaca                Mostra la panoramica dei comandi della pipeline Ithaca"
	@echo "  make ithaca-setup          Configura l'ambiente JAX/Flax e scarica il checkpoint base Ithaca"
	@echo "  make ithaca-data           Prepara il dataset TLG in formato epigrafico per Ithaca"
	@echo "                             (Opzioni: DATASET=CNR-ILC/gs-dataset-tlg-uncased)"
	@echo "  make ithaca-train          Avvia il fine-tuning di Ithaca (freezing teste attribuzione)"
	@echo "                             (es. make ithaca-train ITHACA_EPOCHS=3 ITHACA_BATCH_SIZE=8 ITHACA_LR=2e-5)"
	@echo "  make ithaca-hpo-nsga2      Ottimizzazione genetica NSGA-II per Ithaca con tabelle W&B Pre/Post-FT"
	@echo "                             (es. make ithaca-hpo-nsga2 TRIALS=25 POPULATION=8 OBJECTIVES=2d|em_cer)"
	@echo "  make ithaca-pareto         Ispeziona la frontiera di Pareto di Ithaca e mostra il Knee Point"
	@echo "                             (es. make ithaca-pareto SELECTION=knee|max_em|max_cluster|max_char_acc)"
	@echo "  make ithaca-pareto-train   Addestra il modello Ithaca selezionato da Pareto e pubblica tabelle W&B"
	@echo "  make ithaca-compare        Confronta Ithaca Pre-FT vs Post-FT su test set stratificato"
	@echo "                             (policy: default, word, suffix con metriche Top-1/5/20, CER e Cluster)"
	@echo "                             (Opzioni: ITHACA_OUTPUT_JSON=... ITHACA_WANDB=true)"
	@echo "  make ithaca-publish        Pubblica checkpoint, configurazione e Model Card su Hugging Face Hub"
	@echo "                             (es. make ithaca-publish ITHACA_REPO_ID=CNR-ILC/gs-ithaca-tlg)"
	@echo ""
	@echo "Pipeline DSPy RAG (Qwen / Llama su TLG & MAAT):"
	@echo "  make rag                   Mostra la panoramica dei comandi della pipeline DSPy RAG"
	@echo "  make rag-index             Costruisce e salva l'indice ibrido (BM25 + Dense Embeddings BERT) da data/"
	@echo "  make rag-compile           Compila gli esempi few-shot del modulo DSPy (BootstrapFewShot / MIPROv2)"
	@echo "  make rag-eval              Valuta il modulo DSPy RAG sul test set stratificato (default, word, suffix)"
	@echo "  make rag-predict           Esegue un'inferenza interattiva mostrando loci similes e ragionamento"
	@echo ""
	@echo "Ottimizzazione Multi-Obiettivo (NSGA-II con Optuna):"
	@echo "  make hpo-nsga2             Avvia la ricerca NSGA-II (Exact Match vs Cluster Inclusion / 1-CER)"
	@echo "                             (es. make hpo-nsga2 MODEL=gs-GreBerta|gs-ithaca-tlg TRIALS=25 POPULATION=8)"
	@echo "  make pareto                Ispeziona la frontiera di Pareto e mostra il Knee Point"
	@echo "                             (es. make pareto MODEL=gs-GreBerta|gs-ithaca-tlg SELECTION=knee)"
	@echo "  make pareto-train          Addestra ed esegue il push del modello selezionato da Pareto"
	@echo ""
	@echo "Confronto, Valutazione (Pre-FT vs Post-FT) e Model Card:"
	@echo "  make compare               Confronta baseline Pre-FT e modello Post-FT su un test set"
	@echo "                             (es. make compare MODEL=gs-GreBerta|all EVAL_DATASET=CNR-ILC/gs-dataset-herc WANDB=true)"
	@echo "                             Opzioni: WANDB=true, FROM_JSON=..., UPDATE_CARD=true, PUSH_CARD=true, OUTPUT_CARD=README.md"
	@echo "  make eval-context-ablation Esegue lo studio di ablation della finestra di contesto (word-based) sui modelli BERT"
	@echo "                             (es. make eval-context-ablation MODELS=all|ft|base WINDOWS=2,5,10,25,50,100,-1 MAX_EVAL_CASES=50)"
	@echo "  make model-card            Genera / pubblica su Hugging Face Hub la Model Card con metriche"
	@echo "                             (es. make model-card MODEL=gs-GreBerta FROM_JSON=results.json PUSH_CARD=true)"
	@echo ""
	@echo "Dataset Hugging Face (Composizione & Pubblicazione):"
	@echo "  make dataset-herc          Genera e pubblica il benchmark Ercolano (CNR-ILC/gs-dataset-herc)"
	@echo "  make dataset-eval          Genera e pubblica il dataset di valutazione generale (CNR-ILC/gs-dataset-eval)"
	@echo "  make dataset-train         Genera e pubblica il corpus di addestramento MAAT (CNR-ILC/gs-dataset-train)"
	@echo "  make dataset-tlg           Genera e pubblica i dataset TLG (CNR-ILC/gs-dataset-tlg-uncased/cased)"
	@echo "  make dataset-all           Genera e pubblica tutti i dataset su Hugging Face Hub"
	@echo "  make dataset-dry-run       Verifica in locale senza caricare su HF (DATASET_TARGET=herc|eval|train|tlg)"
	@echo "                             (Opzioni: PUSH_DATASET=false, MIN_GAP=1, MAX_GAP=6, DATASET_REPO=...)"
	@echo ""
	@echo "WandB Sweeps:"
	@echo "  make sweep                 Inizializza lo sweep WandB (SWEEP_YAML=...)"
	@echo "  make sweep-agent           Lancia l'agente WandB (SWEEP_ID=...)"
	@echo "  make sweep-best            Mostra la miglior run dello sweep WandB"
	@echo ""
	@echo "Dati e Servizi:"
	@echo "  make data                  Download ed elaborazione dei corpora"
	@echo "  make tlg-wordlist          Genera il lessico pre-normalizzato TLG (backend/core/resources/tlg.wl.gz) da tlg-bulk"
	@echo "  make export-ngrams         Esporta i checkpoint N-gram pre-addestrati (models/ngrams/checkpoints/)"
	@echo "  make run                   Avvia stack Docker Compose (API + Frontend + Mongo)"
	@echo "  make run-api               Avvia server FastAPI locale con reload"
	@echo "  make run-frontend          Avvia server Angular locale con HMR"
	@echo ""
	@echo "Pubblicazione & Rilascio Docker Hub:"
	@echo "  make publish               Pipeline completa: QA test, build multi-arch e push Hub di API + Frontend"
	@echo "                             (es. make publish VERSION=0.7.0 DOCKER_PLATFORMS=linux/amd64,linux/arm64)"
	@echo "  make publish-api           Pipeline completa per gs-api (test suite, buildx build & push, manifest inspect)"
	@echo "  make publish-frontend      Pipeline completa per frontend (test suite, production build, buildx push)"
	@echo "  make docker-builder        Inizializza/attiva il builder Buildx multi-arch (gs-builder)"
	@echo "  make docker-login          Verifica o esegue il login a Docker Hub"
	@echo "  make docker-check          Verifica rapida ambiente Docker (daemon, builder, login)"
	@echo "  make set-version           Aggiorna la versione su pyproject.toml, uv.lock e frontend/package.json"
	@echo "                             (es. make set-version VERSION=0.7.0)"
	@echo "  make verify-release        Ispeziona i manifest multi-arch pubblicati su Docker Hub con imagetools"
	@echo "=========================================================================="

# ---------------------------------------------------------
# 1. Addestramento Modelli (Training)
# ---------------------------------------------------------

train:
	@echo "=== Avvio Finetuning per [$(CHECKPOINT)] ==="
	uv run python -m models.bert.finetuning.run $(TRAIN_ARGS)

train-test:
	@echo "=== Avvio Smoke-Test Finetuning per [$(CHECKPOINT)] (no push) ==="
	uv run python -m models.bert.finetuning.run \
		--checkpoint "$(CHECKPOINT)" \
		--dataset_name "$(DATASET)" \
		--epochs 1 \
		--batch_size 32 \
		--logging_steps 10 \
		--no_push_to_hub

# ---------------------------------------------------------
# 2. Ottimizzazione Multi-Obiettivo NSGA-II (Optuna)
# ---------------------------------------------------------

hpo-nsga2:
	@echo "=== Avvio Ottimizzazione NSGA-II per [$(CHECKPOINT)] ==="
	@echo "Trials: $(TRIALS) | Population: $(POPULATION) | Obiettivi: $(OBJECTIVES)"
	@echo "Studio: $(STUDY_NAME) | Storage: $(STORAGE)"
	uv run python -m scripts.sweep.optuna_nsga2 \
		--checkpoint "$(CHECKPOINT)" \
		--dataset_name "$(DATASET)" \
		--n_trials $(TRIALS) \
		--population_size $(POPULATION) \
		--objectives $(OBJECTIVES) \
		--max_eval_cases $(MAX_EVAL_CASES) \
		--storage "$(STORAGE)" \
		--study_name "$(STUDY_NAME)"

pareto:
	@echo "=== Analisi Frontiera di Pareto per [$(STUDY_NAME)] ==="
	uv run python -m scripts.sweep.optuna_pareto_analysis \
		--study_name "$(STUDY_NAME)" \
		--storage "$(STORAGE)" \
		--selection_strategy $(SELECTION)

pareto-train:
	@echo "=== Addestramento Finale del Modello Pareto [$(STUDY_NAME)] (Strategia: $(SELECTION)) ==="
	uv run python -m scripts.sweep.optuna_pareto_analysis \
		--study_name "$(STUDY_NAME)" \
		--storage "$(STORAGE)" \
		--selection_strategy $(SELECTION) \
		--train_selected

# ---------------------------------------------------------
# 3. Confronto e Valutazione (Pre-FT vs Post-FT)
# ---------------------------------------------------------

compare:
	@echo "=== Confronto Pre-FT vs Post-FT per [$(CHECKPOINT)] sul test set [$(EVAL_DATASET)] (Split: $(SPLIT)) ==="
	uv run python -m scripts.evaluate_comparison \
		--checkpoint "$(CHECKPOINT)" \
		$(if $(strip $(BASE_MODEL)),--base_model "$(BASE_MODEL)",) \
		--eval_dataset_name "$(EVAL_DATASET)" \
		--split "$(SPLIT)" \
		--policy "$(POLICY)" \
		--max_cases $(MAX_EVAL_CASES) \
		$(if $(strip $(OUTPUT_JSON)),--output_json "$(OUTPUT_JSON)",) \
		$(if $(strip $(OUTPUT_CSV)),--output_csv "$(OUTPUT_CSV)",) \
		$(if $(strip $(FROM_JSON)),--from_json $(FROM_JSON),) \
		$(if $(filter true,$(WANDB)),--log_to_wandb,) \
		$(if $(strip $(WANDB_GROUP)),--wandb_group "$(WANDB_GROUP)",) \
		$(if $(strip $(WANDB_RUN_NAME)),--wandb_run_name "$(WANDB_RUN_NAME)",) \
		$(if $(filter true,$(UPDATE_CARD)),--update_model_card,) \
		$(if $(filter true,$(PUSH_CARD)),--push_model_card,) \
		$(if $(strip $(OUTPUT_CARD)),--output_model_card "$(OUTPUT_CARD)",)

eval-context-ablation:
	@echo "=== Studio di Ablation della Finestra di Contesto [Modelli: $(MODELS) | Finestre: $(WINDOWS)] ==="
	uv run --no-sync python -m models.bert.evaluation.ablation \
		--models "$(MODELS)" \
		--windows "$(WINDOWS)" \
		--eval_dataset_name "$(EVAL_DATASET)" \
		--split "$(SPLIT)" \
		--policy "$(POLICY)" \
		--max_cases $(MAX_EVAL_CASES) \
		$(if $(strip $(OUTPUT_JSON)),--output_json "$(OUTPUT_JSON)",) \
		$(if $(strip $(OUTPUT_PLOT)),--output_plot "$(OUTPUT_PLOT)",) \
		$(if $(strip $(OUTPUT_MD)),--output_md "$(OUTPUT_MD)",) \
		$(if $(filter true,$(WANDB)),--log_to_wandb,) \
		$(if $(strip $(WANDB_GROUP)),--wandb_group "$(WANDB_GROUP)",)

model-card:
	@echo "=== Generazione / Pubblicazione Model Card per [$(CHECKPOINT)] ==="
	uv run python -m scripts.publish_model_card \
		--checkpoint "$(CHECKPOINT)" \
		$(if $(strip $(BASE_MODEL)),--base_model "$(BASE_MODEL)",) \
		$(if $(strip $(FROM_JSON)),--from_json "$(FROM_JSON)",) \
		$(if $(strip $(DATASET)),--dataset_name "$(DATASET)",) \
		$(if $(strip $(OUTPUT_CARD)),--output "$(OUTPUT_CARD)",) \
		$(if $(filter true,$(PUSH_CARD)),--push_to_hub,)

# ---------------------------------------------------------
# 4. Gestione e Pubblicazione Dataset (Hugging Face Hub)
# ---------------------------------------------------------

dataset-herc:
	@echo "=== Generazione e Pubblicazione Dataset Ercolano [CNR-ILC/gs-dataset-herc] ==="
	uv run python -m models.bert.dataset.load --target herc $(if $(filter false,$(PUSH_DATASET)),,--push) $(DATASET_ARGS)

dataset-eval:
	@echo "=== Generazione e Pubblicazione Dataset Valutazione Generale [CNR-ILC/gs-dataset-eval] ==="
	uv run python -m models.bert.dataset.load --target eval $(if $(filter false,$(PUSH_DATASET)),,--push) $(DATASET_ARGS)

dataset-train:
	@echo "=== Generazione e Pubblicazione Corpus Addestramento MAAT [CNR-ILC/gs-dataset-train] ==="
	uv run python -m models.bert.dataset.load --target train $(if $(filter false,$(PUSH_DATASET)),,--push) $(DATASET_ARGS)

dataset-tlg:
	@echo "=== Generazione e Pubblicazione Corpus TLG [CNR-ILC/gs-dataset-tlg-*] ==="
	uv run python -m models.bert.dataset.load --target tlg $(if $(filter false,$(PUSH_DATASET)),,--push) $(DATASET_ARGS)

dataset-all:
	@echo "=== Generazione e Pubblicazione di TUTTI i Dataset su Hugging Face Hub ==="
	uv run python -m models.bert.dataset.load --target all $(if $(filter false,$(PUSH_DATASET)),,--push) $(DATASET_ARGS)

dataset-dry-run:
	@echo "=== Verifica in Locale (Dry Run) Dataset [$(DATASET_TARGET)] (no push) ==="
	uv run python -m models.bert.dataset.load --target $(DATASET_TARGET) $(DATASET_ARGS)

# ---------------------------------------------------------
# 5. Data Ingestion
# ---------------------------------------------------------

data:
	uv run python -m scripts.data.corpus_downloader
	uv run python -m scripts.data.split

export-ngrams:
	@echo "=== Esportazione offline dei checkpoint N-gram per gs-api ==="
	uv run python -m scripts.export_ngram_checkpoints

tlg-wordlist:
	@echo "=== Generazione lessico pre-normalizzato TLG (backend/core/resources/tlg.wl.gz) ==="
	uv run python -m scripts.vocab.build_tlg_wordlist


# ---------------------------------------------------------
# 6. W&B Sweeps (Alternativa Single-Objective)
# ---------------------------------------------------------

sweep:
	@echo "=== Inizializzazione WandB Sweep da [$(SWEEP_YAML)] ==="
	wandb sweep $(SWEEP_YAML)

sweep-agent:
	@if [ -z "$(SWEEP_ID)" ]; then \
		echo "Errore: specifica SWEEP_ID (es. make sweep-agent SWEEP_ID=username/project/xxxxxx)"; \
		exit 1; \
	fi
	uv run wandb agent $(SWEEP_ID)

sweep-best:
	@if [ -z "$(SWEEP_ID)" ]; then \
		echo "Errore: specifica SWEEP_ID (es. make sweep-best SWEEP_ID=username/project/xxxxxx)"; \
		exit 1; \
	fi
	uv run python -m scripts.sweep.get_best_run --sweep_id $(SWEEP_ID)

requirements:
	uv export --format requirements-txt -o requirements.txt --no-hashes
	sed -i "s|file://$(PWD)/packages/|file:./packages/|g" requirements.txt

requirements-api:
	pipreqs . --force --ignore tests,migrations,docs
	mv requirements.txt requirements.txt.tmp
	grep -v "pkg-resources" requirements.txt.tmp > requirements.txt
	rm requirements.txt.tmp

# ---------------------------------------------------------
# 7. Run Services Locally (Development)
# ---------------------------------------------------------

run-api:
	uv run python -m uvicorn backend.api.main:app --reload

frontend/node_modules: frontend/package.json
	cd frontend && npm install
	@touch frontend/node_modules

run-frontend: frontend/node_modules
	cd frontend && npm run start

# ---------------------------------------------------------
# 8. Multi-Container Environment (Docker Compose)
# ---------------------------------------------------------

run:
	docker compose up

stop: 
	docker compose down

restart: stop run

# ---------------------------------------------------------
# 9. Test Suite Pre-Rilascio (Quality Assurance)
# ---------------------------------------------------------

test-api:
	@echo "=== [QA] Esecuzione Test Suite Backend / API ==="
	uv run python -m pytest tests/test_multiple_lacunae.py tests/backend/core/test_preprocess.py tests/backend/core/test_transpiler.py tests/test_model_service_checkpoints.py tests/test_dspy_rag.py tests/test_tlg_categories_dspy.py tests/test_llm_logging.py tests/test_conversation_logging.py


test-frontend:
	@echo "=== [QA] Esecuzione Test Unitari Frontend Angular ==="
	npm --prefix frontend test -- --watch=false
	@echo "=== [QA] Validazione Compilazione Build Angular Production ==="
	npm --prefix frontend run build

# ---------------------------------------------------------
# 10. Helper Docker & Buildx Multi-Arch
# ---------------------------------------------------------

docker-binfmt:
	@if [ ! -f /proc/sys/fs/binfmt_misc/qemu-aarch64 ]; then \
		echo "=== Registrazione emulatori QEMU multi-arch via tonistiigi/binfmt ==="; \
		docker run --privileged --rm tonistiigi/binfmt --install all; \
	fi

docker-builder: docker-binfmt
	@if ! docker buildx inspect $(DOCKER_BUILDER) > /dev/null 2>&1; then \
		echo "=== Inizializzazione builder Buildx multi-arch [$(DOCKER_BUILDER)] ==="; \
		docker buildx create --name $(DOCKER_BUILDER) --driver docker-container --bootstrap --use; \
	else \
		docker buildx use $(DOCKER_BUILDER) > /dev/null 2>&1 || true; \
	fi

docker-login:
	@echo "=== Verifica Autenticazione Docker Hub ==="
	@if [ -n "$$DOCKER_USERNAME" ] && [ -n "$$DOCKER_PASSWORD" ]; then \
		echo "$$DOCKER_PASSWORD" | docker login -u "$$DOCKER_USERNAME" --password-stdin; \
	elif ! docker info 2>/dev/null | grep -qi "Username:"; then \
		echo "Autenticazione richiesta per Docker Hub. Esecuzione 'docker login':"; \
		docker login; \
	else \
		echo "Utente autenticato su Docker Hub: $$(docker info 2>/dev/null | grep -i 'Username:' | head -n1 | awk '{print $$2}')"; \
	fi

docker-check: docker-builder docker-login
	@echo "=== Verifica Configurazione Docker per il Rilascio ==="
	@echo "  - Versione target      : $(VERSION)"
	@echo "  - Immagine API         : $(API_IMAGE)"
	@echo "  - Immagine Frontend    : $(FRONTEND_IMAGE)"
	@echo "  - Piattaforme target   : $(DOCKER_PLATFORMS)"
	@echo "  - Builder attivo       : $(DOCKER_BUILDER)"
	@echo "  - Modalità push Hub    : $(DOCKER_PUSH)"
	@echo "  - No-Cache abilitato   : $(DOCKER_NO_CACHE)"
	@echo "  - Skip test            : $(SKIP_TESTS)"

set-version:
	@if [ -z "$(VERSION)" ]; then \
		echo "Errore: specifica la versione (es. make set-version VERSION=0.7.0)"; \
		exit 1; \
	fi
	@echo "=== Aggiornamento Versione di Progetto a [$(VERSION)] ==="
	@python3 -c "import re; p='pyproject.toml'; c=open(p).read(); open(p,'w').write(re.sub(r'version\s*=\s*\"[^\"]+\"', f'version = \"$(VERSION)\"', c, count=1))"
	@uv lock
	@if [ -f frontend/package.json ]; then \
		python3 -c "import json; p='frontend/package.json'; d=json.load(open(p)); d['version']='$(VERSION)'; json.dump(d,open(p,'w'),indent=2); open(p,'a').write('\n')"; \
	fi
	@echo "Versione impostata con successo a $(VERSION) in pyproject.toml, uv.lock e frontend/package.json."

verify-release:
	@echo "=== Ispezione Manifest Docker Hub per la Versione [$(VERSION)] ==="
	@echo "--- [1/2] $(API_IMAGE) ---"
	docker buildx imagetools inspect $(API_IMAGE):$(VERSION)
	docker buildx imagetools inspect $(API_IMAGE):latest
	@echo "--- [2/2] $(FRONTEND_IMAGE) ---"
	docker buildx imagetools inspect $(FRONTEND_IMAGE):$(VERSION)
	docker buildx imagetools inspect $(FRONTEND_IMAGE):latest
	@echo "Tutti i manifest per la versione $(VERSION) risultano presenti e integri su Docker Hub."

# ---------------------------------------------------------
# 11. Pipeline di Pubblicazione su Docker Hub
# ---------------------------------------------------------

build-api: docker-builder
	@echo "=== Build Immagine gs-api ($(VERSION)) ==="
	docker buildx build \
		--builder $(DOCKER_BUILDER) \
		--platform $(DOCKER_PLATFORMS) \
		$(if $(filter true,$(DOCKER_NO_CACHE)),--no-cache,) \
		-t $(API_IMAGE):$(VERSION) \
		-t $(API_IMAGE):latest \
		-f ./Dockerfile \
		$(BUILDX_ACTION) \
		.

build-frontend: docker-builder
	@echo "=== Build Immagine gs-frontend ($(VERSION)) ==="
	docker buildx build \
		--builder $(DOCKER_BUILDER) \
		--platform $(DOCKER_PLATFORMS) \
		$(if $(filter true,$(DOCKER_NO_CACHE)),--no-cache,) \
		-t $(FRONTEND_IMAGE):$(VERSION) \
		-t $(FRONTEND_IMAGE):latest \
		-f ./frontend/Dockerfile \
		$(BUILDX_ACTION) \
		./frontend

publish-api: docker-builder docker-login
	@echo "=========================================================================="
	@echo "           PIPELINE PUBBLICAZIONE GS-API: $(VERSION)"
	@echo "=========================================================================="
	@echo "--> Step 1/4: Sincronizzazione lockfile..."
	@uv lock --check > /dev/null 2>&1 || uv lock
ifeq ($(SKIP_TESTS),true)
	@echo "--> Step 2/4: Test suite ignorata (SKIP_TESTS=true)"
else
	@echo "--> Step 2/4: Esecuzione test suite API / Core..."
	$(MAKE) test-api
endif
	@echo "--> Step 3/4: Build e pubblicazione multi-arch ($(DOCKER_PLATFORMS))..."
	docker buildx build \
		--builder $(DOCKER_BUILDER) \
		--platform $(DOCKER_PLATFORMS) \
		$(if $(filter true,$(DOCKER_NO_CACHE)),--no-cache,) \
		-t $(API_IMAGE):$(VERSION) \
		-t $(API_IMAGE):latest \
		-f ./Dockerfile \
		$(BUILDX_ACTION) \
		.
ifeq ($(DOCKER_PUSH),true)
	@echo "--> Step 4/4: Verifica manifest su Docker Hub..."
	docker buildx imagetools inspect $(API_IMAGE):$(VERSION)
	docker buildx imagetools inspect $(API_IMAGE):latest
	@echo "✓ gs-api $(VERSION) pubblicato con successo su Docker Hub!"
	@echo "  Repository: https://hub.docker.com/r/$(API_IMAGE)"
else
	@echo "✓ gs-api $(VERSION) costruito (DOCKER_PUSH=false, nessun push effettuato)."
endif

publish-frontend: docker-builder docker-login
	@echo "=========================================================================="
	@echo "        PIPELINE PUBBLICAZIONE GS-FRONTEND: $(VERSION)"
	@echo "=========================================================================="
ifeq ($(SKIP_TESTS),true)
	@echo "--> Step 1/3: Test ed Angular build ignorati (SKIP_TESTS=true)"
else
	@echo "--> Step 1/3: Esecuzione test unitari e test build di produzione..."
	$(MAKE) test-frontend
endif
	@echo "--> Step 2/3: Build e pubblicazione multi-arch ($(DOCKER_PLATFORMS))..."
	docker buildx build \
		--builder $(DOCKER_BUILDER) \
		--platform $(DOCKER_PLATFORMS) \
		$(if $(filter true,$(DOCKER_NO_CACHE)),--no-cache,) \
		-t $(FRONTEND_IMAGE):$(VERSION) \
		-t $(FRONTEND_IMAGE):latest \
		-f ./frontend/Dockerfile \
		$(BUILDX_ACTION) \
		./frontend
ifeq ($(DOCKER_PUSH),true)
	@echo "--> Step 3/3: Verifica manifest su Docker Hub..."
	docker buildx imagetools inspect $(FRONTEND_IMAGE):$(VERSION)
	docker buildx imagetools inspect $(FRONTEND_IMAGE):latest
	@echo "✓ gs-frontend $(VERSION) pubblicato con successo su Docker Hub!"
	@echo "  Repository: https://hub.docker.com/r/$(FRONTEND_IMAGE)"
else
	@echo "✓ gs-frontend $(VERSION) costruito (DOCKER_PUSH=false, nessun push effettuato)."
endif

publish: publish-api publish-frontend
	@echo ""
	@echo "=========================================================================="
	@echo "             PUBBLICAZIONE COMPLETATA CON SUCCESSO!"
	@echo "=========================================================================="
	@echo "  Versione rilasciata : $(VERSION)"
	@echo "  Piattaforme         : $(DOCKER_PLATFORMS)"
	@echo "  API Docker Hub      : https://hub.docker.com/r/$(API_IMAGE)"
	@echo "  Frontend Docker Hub : https://hub.docker.com/r/$(FRONTEND_IMAGE)"
	@echo "  Tag pubblicati      : :$(VERSION) e :latest"
	@echo "=========================================================================="

publish-all: publish

# Alias e comandi manuali per retrocompatibilità
release-api: publish-api
release-frontend: publish-frontend
release: publish

tag-api:
	docker tag $(API_IMAGE):latest $(API_IMAGE):$(VERSION)

tag-frontend:
	docker tag $(FRONTEND_IMAGE):latest $(FRONTEND_IMAGE):$(VERSION)

push-api:
	docker push $(API_IMAGE):$(VERSION)
	docker push $(API_IMAGE):latest

push-frontend:
	docker push $(FRONTEND_IMAGE):$(VERSION)
	docker push $(FRONTEND_IMAGE):latest

# ---------------------------------------------------------
# 12. Ithaca Fine-Tuning, NSGA-II HPO & Evaluation Pipeline
# ---------------------------------------------------------
ITHACA_BASE_CKPT ?= checkpoints/ithaca/checkpoint_v1.pkl
ITHACA_FT_CKPT ?= checkpoints/ithaca/checkpoint_tlg.pkl
ITHACA_REPO_ID ?= CNR-ILC/gs-ithaca-tlg
ITHACA_EPOCHS ?= 3
ITHACA_BATCH_SIZE ?= 8
ITHACA_LR ?= 2e-5
ITHACA_STRATEGY ?= hcb_best_to_worst
ITHACA_BEAM_SIZE ?= 20
ITHACA_TEMPERATURE ?= 1.0
ITHACA_TEST_PATH ?= data/ithaca/tlg_test.jsonl
ITHACA_MAX_CASES ?= 300
ITHACA_OUTPUT_JSON ?= eval/results/eval_results_ithaca_comparison.json
ITHACA_OUTPUT_CSV ?=
ITHACA_OUTPUT_MD ?=
ITHACA_WANDB ?= true
ITHACA_STUDY_NAME ?= nsga_gs_ithaca_tlg_$(OBJECTIVES)

.PHONY: ithaca ithaca-setup ithaca-data ithaca-train ithaca-hpo-nsga2 ithaca-pareto ithaca-pareto-train ithaca-compare ithaca-publish

ithaca:
	@echo "=========================================================================="
	@echo "          PIPELINE ITHACA: FINE-TUNING, NSGA-II & VALUTAZIONE (JAX/FLAX)"
	@echo "=========================================================================="
	@echo "Passaggi per eseguire la pipeline completa:"
	@echo ""
	@echo "1. Setup ambiente JAX e checkpoint base:"
	@echo "   make ithaca-setup"
	@echo ""
	@echo "2. Preparazione dataset TLG epigrafico [----]:"
	@echo "   make ithaca-data [DATASET=$(DATASET)]"
	@echo ""
	@echo "3a. Avvio fine-tuning standard di Ithaca su TLG:"
	@echo "    make ithaca-train [ITHACA_EPOCHS=$(ITHACA_EPOCHS) ITHACA_BATCH_SIZE=$(ITHACA_BATCH_SIZE) ITHACA_LR=$(ITHACA_LR)]"
	@echo ""
	@echo "3b. Hyperparameter Tuning Multi-Obiettivo con NSGA-II (Optuna + W&B):"
	@echo "    make ithaca-hpo-nsga2 [TRIALS=$(TRIALS) POPULATION=$(POPULATION) OBJECTIVES=$(OBJECTIVES)]"
	@echo "    make ithaca-pareto [SELECTION=$(SELECTION)]"
	@echo "    make ithaca-pareto-train [SELECTION=$(SELECTION)]"
	@echo ""
	@echo "4. Valutazione e confronto Pre-FT vs Post-FT (HCB Beam Search + W&B Tables):"
	@echo "   make ithaca-compare [ITHACA_STRATEGY=$(ITHACA_STRATEGY) ITHACA_BEAM_SIZE=$(ITHACA_BEAM_SIZE)]"
	@echo "                       [ITHACA_OUTPUT_JSON=...] [ITHACA_WANDB=true]"
	@echo ""
	@echo "5. Pubblicazione su Hugging Face Hub (checkpoint, config, Model Card):"
	@echo "   make ithaca-publish [ITHACA_REPO_ID=$(ITHACA_REPO_ID)]"
	@echo "=========================================================================="

ithaca-setup:
	@echo "Configurazione ambiente e download checkpoint Ithaca..."
	bash models/ithaca/finetuning/setup_env.sh

ithaca-data:
	@echo "Preparazione dataset TLG per Ithaca..."
	uv run --no-sync python -m models.ithaca.dataset.prepare_tlg --dataset_name "$(DATASET)" --output_dir data/ithaca

ithaca-train:
	@echo "Avvio fine-tuning Ithaca su TLG con freezing teste di attribuzione..."
	uv run --no-sync python -m models.ithaca.finetuning.train \
		--train_path data/ithaca/tlg_train.jsonl \
		--val_path data/ithaca/tlg_val.jsonl \
		--test_path $(ITHACA_TEST_PATH) \
		--checkpoint_path $(ITHACA_BASE_CKPT) \
		--output_dir checkpoints/ithaca \
		--epochs $(ITHACA_EPOCHS) \
		--batch_size $(ITHACA_BATCH_SIZE) \
		--lr $(ITHACA_LR) \
		--strategy $(ITHACA_STRATEGY) \
		--beam_size $(ITHACA_BEAM_SIZE) \
		--temperature $(ITHACA_TEMPERATURE) \
		--max_eval_cases $(ITHACA_MAX_CASES) \
		$(if $(filter false,$(ITHACA_WANDB)),--no_wandb,)

ithaca-hpo-nsga2:
	@echo "=== Avvio Ottimizzazione NSGA-II per Ithaca [$(ITHACA_REPO_ID)] ==="
	@echo "Trials: $(TRIALS) | Population: $(POPULATION) | Obiettivi: $(OBJECTIVES)"
	@echo "Studio: $(ITHACA_STUDY_NAME) | Storage: $(STORAGE)"
	uv run --no-sync python -m scripts.sweep.optuna_nsga2 \
		--checkpoint "$(ITHACA_REPO_ID)" \
		--dataset_name "$(DATASET)" \
		--ithaca_base_ckpt "$(ITHACA_BASE_CKPT)" \
		--beam_size $(ITHACA_BEAM_SIZE) \
		--n_trials $(TRIALS) \
		--population_size $(POPULATION) \
		--objectives $(OBJECTIVES) \
		--max_eval_cases $(MAX_EVAL_CASES) \
		--storage "$(STORAGE)" \
		--study_name "$(ITHACA_STUDY_NAME)" \
		$(if $(filter false,$(ITHACA_WANDB)),--no_wandb,)

ithaca-pareto:
	@echo "=== Analisi Frontiera di Pareto per Ithaca [$(ITHACA_STUDY_NAME)] ==="
	uv run --no-sync python -m scripts.sweep.optuna_pareto_analysis \
		--study_name "$(ITHACA_STUDY_NAME)" \
		--storage "$(STORAGE)" \
		--selection_strategy $(SELECTION)

ithaca-pareto-train:
	@echo "=== Addestramento Finale e Push Hub del Modello Ithaca Pareto [$(ITHACA_STUDY_NAME)] (Strategia: $(SELECTION)) ==="
	uv run --no-sync python -m scripts.sweep.optuna_pareto_analysis \
		--study_name "$(ITHACA_STUDY_NAME)" \
		--checkpoint "$(ITHACA_REPO_ID)" \
		--storage "$(STORAGE)" \
		--selection_strategy $(SELECTION) \
		--train_selected \
		$(if $(filter true,$(NO_PUSH)),--no_push_to_hub,) \
		$(if $(filter false,$(ITHACA_WANDB)),--no_wandb,)

ithaca-compare:
	@echo "Valutazione comparativa Ithaca Pre-FT vs Post-FT (HCB Beam Search, policy: default, word, suffix)..."
	uv run --no-sync python -m models.ithaca.evaluation.compare \
		--pre_checkpoint $(ITHACA_BASE_CKPT) \
		--post_checkpoint $(ITHACA_FT_CKPT) \
		--test_path $(ITHACA_TEST_PATH) \
		--max_cases $(ITHACA_MAX_CASES) \
		--strategy $(ITHACA_STRATEGY) \
		--beam_size $(ITHACA_BEAM_SIZE) \
		--temperature $(ITHACA_TEMPERATURE) \
		--output_json $(ITHACA_OUTPUT_JSON) \
		$(if $(filter true,$(ITHACA_WANDB)),--log_to_wandb,) \
		$(if $(strip $(ITHACA_OUTPUT_CSV)),--output_csv "$(ITHACA_OUTPUT_CSV)",) \
		$(if $(strip $(ITHACA_OUTPUT_MD)),--output_md "$(ITHACA_OUTPUT_MD)",)

ithaca-publish:
	@echo "Pubblicazione modello Ithaca fine-tunato su Hugging Face Hub ($(ITHACA_REPO_ID))..."
	uv run --no-sync python scripts/publish_ithaca_hub.py \
		--repo_id "$(ITHACA_REPO_ID)" \
		--checkpoint_path $(ITHACA_FT_CKPT) \
		--config_path checkpoints/ithaca/config.json \
		--eval_json $(ITHACA_OUTPUT_JSON)

# ---------------------------------------------------------
# 8. Pipeline DSPy RAG (Qwen / Llama su TLG & MAAT)
# ---------------------------------------------------------
TLG_BULK_DIR ?= ../datasets/tlg-bulk/tlg
RAG_SELECTIONS_DIR ?= data/selections
RAG_EXTRA_DATA_DIR ?= data/rag_corpora
RAG_LM ?= Qwen/Qwen2.5-72B-Instruct
RAG_BACKEND ?= auto
RAG_EMBEDDER ?= CNR-ILC/gs-GreBerta
RAG_EMBEDDER_BATCH_SIZE ?= 32
RAG_INDEX_DIR ?= models/rag/index
RAG_MAX_PASSAGES ?= 20000
RAG_TOP_K_PASSAGES ?= 5
RAG_OPTIMIZER ?= miprov2
RAG_MAX_BOOTSTRAPPED_DEMOS ?= 0
RAG_MAX_LABELED_DEMOS ?= 0
RAG_MAX_TRAIN_CASES ?= 40
RAG_TLG_RATIO ?= 0.6
RAG_HERC_DEFAULT_CATEGORY ?= phil.
RAG_NEUTRAL_RATIO ?= 0.15
RAG_CATEGORIES ?=
RAG_COMPILED_PATH ?=
RAG_COMPARE_COMPILED ?= false
RAG_CSV_PATH ?= test_abs.csv
RAG_OUTPUT_MD ?= eval/results/predictions/rag_test_abs_evaluation.md
RAG_OUTPUT_CSV ?= eval/results/predictions/rag_test_abs_predictions.csv
RAG_OUTPUT_JSON ?= eval/results/predictions/rag_test_abs_evaluation.json
RAG_TEST_CSV ?= rag-test-dataset.csv
RAG_TEST_SUBSET_SIZE ?= 500
RAG_TEST_SEED ?= 42
RAG_TEST_SUBSET_MANIFEST ?= eval/results/manifests/rag_test_subset_500.json
RAG_SPLIT_MANIFEST ?= eval/results/manifests/rag_test_split_500.json
RAG_TRAIN_RATIO ?= 0.20
RAG_TEST_SIZE ?= 500
RAG_TEST_STRATIFICATION ?= proportional
RAG_VAL_RATIO ?= 0.25
RAG_ICL_DEMOS ?= 4
RAG_LLM_ABLATE_ZEROSHOT ?= true
RAG_MIPRO_AUTO ?= light
RAG_ICL_BOOTSTRAPPED_DEMOS ?= 3
RAG_ICL_LABELED_DEMOS ?= 2
RAG_COMPILED_ICL_PATH ?= models/rag/checkpoints/compiled_rag_icl_qwen2_5_72b_instruct.json
RAG_EVAL_SPLIT ?= test
RAG_SKIP_NO_RAG ?= true
RAG_SPLIT_OUTPUT_MD ?= eval/results/predictions/rag_test_split_evaluation.md
RAG_SPLIT_OUTPUT_JSON ?= eval/results/predictions/rag_test_split_evaluation.json
RAG_SPLIT_OUTPUT_CSV ?= eval/results/predictions/rag_test_split_predictions.csv
RAG_TEST_AUDIT_MD ?= eval/results/manifests/rag_test_dataset_audit.md
RAG_TEST_GAP_LEN_MODE ?= dots_adaptive
RAG_TEST_MODELS ?= CNR-ILC/gs-GreBerta,CNR-ILC/gs-aristoBERTo,CNR-ILC/gs-Logion,CNR-ILC/gs-ithaca-tlg
RAG_TEST_LLM_MODELS ?= Qwen/Qwen2.5-72B-Instruct,meta-llama/Llama-3.3-70B-Instruct
# Default vuoto: usa le Signature fisse con ICL dinamico k-NN (opt-in esplicito per checkpoint .json)
RAG_TEST_COMPILED_MAP ?=
RAG_DEMOS_JSON ?=
RAG_TEST_LLM_WORKERS ?= 4
RAG_TEST_SKIP_COMPILED ?= true
RAG_TEST_OUTPUT_MD ?= eval/results/predictions/rag_test_evaluation.md
RAG_TEST_OUTPUT_JSON ?= eval/results/predictions/rag_test_evaluation.json
RAG_TEST_OUTPUT_CSV ?= eval/results/predictions/rag_test_predictions.csv
RAG_TEST_ORACLE_OUTPUT_MD ?= eval/results/predictions/rag_test_oracle_evaluation.md
RAG_TEST_ORACLE_OUTPUT_JSON ?= eval/results/predictions/rag_test_oracle_evaluation.json
RAG_TEST_ORACLE_OUTPUT_CSV ?= eval/results/predictions/rag_test_oracle_predictions.csv
RAG_TEST_LLM_OUTPUT_MD ?= eval/results/predictions/rag_test_llm_evaluation.md
RAG_TEST_LLM_OUTPUT_JSON ?= eval/results/predictions/rag_test_llm_evaluation.json
RAG_TEST_LLM_OUTPUT_CSV ?= eval/results/predictions/rag_test_llm_predictions.csv
RAG_TEST_FRONTIER_MODELS ?= anthropic/claude-opus-5-5,openai/gpt-6.2-astra
RAG_TEST_FRONTIER_WORKERS ?= 3
RAG_TEST_FRONTIER_REASONING_EFFORT ?= medium
RAG_REASONING_EFFORT ?=
RAG_PROMPT_PROFILE ?= default
RAG_GENERATE_COT ?= true
RAG_TEST_FRONTIER_PROMPT_PROFILE ?=
RAG_TEST_FRONTIER_GENERATE_COT ?= false
RAG_PREDICT_PROMPT_PROFILE ?=
RAG_PREDICT_GENERATE_COT ?=
RAG_PREDICT_REASONING_EFFORT ?= $(RAG_REASONING_EFFORT)
RAG_DSPY_CACHE ?=
RAG_TEST_FRONTIER_REQUEST_DELAY ?= 0
RAG_TEST_FRONTIER_MAX_REFUSALS ?= 2
RAG_TEST_FRONTIER_MAX_TOTAL_REFUSALS ?= 3
RAG_TEST_FRONTIER_MAX_COST_USD ?=
RAG_TEST_FRONTIER_LIMIT ?=
RAG_TEST_FRONTIER_OUTPUT_MD ?= eval/results/predictions/rag_test_frontier_evaluation.md
RAG_TEST_FRONTIER_OUTPUT_JSON ?= eval/results/predictions/rag_test_frontier_evaluation.json
RAG_TEST_FRONTIER_OUTPUT_CSV ?= eval/results/predictions/rag_test_frontier_evaluation.csv
# Output dedicati per singolo modello Frontier (evitano conflitti di prompt_profile in checkpoint/report)
RAG_TEST_FRONTIER_ASTRA_OUTPUT_MD ?= eval/results/predictions/rag_test_frontier_astra.md
RAG_TEST_FRONTIER_ASTRA_OUTPUT_JSON ?= eval/results/predictions/rag_test_frontier_astra.json
RAG_TEST_FRONTIER_ASTRA_OUTPUT_CSV ?= eval/results/predictions/rag_test_frontier_astra.csv
RAG_TEST_FRONTIER_CLAUDE_OUTPUT_MD ?= eval/results/predictions/rag_test_frontier_claude.md
RAG_TEST_FRONTIER_CLAUDE_OUTPUT_JSON ?= eval/results/predictions/rag_test_frontier_claude.json
RAG_TEST_FRONTIER_CLAUDE_OUTPUT_CSV ?= eval/results/predictions/rag_test_frontier_claude.csv
RAG_TEST_FRONTIER_SAFE_WORKERS ?= 1
RAG_TEST_FRONTIER_SAFE_DELAY ?= 1.0
FRONTIER_CONTINUE_ON_ERROR ?= true
# Parametri orchestrazione remota e sync pull-based (ampere-1.unipi.it -> locale)
REMOTE_HOST ?= giannessi@ampere-1.unipi.it
REMOTE_DIR ?= ~/gs-suggestions-dataset
REMOTE_TMUX_SESSION ?= gs_frontier_eval
FRONTIER_TARGET ?= all
REMOTE_WAIT ?= true
REMOTE_POLL_SECONDS ?= 60
REMOTE_SYNC_ON_POLL ?= true
REMOTE_SYNC_LOGS ?= false
REMOTE_EXPOSE_ON_DONE ?= true
REMOTE_DRY_RUN ?= false
RAG_TEST_CHECKPOINT_DIR ?= eval/results/checkpoints/rag_test_500
# 2 slot nella shared_bert_cache per tenere in memoria sia l'embedder denso (gs-GreBerta) sia il modello MLM valutato
RAG_EVAL_MAX_BERT_MODELS ?= 2
RAG_TEST_RETRIEVAL_OUTPUT_MD ?= eval/results/predictions/rag_test_retrieval_evaluation.md
RAG_TEST_RETRIEVAL_OUTPUT_JSON ?= eval/results/predictions/rag_test_retrieval_evaluation.json
RAG_PLOT_INPUTS ?= eval/results/predictions/rag_test_evaluation.json,eval/results/predictions/rag_test_llm_evaluation.json,$(RAG_TEST_FRONTIER_ASTRA_OUTPUT_JSON),$(RAG_TEST_FRONTIER_CLAUDE_OUTPUT_JSON)
RAG_PLOT_DIR ?= eval/results/plots
RAG_LATEX_OUTPUT ?= eval/results/tables/latex_tables.tex
RAG_LATEX_TABLE_ENV ?= table
RAG_LATEX_FRONTIER_JSONS ?= $(RAG_TEST_FRONTIER_ASTRA_OUTPUT_JSON),$(RAG_TEST_FRONTIER_CLAUDE_OUTPUT_JSON)
RAG_TEXT ?= Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]
RAG_LOG_FILE ?= logs/dspy_conversations.jsonl
RAG_LOG_LAST ?= 5
RAG_LOG_SESSION ?=
RAG_LOG_MODEL ?=

# Parametri studio controllato Claude-5.5-Opus (ICL CoT + DSPy GEPA + Dynamic k-NN)
RAG_STEERING_MODEL ?= anthropic/claude-opus-5-5
RAG_STEERING_SUBSET_MANIFEST ?= eval/results/manifests/claude_steering_subset_150.json
RAG_STEERING_SUBSET_SIZE ?= 150
RAG_STEERING_ARMS ?= unsteered_zeroshot,knn_icl_cot,dspy_opt_knn_icl
RAG_STEERING_OPTIMIZER ?= gepa
RAG_STEERING_GEPA_CALLS ?= 100
RAG_STEERING_VAL_CASES ?= 24
RAG_STEERING_COMPILED_PATH ?= models/rag/checkpoints/compiled_steering_claude_opus_5_5.json
RAG_STEERING_CHECKPOINT_DIR ?= eval/results/checkpoints/steering_study
RAG_STEERING_REASONING_EFFORT ?= none
RAG_STEERING_MAX_CONSECUTIVE_REFUSALS ?= 5
RAG_STEERING_MAX_TOTAL_REFUSALS ?= 15
RAG_STEERING_MAX_REFUSAL_RETRIES ?= 1
RAG_STEERING_MAX_COST_USD ?= 65.0
RAG_STEERING_SMOKE_COST_USD ?= 2.0
RAG_STEERING_OUTPUT_MD ?= eval/results/predictions/steering_study/claude_steering_study.md
RAG_STEERING_OUTPUT_JSON ?= eval/results/predictions/steering_study/claude_steering_study.json
RAG_STEERING_OUTPUT_CSV ?= eval/results/predictions/steering_study/claude_steering_study_cases.csv
RAG_STEERING_LATEX_OUTPUT ?= eval/results/tables/steering_study_tables.tex
RAG_STEERING_PAPER_MD ?= eval/results/tables/steering_study_paper_summary.md
RAG_STEERING_PLOT_DIR ?= eval/results/plots/steering_study
RAG_STEERING_PLOT_DPI ?= 300
RAG_STEERING_TABLE_ENV ?= table

rag:
	@echo "=========================================================================="
	@echo "          PIPELINE DSPy RAG: RETRIEVAL IBRIDO & LLM (QWEN / LLAMA)"
	@echo "=========================================================================="
	@echo "0. Importazione selezioni grc-lab/work-selection da tlg-bulk:"
	@echo "   make rag-import-selection [TLG_BULK_DIR=$(TLG_BULK_DIR)]"
	@echo ""
	@echo "1. Costruzione dell'indice ibrido (BM25 + Dense Embeddings BERT) da data/:"
	@echo "   make rag-index [RAG_MAX_PASSAGES=$(RAG_MAX_PASSAGES) RAG_EMBEDDER=$(RAG_EMBEDDER)]"
	@echo ""
	@echo "2. Compilazione delle istruzioni e ICL CoT del modulo DSPy:"
	@echo "   make rag-compile [RAG_LM=$(RAG_LM) RAG_OPTIMIZER=miprov2|copro|gepa]"
	@echo "   make rag-compile-dataset [RAG_LM=$(RAG_LM) RAG_TEST_CSV=$(RAG_TEST_CSV) RAG_TRAIN_RATIO=$(RAG_TRAIN_RATIO) RAG_MIPRO_AUTO=$(RAG_MIPRO_AUTO)]"
	@echo ""
	@echo "3. Valutazione su benchmark stratificati (default, word, suffix):"
	@echo "   make rag-eval [RAG_LM=$(RAG_LM) EVAL_DATASET=$(EVAL_DATASET) POLICY=$(POLICY) RAG_COMPILED_PATH=... RAG_COMPARE_COMPILED=true]"
	@echo "   make rag-eval-abs [RAG_LM=$(RAG_LM) RAG_CSV_PATH=$(RAG_CSV_PATH) RAG_TOP_K_PASSAGES=$(RAG_TOP_K_PASSAGES)]"
	@echo "   make rag-audit-dataset [RAG_TEST_CSV=$(RAG_TEST_CSV) RAG_TEST_SUBSET_SIZE=$(RAG_TEST_SUBSET_SIZE)]"
	@echo "   make rag-split-dataset [RAG_TEST_CSV=$(RAG_TEST_CSV) RAG_SPLIT_MANIFEST=$(RAG_SPLIT_MANIFEST) RAG_TRAIN_RATIO=$(RAG_TRAIN_RATIO) RAG_TEST_SIZE=$(RAG_TEST_SIZE) RAG_TEST_STRATIFICATION=$(RAG_TEST_STRATIFICATION)]"
	@echo "   make rag-eval-retrieval [RAG_TEST_CSV=$(RAG_TEST_CSV) RAG_SPLIT_MANIFEST=$(RAG_SPLIT_MANIFEST)]"
	@echo "   make rag-eval-dataset [RAG_TEST_MODELS=$(RAG_TEST_MODELS) RAG_SPLIT_MANIFEST=$(RAG_SPLIT_MANIFEST) RAG_TEST_GAP_LEN_MODE=$(RAG_TEST_GAP_LEN_MODE)]"
	@echo "   make rag-eval-dataset-oracle [RAG_TEST_MODELS=$(RAG_TEST_MODELS) RAG_SPLIT_MANIFEST=$(RAG_SPLIT_MANIFEST)]"
	@echo "   make rag-recompute-dataset [RAG_TEST_MODELS=$(RAG_TEST_MODELS) RAG_SPLIT_MANIFEST=$(RAG_SPLIT_MANIFEST)]"
	@echo "   make rag-eval-dataset-llm [RAG_TEST_LLM_MODELS=$(RAG_TEST_LLM_MODELS) RAG_ICL_DEMOS=$(RAG_ICL_DEMOS) RAG_LLM_ABLATE_ZEROSHOT=$(RAG_LLM_ABLATE_ZEROSHOT)]"
	@echo "   make rag-eval-dataset-frontier [RAG_TEST_FRONTIER_MODELS=... RAG_TEST_FRONTIER_PROMPT_PROFILE=default|editorial|infilling_only RAG_TEST_FRONTIER_GENERATE_COT=true|false]"
	@echo "   make rag-eval-dataset-frontier-astra | rag-eval-dataset-frontier-claude | rag-eval-dataset-frontier-all"
	@echo "   make rag-recompute-dataset-frontier [RAG_TEST_FRONTIER_MODELS=... RAG_TEST_FRONTIER_PROMPT_PROFILE=$(RAG_TEST_FRONTIER_PROMPT_PROFILE)]"
	@echo "   make rag-remote-update [REMOTE_HOST=$(REMOTE_HOST)]"
	@echo "   make rag-frontier-remote-run [FRONTIER_TARGET=all|astra|claude REMOTE_WAIT=$(REMOTE_WAIT) REMOTE_EXPOSE_ON_DONE=$(REMOTE_EXPOSE_ON_DONE)]"
	@echo "   make rag-frontier-remote-status | rag-frontier-remote-wait | rag-frontier-pull | rag-frontier-expose"
	@echo "   make rag-eval-split [RAG_LM=$(RAG_LM) RAG_SPLIT_MANIFEST=$(RAG_SPLIT_MANIFEST) RAG_COMPILED_ICL_PATH=$(RAG_COMPILED_ICL_PATH)]"
	@echo "   make rag-plot-dataset [RAG_PLOT_DIR=$(RAG_PLOT_DIR)]"
	@echo "   make rag-export-latex [RAG_LATEX_OUTPUT=$(RAG_LATEX_OUTPUT)]"
	@echo "   make rag-steering-subset | rag-steering-smoke | rag-steering-compile | rag-steering-eval | rag-steering-recompute | rag-steering-paper-assets"
	@echo ""
	@echo "4. Test di inferenza interattiva da terminale:"
	@echo "   make rag-predict RAG_TEXT=\"$(RAG_TEXT)\" [RAG_LM=$(RAG_LM)]"
	@echo ""
	@echo "5. Ispezione dei log di conversazione DSPy <-> LLM (opt-in con RAG_CONVERSATION_LOG_ENABLED=true):"
	@echo "   make rag-logs [RAG_LOG_LAST=$(RAG_LOG_LAST) RAG_LOG_SESSION=... RAG_LOG_MODEL=...]"
	@echo "=========================================================================="

rag-import-selection:
	@echo "=== Importazione Selezione TLG per RAG da [$(RAG_SELECTIONS_DIR)] ==="
	uv run --no-sync python -m scripts.tei.import_work_selection \
		--tlg-dir "$(TLG_BULK_DIR)" \
		--output-dir "$(RAG_EXTRA_DATA_DIR)"

rag-index:
	@echo "=== Costruzione Indice Ibrido DSPy RAG in [$(RAG_INDEX_DIR)] ==="
	uv run --no-sync python -m models.rag.retriever \
		--output-dir "$(RAG_INDEX_DIR)" \
		--extra-data-dir "$(RAG_EXTRA_DATA_DIR)" \
		--max-passages $(RAG_MAX_PASSAGES) \
		--embedder "$(RAG_EMBEDDER)" \
		--embedder-batch-size $(RAG_EMBEDDER_BATCH_SIZE)

rag-compile:
	@echo "=== Compilazione Zero-Shot Istruzioni DSPy GreekRAGInfiller per [$(RAG_LM)] ==="
	uv run --no-sync python -m models.rag.optimizer \
		--lm "$(RAG_LM)" \
		--backend "$(RAG_BACKEND)" \
		--optimizer "$(RAG_OPTIMIZER)" \
		--max-bootstrapped-demos $(RAG_MAX_BOOTSTRAPPED_DEMOS) \
		--max-labeled-demos $(RAG_MAX_LABELED_DEMOS) \
		--max-train-cases $(RAG_MAX_TRAIN_CASES) \
		--tlg-ratio $(RAG_TLG_RATIO) \
		--herc-default-category "$(RAG_HERC_DEFAULT_CATEGORY)" \
		--neutral-ratio $(RAG_NEUTRAL_RATIO) \
		$(if $(strip $(RAG_COMPILED_PATH)),--output "$(RAG_COMPILED_PATH)",)

rag-compile-dataset:
	@echo "=== Compilazione ICL + Steering CoT su [$(RAG_TEST_CSV)] per [$(RAG_LM)] ==="
	uv run --no-sync python -m models.rag.optimizer \
		--rag-test-csv "$(RAG_TEST_CSV)" \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--train-ratio $(RAG_TRAIN_RATIO) \
		--val-ratio $(RAG_VAL_RATIO) \
		--seed $(RAG_TEST_SEED) \
		--lm "$(RAG_LM)" \
		--backend "$(RAG_BACKEND)" \
		--optimizer "$(RAG_OPTIMIZER)" \
		--mipro-auto "$(RAG_MIPRO_AUTO)" \
		--max-bootstrapped-demos $(RAG_ICL_BOOTSTRAPPED_DEMOS) \
		--max-labeled-demos $(RAG_ICL_LABELED_DEMOS) \
		--gap-len-mode "$(RAG_TEST_GAP_LEN_MODE)" \
		$(if $(strip $(RAG_COMPILED_ICL_PATH)),--output "$(RAG_COMPILED_ICL_PATH)",)

rag-eval:
	@echo "=== Valutazione Benchmark DSPy RAG per [$(RAG_LM)] su [$(EVAL_DATASET)] ==="
	uv run --no-sync python -m models.rag.evaluation \
		--lm "$(RAG_LM)" \
		--backend "$(RAG_BACKEND)" \
		--eval-dataset "$(EVAL_DATASET)" \
		--split "$(SPLIT)" \
		--policy "$(POLICY)" \
		--max-cases $(MAX_EVAL_CASES) \
		--top-k-passages $(RAG_TOP_K_PASSAGES) \
		$(if $(strip $(RAG_COMPILED_PATH)),--compiled-path "$(RAG_COMPILED_PATH)",) \
		$(if $(filter true,$(RAG_COMPARE_COMPILED)),--compare-compiled,) \
		$(if $(strip $(OUTPUT_JSON)),--output-json "$(OUTPUT_JSON)",)

rag-eval-abs:
	@echo "=== Valutazione Impatto RAG (No-RAG vs With-RAG) su [$(RAG_CSV_PATH)] per [$(RAG_LM)] ==="
	uv run --no-sync python -m models.rag.evaluation \
		--lm "$(RAG_LM)" \
		--backend "$(RAG_BACKEND)" \
		--csv-path "$(RAG_CSV_PATH)" \
		--compare-no-rag \
		--policy "$(POLICY)" \
		--top-k-passages $(RAG_TOP_K_PASSAGES) \
		$(if $(strip $(RAG_COMPILED_PATH)),--compiled-path "$(RAG_COMPILED_PATH)",) \
		--output-md "$(RAG_OUTPUT_MD)" \
		--output-csv "$(RAG_OUTPUT_CSV)" \
		--output-json "$(RAG_OUTPUT_JSON)"

rag-audit-dataset:
	@echo "=== Audit Qualità e Campionamento Stratificato su [$(RAG_TEST_CSV)] ==="
	uv run --no-sync python -m models.rag.evaluation \
		--rag-test-csv "$(RAG_TEST_CSV)" \
		--audit-only \
		--subset-size $(RAG_TEST_SUBSET_SIZE) \
		--subset-seed $(RAG_TEST_SEED) \
		--subset-manifest "$(RAG_TEST_SUBSET_MANIFEST)" \
		--audit-md "$(RAG_TEST_AUDIT_MD)"

rag-split-dataset:
	@echo "=== Generazione Split Group-Disjoint ($(RAG_TRAIN_RATIO), test_size=$(RAG_TEST_SIZE), $(RAG_TEST_STRATIFICATION)) su [$(RAG_TEST_CSV)] -> [$(RAG_SPLIT_MANIFEST)] ==="
	uv run --no-sync python -c "\
from pathlib import Path; \
from models.rag.rag_test_dataset import (load_rag_test_dataset, split_rag_test_dataset, save_split_manifest, format_rag_test_audit_markdown); \
valid, audit = load_rag_test_dataset('$(RAG_TEST_CSV)'); \
raw_ts = '$(RAG_TEST_SIZE)'.strip(); \
test_sz = int(raw_ts) if raw_ts and int(raw_ts) > 0 else None; \
tr, te, s = split_rag_test_dataset(valid, train_ratio=$(RAG_TRAIN_RATIO), test_size=test_sz, seed=$(RAG_TEST_SEED), group_disjoint=True, test_stratification='$(RAG_TEST_STRATIFICATION)'); \
save_split_manifest('$(RAG_SPLIT_MANIFEST)', tr, te, s, audit_report=audit, csv_path='$(RAG_TEST_CSV)'); \
md = format_rag_test_audit_markdown(audit, split_summary=s); \
p = Path('$(RAG_TEST_AUDIT_MD)'); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(md, encoding='utf-8'); \
print(f'Split salvato: valid={len(valid)}, train={len(tr)}, test={len(te)}, shared_locs={s[\"shared_locations_count\"]}, substr_leak={s[\"context_substring_leak_count\"]}, diff={s[\"test\"][\"counts_by_difficulty\"]}')"

rag-eval-retrieval:
	@echo "=== Valutazione IR e Ablation Retriever (BM25 vs Dense vs Hybrid RRF) su [$(RAG_TEST_CSV)] ==="
	uv run --no-sync python -m models.rag.retrieval_evaluation \
		--rag-test-csv "$(RAG_TEST_CSV)" \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--eval-split "$(RAG_EVAL_SPLIT)" \
		--output-md "$(RAG_TEST_RETRIEVAL_OUTPUT_MD)" \
		--output-json "$(RAG_TEST_RETRIEVAL_OUTPUT_JSON)"

rag-eval-dataset:
	@echo "=== Valutazione Multi-Modello BERT/Ithaca + RAG (No-RAG vs With-RAG) su [$(RAG_TEST_CSV)] ==="
	XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.40 GS_MAX_BERT_MODELS=$(RAG_EVAL_MAX_BERT_MODELS) uv run --no-sync python -m models.rag.evaluation \
		--rag-test-csv "$(RAG_TEST_CSV)" \
		--models "$(RAG_TEST_MODELS)" \
		--top-k-passages $(RAG_TOP_K_PASSAGES) \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--eval-split "$(RAG_EVAL_SPLIT)" \
		--audit-md "$(RAG_TEST_AUDIT_MD)" \
		--gap-len-mode "$(RAG_TEST_GAP_LEN_MODE)" \
		--checkpoint-dir "$(RAG_TEST_CHECKPOINT_DIR)" \
		--output-md "$(RAG_TEST_OUTPUT_MD)" \
		--output-csv "$(RAG_TEST_OUTPUT_CSV)" \
		--output-json "$(RAG_TEST_OUTPUT_JSON)"

rag-eval-dataset-oracle:
	@echo "=== Sensitivity Analysis gold_oracle sui Modelli Locali BERT/Ithaca ==="
	XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.40 GS_MAX_BERT_MODELS=$(RAG_EVAL_MAX_BERT_MODELS) uv run --no-sync python -m models.rag.evaluation \
		--rag-test-csv "$(RAG_TEST_CSV)" \
		--models "$(RAG_TEST_MODELS)" \
		--top-k-passages $(RAG_TOP_K_PASSAGES) \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--eval-split "$(RAG_EVAL_SPLIT)" \
		--audit-md "$(RAG_TEST_AUDIT_MD)" \
		--gap-len-mode gold_oracle \
		--checkpoint-dir "$(RAG_TEST_CHECKPOINT_DIR)" \
		--output-md "$(RAG_TEST_ORACLE_OUTPUT_MD)" \
		--output-csv "$(RAG_TEST_ORACLE_OUTPUT_CSV)" \
		--output-json "$(RAG_TEST_ORACLE_OUTPUT_JSON)"

rag-recompute-dataset:
	@echo "=== Ricalcolo Offline Metriche, Attribuzione 3 Fasce e Statistica da Checkpoint BERT ==="
	uv run --no-sync python -m models.rag.evaluation \
		--rag-test-csv "$(RAG_TEST_CSV)" \
		--models "$(RAG_TEST_MODELS)" \
		--top-k-passages $(RAG_TOP_K_PASSAGES) \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--eval-split "$(RAG_EVAL_SPLIT)" \
		--audit-md "$(RAG_TEST_AUDIT_MD)" \
		--gap-len-mode "$(RAG_TEST_GAP_LEN_MODE)" \
		--recompute-only \
		--checkpoint-dir "$(RAG_TEST_CHECKPOINT_DIR)" \
		--output-md "$(RAG_TEST_OUTPUT_MD)" \
		--output-csv "$(RAG_TEST_OUTPUT_CSV)" \
		--output-json "$(RAG_TEST_OUTPUT_JSON)"

rag-eval-dataset-llm:
	@echo "=== Valutazione Multi-Modello LLM+DSPy RAG (No-RAG vs With-RAG / 2x2 ICL) su [$(RAG_TEST_CSV)] ==="
	uv run --no-sync python -m models.rag.evaluation \
		--rag-test-csv "$(RAG_TEST_CSV)" \
		--models "$(RAG_TEST_LLM_MODELS)" \
		--compiled-map "$(RAG_TEST_COMPILED_MAP)" \
		--backend "$(RAG_BACKEND)" \
		--top-k-passages $(RAG_TOP_K_PASSAGES) \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--eval-split "$(RAG_EVAL_SPLIT)" \
		--icl-demos $(RAG_ICL_DEMOS) \
		$(if $(filter true,$(RAG_LLM_ABLATE_ZEROSHOT)),--ablate-zero-shot,) \
		--audit-md "$(RAG_TEST_AUDIT_MD)" \
		--gap-len-mode "$(RAG_TEST_GAP_LEN_MODE)" \
		--no-fallback \
		--workers $(RAG_TEST_LLM_WORKERS) \
		--prompt-profile "$(RAG_PROMPT_PROFILE)" \
		$(if $(filter false,$(RAG_GENERATE_COT)),--no-cot,) \
		$(if $(filter true,$(RAG_DSPY_CACHE)),--cache,$(if $(filter false,$(RAG_DSPY_CACHE)),--no-cache,)) \
		$(if $(filter true,$(RAG_TEST_SKIP_COMPILED)),--skip-compiled,) \
		--checkpoint-dir "$(RAG_TEST_CHECKPOINT_DIR)" \
		--output-md "$(RAG_TEST_LLM_OUTPUT_MD)" \
		--output-csv "$(RAG_TEST_LLM_OUTPUT_CSV)" \
		--output-json "$(RAG_TEST_LLM_OUTPUT_JSON)"

rag-eval-dataset-frontier:
	@echo "=== Valutazione Upper Bound Modelli di Frontiera (No-RAG+ICL vs With-RAG+ICL) su [$(RAG_TEST_CSV)] ==="
	uv run --no-sync python -m models.rag.evaluation \
		--rag-test-csv "$(RAG_TEST_CSV)" \
		--models "$(RAG_TEST_FRONTIER_MODELS)" \
		--backend cloud_api \
		--top-k-passages $(RAG_TOP_K_PASSAGES) \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--eval-split "$(RAG_EVAL_SPLIT)" \
		--icl-demos $(RAG_ICL_DEMOS) \
		--audit-md "$(RAG_TEST_AUDIT_MD)" \
		--gap-len-mode "$(RAG_TEST_GAP_LEN_MODE)" \
		--no-fallback \
		--skip-compiled \
		--workers $(RAG_TEST_FRONTIER_WORKERS) \
		$(if $(strip $(RAG_TEST_FRONTIER_PROMPT_PROFILE)),--prompt-profile "$(RAG_TEST_FRONTIER_PROMPT_PROFILE)",) \
		$(if $(strip $(RAG_TEST_FRONTIER_PROMPT_PROFILE)),,$(if $(filter false,$(RAG_TEST_FRONTIER_GENERATE_COT)),--no-cot,$(if $(filter true,$(RAG_TEST_FRONTIER_GENERATE_COT)),--cot,))) \
		--request-delay $(RAG_TEST_FRONTIER_REQUEST_DELAY) \
		--max-consecutive-refusals $(RAG_TEST_FRONTIER_MAX_REFUSALS) \
		--max-total-refusals $(RAG_TEST_FRONTIER_MAX_TOTAL_REFUSALS) \
		$(if $(filter true,$(RAG_DSPY_CACHE)),--cache,$(if $(filter false,$(RAG_DSPY_CACHE)),--no-cache,)) \
		$(if $(strip $(RAG_TEST_FRONTIER_REASONING_EFFORT)),--reasoning-effort "$(RAG_TEST_FRONTIER_REASONING_EFFORT)",) \
		$(if $(strip $(RAG_TEST_FRONTIER_MAX_COST_USD)),--max-cost-usd $(RAG_TEST_FRONTIER_MAX_COST_USD),) \
		$(if $(strip $(RAG_TEST_FRONTIER_LIMIT)),--limit $(RAG_TEST_FRONTIER_LIMIT),) \
		--checkpoint-dir "$(RAG_TEST_CHECKPOINT_DIR)" \
		--output-md "$(RAG_TEST_FRONTIER_OUTPUT_MD)" \
		--output-csv "$(RAG_TEST_FRONTIER_OUTPUT_CSV)" \
		--output-json "$(RAG_TEST_FRONTIER_OUTPUT_JSON)"

rag-recompute-dataset-frontier:
	@echo "=== Ricalcolo Offline Metriche & Costi da Checkpoint Modelli di Frontiera ==="
	uv run --no-sync python -m models.rag.evaluation \
		--rag-test-csv "$(RAG_TEST_CSV)" \
		--models "$(RAG_TEST_FRONTIER_MODELS)" \
		--backend cloud_api \
		--top-k-passages $(RAG_TOP_K_PASSAGES) \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--eval-split "$(RAG_EVAL_SPLIT)" \
		--icl-demos $(RAG_ICL_DEMOS) \
		--audit-md "$(RAG_TEST_AUDIT_MD)" \
		--gap-len-mode "$(RAG_TEST_GAP_LEN_MODE)" \
		--skip-compiled \
		--recompute-only \
		$(if $(strip $(RAG_TEST_FRONTIER_PROMPT_PROFILE)),--prompt-profile "$(RAG_TEST_FRONTIER_PROMPT_PROFILE)",) \
		$(if $(strip $(RAG_TEST_FRONTIER_PROMPT_PROFILE)),,$(if $(filter false,$(RAG_TEST_FRONTIER_GENERATE_COT)),--no-cot,$(if $(filter true,$(RAG_TEST_FRONTIER_GENERATE_COT)),--cot,))) \
		$(if $(strip $(RAG_TEST_FRONTIER_REASONING_EFFORT)),--reasoning-effort "$(RAG_TEST_FRONTIER_REASONING_EFFORT)",) \
		--checkpoint-dir "$(RAG_TEST_CHECKPOINT_DIR)" \
		--output-md "$(RAG_TEST_FRONTIER_OUTPUT_MD)" \
		--output-csv "$(RAG_TEST_FRONTIER_OUTPUT_CSV)" \
		--output-json "$(RAG_TEST_FRONTIER_OUTPUT_JSON)"

rag-eval-dataset-frontier-astra:
	@echo "=== Valutazione Frontier dedicata openai/gpt-6.2-astra (profilo default) ==="
	$(MAKE) rag-eval-dataset-frontier \
		RAG_TEST_FRONTIER_MODELS="openai/gpt-6.2-astra" \
		RAG_TEST_FRONTIER_PROMPT_PROFILE=default \
		RAG_TEST_FRONTIER_REASONING_EFFORT="$(RAG_TEST_FRONTIER_REASONING_EFFORT)" \
		RAG_TEST_FRONTIER_WORKERS=$(RAG_TEST_FRONTIER_SAFE_WORKERS) \
		RAG_TEST_FRONTIER_REQUEST_DELAY=$(RAG_TEST_FRONTIER_SAFE_DELAY) \
		RAG_TEST_FRONTIER_MAX_REFUSALS=$(RAG_TEST_FRONTIER_MAX_REFUSALS) \
		RAG_TEST_FRONTIER_MAX_TOTAL_REFUSALS=$(RAG_TEST_FRONTIER_MAX_TOTAL_REFUSALS) \
		RAG_TEST_FRONTIER_OUTPUT_MD="$(RAG_TEST_FRONTIER_ASTRA_OUTPUT_MD)" \
		RAG_TEST_FRONTIER_OUTPUT_CSV="$(RAG_TEST_FRONTIER_ASTRA_OUTPUT_CSV)" \
		RAG_TEST_FRONTIER_OUTPUT_JSON="$(RAG_TEST_FRONTIER_ASTRA_OUTPUT_JSON)"

rag-eval-dataset-frontier-claude:
	@echo "=== Valutazione Frontier dedicata anthropic/claude-opus-5-5 (infilling_only / --no-cot) ==="
	$(MAKE) rag-eval-dataset-frontier \
		RAG_TEST_FRONTIER_MODELS="anthropic/claude-opus-5-5" \
		RAG_TEST_FRONTIER_PROMPT_PROFILE= \
		RAG_TEST_FRONTIER_GENERATE_COT=false \
		RAG_TEST_FRONTIER_REASONING_EFFORT="$(RAG_TEST_FRONTIER_REASONING_EFFORT)" \
		RAG_TEST_FRONTIER_WORKERS=$(RAG_TEST_FRONTIER_SAFE_WORKERS) \
		RAG_TEST_FRONTIER_REQUEST_DELAY=$(RAG_TEST_FRONTIER_SAFE_DELAY) \
		RAG_TEST_FRONTIER_MAX_REFUSALS=$(RAG_TEST_FRONTIER_MAX_REFUSALS) \
		RAG_TEST_FRONTIER_MAX_TOTAL_REFUSALS=$(RAG_TEST_FRONTIER_MAX_TOTAL_REFUSALS) \
		RAG_TEST_FRONTIER_OUTPUT_MD="$(RAG_TEST_FRONTIER_CLAUDE_OUTPUT_MD)" \
		RAG_TEST_FRONTIER_OUTPUT_CSV="$(RAG_TEST_FRONTIER_CLAUDE_OUTPUT_CSV)" \
		RAG_TEST_FRONTIER_OUTPUT_JSON="$(RAG_TEST_FRONTIER_CLAUDE_OUTPUT_JSON)"

rag-eval-dataset-frontier-all:
	@echo "=== Pipeline Sequenziale Frontier (astra -> claude, continue_on_error=$(FRONTIER_CONTINUE_ON_ERROR)) ==="
	@rc_astra=0; rc_claude=0; \
	$(MAKE) rag-eval-dataset-frontier-astra || rc_astra=$$?; \
	if [ "$$rc_astra" -ne 0 ] && [ "$(FRONTIER_CONTINUE_ON_ERROR)" != "true" ]; then \
		exit "$$rc_astra"; \
	fi; \
	$(MAKE) rag-eval-dataset-frontier-claude || rc_claude=$$?; \
	if [ "$$rc_claude" -ne 0 ]; then exit "$$rc_claude"; fi; \
	exit "$$rc_astra"

rag-remote-update:
	@echo "=== Aggiornamento Repository Remoto [$(REMOTE_HOST):$(REMOTE_DIR)] (preserva CUDA 12) ==="
	bash scripts/frontier_remote_sync.sh \
		--action update-remote \
		--host "$(REMOTE_HOST)" \
		--remote-dir "$(REMOTE_DIR)" \
		$(if $(filter true,$(REMOTE_DRY_RUN)),--dry-run,)

rag-frontier-pull:
	@echo "=== Sync Checkpoint & Report Frontier da [$(REMOTE_HOST):$(REMOTE_DIR)] -> locale ==="
	bash scripts/frontier_remote_sync.sh \
		--action pull \
		--host "$(REMOTE_HOST)" \
		--remote-dir "$(REMOTE_DIR)" \
		--checkpoint-dir "$(RAG_TEST_CHECKPOINT_DIR)" \
		--sync-logs "$(REMOTE_SYNC_LOGS)" \
		$(if $(filter true,$(REMOTE_DRY_RUN)),--dry-run,)

rag-frontier-expose: rag-frontier-pull
ifneq ($(filter true,$(REMOTE_DRY_RUN)),true)
	$(MAKE) rag-export-latex
	$(MAKE) rag-plot-dataset
endif

rag-frontier-remote-run:
	@echo "=== Avvio Valutazione Frontier Remota [$(FRONTIER_TARGET)] su [$(REMOTE_HOST)] ==="
	bash scripts/frontier_remote_sync.sh \
		--action run \
		--host "$(REMOTE_HOST)" \
		--remote-dir "$(REMOTE_DIR)" \
		--checkpoint-dir "$(RAG_TEST_CHECKPOINT_DIR)" \
		--tmux-session "$(REMOTE_TMUX_SESSION)" \
		--target "$(FRONTIER_TARGET)" \
		--wait "$(REMOTE_WAIT)" \
		--poll-seconds "$(REMOTE_POLL_SECONDS)" \
		--sync-on-poll "$(REMOTE_SYNC_ON_POLL)" \
		--sync-logs "$(REMOTE_SYNC_LOGS)" \
		--expose-on-done "$(REMOTE_EXPOSE_ON_DONE)" \
		--continue-on-error "$(FRONTIER_CONTINUE_ON_ERROR)" \
		--workers "$(RAG_TEST_FRONTIER_SAFE_WORKERS)" \
		--request-delay "$(RAG_TEST_FRONTIER_SAFE_DELAY)" \
		--max-refusals "$(RAG_TEST_FRONTIER_MAX_REFUSALS)" \
		--max-total-refusals "$(RAG_TEST_FRONTIER_MAX_TOTAL_REFUSALS)" \
		--max-cost-usd "$(RAG_TEST_FRONTIER_MAX_COST_USD)" \
		--limit "$(RAG_TEST_FRONTIER_LIMIT)" \
		$(if $(filter true,$(REMOTE_DRY_RUN)),--dry-run,)

rag-frontier-remote-wait:
	@echo "=== Attesa & Sync Sessione Tmux Remota [$(REMOTE_TMUX_SESSION)] su [$(REMOTE_HOST)] ==="
	bash scripts/frontier_remote_sync.sh \
		--action wait \
		--host "$(REMOTE_HOST)" \
		--remote-dir "$(REMOTE_DIR)" \
		--checkpoint-dir "$(RAG_TEST_CHECKPOINT_DIR)" \
		--tmux-session "$(REMOTE_TMUX_SESSION)" \
		--poll-seconds "$(REMOTE_POLL_SECONDS)" \
		--sync-on-poll "$(REMOTE_SYNC_ON_POLL)" \
		--sync-logs "$(REMOTE_SYNC_LOGS)" \
		--expose-on-done "$(REMOTE_EXPOSE_ON_DONE)" \
		$(if $(filter true,$(REMOTE_DRY_RUN)),--dry-run,)

rag-frontier-remote-status:
	@echo "=== Stato Sessione Tmux & Checkpoint Frontier su [$(REMOTE_HOST)] ==="
	bash scripts/frontier_remote_sync.sh \
		--action status \
		--host "$(REMOTE_HOST)" \
		--remote-dir "$(REMOTE_DIR)" \
		--checkpoint-dir "$(RAG_TEST_CHECKPOINT_DIR)" \
		--tmux-session "$(REMOTE_TMUX_SESSION)" \
		$(if $(filter true,$(REMOTE_DRY_RUN)),--dry-run,)

rag-eval-split:
	@echo "=== Valutazione Baseline vs Compiled sullo Split [$(RAG_EVAL_SPLIT)] da [$(RAG_SPLIT_MANIFEST)] ==="
	uv run --no-sync python -m models.rag.evaluation \
		--rag-test-csv "$(RAG_TEST_CSV)" \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--eval-split "$(RAG_EVAL_SPLIT)" \
		--models "$(RAG_LM)" \
		--compiled-map "$(RAG_LM)=$(RAG_COMPILED_ICL_PATH)" \
		--backend "$(RAG_BACKEND)" \
		--top-k-passages $(RAG_TOP_K_PASSAGES) \
		--gap-len-mode "$(RAG_TEST_GAP_LEN_MODE)" \
		--no-fallback \
		--workers $(RAG_TEST_LLM_WORKERS) \
		$(if $(filter true,$(RAG_SKIP_NO_RAG)),--skip-no-rag,) \
		$(if $(filter true,$(RAG_DSPY_CACHE)),--cache,$(if $(filter false,$(RAG_DSPY_CACHE)),--no-cache,)) \
		--checkpoint-dir "$(RAG_TEST_CHECKPOINT_DIR)" \
		--output-md "$(RAG_SPLIT_OUTPUT_MD)" \
		--output-csv "$(RAG_SPLIT_OUTPUT_CSV)" \
		--output-json "$(RAG_SPLIT_OUTPUT_JSON)"

rag-plot-dataset:
	@echo "=== Generazione Grafici Publication-Ready (PNG/SVG) in [$(RAG_PLOT_DIR)] ==="
	uv run --no-sync python -m scripts.plot_rag_evaluation \
		--inputs "$(RAG_PLOT_INPUTS)" \
		--retrieval-input "$(RAG_TEST_RETRIEVAL_OUTPUT_JSON)" \
		--output-dir "$(RAG_PLOT_DIR)"

rag-export-latex:
	@echo "=== Esportazione Tabelle Benchmark N=500 in LaTeX -> [$(RAG_LATEX_OUTPUT)] ==="
	uv run --no-sync python -m scripts.export_latex_tables \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--retrieval-json "$(RAG_TEST_RETRIEVAL_OUTPUT_JSON)" \
		--local-json "$(RAG_TEST_OUTPUT_JSON)" \
		--llm-json "$(RAG_TEST_LLM_OUTPUT_JSON)" \
		$(if $(strip $(RAG_LATEX_FRONTIER_JSONS)),--frontier-jsons "$(RAG_LATEX_FRONTIER_JSONS)",) \
		--table-env "$(RAG_LATEX_TABLE_ENV)" \
		--output "$(RAG_LATEX_OUTPUT)"

rag-predict:
	@echo "=== Inferenza Text-Infilling DSPy RAG con [$(RAG_LM)] ==="
	uv run --no-sync python -m models.rag.inference \
		--text "$(RAG_TEXT)" \
		--lm "$(RAG_LM)" \
		--backend "$(RAG_BACKEND)" \
		--top-k-passages $(RAG_TOP_K_PASSAGES) \
		$(if $(strip $(RAG_PREDICT_PROMPT_PROFILE)),--prompt-profile "$(RAG_PREDICT_PROMPT_PROFILE)",) \
		$(if $(strip $(RAG_PREDICT_PROMPT_PROFILE)),,$(if $(filter false,$(RAG_PREDICT_GENERATE_COT)),--no-cot,$(if $(filter true,$(RAG_PREDICT_GENERATE_COT)),--cot,))) \
		$(if $(strip $(RAG_PREDICT_REASONING_EFFORT)),--reasoning-effort "$(RAG_PREDICT_REASONING_EFFORT)",) \
		$(if $(filter true,$(RAG_DSPY_CACHE)),--cache,$(if $(filter false,$(RAG_DSPY_CACHE)),--no-cache,)) \
		$(if $(strip $(RAG_CATEGORIES)),--category $(RAG_CATEGORIES),) \
		$(if $(strip $(RAG_COMPILED_PATH)),--compiled-path "$(RAG_COMPILED_PATH)",) \
		$(if $(strip $(RAG_DEMOS_JSON)),--demos-json "$(RAG_DEMOS_JSON)",)

rag-logs:
	@echo "=== Log Conversazioni DSPy <-> LLM [$(RAG_LOG_FILE)] ==="
	uv run --no-sync python -m models.rag.conversation_logging \
		--file "$(RAG_LOG_FILE)" \
		--last $(RAG_LOG_LAST) \
		$(if $(strip $(RAG_LOG_SESSION)),--session-id "$(RAG_LOG_SESSION)",) \
		$(if $(strip $(RAG_LOG_MODEL)),--model "$(RAG_LOG_MODEL)",)

rag-steering-subset:
	@echo "=== Generazione Manifest Subset Stratificato (N=$(RAG_STEERING_SUBSET_SIZE)) ==="
	uv run --no-sync python -m models.rag.steering_study \
		--mode subset \
		--csv-path "$(RAG_TEST_CSV)" \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--subset-manifest "$(RAG_STEERING_SUBSET_MANIFEST)" \
		--subset-size $(RAG_STEERING_SUBSET_SIZE) \
		--seed $(RAG_TEST_SEED)

rag-steering-smoke:
	@echo "=== Smoke-Test Pre-Flight Anti-Refusal (N=5) su [$(RAG_STEERING_MODEL)] ==="
	uv run --no-sync python -m models.rag.steering_study \
		--mode eval \
		--csv-path "$(RAG_TEST_CSV)" \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--subset-manifest "$(RAG_STEERING_SUBSET_MANIFEST)" \
		--subset-size $(RAG_STEERING_SUBSET_SIZE) \
		--model "$(RAG_STEERING_MODEL)" \
		--arms unsteered_zeroshot,knn_icl_cot \
		--icl-demos $(RAG_ICL_DEMOS) \
		--reasoning-effort "$(RAG_STEERING_REASONING_EFFORT)" \
		--request-delay $(RAG_TEST_FRONTIER_SAFE_DELAY) \
		--max-consecutive-refusals $(RAG_STEERING_MAX_CONSECUTIVE_REFUSALS) \
		--max-total-refusals $(RAG_STEERING_MAX_TOTAL_REFUSALS) \
		--max-refusal-retries $(RAG_STEERING_MAX_REFUSAL_RETRIES) \
		--max-cost-usd $(RAG_STEERING_SMOKE_COST_USD) \
		--limit 5 \
		--checkpoint-dir "$(RAG_STEERING_CHECKPOINT_DIR)" \
		--output-md "$(RAG_STEERING_OUTPUT_MD)" \
		--output-json "$(RAG_STEERING_OUTPUT_JSON)" \
		--output-csv "$(RAG_STEERING_OUTPUT_CSV)"

rag-steering-compile:
	@echo "=== Compilazione DSPy ($(RAG_STEERING_OPTIMIZER)) + Dynamic k-NN su [$(RAG_STEERING_MODEL)] ==="
	uv run --no-sync python -m models.rag.steering_study \
		--mode compile \
		--csv-path "$(RAG_TEST_CSV)" \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--subset-manifest "$(RAG_STEERING_SUBSET_MANIFEST)" \
		--subset-size $(RAG_STEERING_SUBSET_SIZE) \
		--model "$(RAG_STEERING_MODEL)" \
		--optimizer "$(RAG_STEERING_OPTIMIZER)" \
		--gepa-max-metric-calls $(RAG_STEERING_GEPA_CALLS) \
		--max-val-cases $(RAG_STEERING_VAL_CASES) \
		--icl-demos $(RAG_ICL_DEMOS) \
		--reasoning-effort "$(RAG_TEST_FRONTIER_REASONING_EFFORT)" \
		--compiled-path "$(RAG_STEERING_COMPILED_PATH)" \
		--seed $(RAG_TEST_SEED)

rag-steering-eval:
	@echo "=== Valutazione Studio Controllato 3 Bracci (N=$(RAG_STEERING_SUBSET_SIZE)) su [$(RAG_STEERING_MODEL)] ==="
	uv run --no-sync python -m models.rag.steering_study \
		--mode eval \
		--csv-path "$(RAG_TEST_CSV)" \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--subset-manifest "$(RAG_STEERING_SUBSET_MANIFEST)" \
		--subset-size $(RAG_STEERING_SUBSET_SIZE) \
		--model "$(RAG_STEERING_MODEL)" \
		--arms "$(RAG_STEERING_ARMS)" \
		--icl-demos $(RAG_ICL_DEMOS) \
		--reasoning-effort "$(RAG_STEERING_REASONING_EFFORT)" \
		--compiled-path "$(RAG_STEERING_COMPILED_PATH)" \
		--request-delay $(RAG_TEST_FRONTIER_SAFE_DELAY) \
		--max-consecutive-refusals $(RAG_STEERING_MAX_CONSECUTIVE_REFUSALS) \
		--max-total-refusals $(RAG_STEERING_MAX_TOTAL_REFUSALS) \
		--max-refusal-retries $(RAG_STEERING_MAX_REFUSAL_RETRIES) \
		--max-cost-usd $(RAG_STEERING_MAX_COST_USD) \
		--checkpoint-dir "$(RAG_STEERING_CHECKPOINT_DIR)" \
		--output-md "$(RAG_STEERING_OUTPUT_MD)" \
		--output-json "$(RAG_STEERING_OUTPUT_JSON)" \
		--output-csv "$(RAG_STEERING_OUTPUT_CSV)"

rag-steering-recompute:
	@echo "=== Ricalcolo Offline Report Studio Controllato dai Checkpoint ==="
	uv run --no-sync python -m models.rag.steering_study \
		--mode recompute \
		--csv-path "$(RAG_TEST_CSV)" \
		--split-manifest "$(RAG_SPLIT_MANIFEST)" \
		--subset-manifest "$(RAG_STEERING_SUBSET_MANIFEST)" \
		--subset-size $(RAG_STEERING_SUBSET_SIZE) \
		--model "$(RAG_STEERING_MODEL)" \
		--arms "$(RAG_STEERING_ARMS)" \
		--icl-demos $(RAG_ICL_DEMOS) \
		--reasoning-effort "$(RAG_STEERING_REASONING_EFFORT)" \
		--compiled-path "$(RAG_STEERING_COMPILED_PATH)" \
		--checkpoint-dir "$(RAG_STEERING_CHECKPOINT_DIR)" \
		--output-md "$(RAG_STEERING_OUTPUT_MD)" \
		--output-json "$(RAG_STEERING_OUTPUT_JSON)" \
		--output-csv "$(RAG_STEERING_OUTPUT_CSV)"

rag-steering-paper-assets:
	@echo "=== Esportazione Tabelle LaTeX, Markdown e Grafici (PNG 300 DPI + SVG) Studio Steering ==="
	uv run --no-sync python -m scripts.export_steering_paper_assets \
		--input-json "$(RAG_STEERING_OUTPUT_JSON)" \
		--output-tex "$(RAG_STEERING_LATEX_OUTPUT)" \
		--output-md "$(RAG_STEERING_PAPER_MD)" \
		--output-plot-dir "$(RAG_STEERING_PLOT_DIR)" \
		--table-env "$(RAG_STEERING_TABLE_ENV)" \
		--dpi $(RAG_STEERING_PLOT_DPI)
