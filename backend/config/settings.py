import json
import os
from pathlib import Path
from typing import Any

# Parametri per lo splitting dei dati nei file
CORPUS_PATHS = [
    "/home/gabriele/cltk_data/grc/corpora/First1KGreek/data/",
    "/home/gabriele/cltk_data/grc/corpora/canonical-greekL/data/",
    "/home/gabriele/cltk_data/grc/corpora/idp.data/DDB_EpiDoc_XML/",
    "/home/gabriele/cltk_data/grc/corpora/idp.data/DCLP/",
]

LIM = 50  # MAX MB per file
INDENT = 0  # indentazione

# Iperparametri per il modello
RANDOM_SEED = 42
LM_TYPE = "LIDSTONE"  # Tipo di Language Model
GAMMA = 0.001  # k-smoothing
K_PRED = 20  # Numero delle predizioni del modello 
BATCH_SIZE = 64  # Dimensione del batch per il calcolo dell'accuracy
DATA_PATH = Path("data/")  # Percorso al dataset
TEST_SIZE = 0.05  # Percentuale di dati di test
MIN_FREQ = 1  # Frequenza minima per i token dentro il modello
N = 3  # Dimensione degli ngrammi
CORPUS_NAMES = set(["DDbDP", "DCLP", "EDH", "tlg"])
LAMBDA = 0.2 #interpolazione
ALPHA = 0 #NLL score
BETA = 1 #edit distance 
DELTA = 1 #length penalty

BERT_CHECKPOINTS = ["CNR-ILC/gs-aristoBERTo", "CNR-ILC/gs-GreBerta", "CNR-ILC/gs-Logion"]
ITHACA_CHECKPOINTS = ["CNR-ILC/gs-ithaca-tlg"]

# Spazio di ricerca degli iperparametri
LM_TYPES = ["LIDSTONE", "MLE"]
GAMMAS = [0.001, 0.01, 0.1]
K_PREDICTIONS = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
MIN_FREQS = [1, 2, 3, 4]
TEST_SIZES = [0.05, 0.1, 0.2]
DIMENSIONS = [2, 3]
BATCH_SIZES = [32, 64]

# Parametri di gestione memoria, cache condivisa e runtime leggero per gs-api
GS_MAX_BERT_MODELS = int(os.getenv("GS_MAX_BERT_MODELS", "1"))
GS_MODEL_IDLE_TTL_SECONDS = int(os.getenv("GS_MODEL_IDLE_TTL_SECONDS", "600"))
GS_CACHE_SWEEP_INTERVAL_SECONDS = int(os.getenv("GS_CACHE_SWEEP_INTERVAL_SECONDS", "60"))
GS_ITHACA_MICRO_BATCH = int(os.getenv("GS_ITHACA_MICRO_BATCH", "4"))

# Percorsi checkpoint pre-addestrati N-gram
NGRAM_CHECKPOINTS_DIR = Path("models/ngrams/checkpoints")

# Parametri di default per il sistema DSPy RAG
RAG_INDEX_DIR = Path(os.getenv("RAG_INDEX_DIR", "models/rag/index"))
RAG_EXTRA_DATA_PATH = Path(os.getenv("RAG_EXTRA_DATA_PATH", "data/rag_corpora"))
RAG_SELECTIONS_DIR = Path(os.getenv("RAG_SELECTIONS_DIR", "data/selections"))
RAG_DEFAULT_MAX_PASSAGES = int(os.getenv("RAG_DEFAULT_MAX_PASSAGES", "20000"))
RAG_COMPILED_DIR = Path("models/rag/checkpoints")
RAG_DEFAULT_LM = os.getenv("RAG_DEFAULT_LM", "Qwen/Qwen2.5-72B-Instruct")
RAG_DEFAULT_BERT = os.getenv("RAG_DEFAULT_BERT", "CNR-ILC/gs-GreBerta")
RAG_DEFAULT_ITHACA = os.getenv("RAG_DEFAULT_ITHACA", "CNR-ILC/gs-ithaca-tlg")
RAG_DEFAULT_BACKEND = os.getenv("RAG_DEFAULT_BACKEND", "auto")
RAG_DEFAULT_EMBEDDER = os.getenv("RAG_DEFAULT_EMBEDDER", "CNR-ILC/gs-GreBerta")
RAG_TOP_K_PASSAGES = int(os.getenv("RAG_TOP_K_PASSAGES", "5"))
RAG_CHECKPOINTS = [
    RAG_DEFAULT_LM,
    "meta-llama/Llama-3.3-70B-Instruct",
    RAG_DEFAULT_BERT,
    RAG_DEFAULT_ITHACA,
]


def parse_rag_compiled_programs_env(raw: str | None = None) -> dict[str, str]:
    """
    Parsa la mappa opt-in `RAG_COMPILED_PROGRAMS` da variabile d'ambiente:
    supporta sia JSON (`{"Qwen/Qwen2.5-72B-Instruct": "models/...json"}`) sia
    coppie `checkpoint=path` separate da virgola o punto e virgola.
    Di default restituisce `{}` (tutti i modelli usano `COMPILED_PROGRAM_PATH=None`).
    """
    value = (os.getenv("RAG_COMPILED_PROGRAMS") if raw is None else raw) or ""
    value = value.strip()
    if not value:
        return {}

    if value.startswith("{"):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return {
                str(k).strip(): str(v).strip()
                for k, v in parsed.items()
                if str(k).strip() and v is not None and str(v).strip()
            }
        return {}

    mapping: dict[str, str] = {}
    for entry in value.replace(";", ",").split(","):
        item = entry.strip()
        if not item or "=" not in item:
            continue
        ckpt, path = item.split("=", 1)
        ckpt_clean = ckpt.strip()
        path_clean = path.strip()
        if ckpt_clean and path_clean:
            mapping[ckpt_clean] = path_clean
    return mapping


RAG_COMPILED_PROGRAMS: dict[str, str] = parse_rag_compiled_programs_env()

# Catalogo di modelli LLM e BERT neuro-lessicali supportati per il sistema DSPy RAG
RAG_SUPPORTED_LMS: list[dict[str, Any]] = [
    {
        "id": "CNR-ILC/gs-GreBerta",
        "name": "gs-GreBerta + RAG (Neuro-lessicale locale)",
        "category": "BERT + RAG",
        "recommended": True,
        "description": "Modello BERT neuro-lessicale con retrieval ibrido BM25+GreBerta, attestazioni TLG e HCB Beam Search (100% in-process locale, zero dipendenze da LLM esterni)",
    },
    {
        "id": "CNR-ILC/gs-aristoBERTo",
        "name": "gs-aristoBERTo + RAG (Neuro-lessicale locale)",
        "category": "BERT + RAG",
        "recommended": False,
        "description": "Modello BERT (aristoBERTo) accostato al sistema RAG con retrieval ibrido BM25+GreBerta e attestazioni TLG (in-process locale)",
    },
    {
        "id": "CNR-ILC/gs-Logion",
        "name": "gs-Logion + RAG (Neuro-lessicale locale)",
        "category": "BERT + RAG",
        "recommended": False,
        "description": "Modello BERT (Logion) accostato al sistema RAG con retrieval ibrido BM25+GreBerta e attestazioni TLG (in-process locale)",
    },
    {
        "id": "CNR-ILC/gs-ithaca-tlg",
        "name": "gs-ithaca-tlg + RAG (Neuro-lessicale locale)",
        "category": "Ithaca + RAG",
        "recommended": True,
        "description": "Modello BigBird character-level Ithaca accostato al sistema RAG con retrieval ibrido BM25+GreBerta, attestazioni TLG e HCB Beam Search (100% in-process locale)",
    },
    {
        "id": "Qwen/Qwen2.5-72B-Instruct",
        "name": "Qwen 2.5 72B Instruct (Qwen)",
        "category": "Qwen",
        "recommended": True,
        "description": "Modello 72B ad altissima precisione filologica e sintesi CoT articolata (HF Router)",
    },
    {
        "id": "meta-llama/Llama-3.3-70B-Instruct",
        "name": "Llama 3.3 70B Instruct (Meta)",
        "category": "Llama",
        "recommended": False,
        "description": "Modello 70B di ultima generazione Meta per completamento e ragionamento (HF Router)",
    },
    {
        "id": "meta-llama/Llama-3.1-8B-Instruct",
        "name": "Llama 3.1 8B Instruct (Meta)",
        "category": "Llama",
        "recommended": False,
        "description": "Modello compatto da 8B, rapido e a basso costo computazionale (HF Router)",
    },
    {
        "id": "google/gemma-3-12b-it",
        "name": "Gemma 3 12B Instruct (Google)",
        "category": "Gemma",
        "recommended": False,
        "description": "Modello multilingue bilanciato Google DeepMind da 12B (HF Router)",
    },
    {
        "id": "google/gemma-3-27b-it",
        "name": "Gemma 3 27B Instruct (Google)",
        "category": "Gemma",
        "recommended": False,
        "description": "Modello 27B Google DeepMind con forte competenza linguistica (HF Router)",
    },
    {
        "id": "google/gemma-4-31B-it",
        "name": "Gemma 4 31B Instruct (Google)",
        "category": "Gemma",
        "recommended": False,
        "description": "Modello di frontiera Gemma 4 da 31B per inferenza avanzata (HF Router)",
    },
    {
        "id": "deepseek-ai/DeepSeek-V3",
        "name": "DeepSeek V3 (DeepSeek)",
        "category": "DeepSeek",
        "recommended": False,
        "description": "Architettura Mixture-of-Experts da 671B con alta efficienza (HF Router)",
    },
    {
        "id": "gemma4:e4b",
        "name": "Gemma 4 E4B (Ollama locale)",
        "category": "Ollama",
        "recommended": False,
        "description": "Esecuzione locale offline su CPU/GPU tramite demone Ollama",
    },
]

# Preset opt-in per modelli cloud di frontiera (Anthropic, OpenAI, Google Gemini):
# restano nascosti all'utente finale (Thin-Client) finché la relativa API key non è configurata nel .env server-side.
RAG_FRONTIER_ANTHROPIC_MODEL = os.getenv(
    "RAG_FRONTIER_ANTHROPIC_MODEL", "anthropic/claude-opus-5-5"
)
RAG_FRONTIER_OPENAI_MODEL = os.getenv(
    "RAG_FRONTIER_OPENAI_MODEL", "openai/gpt-6.2-astra"
)
RAG_FRONTIER_GEMINI_MODEL = os.getenv(
    "RAG_FRONTIER_GEMINI_MODEL", "gemini/gemini-4-neon"
)
# Default server-side per modelli di frontiera: reasoning interno "medium" senza stampa CoT in output
RAG_FRONTIER_REASONING_EFFORT = os.getenv("RAG_FRONTIER_REASONING_EFFORT", "medium")
RAG_FRONTIER_GENERATE_COT = (
    os.getenv("RAG_FRONTIER_GENERATE_COT", "false").strip().lower()
    in ("1", "true", "yes", "on", "si", "sì")
)
RAG_FRONTIER_PROMPT_PROFILE = (
    (os.getenv("RAG_FRONTIER_PROMPT_PROFILE") or "").strip().lower() or None
)

RAG_FRONTIER_LMS: list[dict[str, Any]] = [
    {
        "id": RAG_FRONTIER_ANTHROPIC_MODEL,
        "name": "Claude Opus 5.5 (Anthropic Frontier)",
        "category": "Frontier (Anthropic)",
        "recommended": False,
        "tier": "frontier",
        "backend": "cloud_api",
        "required_env_vars": ("ANTHROPIC_API_KEY",),
        "description": "Modello di frontiera Anthropic (opt-in server-side via ANTHROPIC_API_KEY) per upper-bound filologico con DSPy RAG",
    },
    {
        "id": RAG_FRONTIER_OPENAI_MODEL,
        "name": "GPT Astra 6.2 (OpenAI Frontier)",
        "category": "Frontier (OpenAI)",
        "recommended": False,
        "tier": "frontier",
        "backend": "cloud_api",
        "required_env_vars": ("OPENAI_API_KEY",),
        "description": "Modello di frontiera OpenAI (opt-in server-side via OPENAI_API_KEY) per upper-bound filologico con DSPy RAG",
    },
    {
        "id": RAG_FRONTIER_GEMINI_MODEL,
        "name": "Gemini 4 Neon (Google Frontier)",
        "category": "Frontier (Google)",
        "recommended": False,
        "tier": "frontier",
        "backend": "cloud_api",
        "required_env_vars": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "description": "Modello di frontiera Google Gemini (opt-in server-side via GEMINI_API_KEY / GOOGLE_API_KEY) per upper-bound filologico con DSPy RAG",
    },
]


def get_supported_rag_lms(include_configured_frontier: bool = True) -> list[dict[str, Any]]:
    """
    Restituisce il catalogo dei modelli RAG supportati da `gs-api`, includendo i preset
    di frontiera (`RAG_FRONTIER_LMS`) solo quando almeno una relativa API key server-side
    è valorizzata nell'ambiente (principio Thin-Client).
    """
    catalog: list[dict[str, Any]] = [dict(entry) for entry in RAG_SUPPORTED_LMS]
    if not include_configured_frontier:
        return catalog

    for entry in RAG_FRONTIER_LMS:
        req_vars = entry.get("required_env_vars") or ()
        if any((os.getenv(var_name) or "").strip() for var_name in req_vars):
            public_entry = {k: v for k, v in entry.items() if k != "required_env_vars"}
            catalog.append(public_entry)
    return catalog


def get_ngram_checkpoint_path(
    lm_type: str,
    n: int = N,
    gamma: float | None = None,
    base_dir: Path | None = None,
) -> Path:
    """Restituisce il percorso del file di checkpoint per una data configurazione N-gram."""
    base = base_dir or NGRAM_CHECKPOINTS_DIR
    lm = lm_type.upper()
    if lm == "MLE":
        filename = f"ngram_mle_n{n}.pkl.zlib"
    else:
        gamma_val = gamma if gamma is not None else GAMMA
        filename = f"ngram_{lm.lower()}_n{n}_gamma{gamma_val}.pkl.zlib"
    return base / filename


def get_compact_ngram_checkpoint_path(
    n: int = N,
    base_dir: Path | None = None,
) -> Path:
    """Restituisce il percorso del checkpoint SQLite compatto condiviso per i modelli N-gram."""
    base = base_dir or NGRAM_CHECKPOINTS_DIR
    return base / f"ngram_n{n}.sqlite"

