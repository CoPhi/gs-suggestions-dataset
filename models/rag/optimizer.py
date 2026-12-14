"""
Ottimizzazione e Compilazione Automatica del Programma DSPy (`GreekRAGInfiller`).

Supporta due modalità di ottimizzazione guidata:
1. Dataset papirologico strutturato (`--rag-test-csv`, `MIPROv2` con few-shot CoT +
   instruction steering di default, `GEPA` e `BootstrapFewShot`), utilizzando le
   categorie/assi di ragionamento filologico (`spazio`, `grammatica`, `sintassi`,
   `attestazioni`, `contesto`, `paleografia` osservabile) esclusivamente in fase di
   training tramite `GuidedReasoningTeacher`, metrica di allineamento e sanitizzazione
   dei `demos` per garantire zero data leakage a test/inference time.
2. Ottimizzazione zero-shot sulle categorie TLG `<cla>` di `canon.xml` (`P.Herc.` + TLG).
"""

from __future__ import annotations

import argparse
import inspect
import random
import re
import threading
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, Sequence

import dspy

from backend.config.settings import (
    RAG_COMPILED_DIR,
    RAG_DEFAULT_BACKEND,
    RAG_DEFAULT_EMBEDDER,
    RAG_DEFAULT_LM,
    RAG_EXTRA_DATA_PATH,
    RAG_INDEX_DIR,
    RAG_TOP_K_PASSAGES,
)
from backend.core.cleaner import load_abs, split_abs_herc_dev
from backend.core.preprocess import normalize_greek, strip_diacritics, transpile
from models.bert.dataset.dev_set import DevCase, build_dev_set
from models.rag.categories import (
    TLG_CATEGORY_BY_CODE,
    get_reasoning_profile,
    load_tlg_work_categories_from_canon,
    normalize_text_categories,
)
from models.rag.lm import (
    build_dspy_lm,
    is_frontier_execution,
    resolve_dspy_cache_enabled,
    resolve_frontier_reasoning_effort,
)
from models.rag.modules import (
    GreekRAGInfiller,
    _greek_char_len,
    coerce_dspy_candidates,
    extract_lacuna_metadata,
)
from models.rag.rag_test_dataset import (
    RagTestCase,
    build_case_context_clusters,
    load_rag_test_dataset,
    load_split_manifest,
    save_split_manifest,
    split_rag_test_dataset,
    split_train_val_cases,
)
from models.rag.retriever import (
    GreekHybridRetriever,
    get_or_build_default_retriever,
    load_rag_extra_blocks,
    parse_passage_metadata,
)
from models.rag.signatures import (
    GreekCandidate,
    PromptProfile,
    format_gap_constraints,
    resolve_prompt_profile,
)

DEFAULT_CANON_XML_PATH = (
    Path(__file__).resolve().parent.parent.parent.parent
    / "datasets"
    / "tlg-bulk"
    / "tlg"
    / "canon.xml"
)


def compute_cer(pred: str, target: str) -> float:
    """Calcola il Character Error Rate (distanza di Levenshtein normalizzata sulla lunghezza target)."""
    p = normalize_greek(pred, case_folding="fold", strip_diacritics_flag=True)
    t = normalize_greek(target, case_folding="fold", strip_diacritics_flag=True)
    p = re.sub(r"[\s\u200B-\u200D\uFEFF]", "", p)
    t = re.sub(r"[\s\u200B-\u200D\uFEFF]", "", t)

    if not t:
        return 0.0 if not p else 1.0

    dp = [[0] * (len(t) + 1) for _ in range(len(p) + 1)]
    for i in range(len(p) + 1):
        dp[i][0] = i
    for j in range(len(t) + 1):
        dp[0][j] = j

    for i in range(1, len(p) + 1):
        for j in range(1, len(t) + 1):
            cost = 0 if p[i - 1] == t[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    return dp[len(p)][len(t)] / len(t)


def dev_cases_to_dspy_examples(
    cases: Sequence[DevCase | dict[str, Any]],
    default_categories: str | Sequence[str] | None = None,
) -> list[dspy.Example]:
    """
    Converte una sequenza di `DevCase` (o dizionari con chiavi `x` e `y`) in
    oggetti `dspy.Example` pronti per gli ottimizzatori `BootstrapFewShot` / `MIPROv2`,
    includendo il metadato di categoria TLG (`text_category`) negli input del programma.
    """
    examples: list[dspy.Example] = []

    for case in cases:
        if isinstance(case, DevCase):
            x_text = case.x
            y_val = " ".join(case.y) if isinstance(case.y, list) else str(case.y)
            gap_len = case.gap_length
            raw_cats = case.text_categories
        else:
            x_text = str(case.get("x") or case.get("context_with_gap") or "")
            raw_y = case.get("y") or case.get("gold_supplement") or case.get("gold_target") or ""
            y_val = " ".join(raw_y) if isinstance(raw_y, list) else str(raw_y)
            gap_len = case.get("gap_length")
            if "text_categories" in case:
                raw_cats = case.get("text_categories")
            elif "text_category" in case:
                raw_cats = case.get("text_category")
            else:
                raw_cats = case.get("cla")

        if not x_text or not y_val:
            continue

        try:
            meta = extract_lacuna_metadata(x_text, n_chars=gap_len)
        except ValueError:
            continue

        gold_norm = normalize_greek(
            y_val,
            case_folding="fold",
            strip_diacritics_flag=True,
        )
        gold_norm = re.sub(r"[\s\u200B-\u200D\uFEFF]", "", gold_norm).strip()
        if not gold_norm:
            continue

        # Preserva una lista esplicita `[]` come esempio neutro (categoria non specificata)
        if raw_cats is None:
            effective_cats = normalize_text_categories(default_categories)
        else:
            effective_cats = normalize_text_categories(raw_cats)

        ex = dspy.Example(
            context_with_gap=meta["context_with_gap"],
            text_category=", ".join(effective_cats),
            min_chars=meta["min_chars"],
            max_chars=meta["max_chars"],
            word_prefix=meta["word_prefix"],
            word_suffix=meta["word_suffix"],
            gold_supplement=gold_norm,
        ).with_inputs(
            "context_with_gap",
            "text_category",
            "min_chars",
            "max_chars",
            "word_prefix",
            "word_suffix",
        )
        examples.append(ex)

    return examples


_GREEK_ALPHA_WORD_RE = re.compile(r"^[\u0370-\u03ff\u1f00-\u1fff]+$")


def _resolve_block_categories(
    ab: dict[str, Any],
    work_cat_map: dict[str, list[str]],
) -> list[str]:
    """Risolve i codici `<cla>` normalizzati per un blocco TLG tramite `canon.xml` o metadato locale."""
    file_id = str(ab.get("file_id") or "").strip()
    work_id = str(ab.get("work_id") or "").strip()
    if file_id and file_id in work_cat_map:
        return list(work_cat_map[file_id])
    if work_id and work_id in work_cat_map:
        return list(work_cat_map[work_id])

    raw_cla = ab.get("cla")
    if raw_cla:
        try:
            return normalize_text_categories(raw_cla)
        except ValueError:
            return []
    return []


def _synthesize_case_from_block(
    ab: dict[str, Any],
    categories: list[str],
    min_gap_length: int,
    max_gap_length: int,
    rng: random.Random,
    prefer_partial: bool = False,
) -> DevCase | None:
    """Genera una lacuna sintetica papirologica (inter- o intra-parola) da un blocco TLG."""
    raw_text = ab.get("training_text") or ab.get("text") or ""
    if not raw_text:
        return None

    clean_text = transpile(
        raw_text,
        case_folding="none",
        normalize=True,
        strip_diacritics=False,
    )
    clean_text = re.sub(r"<UNK>", " ", clean_text, flags=re.IGNORECASE)
    words = [w for w in clean_text.split() if w]
    if len(words) < 6:
        return None

    # Finestra contestuale compatta centrata su una porzione del blocco
    max_window = min(28, len(words))
    start_idx = rng.randint(0, max(0, len(words) - max_window))
    window = words[start_idx : start_idx + max_window]

    candidate_indices: list[tuple[int, str, str]] = []
    for idx in range(1, len(window) - 1):
        tok = window[idx]
        if not _GREEK_ALPHA_WORD_RE.match(tok):
            continue
        base_len = len(strip_diacritics(tok))
        if base_len < min_gap_length:
            continue
        candidate_indices.append((idx, tok, strip_diacritics(tok)))

    if not candidate_indices:
        return None

    rng.shuffle(candidate_indices)
    chosen = candidate_indices[0]
    if prefer_partial:
        for item in candidate_indices:
            if len(item[2]) > min_gap_length + 1:
                chosen = item
                break

    tok_idx, surface_tok, base_tok = chosen
    tok_len = len(base_tok)

    # Alterna lacune inter-parola (quando compatibile col range) e intra-parola (suffisso/centrale)
    can_full_word = min_gap_length <= tok_len <= max_gap_length
    if can_full_word and not (prefer_partial and tok_len >= min_gap_length + 2):
        gap_len = tok_len
        gold_supp = normalize_greek(surface_tok, case_folding="fold", strip_diacritics_flag=True)
        masked_tok = f"[{'.' * gap_len}]"
        gap_type = "word"
    else:
        # Maschera una porzione di lunghezza controllata preservando almeno 2 lettere di affisso
        max_mask = min(max_gap_length, max(min_gap_length, tok_len - 2))
        gap_len = rng.randint(min_gap_length, max(min_gap_length, max_mask))
        if tok_len - gap_len < 1:
            return None
        # Usa surface_tok solo se privo di diacritici complessi disallineati su indici base;
        # per stabilità degli indici caratteriali operiamo sulla forma NFC priva di diacritici combinatori
        clean_surface = strip_diacritics(surface_tok)
        if len(clean_surface) != tok_len:
            return None
        if rng.random() < 0.7 or tok_len - gap_len < 3:
            split_pos = tok_len - gap_len
            masked_tok = f"{clean_surface[:split_pos]}[{'.' * gap_len}]"
            gold_supp = normalize_greek(
                clean_surface[split_pos:], case_folding="fold", strip_diacritics_flag=True
            )
            gap_type = "suffix"
        else:
            prefix_len = rng.randint(1, tok_len - gap_len - 1)
            masked_tok = (
                f"{clean_surface[:prefix_len]}[{'.' * gap_len}]"
                f"{clean_surface[prefix_len + gap_len :]}"
            )
            gold_supp = normalize_greek(
                clean_surface[prefix_len : prefix_len + gap_len],
                case_folding="fold",
                strip_diacritics_flag=True,
            )
            gap_type = "default"

    if not gold_supp or len(strip_diacritics(gold_supp)) != gap_len:
        return None

    masked_window = list(window)
    masked_window[tok_idx] = masked_tok
    context_str = " ".join(masked_window)

    return DevCase(
        x=context_str,
        y=[gold_supp],
        gap_length=gap_len,
        corpus_id=str(ab.get("corpus_id") or "tlg"),
        file_id=str(ab.get("file_id") or ab.get("id") or ""),
        gap_type=gap_type,
        text_categories=list(categories),
    )


def build_synthetic_tlg_category_cases(
    max_cases: int = 24,
    min_gap_length: int = 2,
    max_gap_length: int = 6,
    canon_xml_path: str | Path | None = None,
    blocks_override: Sequence[dict[str, Any]] | None = None,
    extra_data_dirs: Sequence[Path | str] | None = None,
    seed: int = 42,
) -> list[DevCase]:
    """
    Campiona lacune sintetiche stratificate per categoria `<cla>` dai corpora TLG locali
    (`data/tlg_*.json` e `data/rag_corpora/`), mappando ciascun blocco ai codici `<cla>`
    di `canon.xml` così da esporre l'ottimizzatore DSPy a generi diversi.
    """
    if max_cases <= 0:
        return []

    canon_path = Path(canon_xml_path) if canon_xml_path is not None else DEFAULT_CANON_XML_PATH
    work_cat_map = load_tlg_work_categories_from_canon(canon_path) if canon_path.exists() else {}

    if blocks_override is not None:
        raw_blocks = list(blocks_override)
    else:
        raw_blocks = load_abs(corpus_set=["tlg"])
        resolved_extra = (
            list(extra_data_dirs)
            if extra_data_dirs is not None
            else ([RAG_EXTRA_DATA_PATH] if RAG_EXTRA_DATA_PATH.exists() else [])
        )
        raw_blocks.extend(load_rag_extra_blocks(resolved_extra, corpus_set=["tlg"]))

    rng = random.Random(seed)
    by_primary_cat: dict[str, list[tuple[dict[str, Any], list[str]]]] = defaultdict(list)
    for ab in raw_blocks:
        cats = _resolve_block_categories(ab, work_cat_map)
        if not cats:
            continue
        by_primary_cat[cats[0]].append((ab, cats))

    if not by_primary_cat:
        return []

    cat_keys = sorted(by_primary_cat.keys())
    rng.shuffle(cat_keys)
    for k in cat_keys:
        rng.shuffle(by_primary_cat[k])

    cases: list[DevCase] = []
    # Estrazione round-robin fra le categorie disponibili per massimizzare la copertura dei generi
    exhausted = False
    while len(cases) < max_cases and not exhausted:
        exhausted = True
        for k in cat_keys:
            if len(cases) >= max_cases:
                break
            bucket = by_primary_cat[k]
            while bucket:
                ab, cats = bucket.pop()
                case = _synthesize_case_from_block(
                    ab=ab,
                    categories=cats,
                    min_gap_length=min_gap_length,
                    max_gap_length=max_gap_length,
                    rng=rng,
                    prefer_partial=(len(cases) % 2 == 1),
                )
                if case is not None:
                    cases.append(case)
                    exhausted = False
                    break

    return cases


def build_mixed_optimization_cases(
    herc_cases: Sequence[DevCase],
    max_total_cases: int = 40,
    tlg_ratio: float = 0.6,
    herc_default_categories: str | Sequence[str] | None = ("phil.",),
    neutral_ratio: float = 0.15,
    canon_xml_path: str | Path | None = None,
    tlg_blocks_override: Sequence[dict[str, Any]] | None = None,
    extra_data_dirs: Sequence[Path | str] | None = None,
    seed: int = 42,
) -> list[DevCase]:
    """
    Costruisce un trainset misto stratificato per l'ottimizzatore DSPy combinando:
    - Casi papirologici reali (`P.Herc.`, tipicamente filosofici `phil.`).
    - Lacune sintetiche stratificate dai corpora TLG locali con `<cla>` da `canon.xml`.
    - Una quota di esempi neutri (`text_categories=[]`) per preservare l'affidabilità
      quando l'utente non specifica la categoria a runtime.
    """
    if max_total_cases <= 0:
        return []

    clamped_tlg_ratio = max(0.0, min(1.0, float(tlg_ratio)))
    target_tlg = int(round(max_total_cases * clamped_tlg_ratio))
    target_herc = max_total_cases - target_tlg

    default_herc_cats = normalize_text_categories(herc_default_categories)
    selected_herc: list[DevCase] = []
    for c in herc_cases[:target_herc]:
        cats = list(c.text_categories) if c.text_categories is not None else list(default_herc_cats)
        selected_herc.append(replace(c, text_categories=cats))

    tlg_cases = build_synthetic_tlg_category_cases(
        max_cases=target_tlg,
        canon_xml_path=canon_xml_path,
        blocks_override=tlg_blocks_override,
        extra_data_dirs=extra_data_dirs,
        seed=seed,
    )

    # Se i corpora TLG locali forniscono meno casi del target, compensa coi casi reali residui
    combined = list(selected_herc) + list(tlg_cases)
    if len(combined) < max_total_cases and len(herc_cases) > len(selected_herc):
        needed = max_total_cases - len(combined)
        for c in herc_cases[len(selected_herc) : len(selected_herc) + needed]:
            cats = list(c.text_categories) if c.text_categories is not None else list(default_herc_cats)
            combined.append(replace(c, text_categories=cats))

    rng = random.Random(seed)
    rng.shuffle(combined)

    clamped_neutral = max(0.0, min(1.0, float(neutral_ratio)))
    num_neutral = int(round(len(combined) * clamped_neutral))
    if num_neutral > 0 and combined:
        neutral_indices = set(rng.sample(range(len(combined)), min(num_neutral, len(combined))))
        combined = [
            replace(case, text_categories=[]) if idx in neutral_indices else case
            for idx, case in enumerate(combined)
        ]

    return combined


_GENERAL_PHILOLOGY_CUES = (
    "morfolog",
    "sintass",
    "contest",
    "lacun",
    "letter",
    "paralle",
    "loci",
    "attest",
    "prefiss",
    "suffiss",
    "lessic",
    "radic",
    "semantic",
    "caso",
    "verb",
)

# Assi canonici di ragionamento filologico estratti dalle proprietà del dataset strutturato.
# Nota: l'asse `paleografia` viene mappato rigorosamente su vincoli osservabili dal testo
# (affissi superstiti, confini di parola, elisione, crasi, scriptio continua) senza
# introdurre codici di tracce d'inchiostro diplomatiche assenti a test time.
DATASET_REASONING_AXES: dict[str, dict[str, Any]] = {
    "spazio": {
        "label": "Spazio in lacuna",
        "focus": "rispetto esatto del numero di lettere greche in scriptio continua nella lacuna",
        "cues": ("spazi", "letter", "caratter", "lunghezz", "lacun", "mezz", "scriptio", "ampiezz"),
    },
    "grammatica": {
        "label": "Grammatica e morfologia",
        "focus": "flessione, caso, genere, numero, tempo, modo, persona, radice e suffissi",
        "cues": (
            "grammat",
            "morfolog",
            "nominativ",
            "genitiv",
            "dativ",
            "accusativ",
            "vocativ",
            "particip",
            "infinit",
            "ottativ",
            "congiuntiv",
            "indicativ",
            "imperativ",
            "aorist",
            "present",
            "imperfett",
            "futur",
            "perfett",
            "singolar",
            "plural",
            "maschil",
            "femminil",
            "neutr",
            "concord",
            "desinenz",
            "radic",
            "prefiss",
            "suffiss",
            "articol",
            "pronom",
            "avverbi",
            "particell",
            "preposiz",
        ),
    },
    "sintassi": {
        "label": "Sintassi",
        "focus": "reggenze verbali/preposizionali, correlazioni, dipendenze e struttura del periodo",
        "cues": (
            "sintass",
            "sintatt",
            "regg",
            "costruz",
            "proposiz",
            "period",
            "correlaz",
            "soggett",
            "oggett",
            "predicat",
            "dipend",
            "protasi",
            "apodosi",
            "subordinat",
            "coordinat",
            "relativ",
            "condizional",
            "negazion",
            "incis",
            "complement",
        ),
    },
    "attestazioni": {
        "label": "Attestazioni e luoghi paralleli",
        "focus": "conferma lessicale o formulare tramite loci similes nei passi recuperati",
        "cues": (
            "attest",
            "parallel",
            "loci",
            "locus",
            "similes",
            "corpus",
            "font",
            "pass",
            "occorrenz",
            "iunctur",
            "citaz",
            "esemp",
        ),
    },
    "contesto": {
        "label": "Contesto micro e macro della fonte",
        "focus": "coerenza micro/macro, scelte lessicali, registro e ambito dottrinale dell'opera",
        "cues": (
            "contest",
            "micro",
            "macro",
            "argoment",
            "dottrin",
            "filosof",
            "polemic",
            "retoric",
            "semantic",
            "sens",
            "concett",
            "interlocut",
            "gener",
            "stil",
            "lessic",
            "vocab",
            "termin",
            "accez",
            "usus",
            "significat",
        ),
    },
    "paleografia": {
        "label": "Fenomeni paleografico-testuali osservabili",
        "focus": (
            "compatibilità ortografica con le lettere superstiti adiacenti alla lacuna, "
            "confini di parola, elisioni, crasi e scriptio continua"
        ),
        "cues": (
            "paleograf",
            "vincol",
            "affiss",
            "prefiss",
            "suffiss",
            "superstit",
            "bord",
            "elis",
            "cras",
            "ortograf",
            "raddoppi",
            "scriptio",
            "confin",
            "sequenz",
            "terminaz",
            "inizial",
            "final",
        ),
    },
    "alternative": {
        "label": "Integrazioni plausibili alternative",
        "focus": "confronto differenziale tra il candidato principale e le alternative compatibili con lo spazio",
        "cues": (
            "alternativ",
            "rispetto",
            "confront",
            "preferib",
            "concorrent",
            "esclud",
            "secondar",
            "invece",
            "oppure",
            "meno persuasiv",
        ),
    },
    "motivazione": {
        "label": "Motivazione principale della scelta",
        "focus": "sintesi esplicita dei criteri decisivi che determinano il supplemento prioritario",
        "cues": (
            "motivazion",
            "principal",
            "decisiv",
            "determinant",
            "criter",
            "preval",
            "scelt",
            "prioritar",
        ),
    },
}

# Tutte le categorie filologiche che devono orientare stabilmente la Macro CoT (nessuna data in input).
REQUIRED_COT_AXES: tuple[str, ...] = (
    "spazio",
    "paleografia",
    "grammatica",
    "sintassi",
    "attestazioni",
    "contesto",
    "alternative",
    "motivazione",
)
REQUIRED_COT_AXES_NO_RAG: tuple[str, ...] = tuple(
    ax for ax in REQUIRED_COT_AXES if ax != "attestazioni"
)

_BOILERPLATE_RATIONALE_PATTERNS: tuple[str, ...] = (
    "integrazione conforme a spazio, sintassi e contesto",
    "alternativa filologicamente plausibile rispetto al contesto e allo spazio",
    "plausibile per sintassi, morfologia e coerenza semantica col contesto",
    "completa la parola greca",
    "tentativo errato",
    "inserisco due lettere casuali",
)

_ITALIAN_REF_STOPWORDS = frozenset(
    {
        "anche",
        "alla",
        "alle",
        "allo",
        "all",
        "come",
        "con",
        "contesto",
        "dalla",
        "dalle",
        "dallo",
        "degli",
        "dei",
        "della",
        "delle",
        "dello",
        "deve",
        "dove",
        "dunque",
        "essere",
        "forma",
        "frase",
        "gli",
        "il",
        "inoltre",
        "integrazione",
        "lacuna",
        "lettera",
        "lettere",
        "nel",
        "nella",
        "nelle",
        "nello",
        "non",
        "oppure",
        "parola",
        "parole",
        "per",
        "perche",
        "però",
        "più",
        "prima",
        "può",
        "quale",
        "quindi",
        "restituisce",
        "richiede",
        "rispetto",
        "secondo",
        "segue",
        "seguente",
        "sequenza",
        "solo",
        "sono",
        "sotto",
        "stesso",
        "sulla",
        "tale",
        "tra",
        "una",
        "uno",
        "verso",
    }
)


def _normalize_motivation_tag_list(raw_tags: Any) -> list[str]:
    """Normalizza i tag di motivazione canonici accettando lista, stringa o `None`."""
    if not raw_tags:
        return []
    if isinstance(raw_tags, str):
        items = [tok.strip().lower() for tok in re.split(r"[,;/]+", raw_tags) if tok.strip()]
    else:
        items = [str(tok).strip().lower() for tok in raw_tags if tok and str(tok).strip()]
    canonical: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item in DATASET_REASONING_AXES and item not in seen:
            seen.add(item)
            canonical.append(item)
    return canonical


def _resolve_rag_test_gap_bounds(
    case: RagTestCase,
    gap_len_mode: Literal["dots_adaptive", "dots_strict", "gold_oracle"] = "dots_adaptive",
) -> tuple[int, int]:
    """Determina `(n_chars, char_tolerance)` coerenti con `evaluation.py`."""
    if gap_len_mode == "gold_oracle":
        return max(1, int(case.gap_length_gold or case.gap_length_dots or 1)), 0
    if gap_len_mode == "dots_strict":
        return max(1, int(case.gap_length_dots or 1)), 0
    return max(1, int(case.gap_length_dots or 1)), int(case.char_tolerance_hint or 0)


def _build_observable_paleography_note(case: RagTestCase) -> str:
    """
    Traduce la presenza di vincoli paleografici in soli indizi osservabili dal testo
    (affissi superstiti, elisioni, crasi, scriptio continua), escludendo codici diplomatici.
    """
    try:
        meta = extract_lacuna_metadata(case.x)
    except Exception:
        return ""
    w_pref = meta.get("word_prefix") or ""
    w_suff = meta.get("word_suffix") or ""
    parts: list[str] = []
    if w_pref and w_suff:
        parts.append(f"compatibilità con il prefisso '{w_pref}' e il suffisso '{w_suff}' in scriptio continua")
    elif w_pref:
        parts.append(f"continuità ortografica dopo il prefisso '{w_pref}'")
    elif w_suff:
        parts.append(f"continuità ortografica prima del suffisso '{w_suff}'")
    else:
        parts.append("confini di parola compatibili con i token adiacenti")
    if "’" in case.x or "'" in case.x:
        parts.append("verifica di eventuale elisione o crasi")
    return "; ".join(parts)


def _extract_complete_sentences(text: str, max_len: int = 240) -> list[str]:
    """Spezza un testo in frasi complete senza troncare a metà parola."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return []
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!;])\s+", cleaned) if s.strip()]
    out: list[str] = []
    for s in raw_sents:
        if len(s) <= max_len:
            out.append(s)
        else:
            cut = s[:max_len].rsplit(" ", 1)[0].strip()
            out.append((cut or s[:max_len]).rstrip(",;:") + ".")
    return out


def _synthesize_candidate_rationale(
    case: RagTestCase,
    supplement: str,
    *,
    is_gold: bool,
    word_prefix: str = "",
    word_suffix: str = "",
    primary_form: str = "",
) -> str:
    """
    Costruisce una Micro CoT (`rationale`) specifica per singolo candidato, priva di frasi
    fatte generiche, esplicitando forma ricostruita, lunghezza, funzione morfologico-sintattica
    e confronto differenziale (per le alternative).
    """
    reconstructed = f"{word_prefix}{supplement}{word_suffix}".strip() or supplement
    n_letters = _greek_char_len(supplement)
    len_label = f"{n_letters} {'lettera' if n_letters == 1 else 'lettere'}"
    sentences = _extract_complete_sentences(case.gold_reasoning, max_len=200)
    alt_norm = normalize_greek(reconstructed, case_folding="fold", strip_diacritics_flag=True)
    supp_norm = normalize_greek(supplement, case_folding="fold", strip_diacritics_flag=True)

    if is_gold:
        parts: list[str] = [f"Ricostruisce '{reconstructed}' ({len_label})."]
        if sentences:
            parts.append(sentences[0].rstrip(".") + ".")
        elif word_prefix or word_suffix:
            parts.append(
                f"Salda prefisso/suffisso superstiti in scriptio continua rispettando la reggenza del contesto."
            )
        else:
            parts.append(
                f"Soddisfa i vincoli morfo-sintattici e semantici del periodo rispetto al lessico circostante."
            )
        if case.alternatives:
            parts.append("Preferita alle alternative concorrenti per migliore tenuta sintattica.")
        return " ".join(parts)

    # Per un'alternativa plausibile cerca eventuale analisi esplicita nelle note gold del dataset
    matched_alt_sent = ""
    for sent in sentences:
        sent_norm = normalize_greek(sent, case_folding="fold", strip_diacritics_flag=True)
        if (alt_norm and alt_norm in sent_norm) or (supp_norm and len(supp_norm) >= 2 and supp_norm in sent_norm):
            if any(kw in sent.lower() for kw in ("alternativ", "meno", "richiederebbe", "esclud", "invece", "mentre")):
                matched_alt_sent = sent.rstrip(".") + "."
                break
    primary_ref = primary_form or case.gold_word or (case.y[0] if case.y else "")
    if matched_alt_sent:
        return (
            f"Variante '{reconstructed}' ({len_label}), compatibile con lo spazio ma secondaria rispetto "
            f"a '{primary_ref}': {matched_alt_sent}"
        )
    return (
        f"Alternativa '{reconstructed}' ({len_label}) compatibile con i confini di lacuna, "
        f"ma meno persuasiva di '{primary_ref}' per reggenza sintattica o aderenza semantica al passo."
    )


# Regex per individuare citazioni bibliografiche/papirologiche esterne puntuali (es. Plut. Adv. Col.,
# PHerc., col. 59, 1122A) così da filtrarle in modalità `strict_grounding=True` ed evitare che i demo
# insegnino all'LLM a citare opere o colonne non presenti in `context_with_gap` né in `retrieved_passages`.
_EXTERNAL_BIBLIO_CITATION_RE = re.compile(
    r"(?:"
    r"\b(?:PHerc|col|coll|rr|cap|Plut|Plat|Pl|Arist|Xen|Thuc|Dem|Diog|Philod|Isoc|Epic|Epicur|Sext|Lys|Eur|Greg|Dion|Hipp|Hipparch|Strab|Polyb|Epict|Tat|Philo)\."
    r"|\b(?:PHerc|Phaedo|Adv\.?\s*Col|Euthd|Euthyd|De\s+rhet|Resp|Symp|Phd|Phdr|Grg|Lys|Charm|Men|Prot|Prt|Soph|Cat|Olynth|Hell|Arat|Nub)\b"
    r"|\b\d{2,4}[a-fA-F]\b"
    r"|\b\d+\.\d+\b"
    r")",
    flags=re.IGNORECASE,
)


def _clean_display_greek_form(raw_form: str) -> str:
    """Rimuove eventuali marcatori editoriali `*` preservando la grafia greca leggibile."""
    return re.sub(r"\*+", "", (raw_form or "")).strip() or "principale"


def _build_grounded_parallels_sentence(
    case: RagTestCase,
    retrieved_passages: Sequence[str] | None,
    reconstructed_form: str,
) -> str:
    """
    Genera la frase sui luoghi paralleli ancorandola esclusivamente ai `retrieved_passages`
    passati in input al demo, evitando citazioni esterne non osservabili dal modello.
    """
    display_form = _clean_display_greek_form(reconstructed_form)
    target_norm = normalize_greek(display_form, case_folding="fold", strip_diacritics_flag=True)
    target_tokens = [t for t in re.findall(r"[^\W\d_]+", target_norm) if t]

    passages_list = [p for p in (retrieved_passages or []) if p and p.strip()]
    exact_labels: list[str] = []
    partial_labels: list[str] = []

    for raw_p in passages_list:
        meta = parse_passage_metadata(raw_p)
        norm_p = normalize_greek(meta.get("passage", ""), case_folding="fold", strip_diacritics_flag=True)
        p_words = re.findall(r"[^\W\d_]+", norm_p)
        if not p_words or not target_tokens:
            continue

        exact_hit = False
        partial_hit = False
        if len(target_tokens) == 1:
            exact_hit = target_tokens[0] in p_words
        else:
            n_t = len(target_tokens)
            for i in range(max(0, len(p_words) - n_t + 1)):
                if p_words[i : i + n_t] == target_tokens:
                    exact_hit = True
                    break
            if not exact_hit:
                long_tokens = [t for t in target_tokens if len(t) >= 4]
                if long_tokens and any(t in p_words for t in long_tokens):
                    partial_hit = True

        if exact_hit or partial_hit:
            corpus_id = meta.get("corpus_id") or "corpus"
            source_id = meta.get("source_id") or ""
            label = f"{corpus_id} | {source_id}" if source_id else corpus_id
            bucket = exact_labels if exact_hit else partial_labels
            if label not in bucket:
                bucket.append(label)

    matched_labels: list[str] = []
    for lbl in exact_labels + partial_labels:
        if lbl not in matched_labels:
            matched_labels.append(lbl)
        if len(matched_labels) >= 2:
            break

    if matched_labels:
        return (
            f"Sul fronte delle attestazioni e dei luoghi paralleli, la forma '{display_form}' "
            f"trova riscontro diretto nei passi paralleli recuperati ({', '.join(matched_labels)})."
        )
    if passages_list:
        return (
            f"Sul fronte delle attestazioni e dei luoghi paralleli, i passi paralleli recuperati "
            f"non offrono un riscontro letterale della forma '{display_form}', ma il confronto con "
            f"l'usus lessicale attestato nella lingua greca ne conferma la piena plausibilità."
        )
    return (
        f"Sul fronte delle attestazioni e dei luoghi paralleli, in assenza di passi paralleli "
        f"recuperati il riscontro si fonda sull'usus lessicale attestato nella lingua greca per '{display_form}'."
    )


def synthesize_clean_gold_reasoning(
    case: RagTestCase,
    include_attestations: bool = True,
    *,
    retrieved_passages: Sequence[str] | None = None,
    strict_grounding: bool = False,
) -> str:
    """
    Sintetizza una Macro Chain-of-Thought in prosa filologica continua e coesa (senza
    etichette chiave-valore) che copre tutte le 7 categorie osservabili di
    `rag-test-dataset.csv` escludendo codici diplomatici di tracce d'inchiostro.
    Con `include_attestations=False` omette i luoghi paralleli per mantenere puro il No-RAG.
    Con `strict_grounding=True` evita qualsiasi citazione bibliografica esterna non presente
    nei `retrieved_passages` forniti al demo.
    """
    sentences: list[str] = []
    primary_raw = case.gold_word or (case.y[0] if case.y else "principale")
    primary_disp = _clean_display_greek_form(primary_raw) if strict_grounding else primary_raw

    # 1-2. Spazio in lacuna + fenomeni paleografico-testuali osservabili (zero codici d'inchiostro)
    if case.space_note:
        space_part = case.space_note.strip().rstrip(".")
    elif case.gap_length_dots:
        space_part = f"la lacuna misura circa {case.gap_length_dots} lettere"
    else:
        space_part = "l'integrazione deve commisurarsi all'ampiezza stimata della lacuna"

    obs_paleo = _build_observable_paleography_note(case)
    paleo_part = (
        obs_paleo.rstrip(".")
        if obs_paleo
        else "coerenza ortografica in scriptio continua coi confini di parola"
    )
    sentences.append(
        f"Sul piano spaziale, {space_part}; quanto ai vincoli testuali osservabili, {paleo_part}."
    )

    # 3. Grammatica e sintassi
    if case.gold_reasoning:
        sentences.append(
            f"Dal punto di vista grammaticale e sintattico, {case.gold_reasoning.strip().rstrip('.')}."
        )
    else:
        sentences.append(
            "Dal punto di vista grammaticale e sintattico, la flessione morfologica e le reggenze devono concordare con i costituenti adiacenti."
        )

    # 4. Attestazione e luoghi paralleli (solo in modalità RAG / quando abilitato)
    if include_attestations:
        if strict_grounding:
            sentences.append(
                _build_grounded_parallels_sentence(
                    case=case,
                    retrieved_passages=retrieved_passages,
                    reconstructed_form=primary_disp,
                )
            )
        elif case.gold_parallels:
            sentences.append(
                f"Sul fronte delle attestazioni e dei luoghi paralleli, {case.gold_parallels.strip().rstrip('.')}."
            )
        else:
            sentences.append(
                "Sul fronte delle attestazioni e dei luoghi paralleli, la iunctura e l'usus lessicale trovano verifica nei passi paralleli recuperati."
            )

    # 5. Confronto con il contesto micro e macro della fonte (incluse scelte lessicali)
    cats_label = ", ".join(case.text_categories) if case.text_categories else "prosa argomentativa"
    if strict_grounding:
        macro_note = (case.macro_context_note or "").strip()
        # Esclude note di macro-contesto contenenti citazioni bibliografiche esterne assenti dall'input
        if macro_note and not _EXTERNAL_BIBLIO_CITATION_RE.search(macro_note):
            sentences.append(
                f"Nel contesto micro- e macro-testuale, {macro_note.rstrip('.')}."
            )
        else:
            sentences.append(
                f"Nel contesto micro- e macro-testuale, '{primary_disp}' si inserisce con coerenza "
                f"nel filo argomentativo del frammento conservato e nel registro lessicale del genere ({cats_label})."
            )
    elif case.macro_context_note:
        sentences.append(
            f"Nel contesto micro- e macro-testuale, {case.macro_context_note.strip().rstrip('.')}."
        )
    else:
        sentences.append(
            f"Nel contesto micro- e macro-testuale, l'integrazione mantiene coerenza semantico-lessicale col brano e col registro ({cats_label})."
        )

    # 6. Integrazioni plausibili alternative
    if case.alternatives:
        try:
            gap_meta = extract_lacuna_metadata(
                case.x,
                n_chars=case.gap_length_dots or None,
                char_tolerance=case.char_tolerance_hint or 0,
            )
        except Exception:
            gap_meta = {"word_prefix": "", "word_suffix": "", "min_chars": 1, "max_chars": 99}
        w_pref = str(gap_meta.get("word_prefix") or "")
        w_suff = str(gap_meta.get("word_suffix") or "")
        w_pref_norm = normalize_greek(w_pref, case_folding="fold", strip_diacritics_flag=True)
        w_suff_norm = normalize_greek(w_suff, case_folding="fold", strip_diacritics_flag=True)
        formatted_alts: list[str] = []
        for a in case.alternatives[:3]:
            if not a:
                continue
            a_norm = normalize_greek(a, case_folding="fold", strip_diacritics_flag=True)
            a_len = _greek_char_len(a)
            if gap_meta["min_chars"] <= a_len <= gap_meta["max_chars"]:
                formatted_alts.append(f"{w_pref}{a}{w_suff}")
            elif w_pref and not a_norm.startswith(w_pref_norm) and (not w_suff_norm or not a_norm.endswith(w_suff_norm)):
                formatted_alts.append(f"{w_pref}{a}")
            else:
                formatted_alts.append(a)
        alts_disp = ", ".join(formatted_alts) if formatted_alts else ", ".join(case.alternatives[:3])
        sentences.append(
            f"Valutando le integrazioni alternative plausibili rispetto a '{primary_disp}', "
            f"le forme concorrenti ({alts_disp}) rispettano lo spazio ma risultano secondarie per reggenza sintattica o senso contestuale."
        )
    else:
        sentences.append(
            f"Valutando eventuali alternative plausibili compatibili con lo spazio, le forme concorrenti non soddisfano con pari precisione i vincoli grammaticali e lessicali di '{primary_disp}'."
        )

    # 7. Motivazione principale della scelta
    tags = _normalize_motivation_tag_list(case.motivation_tags)
    if tags:
        labels = [DATASET_REASONING_AXES[t]["label"].lower() for t in tags if t in DATASET_REASONING_AXES]
        sentences.append(
            f"In conclusione, la motivazione principale che rende prioritaria questa scelta è la convergenza decisiva di {', '.join(labels)}."
        )
    else:
        sentences.append(
            "In conclusione, la motivazione principale che rende prioritaria questa scelta è la convergenza decisiva tra vincolo spaziale, analisi morfo-sintattica e coerenza lessicale del passo."
        )

    return " ".join(sentences)


def rag_test_cases_to_dspy_examples(
    cases: Sequence[RagTestCase],
    retriever: GreekHybridRetriever | None = None,
    top_k_passages: int = RAG_TOP_K_PASSAGES,
    gap_len_mode: Literal["dots_adaptive", "dots_strict", "gold_oracle"] = "dots_adaptive",
    use_tlg_categories: bool = True,
    demo_num_candidates: int = 5,
) -> list[dspy.Example]:
    """
    Converte una sequenza di `RagTestCase` in `dspy.Example` pronti per l'ottimizzazione DSPy.
    Gli input di runtime (`with_inputs`) includono esclusivamente campi disponibili in inferenza;
    le annotazioni di ragionamento sono salvate solo come metadati di training.
    """
    examples: list[dspy.Example] = []
    for case in cases:
        if not case.x or not case.y:
            continue

        n_chars, char_tol = _resolve_rag_test_gap_bounds(case, gap_len_mode)
        try:
            meta = extract_lacuna_metadata(case.x, n_chars=n_chars, char_tolerance=char_tol)
        except ValueError:
            continue

        norm_targets: list[str] = []
        for raw_y in case.y:
            y_norm = normalize_greek(raw_y, case_folding="fold", strip_diacritics_flag=True)
            y_norm = re.sub(r"[\s\u200B-\u200D\uFEFF]+", " ", y_norm).strip()
            if y_norm and y_norm not in norm_targets:
                norm_targets.append(y_norm)
        if not norm_targets:
            continue

        norm_alts: list[str] = []
        for raw_alt in case.alternatives or []:
            alt_norm = normalize_greek(raw_alt, case_folding="fold", strip_diacritics_flag=True)
            alt_norm = re.sub(r"[\s\u200B-\u200D\uFEFF]+", " ", alt_norm).strip()
            if alt_norm and alt_norm not in norm_targets and alt_norm not in norm_alts:
                norm_alts.append(alt_norm)

        effective_cats = (
            normalize_text_categories(case.text_categories)
            if use_tlg_categories and case.text_categories
            else []
        )
        text_category_str = ", ".join(effective_cats)
        gap_constraints_str = format_gap_constraints(
            min_chars=meta["min_chars"],
            max_chars=meta["max_chars"],
            word_prefix=meta["word_prefix"],
            word_suffix=meta["word_suffix"],
        )

        retrieved_passages: list[str] = []
        if retriever is not None and top_k_passages > 0:
            try:
                try:
                    ret_pred = retriever(
                        query=meta["context_with_gap"],
                        k=top_k_passages,
                        word_prefix=meta["word_prefix"],
                        word_suffix=meta["word_suffix"],
                        exclude_query_overlap=True,
                        min_chars=meta["min_chars"],
                        max_chars=meta["max_chars"],
                    )
                except TypeError:
                    ret_pred = retriever(
                        query=meta["context_with_gap"],
                        k=top_k_passages,
                        word_prefix=meta["word_prefix"],
                        word_suffix=meta["word_suffix"],
                        exclude_query_overlap=True,
                    )
                retrieved_passages = list(getattr(ret_pred, "passages", []) or [])
            except Exception:
                retrieved_passages = []

        clean_cot = synthesize_clean_gold_reasoning(case, include_attestations=True)
        primary_form = f"{meta['word_prefix']}{norm_targets[0]}{meta['word_suffix']}".strip()
        gold_cands: list[GreekCandidate] = [
            GreekCandidate(
                supplement=tgt,
                confidence=0.95 if idx == 0 else 0.85,
                rationale=_synthesize_candidate_rationale(
                    case,
                    tgt,
                    is_gold=True,
                    word_prefix=meta["word_prefix"],
                    word_suffix=meta["word_suffix"],
                    primary_form=primary_form,
                ),
            )
            for idx, tgt in enumerate(norm_targets[:demo_num_candidates])
        ]
        for alt in norm_alts:
            if len(gold_cands) >= demo_num_candidates:
                break
            if meta["min_chars"] <= _greek_char_len(alt) <= meta["max_chars"]:
                gold_cands.append(
                    GreekCandidate(
                        supplement=alt,
                        confidence=0.60,
                        rationale=_synthesize_candidate_rationale(
                            case,
                            alt,
                            is_gold=False,
                            word_prefix=meta["word_prefix"],
                            word_suffix=meta["word_suffix"],
                            primary_form=primary_form,
                        ),
                    )
                )

        ex = dspy.Example(
            context_with_gap=meta["context_with_gap"],
            text_category=text_category_str,
            min_chars=meta["min_chars"],
            max_chars=meta["max_chars"],
            word_prefix=meta["word_prefix"],
            word_suffix=meta["word_suffix"],
            gap_constraints=gap_constraints_str,
            retrieved_passages=retrieved_passages,
            num_candidates=demo_num_candidates,
            philological_reasoning=clean_cot,
            candidates=gold_cands,
            # Campi solo-training esclusi rigorosamente da `.with_inputs(...)`
            gold_supplement=norm_targets[0],
            gold_targets=norm_targets,
            gold_alternatives=norm_alts,
            motivation_tags=_normalize_motivation_tag_list(case.motivation_tags),
            space_note=case.space_note,
            gold_reasoning=case.gold_reasoning,
            gold_parallels=case.gold_parallels,
            macro_context_note=case.macro_context_note,
            has_paleography_note=bool(case.paleography_note),
            difficulty=case.difficulty,
            papyrus=case.papyrus,
            case_id=case.case_id,
        ).with_inputs(
            "context_with_gap",
            "text_category",
            "min_chars",
            "max_chars",
            "word_prefix",
            "word_suffix",
        )
        examples.append(ex)

    return examples


def split_train_val_cases_cluster_disjoint(
    train_cases: Sequence[RagTestCase],
    val_ratio: float = 0.25,
    max_val_cases: int | None = None,
    seed: int = 42,
) -> tuple[list[RagTestCase], list[RagTestCase]]:
    """
    Suddivide il training set in `(inner_train, inner_val)` a livello di cluster Union-Find
    (zero colonne e zero sottostringhe >= 25 caratteri condivise), prevenendo overfitting
    intra-colonna durante l'ottimizzazione DSPy (`GEPA` / `MIPROv2`).
    """
    ordered = sorted(train_cases, key=lambda c: (c.difficulty or 99, c.case_id))
    if len(ordered) < 8 or val_ratio <= 0.0:
        return ordered, []

    clusters = build_case_context_clusters(ordered)
    if len(clusters) < 2:
        return split_train_val_cases(ordered, val_ratio=val_ratio, seed=seed)

    target_val = max(1, int(round(len(ordered) * max(0.05, min(0.5, float(val_ratio))))))
    if max_val_cases is not None and int(max_val_cases) > 0:
        target_val = min(target_val, int(max_val_cases))

    rng = random.Random(seed + 101)
    # Ordina i cluster in modo deterministico con preferenza per quelli di taglia moderata,
    # così da avvicinarsi al target di validazione coprendo tutte e 3 le difficoltà.
    shuffled = list(clusters)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda cl: (abs(len(cl) - max(3, target_val // 3)), len(cl)))

    val_clusters: list[list[RagTestCase]] = []
    val_count = 0
    for cl in shuffled:
        if len(clusters) - len(val_clusters) <= 1:
            break
        if val_count >= target_val:
            break
        # Evita di spostare un cluster gigante che svuoterebbe inner_train
        if val_count > 0 and (val_count + len(cl)) > int(target_val * 1.45):
            continue
        if len(cl) > int(len(ordered) * 0.45):
            continue
        val_clusters.append(cl)
        val_count += len(cl)

    if not val_clusters:
        smallest = min(clusters, key=len)
        val_clusters = [smallest]

    val_ids = {c.case_id for cl in val_clusters for c in cl}
    inner_val = [c for c in ordered if c.case_id in val_ids]
    inner_train = [c for c in ordered if c.case_id not in val_ids]
    return inner_train, inner_val


def _extract_reference_keywords(
    reference_reasoning: str,
    reference_parallels: str,
    reference_macro_context: str,
) -> tuple[set[str], set[str]]:
    """Estrae termini greci normalizzati e parole chiave filologiche dalle note di riferimento."""
    combined = " ".join(
        p.strip()
        for p in (reference_reasoning, reference_parallels, reference_macro_context)
        if p and p.strip()
    )
    if not combined:
        return set(), set()

    greek_tokens: set[str] = set()
    for tok in re.findall(r"[\u0370-\u03ff\u1f00-\u1fff]+", combined):
        norm = normalize_greek(tok, case_folding="fold", strip_diacritics_flag=True)
        norm = re.sub(r"[\s\u200B-\u200D\uFEFF]+", "", norm)
        if len(norm) >= 3:
            greek_tokens.add(norm)

    latin_keywords: set[str] = set()
    for tok in re.findall(r"[a-zA-ZàèéìòùÀÈÉÌÒÙ]{4,}", combined.lower()):
        if tok not in _ITALIAN_REF_STOPWORDS:
            latin_keywords.add(tok)

    return greek_tokens, latin_keywords


def _score_micro_cot_quality(
    candidates: Sequence[Any],
) -> tuple[float, list[str]]:
    """
    Valuta specificità e assenza di frasi fatte nella Micro CoT (`rationale`) dei candidati Top-3.
    Restituisce `(score in [0.0, 1.0], note_di_feedback)`.
    """
    top_slice = list((candidates or ())[:3])
    if not top_slice:
        return 0.0, ["Nessun candidato disponibile per valutare la Micro CoT."]

    notes: list[str] = []
    per_cand_scores: list[float] = []
    seen_rationales: list[str] = []
    boilerplate_found = False
    too_short_found = False

    for c in top_slice:
        rat = str(getattr(c, "rationale", None) or getattr(c, "justification", "") or "").strip()
        if not rat:
            per_cand_scores.append(0.0)
            continue
        low = rat.lower()
        if any(bp in low for bp in _BOILERPLATE_RATIONALE_PATTERNS):
            boilerplate_found = True
            per_cand_scores.append(0.20)
            continue
        if len(rat) < 25:
            too_short_found = True
            per_cand_scores.append(0.45)
            continue
        norm_rat = re.sub(r"\s+", " ", low)
        if norm_rat in seen_rationales:
            # Penalizza Micro CoT copiate identiche su candidati diversi
            per_cand_scores.append(0.35)
            continue
        seen_rationales.append(norm_rat)

        has_greek = bool(re.search(r"[\u0370-\u03ff\u1f00-\u1fff]", rat))
        has_phil_cue = any(cue in low for cue in _GENERAL_PHILOLOGY_CUES) or any(
            cue in low
            for ax in ("grammatica", "sintassi", "spazio", "alternative")
            for cue in DATASET_REASONING_AXES[ax]["cues"][:10]
        )
        score = 0.60 + (0.20 if has_greek else 0.0) + (0.20 if has_phil_cue else 0.0)
        per_cand_scores.append(min(1.0, score))

    if any(
        not str(getattr(c, "rationale", None) or getattr(c, "justification", "") or "").strip()
        for c in top_slice
    ):
        notes.append("Alcuni candidati Top-3 sono privi di giustificazione specifica (`justification`).")
    if boilerplate_found:
        notes.append("Rilevate frasi fatte generiche nella giustificazione dei candidati.")
    if too_short_found:
        notes.append("Giustificazione troppo sintetica (<25 caratteri) su alcuni candidati.")
    if len(seen_rationales) < sum(
        1
        for c in top_slice
        if str(getattr(c, "rationale", None) or getattr(c, "justification", "") or "").strip()
    ) and not boilerplate_found:
        notes.append("Giustificazione duplicata tra candidati distinti: rendi il confronto differenziale.")

    return sum(per_cand_scores) / len(top_slice), notes


def score_dataset_reasoning_alignment(
    reasoning: str,
    motivation_tags: Sequence[str] | str | None = None,
    reference_reasoning: str = "",
    reference_parallels: str = "",
    reference_macro_context: str = "",
    space_note: str = "",
    candidates: Sequence[Any] = (),
    text_categories: Sequence[str] | str | None = None,
    neutral_editorial_wording: bool = False,
) -> tuple[float, list[str], dict[str, float]]:
    """
    Valuta in modo deterministico l'allineamento di Macro CoT (`philological_reasoning` / `editorial_note`)
    e Micro CoT (`rationale` / `justification` Top-3) rispetto a tutte le 7 categorie filologiche del dataset:
    - Sostanza e articolazione della nota critica (peso 0.15)
    - Copertura di TUTTE le categorie richieste in `REQUIRED_COT_AXES` con peso 1.5x sugli assi prioritari (peso 0.40)
    - Ancoraggio lessicale/filologico alle annotazioni di riferimento (peso 0.25)
    - Qualità specifica e anti-boilerplate della giustificazione nei Top-3 candidati (peso 0.20)
    Restituisce `(score in [0.0, 1.0], note_di_feedback, axis_breakdown)`.
    """
    clean_reasoning = (reasoning or "").strip()
    lower_reasoning = clean_reasoning.lower()
    feedback_notes: list[str] = []

    rationale_texts = [
        str(getattr(c, "rationale", None) or getattr(c, "justification", "") or "").strip()
        for c in (candidates or ())[:3]
        if str(getattr(c, "rationale", None) or getattr(c, "justification", "") or "").strip()
    ]
    combined_lower = f"{lower_reasoning} {' '.join(rationale_texts).lower()}".strip()
    combined_greek_norm = normalize_greek(
        f"{clean_reasoning} {' '.join(rationale_texts)}",
        case_folding="fold",
        strip_diacritics_flag=True,
    )

    # 1. Sostanza (peso 0.15)
    note_label = "nota critica (`editorial_note`)" if neutral_editorial_wording else "Macro CoT (`philological_reasoning`)"
    if len(clean_reasoning) >= 120:
        substance_score = 0.15
    elif len(clean_reasoning) >= 60:
        substance_score = 0.11
    elif len(clean_reasoning) >= 25:
        substance_score = 0.06
        feedback_notes.append(
            f"La {note_label} è troppo sintetica rispetto alle 7 categorie."
        )
    else:
        substance_score = 0.0
        feedback_notes.append(
            f"Manca una {note_label} articolata lungo le categorie filologiche richieste."
        )

    # 2. Copertura di TUTTE le categorie richieste (peso 0.40; 1.5x sugli assi attivi in motivation_tags)
    priority_axes = set(_normalize_motivation_tag_list(motivation_tags))
    axis_breakdown: dict[str, float] = {}
    missed_axes: list[str] = []
    weighted_sum = 0.0
    total_weight = 0.0

    for axis in REQUIRED_COT_AXES:
        axis_meta = DATASET_REASONING_AXES[axis]
        cues = axis_meta["cues"]
        hits = sum(1 for cue in cues if cue in combined_lower)
        label_hit = axis_meta["label"].split()[0].lower() in combined_lower
        if hits >= 2 or (hits >= 1 and label_hit):
            ax_val = 1.0
        elif hits == 1 or label_hit:
            ax_val = 0.6
        else:
            ax_val = 0.0
            missed_axes.append(f"'{axis_meta['label']}'")
        axis_breakdown[axis] = ax_val
        w = 1.5 if axis in priority_axes else 1.0
        weighted_sum += w * ax_val
        total_weight += w

    axis_coverage_score = 0.40 * (weighted_sum / max(1e-6, total_weight))
    if missed_axes:
        axes_subj = "nella nota critica" if neutral_editorial_wording else "nella CoT"
        feedback_notes.append(
            f"Assi di ragionamento trascurati {axes_subj}: {', '.join(missed_axes)}."
        )

    # 3. Ancoraggio alle note filologiche di riferimento (peso 0.25)
    ref_greek, ref_latin = _extract_reference_keywords(
        reference_reasoning=reference_reasoning,
        reference_parallels=reference_parallels,
        reference_macro_context=reference_macro_context,
    )
    if space_note:
        for tok in re.findall(r"[a-zA-ZàèéìòùÀÈÉÌÒÙ]{4,}", space_note.lower()):
            if tok not in _ITALIAN_REF_STOPWORDS:
                ref_latin.add(tok)

    if ref_greek or ref_latin:
        pred_greek_tokens = set(re.findall(r"[\u0370-\u03ff\u1f00-\u1fff]+", combined_greek_norm))
        greek_hits = sum(
            1
            for g in ref_greek
            if g in pred_greek_tokens or g in combined_greek_norm
        )
        latin_hits = sum(1 for kw in ref_latin if kw[:5] in combined_lower)
        total_ref_hits = greek_hits + latin_hits
        if total_ref_hits >= 3:
            ref_grounding_score = 0.25
        elif total_ref_hits == 2:
            ref_grounding_score = 0.18
        elif total_ref_hits == 1:
            ref_grounding_score = 0.10
        else:
            ref_grounding_score = 0.0
            note_subj = "La nota critica" if neutral_editorial_wording else "La CoT"
            feedback_notes.append(
                f"{note_subj} non richiama i vincoli grammaticali, sintattici o i paralleli specifici del passo."
            )
    else:
        base_score, _ = score_philological_reasoning(
            reasoning=clean_reasoning,
            text_categories=text_categories,
            candidates=candidates,
        )
        ref_grounding_score = 0.25 * base_score

    # 4. Qualità specifica e anti-boilerplate della Micro CoT nei Top-3 (peso 0.20)
    micro_quality, micro_notes = _score_micro_cot_quality(candidates)
    micro_cot_score = 0.20 * micro_quality
    feedback_notes.extend(micro_notes)

    total = min(
        1.0,
        max(0.0, substance_score + axis_coverage_score + ref_grounding_score + micro_cot_score),
    )
    return float(total), feedback_notes, axis_breakdown


class ReasoningAlignmentJudgeSignature(dspy.Signature):
    """Valuta in modo rigoroso quanto la Chain-of-Thought filologica prodotta dal modello
    copra gli assi di ragionamento attesi e le annotazioni di riferimento."""

    predicted_reasoning: str = dspy.InputField(
        desc="Ragionamento filologico generato dal modello (CoT di 1° livello e rationale)."
    )
    active_axes: str = dspy.InputField(
        desc="Assi di ragionamento filologico prioritari per il caso (es. spazio, grammatica, sintassi, attestazioni, contesto, paleografia)."
    )
    reference_notes: str = dspy.InputField(
        desc="Annotazioni filologiche di riferimento per verificare coerenza e completezza."
    )

    alignment_score: float = dspy.OutputField(
        desc="Punteggio numerico di allineamento compreso tra 0.0 e 1.0."
    )
    critique: str = dspy.OutputField(
        desc="Breve critica in italiano sugli eventuali assi di ragionamento mancanti o imprecisi."
    )


def score_reasoning_with_llm_judge(
    reasoning: str,
    motivation_tags: Sequence[str] | str | None = None,
    reference_reasoning: str = "",
    reference_parallels: str = "",
    reference_macro_context: str = "",
    space_note: str = "",
    judge_lm: dspy.BaseLM | None = None,
) -> tuple[float | None, str]:
    """Valutazione opzionale tramite LLM-as-a-Judge (opt-in con `--llm-judge`)."""
    active_axes = _normalize_motivation_tag_list(motivation_tags)
    axes_desc = ", ".join(
        DATASET_REASONING_AXES[a]["label"] for a in active_axes
    ) or "Spazio, Grammatica, Sintassi"
    ref_parts = [
        f"{lbl}: {txt.strip()}"
        for lbl, txt in (
            ("Spazio", space_note),
            ("Grammatica/Sintassi", reference_reasoning),
            ("Paralleli", reference_parallels),
            ("Contesto", reference_macro_context),
        )
        if txt and txt.strip()
    ]
    if not ref_parts:
        return None, ""

    try:
        predictor = dspy.Predict(ReasoningAlignmentJudgeSignature)
        ctx = dspy.context(lm=judge_lm) if judge_lm is not None else dspy.context()
        with ctx:
            out = predictor(
                predicted_reasoning=reasoning,
                active_axes=axes_desc,
                reference_notes=" | ".join(ref_parts),
            )
        raw_score = getattr(out, "alignment_score", None)
        if isinstance(raw_score, str):
            m = re.search(r"0?\.\d+|1(?:\.0+)?|0", raw_score)
            raw_score = float(m.group(0)) if m else None
        if raw_score is None:
            return None, ""
        score = min(1.0, max(0.0, float(raw_score)))
        critique = str(getattr(out, "critique", "") or "").strip()
        return score, critique
    except Exception:
        return None, ""


class GuidedReasoningTeacher(GreekRAGInfiller):
    """
    Teacher usato esclusivamente durante la compilazione (`MIPROv2` / `BootstrapFewShot`)
    per distillare dimostrazioni CoT allineate alle categorie di ragionamento del dataset
    senza esporre campi extra nelle Signature né causare data leakage a inferenza/test.
    """

    def __init__(
        self,
        guidance_by_context: dict[str, dict[str, Any]] | None = None,
        retriever: GreekHybridRetriever | None = None,
        top_k_passages: int = 5,
        enable_refinement: bool = True,
        default_exclude_query_overlap: bool = True,
        prompt_profile: PromptProfile = "default",
    ) -> None:
        super().__init__(
            retriever=retriever,
            top_k_passages=top_k_passages,
            enable_refinement=enable_refinement,
            default_exclude_query_overlap=default_exclude_query_overlap,
            prompt_profile=prompt_profile,
        )
        self._guidance_by_context: dict[str, dict[str, Any]] = dict(guidance_by_context or {})
        self._sig_lock = threading.Lock()

    @classmethod
    def from_examples(
        cls,
        trainset: Sequence[dspy.Example],
        retriever: GreekHybridRetriever | None = None,
        top_k_passages: int = 5,
        enable_refinement: bool = True,
        default_exclude_query_overlap: bool = True,
        prompt_profile: PromptProfile = "default",
    ) -> GuidedReasoningTeacher:
        """Indicizza esclusivamente gli esempi del `trainset` per fornire steering solo in training."""
        guidance_map: dict[str, dict[str, Any]] = {}
        for ex in trainset:
            ctx = str(getattr(ex, "context_with_gap", "") or "").strip()
            if not ctx:
                continue
            tags = _normalize_motivation_tag_list(getattr(ex, "motivation_tags", None))
            guidance_map[ctx] = {
                "motivation_tags": tags,
                "space_note": str(getattr(ex, "space_note", "") or "").strip(),
                "gold_reasoning": str(getattr(ex, "gold_reasoning", "") or "").strip(),
                "gold_parallels": str(getattr(ex, "gold_parallels", "") or "").strip(),
                "macro_context_note": str(getattr(ex, "macro_context_note", "") or "").strip(),
                "has_paleography": bool(getattr(ex, "has_paleography_note", False)),
            }
        return cls(
            guidance_by_context=guidance_map,
            retriever=retriever,
            top_k_passages=top_k_passages,
            enable_refinement=enable_refinement,
            default_exclude_query_overlap=default_exclude_query_overlap,
            prompt_profile=prompt_profile,
        )

    def _build_steering_addendum(self, guidance: dict[str, Any]) -> str:
        """Costruisce un addendum di steering che impone tutte le 7 categorie nella nota critica e nelle giustificazioni."""
        priority_set = set(guidance.get("motivation_tags") or ())
        axis_lines = [
            (
                f"- {'[PRIORITARIO] ' if ax in priority_set else ''}"
                f"{DATASET_REASONING_AXES[ax]['label']}: {DATASET_REASONING_AXES[ax]['focus']}"
            )
            for ax in REQUIRED_COT_AXES
            if ax in DATASET_REASONING_AXES
        ]

        cues_parts: list[str] = []
        if guidance.get("space_note"):
            cues_parts.append(f"Spazio atteso: {guidance['space_note'][:120]}")
        if guidance.get("gold_reasoning"):
            cues_parts.append(f"Snodo grammaticale/sintattico: {guidance['gold_reasoning'][:220]}")
        if guidance.get("gold_parallels"):
            cues_parts.append(f"Riferimenti paralleli: {guidance['gold_parallels'][:180]}")
        if guidance.get("macro_context_note"):
            cues_parts.append(f"Contesto dell'opera: {guidance['macro_context_note'][:180]}")

        is_editorial = self.prompt_profile in ("editorial", "unsteered")
        if is_editorial:
            header = (
                "GUIDA EDITORIALE PER QUESTO ESEMPIO DI TRAINING (redigi `editorial_note` "
                "come un unico discorso filologico continuo e fluido in prosa, SENZA etichette chiave-valore né elenchi puntati, "
                "integrando organicamente TUTTI i 7 assi seguenti e una `justification` specifica per ciascun candidato, giustificandole solo "
                "con evidenze osservabili nel frammento, nei vincoli di lacuna e nei passi paralleli, senza citare "
                "note esterne né codici diplomatici di tracce; VIETA frasi fatte generiche nelle `justification`):"
            )
            cues_header = "Elementi filologici chiave da verificare ed esplicitare nell'apparato:"
        else:
            header = (
                "GUIDA DI RAGIONAMENTO PER QUESTO ESEMPIO DI TRAINING (scrivi la Macro CoT `philological_reasoning` "
                "come un unico discorso filologico continuo e fluido in prosa, SENZA etichette chiave-valore né elenchi puntati, "
                "integrando organicamente TUTTI i 7 assi seguenti e una Micro CoT specifica per ciascun candidato, giustificandole solo "
                "con evidenze osservabili nel frammento, nei vincoli di lacuna e nei passi paralleli, senza citare "
                "note esterne né codici diplomatici di tracce; VIETA frasi fatte generiche nei `rationale`):"
            )
            cues_header = "Elementi filologici chiave da verificare ed esplicitare nella Macro e Micro CoT:"

        lines = [header, *axis_lines]
        if cues_parts:
            lines.append(cues_header)
            lines.extend(f"  * {p}" for p in cues_parts)
        return "\n".join(lines)

    def forward(
        self,
        context_with_gap: str,
        min_chars: int | None = None,
        max_chars: int | None = None,
        word_prefix: str | None = None,
        word_suffix: str | None = None,
        num_candidates: int = 20,
        exclude_query_overlap: bool | None = None,
        human_feedback: str = "",
        rejected_candidates: list[str] | None = None,
        text_category: str | typing.Sequence[str] | None = None,
    ) -> dspy.Prediction:
        try:
            clean_ctx = extract_lacuna_metadata(context_with_gap)["context_with_gap"]
        except Exception:
            clean_ctx = (context_with_gap or "").strip()

        guidance = self._guidance_by_context.get(clean_ctx)
        if not guidance:
            return super().forward(
                context_with_gap=context_with_gap,
                min_chars=min_chars,
                max_chars=max_chars,
                word_prefix=word_prefix,
                word_suffix=word_suffix,
                num_candidates=num_candidates,
                exclude_query_overlap=exclude_query_overlap,
                human_feedback=human_feedback,
                rejected_candidates=rejected_candidates,
                text_category=text_category,
            )

        addendum = self._build_steering_addendum(guidance)
        with self._sig_lock:
            orig_sig = self.generate_infill.signature
            try:
                self.generate_infill.signature = orig_sig.with_instructions(
                    f"{orig_sig.instructions}\n\n{addendum}"
                )
                return super().forward(
                    context_with_gap=context_with_gap,
                    min_chars=min_chars,
                    max_chars=max_chars,
                    word_prefix=word_prefix,
                    word_suffix=word_suffix,
                    num_candidates=num_candidates,
                    exclude_query_overlap=exclude_query_overlap,
                    human_feedback=human_feedback,
                    rejected_candidates=rejected_candidates,
                    text_category=text_category,
                )
            finally:
                self.generate_infill.signature = orig_sig

    def __deepcopy__(self, memo: dict[int, Any]) -> GuidedReasoningTeacher:
        copied = GuidedReasoningTeacher(
            guidance_by_context={k: dict(v) for k, v in self._guidance_by_context.items()},
            retriever=self.retriever,
            top_k_passages=self.top_k_passages,
            enable_refinement=self.enable_refinement,
            default_exclude_query_overlap=self.default_exclude_query_overlap,
        )
        copied.generate_infill.signature = self.generate_infill.signature
        copied.refine_infill.signature = self.refine_infill.signature
        copied.generate_infill.demos = list(self.generate_infill.demos)
        copied.refine_infill.demos = list(self.refine_infill.demos)
        return copied


def score_philological_reasoning(
    reasoning: str,
    text_categories: Sequence[str] | str | None = None,
    candidates: Sequence[Any] = (),
) -> tuple[float, list[str]]:
    """
    Valuta qualità filologica e allineamento alle categorie di ragionamento (`<cla>`)
    della Chain-of-Thought di 1° livello (`philological_reasoning`) e dei `rationale`
    di 2° livello. Restituisce `(score in [0.0, 1.0], note_di_feedback)`.
    """
    clean_reasoning = (reasoning or "").strip()
    lower_reasoning = clean_reasoning.lower()
    feedback_notes: list[str] = []

    # 1. Sostanza del ragionamento di 1° livello (peso 0.30)
    if len(clean_reasoning) >= 40:
        substance_score = 0.30
    elif len(clean_reasoning) >= 15:
        substance_score = 0.15
        feedback_notes.append(
            "Il ragionamento filologico di 1° livello è troppo sintetico (<40 caratteri)."
        )
    else:
        substance_score = 0.0
        feedback_notes.append(
            "Manca un ragionamento filologico articolato in `philological_reasoning`."
        )

    # 2. Ancoraggio metodologico generale (peso 0.25)
    general_hits = sum(1 for cue in _GENERAL_PHILOLOGY_CUES if cue in lower_reasoning)
    if general_hits >= 2:
        grounding_score = 0.25
    elif general_hits == 1:
        grounding_score = 0.15
        feedback_notes.append(
            "Esplicita più chiaramente i vincoli morfologici, sintattici e i passi paralleli."
        )
    else:
        grounding_score = 0.0
        feedback_notes.append(
            "Il ragionamento non richiama criteri filologici espliciti (morfologia, sintassi, contesto, loci similes)."
        )

    # 3. Allineamento all'asse di ragionamento della categoria <cla> (peso 0.30)
    norm_cats = normalize_text_categories(text_categories)
    rationale_texts = [
        str(getattr(c, "rationale", "") or "").strip()
        for c in (candidates or ())[:3]
        if str(getattr(c, "rationale", "") or "").strip()
    ]
    combined_reasoning = f"{lower_reasoning} {' '.join(rationale_texts).lower()}".strip()

    if norm_cats:
        profile = get_reasoning_profile(norm_cats)
        cat_cues = list(profile["cues"])
        for code in norm_cats:
            cat_info = TLG_CATEGORY_BY_CODE.get(code)
            if cat_info:
                cat_cues.append(cat_info.label.lower().split()[0])
                cat_cues.append(code.rstrip("."))
        cat_hits = sum(1 for cue in set(cat_cues) if cue and cue in combined_reasoning)
        if cat_hits >= 2:
            category_score = 0.30
        elif cat_hits == 1:
            category_score = 0.20
        else:
            category_score = 0.0
            labels_str = ", ".join(profile["labels"])
            focus_str = "; ".join(profile["focuses"])
            feedback_notes.append(
                f"Il ragionamento non applica i criteri della categoria '{labels_str}' ({focus_str})."
            )
    else:
        # Per esempi neutri senza categoria assegnata premia sostanza + ancoraggio filologico
        category_score = 0.30 if (substance_score >= 0.15 and grounding_score >= 0.15) else 0.15

    # 4. Copertura della CoT di 2° livello nei candidati Top-3 (peso 0.15)
    top_slice = list((candidates or ())[:3])
    if top_slice:
        rationale_ratio = sum(
            1 for c in top_slice if str(getattr(c, "rationale", "") or "").strip()
        ) / len(top_slice)
        rationale_score = 0.15 * rationale_ratio
        if rationale_ratio < 1.0:
            feedback_notes.append(
                "Alcuni candidati principali sono privi di `rationale` (CoT di 2° livello)."
            )
    else:
        rationale_score = 0.0

    total = min(1.0, max(0.0, substance_score + grounding_score + category_score + rationale_score))
    return float(total), feedback_notes


def _evaluate_prediction_components(
    example: dspy.Example,
    pred: dspy.Prediction,
    use_llm_judge: bool = False,
    judge_lm: dspy.BaseLM | None = None,
    neutral_editorial_wording: bool = False,
) -> dict[str, Any]:
    """Calcola tutte le sotto-metriche filologiche e di ragionamento per `example`/`pred`."""
    raw_targets = getattr(example, "gold_targets", None) or []
    gold_norms: list[str] = []
    for raw_t in raw_targets:
        t_norm = normalize_greek(str(raw_t), case_folding="fold", strip_diacritics_flag=True)
        t_norm = re.sub(r"[\s\u200B-\u200D\uFEFF]+", " ", t_norm).strip()
        if t_norm and t_norm not in gold_norms:
            gold_norms.append(t_norm)

    if not gold_norms:
        gold = getattr(example, "gold_supplement", "") or ""
        gold_norm = normalize_greek(gold, case_folding="fold", strip_diacritics_flag=True)
        gold_norm = re.sub(r"[\s\u200B-\u200D\uFEFF]+", " ", gold_norm).strip()
        if gold_norm:
            gold_norms.append(gold_norm)

    if not gold_norms:
        return {"valid": False, "score": 0.0, "gold_norm": ""}

    gold_norm = gold_norms[0]
    alt_norms: list[str] = []
    for raw_alt in getattr(example, "gold_alternatives", None) or []:
        a_norm = normalize_greek(str(raw_alt), case_folding="fold", strip_diacritics_flag=True)
        a_norm = re.sub(r"[\s\u200B-\u200D\uFEFF]+", " ", a_norm).strip()
        if a_norm and a_norm not in gold_norms and a_norm not in alt_norms:
            alt_norms.append(a_norm)

    raw_cands = coerce_dspy_candidates(getattr(pred, "candidates", []))
    if not raw_cands:
        return {"valid": False, "score": 0.0, "gold_norm": gold_norm, "no_cands": True}

    min_chars = int(getattr(example, "min_chars", _greek_char_len(gold_norm)))
    max_chars = int(getattr(example, "max_chars", _greek_char_len(gold_norm)))

    norm_supps: list[str] = []
    valid_len_count = 0
    for c in raw_cands:
        s_norm = normalize_greek(
            c.supplement,
            case_folding="fold",
            strip_diacritics_flag=True,
        )
        s_norm = re.sub(r"[\s\u200B-\u200D\uFEFF]+", " ", s_norm).strip()
        if not s_norm:
            continue
        norm_supps.append(s_norm)
        if min_chars <= _greek_char_len(s_norm) <= max_chars:
            valid_len_count += 1

    if not norm_supps:
        return {"valid": False, "score": 0.0, "gold_norm": gold_norm, "no_cands": True}

    gold_set = set(gold_norms)
    alt_set = set(alt_norms)
    top1_em = 1.0 if norm_supps[0] in gold_set else 0.0
    top5_em = 1.0 if any(s in gold_set for s in norm_supps[:5]) else 0.0
    plausible_top1 = 1.0 if (norm_supps[0] in gold_set or norm_supps[0] in alt_set) else 0.0
    plausible_top5 = 1.0 if any((s in gold_set or s in alt_set) for s in norm_supps[:5]) else 0.0

    cer_top1 = min(compute_cer(norm_supps[0], g) for g in gold_norms)
    char_acc = max(0.0, 1.0 - cer_top1)
    valid_len_ratio = valid_len_count / len(norm_supps)

    reasoning_text = str(
        getattr(pred, "philological_reasoning", None)
        or getattr(pred, "editorial_note", None)
        or ""
    )
    example_cats = normalize_text_categories(getattr(example, "text_category", None))

    motivation_tags = _normalize_motivation_tag_list(getattr(example, "motivation_tags", None))
    ref_reasoning = str(getattr(example, "gold_reasoning", "") or "").strip()
    ref_parallels = str(getattr(example, "gold_parallels", "") or "").strip()
    ref_macro = str(getattr(example, "macro_context_note", "") or "").strip()
    space_note = str(getattr(example, "space_note", "") or "").strip()
    has_dataset_reasoning = bool(motivation_tags or ref_reasoning or ref_parallels or ref_macro)

    axis_breakdown: dict[str, float] = {}
    if has_dataset_reasoning:
        reasoning_score, reasoning_notes, axis_breakdown = score_dataset_reasoning_alignment(
            reasoning=reasoning_text,
            motivation_tags=motivation_tags,
            reference_reasoning=ref_reasoning,
            reference_parallels=ref_parallels,
            reference_macro_context=ref_macro,
            space_note=space_note,
            candidates=raw_cands,
            text_categories=example_cats,
            neutral_editorial_wording=neutral_editorial_wording,
        )
        if use_llm_judge:
            judge_score, judge_critique = score_reasoning_with_llm_judge(
                reasoning=reasoning_text,
                motivation_tags=motivation_tags,
                reference_reasoning=ref_reasoning,
                reference_parallels=ref_parallels,
                reference_macro_context=ref_macro,
                space_note=space_note,
                judge_lm=judge_lm,
            )
            if judge_score is not None:
                reasoning_score = 0.5 * reasoning_score + 0.5 * judge_score
                if judge_critique:
                    reasoning_notes.append(f"Giudice LLM: {judge_critique}")

        # Credito parziale (0.5) per le alternative plausibili annotate nel dataset
        eff_top1 = 1.0 if top1_em >= 1.0 else (0.5 if plausible_top1 >= 1.0 else 0.0)
        eff_top5 = 1.0 if top5_em >= 1.0 else (0.5 if plausible_top5 >= 1.0 else 0.0)
        total_score = float(
            0.35 * eff_top1
            + 0.15 * eff_top5
            + 0.15 * char_acc
            + 0.10 * valid_len_ratio
            + 0.25 * reasoning_score
        )
    else:
        reasoning_score, reasoning_notes = score_philological_reasoning(
            reasoning=reasoning_text,
            text_categories=example_cats,
            candidates=raw_cands,
        )
        total_score = float(
            0.40 * top1_em
            + 0.15 * top5_em
            + 0.15 * char_acc
            + 0.10 * valid_len_ratio
            + 0.20 * reasoning_score
        )

    return {
        "valid": True,
        "score": total_score,
        "gold_norm": gold_norm,
        "top1_supp": norm_supps[0],
        "top1_em": top1_em,
        "top5_em": top5_em,
        "plausible_top1": plausible_top1,
        "plausible_top5": plausible_top5,
        "char_acc": char_acc,
        "valid_len_ratio": valid_len_ratio,
        "min_chars": min_chars,
        "max_chars": max_chars,
        "example_cats": example_cats,
        "has_dataset_reasoning": has_dataset_reasoning,
        "motivation_tags": motivation_tags,
        "axis_breakdown": axis_breakdown,
        "reasoning_score": reasoning_score,
        "reasoning_notes": reasoning_notes,
    }


def greek_infilling_dspy_metric(
    example: dspy.Example,
    pred: dspy.Prediction,
    trace: Any = None,
    *,
    use_llm_judge: bool = False,
    judge_lm: dspy.BaseLM | None = None,
) -> float | bool:
    """
    Metrica filologica multi-criterio per l'ottimizzazione DSPy:
    - Su esempi da dataset strutturato: combina Top-1/Top-5 Strict + credito parziale su
      alternative plausibili, Character Accuracy `1 - CER`, rispetto lunghezza lacuna
      e allineamento della CoT agli assi di ragionamento in `motivation_tags` (peso 0.25).
    - Su esempi legacy (`DevCase` / `<cla>`): mantiene la formula storica con peso 0.20
      su `score_philological_reasoning`.

    Quando `trace is not None` (bootstrapping few-shot), filtra le tracce imponendo anche
    una soglia minima di qualità del ragionamento (`>= 0.45`) per esempi del dataset strutturato.
    """
    comp = _evaluate_prediction_components(
        example,
        pred,
        use_llm_judge=use_llm_judge,
        judge_lm=judge_lm,
    )
    if not comp["valid"]:
        return False if trace is not None else 0.0

    if trace is not None:
        supp_ok = bool(
            comp["top5_em"] > 0.0
            or comp.get("plausible_top5", 0.0) > 0.0
            or (comp["char_acc"] >= 0.60 and comp["valid_len_ratio"] >= 0.5)
        )
        if comp.get("has_dataset_reasoning"):
            return bool(supp_ok and comp["reasoning_score"] >= 0.45)
        return supp_ok

    return float(comp["score"])


def make_reasoning_dspy_metric(
    use_llm_judge: bool = False,
    judge_lm: dspy.BaseLM | None = None,
):
    """Restituisce una funzione metrica compatibile con i teleprompter DSPy configurata per il judge."""
    if not use_llm_judge:
        return greek_infilling_dspy_metric

    def _metric(example: dspy.Example, pred: dspy.Prediction, trace: Any = None) -> float | bool:
        return greek_infilling_dspy_metric(
            example,
            pred,
            trace=trace,
            use_llm_judge=True,
            judge_lm=judge_lm,
        )

    return _metric


def greek_infilling_gepa_metric(
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace: Any = None,
    pred_name: str | None = None,
    pred_trace: Any = None,
    *,
    use_llm_judge: bool = False,
    judge_lm: dspy.BaseLM | None = None,
    neutral_editorial_wording: bool = False,
) -> dspy.Prediction:
    """
    Metrica con feedback testuale strutturato per `dspy.GEPA`, pensata per raffinare
    le istruzioni di ragionamento filologico rispetto alle categorie `<cla>` e agli assi del dataset.
    """
    comp = _evaluate_prediction_components(
        gold,
        pred,
        use_llm_judge=use_llm_judge,
        judge_lm=judge_lm,
        neutral_editorial_wording=neutral_editorial_wording,
    )
    if not comp["valid"]:
        reason = (
            "Nessun candidato greco valido generato per la lacuna."
            if comp.get("no_cands")
            else "Esempio privo di gold_supplement valida."
        )
        return dspy.Prediction(score=0.0, feedback=reason)

    feedback_parts: list[str] = []
    if comp["top1_em"] >= 1.0:
        feedback_parts.append(f"Top-1 esatto ('{comp['gold_norm']}').")
    elif comp.get("plausible_top1", 0.0) >= 1.0:
        feedback_parts.append(
            f"Top-1 è un'alternativa plausibile ('{comp['top1_supp']}') ma non il gold canonico ('{comp['gold_norm']}')."
        )
    elif comp["top5_em"] >= 1.0:
        feedback_parts.append(
            f"Target '{comp['gold_norm']}' presente in Top-5 ma non in prima posizione "
            f"(Top-1 proposto: '{comp['top1_supp']}', char_acc={comp['char_acc']:.2f})."
        )
    elif comp.get("plausible_top5", 0.0) >= 1.0:
        feedback_parts.append(
            f"Alternativa plausibile in Top-5, ma gold '{comp['gold_norm']}' mancato "
            f"(Top-1: '{comp['top1_supp']}', char_acc={comp['char_acc']:.2f})."
        )
    else:
        feedback_parts.append(
            f"Target '{comp['gold_norm']}' mancato (Top-1: '{comp['top1_supp']}', "
            f"char_acc={comp['char_acc']:.2f})."
        )

    if comp["valid_len_ratio"] < 1.0:
        feedback_parts.append(
            f"Rispetto lunghezza [{comp['min_chars']}..{comp['max_chars']}] parziale "
            f"({comp['valid_len_ratio']:.0%})."
        )

    if comp["reasoning_notes"]:
        feedback_parts.extend(comp["reasoning_notes"])
    elif comp.get("has_dataset_reasoning") and comp.get("motivation_tags"):
        labels = [DATASET_REASONING_AXES[t]["label"] for t in comp["motivation_tags"] if t in DATASET_REASONING_AXES]
        subj = "Nota critica" if neutral_editorial_wording else "Ragionamento"
        feedback_parts.append(
            f"{subj} ben allineata agli assi '{', '.join(labels)}' "
            f"(score={comp['reasoning_score']:.2f})."
        )
    elif comp["example_cats"]:
        profile = get_reasoning_profile(comp["example_cats"])
        subj = "Nota critica" if neutral_editorial_wording else "Ragionamento"
        feedback_parts.append(
            f"{subj} ben allineata alla categoria '{', '.join(profile['labels'])}' "
            f"(score={comp['reasoning_score']:.2f})."
        )

    return dspy.Prediction(
        score=float(comp["score"]),
        feedback=" ".join(feedback_parts),
    )


def make_reasoning_gepa_metric(
    use_llm_judge: bool = False,
    judge_lm: dspy.BaseLM | None = None,
    neutral_editorial_wording: bool = False,
):
    """Restituisce una metrica `GEPA` configurata per l'eventuale LLM judge e wording editoriale."""
    if not use_llm_judge and not neutral_editorial_wording:
        return greek_infilling_gepa_metric

    def _gepa_metric(
        gold: dspy.Example,
        pred: dspy.Prediction,
        trace: Any = None,
        pred_name: str | None = None,
        pred_trace: Any = None,
    ) -> dspy.Prediction:
        return greek_infilling_gepa_metric(
            gold,
            pred,
            trace=trace,
            pred_name=pred_name,
            pred_trace=pred_trace,
            use_llm_judge=use_llm_judge,
            judge_lm=judge_lm,
            neutral_editorial_wording=neutral_editorial_wording,
        )

    return _gepa_metric


def _clear_predictor_demos(program: dspy.Module) -> None:
    """Garantisce un programma puramente zero-shot azzerando eventuali `demos` residui."""
    for predictor in program.predictors():
        if hasattr(predictor, "demos"):
            predictor.demos = []


def _sanitize_predictor_demos(program: dspy.Module) -> None:
    """
    Rimuove dai `demos` salvati nei predittori qualsiasi campo solo-training estraneo alla
    Signature (`motivation_tags`, `gold_supplement`, `gold_reasoning`, ecc.) per prevenire
    ogni data leakage nei checkpoint JSON serializzati.
    """
    for predictor in program.predictors():
        demos = getattr(predictor, "demos", None)
        if not demos:
            continue
        sig_fields = set(getattr(predictor.signature, "fields", {}).keys())
        if not sig_fields:
            continue
        cleaned_demos: list[dict[str, Any]] = []
        for demo in demos:
            if isinstance(demo, dspy.Example):
                raw_dict = dict(demo.toDict())
            elif isinstance(demo, dict):
                raw_dict = dict(demo)
            else:
                continue
            filtered = {k: v for k, v in raw_dict.items() if k in sig_fields}
            if filtered:
                cleaned_demos.append(filtered)
        predictor.demos = cleaned_demos


def compile_greek_rag_infiller(
    trainset: Sequence[dspy.Example],
    lm: dspy.BaseLM,
    retriever: GreekHybridRetriever | None = None,
    top_k_passages: int = RAG_TOP_K_PASSAGES,
    optimizer_type: Literal["miprov2", "copro", "gepa", "bootstrap"] = "miprov2",
    max_bootstrapped_demos: int = 0,
    max_labeled_demos: int = 0,
    output_path: str | Path | None = None,
    prompt_lm: dspy.BaseLM | None = None,
    mipro_auto: Literal["light", "medium", "heavy"] = "light",
    copro_breadth: int = 6,
    copro_depth: int = 2,
    valset: Sequence[dspy.Example] | None = None,
    teacher: dspy.Module | None = None,
    use_guided_teacher: bool = False,
    use_llm_judge: bool = False,
    judge_lm: dspy.BaseLM | None = None,
    mipro_num_trials: int | None = None,
    mipro_num_candidates: int | None = None,
    prompt_profile: PromptProfile = "default",
    icl_bank: Any | None = None,
    icl_k_demos: int = 0,
    gepa_max_metric_calls: int | None = None,
    gepa_reflection_minibatch_size: int = 3,
    num_threads: int = 1,
    enable_refinement: bool = True,
    metadata_out_path: str | Path | None = None,
    seed: int = 42,
) -> GreekRAGInfiller:
    """
    Compila `GreekRAGInfiller` ottimizzando istruzioni di ragionamento filologico e/o
    esempi few-shot (`miprov2`, `copro`, `gepa`, `bootstrap`) e salva su disco il JSON
    sanitizzato (e l'eventuale sidecar `.meta.json` con metriche, costi e diff istruzioni).
    """
    if not trainset:
        raise ValueError("Il trainset per la compilazione DSPy non può essere vuoto.")

    import json

    resolved_profile = resolve_prompt_profile(prompt_profile)
    eff_icl_k = max(0, int(icl_k_demos)) if icl_bank is not None else 0
    neutral_wording = resolved_profile in ("editorial", "unsteered")

    # Attiva sempre il filtro anti-data-leakage durante la compilazione per impedire che
    # eventuali lacune sintetiche o passi paralleli recuperino la soluzione non mascherata.
    student = GreekRAGInfiller(
        retriever=retriever,
        top_k_passages=top_k_passages,
        enable_refinement=enable_refinement,
        default_exclude_query_overlap=True,
        prompt_profile=resolved_profile,
        icl_bank=icl_bank,
        icl_k_demos=eff_icl_k,
    )
    initial_instructions = str(getattr(student.generate_infill.signature, "instructions", "") or "")

    effective_teacher = teacher
    if (
        effective_teacher is None
        and use_guided_teacher
        and optimizer_type in {"miprov2", "bootstrap"}
    ):
        effective_teacher = GuidedReasoningTeacher.from_examples(
            trainset,
            retriever=retriever,
            top_k_passages=top_k_passages,
            enable_refinement=enable_refinement,
            default_exclude_query_overlap=True,
            prompt_profile=resolved_profile,
        )

    dspy_metric = make_reasoning_dspy_metric(use_llm_judge=use_llm_judge, judge_lm=judge_lm)
    gepa_metric = make_reasoning_gepa_metric(
        use_llm_judge=use_llm_judge,
        judge_lm=judge_lm,
        neutral_editorial_wording=neutral_wording,
    )
    val_list = list(valset) if valset else None

    instruction_lm = prompt_lm or lm
    lm_hist_start = len(getattr(lm, "history", []) or [])
    inst_hist_start = (
        len(getattr(instruction_lm, "history", []) or [])
        if instruction_lm is not lm
        else lm_hist_start
    )

    from models.rag.inference import SafeGreekChatAdapter, _InvocationUsageCollector

    compile_collector = _InvocationUsageCollector()
    with dspy.context(
        lm=lm,
        callbacks=[compile_collector],
        adapter=SafeGreekChatAdapter(compile_collector),
    ):
        if optimizer_type == "miprov2":
            zeroshot_only = (max_bootstrapped_demos == 0 and max_labeled_demos == 0)
            # In DSPy 3.4 `auto` e `num_trials`/`num_candidates` sono mutuamente esclusivi
            use_explicit_budget = (
                mipro_num_trials is not None or mipro_num_candidates is not None
            )
            mipro_init_kwargs: dict[str, Any] = {
                "metric": dspy_metric,
                "prompt_model": instruction_lm,
                "task_model": lm,
                "auto": None if use_explicit_budget else mipro_auto,
                "max_bootstrapped_demos": max_bootstrapped_demos,
                "max_labeled_demos": max_labeled_demos,
                "num_threads": max(1, int(num_threads)),
            }
            if mipro_num_candidates is not None:
                mipro_init_kwargs["num_candidates"] = int(mipro_num_candidates)

            teleprompter = dspy.MIPROv2(**mipro_init_kwargs)
            eval_pool_size = len(val_list) if val_list else len(trainset)
            compile_kwargs: dict[str, Any] = {
                "trainset": list(trainset),
                "max_bootstrapped_demos": max_bootstrapped_demos,
                "max_labeled_demos": max_labeled_demos,
                "minibatch": eval_pool_size >= 35,
                "fewshot_aware_proposer": not zeroshot_only,
            }
            if val_list is not None:
                compile_kwargs["valset"] = val_list
            if effective_teacher is not None:
                compile_kwargs["teacher"] = effective_teacher
            if mipro_num_trials is not None:
                compile_kwargs["num_trials"] = int(mipro_num_trials)

            compiled_program = teleprompter.compile(student, **compile_kwargs)
            if zeroshot_only or eff_icl_k > 0:
                _clear_predictor_demos(compiled_program)
            else:
                _sanitize_predictor_demos(compiled_program)
        elif optimizer_type == "copro":
            teleprompter = dspy.COPRO(
                metric=dspy_metric,
                prompt_model=instruction_lm,
                breadth=copro_breadth,
                depth=copro_depth,
            )
            compiled_program = teleprompter.compile(
                student,
                trainset=list(trainset),
                eval_kwargs={"num_threads": max(1, int(num_threads)), "display_progress": False},
            )
            _clear_predictor_demos(compiled_program)
        elif optimizer_type == "gepa":
            # In DSPy 3.4 `auto` e `max_metric_calls` sono mutuamente esclusivi su GEPA
            gepa_init_kwargs: dict[str, Any] = {
                "metric": gepa_metric,
                "reflection_lm": instruction_lm,
                "reflection_minibatch_size": max(1, int(gepa_reflection_minibatch_size)),
                "num_threads": max(1, int(num_threads)),
                "track_stats": True,
                "add_format_failure_as_feedback": True,
                "seed": int(seed),
            }
            if gepa_max_metric_calls is not None:
                gepa_init_kwargs["auto"] = None
                gepa_init_kwargs["max_metric_calls"] = int(gepa_max_metric_calls)
            else:
                gepa_init_kwargs["auto"] = mipro_auto

            teleprompter = dspy.GEPA(**gepa_init_kwargs)
            gepa_compile_kwargs: dict[str, Any] = {"trainset": list(trainset)}
            gepa_sig = inspect.signature(teleprompter.compile)
            accepts_valset = (
                "valset" in gepa_sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in gepa_sig.parameters.values())
            )
            if val_list is not None and accepts_valset:
                gepa_compile_kwargs["valset"] = val_list
            compiled_program = teleprompter.compile(student, **gepa_compile_kwargs)
            _clear_predictor_demos(compiled_program)
        else:
            boot_demos = max_bootstrapped_demos if max_bootstrapped_demos > 0 else 3
            label_demos = max_labeled_demos if max_labeled_demos > 0 else 3
            teleprompter = dspy.BootstrapFewShot(
                metric=dspy_metric,
                max_bootstrapped_demos=boot_demos,
                max_labeled_demos=label_demos,
                max_rounds=1,
            )
            boot_kwargs: dict[str, Any] = {"trainset": list(trainset)}
            if effective_teacher is not None:
                boot_kwargs["teacher"] = effective_teacher
            compiled_program = teleprompter.compile(student, **boot_kwargs)
            if eff_icl_k > 0:
                _clear_predictor_demos(compiled_program)
            else:
                _sanitize_predictor_demos(compiled_program)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        compiled_program.save(str(out))

        # Calcola costi cumulati dalle entry aggiunte a `history` durante la compilazione
        def _sum_history_usage(target_lm: dspy.BaseLM, start_idx: int) -> dict[str, Any]:
            hist = list(getattr(target_lm, "history", []) or [])[start_idx:]
            calls = len(hist)
            cost_usd = 0.0
            in_tok = 0
            out_tok = 0
            for item in hist:
                if not isinstance(item, dict):
                    continue
                if item.get("cost") is not None:
                    try:
                        cost_usd += float(item["cost"])
                    except (TypeError, ValueError):
                        pass
                usage = item.get("usage") or {}
                if isinstance(usage, dict):
                    in_tok += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                    out_tok += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            return {
                "calls": calls,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": round(cost_usd, 6),
            }

        lm_usage = _sum_history_usage(lm, lm_hist_start)
        inst_usage = (
            _sum_history_usage(instruction_lm, inst_hist_start)
            if instruction_lm is not lm
            else {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        )
        collector_summary = compile_collector.summary()
        if int(collector_summary.get("lm_calls", 0) or 0) > 0 and float(
            collector_summary.get("cost_usd", 0.0) or 0.0
        ) > 0.0:
            total_compile_cost = round(float(collector_summary["cost_usd"]), 6)
        else:
            total_compile_cost = round(
                float(lm_usage["cost_usd"]) + float(inst_usage["cost_usd"]), 6
            )
        optimized_instructions = str(
            getattr(compiled_program.generate_infill.signature, "instructions", "") or ""
        )
        detailed_res = getattr(compiled_program, "detailed_results", None)
        gepa_stats: dict[str, Any] | None = None
        if detailed_res is not None:
            subscores = list(getattr(detailed_res, "val_aggregate_subscores", []) or [])
            best_idx = getattr(detailed_res, "best_idx", None)
            gepa_stats = {
                "best_idx": best_idx,
                "best_val_score": (
                    round(float(subscores[best_idx]), 6)
                    if isinstance(best_idx, int) and 0 <= best_idx < len(subscores)
                    else (round(max(float(s) for s in subscores), 6) if subscores else None)
                ),
                "val_aggregate_subscores": [round(float(s), 6) for s in subscores],
                "total_metric_calls": getattr(detailed_res, "total_metric_calls", None),
                "num_full_val_evals": getattr(detailed_res, "num_full_val_evals", None),
            }

        meta_path = (
            Path(metadata_out_path)
            if metadata_out_path is not None
            else out.with_suffix(".meta.json")
        )
        meta_payload = {
            "optimizer_type": optimizer_type,
            "prompt_profile": resolved_profile,
            "icl_k_demos": eff_icl_k,
            "icl_encoder": getattr(icl_bank, "encoder_descriptor", None) if icl_bank is not None else None,
            "num_train": len(trainset),
            "num_val": len(val_list or []),
            "gepa_max_metric_calls": gepa_max_metric_calls,
            "mipro_auto": mipro_auto,
            "initial_instructions": initial_instructions,
            "optimized_instructions": optimized_instructions,
            "instructions_changed": optimized_instructions.strip() != initial_instructions.strip(),
            "gepa_results": gepa_stats,
            "lm_usage": lm_usage,
            "instruction_lm_usage": inst_usage,
            "collector_usage": collector_summary,
            "total_cost_usd": total_compile_cost,
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return compiled_program


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compilazione e ottimizzazione del modulo DSPy GreekRAGInfiller."
    )
    parser.add_argument(
        "--lm",
        type=str,
        default=RAG_DEFAULT_LM,
        help=f"Modello LLM Hugging Face da ottimizzare (default: {RAG_DEFAULT_LM})",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=RAG_DEFAULT_BACKEND,
        choices=["auto", "hf_api", "local", "openai_compatible", "cloud_api"],
        help="Backend di inferenza per l'LLM",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        choices=["none", "low", "medium", "high"],
        help="Livello opzionale di reasoning/thinking per modelli cloud di frontiera",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Numero massimo di token generati dall'LLM",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="miprov2",
        choices=["miprov2", "copro", "gepa", "bootstrap"],
        help="Teleprompter DSPy da utilizzare (default: 'miprov2'; supporta 'copro', 'gepa', 'bootstrap')",
    )
    parser.add_argument(
        "--max-bootstrapped-demos",
        type=int,
        default=None,
        help=(
            "Numero di demo bootstrapped nel prompt (default: 3 con --rag-test-csv per ICL CoT, "
            "0 in modalità zero-shot P.Herc.+TLG)"
        ),
    )
    parser.add_argument(
        "--max-labeled-demos",
        type=int,
        default=None,
        help=(
            "Numero di demo etichettate nel prompt (default: 2 con --rag-test-csv per ICL CoT, "
            "0 in modalità zero-shot P.Herc.+TLG)"
        ),
    )
    parser.add_argument(
        "--max-train-cases",
        type=int,
        default=None,
        help="Numero massimo di casi di training da usare per la compilazione (default: tutti i train del split su --rag-test-csv, 40 altrimenti)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Percorso file JSON dove salvare il programma DSPy compilato",
    )
    parser.add_argument(
        "--rag-test-csv",
        type=str,
        default=None,
        help="Percorso a rag-test-dataset.csv per ottimizzazione ICL + steering su categorie di ragionamento",
    )
    parser.add_argument(
        "--split-manifest",
        type=str,
        default="eval/results/manifests/rag_test_split_500.json",
        help="Percorso al manifest JSON dello split train/test disgiunto (creato se assente)",
    )
    parser.add_argument(
        "--difficulties",
        type=str,
        default=None,
        help="Livelli di difficoltà ammessi nel trainset separati da virgola (es. '1,2')",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.25,
        help="Quota (0.0-1.0) di training per lo split stratificato di --rag-test-csv (default: 0.25)",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=None,
        help="Numero esatto opzionale di casi di training (sovrascrive --train-ratio)",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=None,
        help="Numero esatto opzionale di casi di test campionati dal complemento del train",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.25,
        help="Quota interna del train da riservare come valset per MIPROv2/GEPA (default: 0.25)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed deterministico per lo split train/test/val (default: 42)",
    )
    parser.add_argument(
        "--gap-len-mode",
        type=str,
        default="dots_adaptive",
        choices=["dots_adaptive", "dots_strict", "gold_oracle"],
        help="Strategia vincolo lunghezza lacuna in compilazione su --rag-test-csv (default: dots_adaptive)",
    )
    parser.add_argument(
        "--no-tlg-categories",
        action="store_true",
        help="Disattiva l'invio delle categorie TLG (<cla>) durante la compilazione su --rag-test-csv",
    )
    parser.add_argument(
        "--mipro-auto",
        type=str,
        default="light",
        choices=["light", "medium", "heavy"],
        help="Livello budget automatico per MIPROv2/GEPA (default: light)",
    )
    parser.add_argument(
        "--no-guided-teacher",
        action="store_true",
        help="Disattiva il teacher solo-training GuidedReasoningTeacher durante il bootstrapping",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Abilita l'LLM-as-a-Judge aggiuntivo nella metrica di allineamento del ragionamento",
    )
    parser.add_argument(
        "--canon-xml",
        type=str,
        default=str(DEFAULT_CANON_XML_PATH),
        help="Percorso al file canon.xml del TLG per mappare i tag <cla> delle opere",
    )
    parser.add_argument(
        "--tlg-ratio",
        type=float,
        default=0.6,
        help="Quota (0.0-1.0) di esempi sintetici TLG stratificati per <cla> nel trainset misto (default: 0.6)",
    )
    parser.add_argument(
        "--herc-default-category",
        type=str,
        default="phil.",
        help="Categoria TLG <cla> di default da associare ai casi P.Herc. (default: 'phil.'; usare 'none' per neutro)",
    )
    parser.add_argument(
        "--neutral-ratio",
        type=float,
        default=0.15,
        help="Quota (0.0-1.0) di esempi senza categoria specificata per mantenere robustezza neutra (default: 0.15)",
    )
    parser.add_argument(
        "--prompt-profile",
        type=str,
        default="default",
        choices=["default", "editorial", "unsteered"],
        help="Profilo Signature di partenza per l'ottimizzazione DSPy (default: 'default'; usare 'unsteered' o 'editorial' su Anthropic)",
    )
    parser.add_argument(
        "--icl-demos",
        type=int,
        default=0,
        help="Numero m di demo k-NN dinamici iniettati durante la compilazione DSPy (0 = disattivato; es. 4 per dynamic k-NN)",
    )
    parser.add_argument(
        "--icl-encoder",
        type=str,
        default="auto",
        choices=["auto", "dense_centered", "dense_raw", "char_3gram"],
        help="Encoder per la selezione k-NN in compilazione (default: auto)",
    )
    parser.add_argument(
        "--gepa-max-metric-calls",
        type=int,
        default=None,
        help="Budget esplicito di chiamate alla metrica per GEPA (sovrascrive --mipro-auto)",
    )
    parser.add_argument(
        "--max-val-cases",
        type=int,
        default=None,
        help="Numero massimo opzionale di casi in inner_val (utile su modelli cloud per contenere il budget GEPA)",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=1,
        help="Numero di thread in compilazione DSPy (default: 1, raccomandato per Anthropic)",
    )
    parser.add_argument(
        "--no-refinement",
        action="store_true",
        help="Disattiva il passo di self-refinement in compilazione per risparmiare chiamate API",
    )
    parser.add_argument(
        "--prompt-lm",
        type=str,
        default=None,
        help="Modello opzionale dedicato alla reflection/proposizione istruzioni (default: stesso di --lm)",
    )
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--cache",
        dest="use_cache",
        action="store_true",
        default=None,
        help="Abilita la cache DSPy durante la compilazione",
    )
    cache_group.add_argument(
        "--no-cache",
        dest="use_cache",
        action="store_false",
        help="Disabilita la cache DSPy durante la compilazione",
    )
    args = parser.parse_args()

    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", args.lm.split("/")[-1]).lower()
    retriever = get_or_build_default_retriever(
        index_dir=RAG_INDEX_DIR,
        embedder_checkpoint=RAG_DEFAULT_EMBEDDER,
    )
    is_frontier = is_frontier_execution(args.lm, args.backend)
    eff_reasoning = resolve_frontier_reasoning_effort(
        checkpoint=args.lm,
        backend=args.backend,
        reasoning_effort=args.reasoning_effort,
    )
    eff_cache = resolve_dspy_cache_enabled(args.use_cache, default=not is_frontier)
    lm_kwargs: dict[str, Any] = {
        "checkpoint": args.lm,
        "backend": args.backend,
        "cache": eff_cache,
    }
    if eff_reasoning is not None:
        lm_kwargs["reasoning_effort"] = eff_reasoning
    if args.max_tokens is not None:
        lm_kwargs["max_tokens"] = args.max_tokens
    elif args.rag_test_csv and not is_frontier:
        lm_kwargs["max_tokens"] = 3072
    lm = build_dspy_lm(**lm_kwargs)

    prompt_lm_obj: dspy.BaseLM | None = None
    if args.prompt_lm:
        p_kwargs: dict[str, Any] = {
            "checkpoint": args.prompt_lm,
            "backend": args.backend,
            "cache": eff_cache,
        }
        p_effort = resolve_frontier_reasoning_effort(args.prompt_lm, args.backend, args.reasoning_effort)
        if p_effort is not None:
            p_kwargs["reasoning_effort"] = p_effort
        prompt_lm_obj = build_dspy_lm(**p_kwargs)

    if args.rag_test_csv:
        boot_demos = (
            0
            if int(args.icl_demos or 0) > 0
            else (3 if args.max_bootstrapped_demos is None else int(args.max_bootstrapped_demos))
        )
        label_demos = (
            0
            if int(args.icl_demos or 0) > 0
            else (2 if args.max_labeled_demos is None else int(args.max_labeled_demos))
        )
        out_path = (
            Path(args.output)
            if args.output
            else (RAG_COMPILED_DIR / f"compiled_rag_icl_{slug}.json")
        )

        manifest_path = Path(args.split_manifest)
        if manifest_path.is_file():
            train_cases, test_cases, split_meta = load_split_manifest(manifest_path)
            print(
                f"[DSPy Optimizer] Caricato split manifest esistente '{manifest_path}' "
                f"(train={len(train_cases)}, test={len(test_cases)})."
            )
        else:
            all_valid, audit_report = load_rag_test_dataset(args.rag_test_csv)
            train_cases, test_cases, split_summary = split_rag_test_dataset(
                all_valid,
                train_ratio=args.train_ratio,
                train_size=args.train_size,
                test_size=args.test_size,
                seed=args.seed,
            )
            save_split_manifest(
                manifest_path,
                train_cases=train_cases,
                test_cases=test_cases,
                split_summary=split_summary,
                audit_report=audit_report,
                csv_path=args.rag_test_csv,
            )
            print(
                f"[DSPy Optimizer] Generato nuovo split stratificato in '{manifest_path}' "
                f"(validi={len(all_valid)}, train={len(train_cases)}, test={len(test_cases)})."
            )

        selected_train = list(train_cases)
        if args.difficulties:
            allowed_diffs = {
                int(d.strip())
                for d in args.difficulties.split(",")
                if d.strip().isdigit()
            }
            if allowed_diffs:
                selected_train = [c for c in selected_train if c.difficulty in allowed_diffs]
                print(
                    f"[DSPy Optimizer] Filtrato trainset su difficoltà {sorted(allowed_diffs)}: "
                    f"{len(selected_train)}/{len(train_cases)} casi."
                )
        if args.max_train_cases is not None and 0 < int(args.max_train_cases) < len(selected_train):
            rng = random.Random(args.seed)
            rng.shuffle(selected_train)
            selected_train = selected_train[: int(args.max_train_cases)]

        inner_train_cases, inner_val_cases = split_train_val_cases_cluster_disjoint(
            selected_train,
            val_ratio=args.val_ratio,
            max_val_cases=args.max_val_cases,
            seed=args.seed,
        )
        icl_bank_obj = None
        if int(args.icl_demos or 0) > 0:
            from models.rag.icl import GreekIclExampleBank

            # Costruisce la banca k-NN solo su `inner_train_cases` per evitare qualsiasi leakage con `inner_val`
            icl_bank_obj = GreekIclExampleBank(
                inner_train_cases,
                retriever=retriever,
                top_k_passages=RAG_TOP_K_PASSAGES,
                gap_len_mode=args.gap_len_mode,
                use_tlg_categories=not args.no_tlg_categories,
                require_gold_reasoning=True,
                encoder_mode=args.icl_encoder,
                neutral_editorial_wording=args.prompt_profile in ("editorial", "unsteered"),
            )

        print("[DSPy Optimizer] Conversione split di training con retrieval controllato (anti-leakage)...")
        trainset = rag_test_cases_to_dspy_examples(
            inner_train_cases,
            retriever=retriever,
            top_k_passages=RAG_TOP_K_PASSAGES,
            gap_len_mode=args.gap_len_mode,
            use_tlg_categories=not args.no_tlg_categories,
        )
        valset = (
            rag_test_cases_to_dspy_examples(
                inner_val_cases,
                retriever=retriever,
                top_k_passages=RAG_TOP_K_PASSAGES,
                gap_len_mode=args.gap_len_mode,
                use_tlg_categories=not args.no_tlg_categories,
            )
            if inner_val_cases
            else []
        )

        mot_dist = Counter(
            tag
            for ex in (trainset + valset)
            for tag in (getattr(ex, "motivation_tags", None) or [])
        )
        print(
            f"[DSPy Optimizer] Avvio compilazione ({args.optimizer}, profile={args.prompt_profile}, "
            f"auto={args.mipro_auto}, gepa_max_calls={args.gepa_max_metric_calls}, "
            f"inner_train={len(trainset)}, inner_val={len(valset)}, "
            f"dynamic_knn={int(args.icl_demos or 0)}, bootstrapped_demos={boot_demos}, labeled_demos={label_demos}, "
            f"guided_teacher={not args.no_guided_teacher}, llm_judge={args.llm_judge}) "
            f"per '{args.lm}' (tag_ragionamento={dict(mot_dist)})."
        )
        compile_greek_rag_infiller(
            trainset=trainset,
            valset=valset or None,
            lm=lm,
            prompt_lm=prompt_lm_obj,
            retriever=retriever,
            optimizer_type=args.optimizer,
            max_bootstrapped_demos=boot_demos,
            max_labeled_demos=label_demos,
            output_path=out_path,
            mipro_auto=args.mipro_auto,
            use_guided_teacher=not args.no_guided_teacher,
            use_llm_judge=args.llm_judge,
            prompt_profile=args.prompt_profile,
            icl_bank=icl_bank_obj,
            icl_k_demos=int(args.icl_demos or 0),
            gepa_max_metric_calls=args.gepa_max_metric_calls,
            num_threads=args.num_threads,
            enable_refinement=not args.no_refinement,
            seed=args.seed,
        )
        print(f"[DSPy Optimizer] Programma compilato salvato in '{out_path}'.")
        print(
            "[DSPy Optimizer] Comando pronto per valutare Baseline vs Compiled sul Test split:\n"
            f"  uv run --no-sync python -m models.rag.evaluation "
            f"--rag-test-csv {args.rag_test_csv} --split-manifest {manifest_path} "
            f"--eval-split test --skip-no-rag --models {args.lm} "
            f"--compiled-map {args.lm}={out_path} --backend {args.backend} --no-fallback"
        )
        return

    boot_demos = 0 if args.max_bootstrapped_demos is None else int(args.max_bootstrapped_demos)
    label_demos = 0 if args.max_labeled_demos is None else int(args.max_labeled_demos)
    max_train = 40 if args.max_train_cases is None else int(args.max_train_cases)
    out_path = Path(args.output) if args.output else (RAG_COMPILED_DIR / f"compiled_rag_{slug}.json")

    print("[DSPy Optimizer] Caricamento casi di sviluppo P.Herc. e corpora TLG...")
    _, dev_abs = split_abs_herc_dev(load_abs(budget=25), test_size=0.2)
    herc_cases = build_dev_set(dev_abs, min_gap_length=1, max_gap_length=6)
    herc_cats = (
        None
        if str(args.herc_default_category).strip().lower() in {"", "none", "null"}
        else args.herc_default_category
    )
    mixed_cases = build_mixed_optimization_cases(
        herc_cases=herc_cases,
        max_total_cases=max_train,
        tlg_ratio=args.tlg_ratio,
        herc_default_categories=herc_cats,
        neutral_ratio=args.neutral_ratio,
        canon_xml_path=args.canon_xml,
    )
    trainset = dev_cases_to_dspy_examples(mixed_cases)
    cat_dist = Counter(
        (ex.text_category or "<neutra>") for ex in trainset
    )
    rc_dist = Counter(
        rc
        for ex in trainset
        for rc in get_reasoning_profile(ex.text_category or None)["reasoning_categories"]
    )
    print(
        f"[DSPy Optimizer] Preparati {len(trainset)} esempi DSPy "
        f"(categorie={dict(cat_dist.most_common(10))}, "
        f"assi_ragionamento={dict(rc_dist)})."
    )

    print(
        f"[DSPy Optimizer] Avvio compilazione ({args.optimizer}, "
        f"bootstrapped_demos={boot_demos}, "
        f"labeled_demos={label_demos}) per '{args.lm}'..."
    )
    compile_greek_rag_infiller(
        trainset=trainset,
        lm=lm,
        retriever=retriever,
        optimizer_type=args.optimizer,
        max_bootstrapped_demos=boot_demos,
        max_labeled_demos=label_demos,
        output_path=out_path,
        mipro_auto=args.mipro_auto,
    )
    print(f"[DSPy Optimizer] Programma compilato salvato in '{out_path}'.")


if __name__ == "__main__":
    main()
