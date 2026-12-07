"""
Loader, audit di qualità e campionamento stratificato deterministico per `rag-test-dataset.csv`.

Gestisce le peculiarità del dataset papirologico:
- Notazione delle lacune `*...*`, `*<testo>*` e `..` convertite nel formato standard `[...]`.
- Disambiguazione di eventuali contesti multi-lacuna (es. `gs-0078`).
- Pulizia di parentesi quadre editoriali residue nel contesto e normalizzazione di omoglifi latini nel gold.
- Rilevamento automatico e quarantena delle righe con incongruenze in `Supplemento Caretteri`
  o prive di gold canonico, con stampa della tabella riepilogativa per la revisione.
- Estrazione di metadati (`Difficoltà`, papiro, categorie TLG `<cla>`, alternative plausibili,
  tag di motivazione, tolleranza spaziale, CoT e luoghi paralleli gold).
- Campionamento stratificato riproducibile (es. 250 casi con tutti i casi validi di Difficoltà 3
  e ripartizione equa su Difficoltà 1 e 2) con salvataggio/caricamento di un manifest JSON fisso.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd

from backend.core import UNK_TOKEN
from backend.core.preprocess import normalize_greek, strip_diacritics
from models.rag.modules import _greek_char_len, extract_lacuna_metadata

# Mappa sicura degli omoglifi latini che possono comparire per refuso di tastiera nel gold/contesto greco
_LATIN_HOMOGLYPH_MAP = str.maketrans(
    {
        "i": "ι",
        "I": "Ι",
        "o": "ο",
        "O": "Ο",
        "a": "α",
        "A": "Α",
        "e": "ε",
        "E": "Ε",
        "p": "ρ",
        "P": "Ρ",
        "c": "σ",
        "C": "Σ",
        "v": "ν",
        "k": "κ",
        "K": "Κ",
        "t": "τ",
        "T": "Τ",
        "x": "χ",
        "X": "Χ",
        "y": "υ",
        "Y": "Υ",
        "u": "υ",
        "M": "Μ",
        "B": "Β",
        "H": "Η",
        "N": "Ν",
        "Z": "Ζ",
    }
)
_HOMOGLYPH_LATIN_CHARS = frozenset("iIoOaAeEpPcCvkKtTxXyYuMBHNZ")
_GREEK_CHAR_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")

# Associazione canonica tra papiro ercolanese e categorie letterarie TLG (<cla>)
PAPYRUS_TO_TLG_CATEGORIES: dict[str, list[str]] = {
    "PHerc. 1032": ["phil."],
    "PHerc. 1020": ["phil."],
    "PHerc. 1004": ["phil.", "rhet."],
    "PHerc. 1018": ["phil.", "biogr."],
    "PHerc. 1021": ["phil.", "biogr."],
    "PHerc. 164": ["phil.", "biogr."],
    "PHerc. 1506": ["phil.", "rhet."],
    "PHerc. 1390": ["phil."],
    "PHerc. 1014": ["phil.", "mus."],
}

_STAR_ANY_RE = re.compile(r"\*([^*]+)\*")
_STAR_DOTS_RE = re.compile(r"\*(\.+)\*")
_PHERC_RE = re.compile(r"P\.?\s*Herc\.?\s*(\d+)", re.IGNORECASE)


def _norm_cmp(text: str) -> str:
    """Normalizzazione compatta (solo lettere greche base, senza diacritici, spazi o punteggiatura)."""
    norm = normalize_greek(text or "", case_folding="fold", strip_diacritics_flag=True)
    return re.sub(r"[\W\d_]+", "", norm).strip()


def _fix_latin_homoglyphs(text: str) -> tuple[str, bool]:
    """Converte eventuali omoglifi latini isolati in lettere greche corrispondenti."""
    if not text or not re.search(r"[A-Za-z]", text):
        return text, False
    fixed = text.translate(_LATIN_HOMOGLYPH_MAP)
    return fixed, fixed != text


def _fix_latin_homoglyphs_in_greek_text(text: str) -> tuple[str, bool]:
    """
    Sanifica gli omoglifi latini nei frammenti testuali e nelle parole ricostruite greche,
    preservando rigorosamente i token di controllo `<UNK>` / `UNK` ed eventuali sigle editoriali non greche.
    """
    if not text or not re.search(r"[A-Za-z]", text):
        return text, False

    parts = re.split(r"(\s+)", text)
    changed = False
    out_parts: list[str] = []
    for part in parts:
        if not part or part.isspace():
            out_parts.append(part)
            continue
        # Preserva intatto il marcatore di lacuna sconosciuta `<UNK>` / `UNK`
        if "UNK" in part.upper() and not _GREEK_CHAR_RE.search(part):
            out_parts.append(part)
            continue
        latin_letters = re.findall(r"[A-Za-z]", part)
        if not latin_letters:
            out_parts.append(part)
            continue
        # Converte se il token è misto greco+latino oppure se tutte le lettere latine sono omoglifi noti
        if _GREEK_CHAR_RE.search(part) or all(ch in _HOMOGLYPH_LATIN_CHARS for ch in latin_letters):
            fixed = part.translate(_LATIN_HOMOGLYPH_MAP)
            if fixed != part:
                changed = True
            out_parts.append(fixed)
        else:
            out_parts.append(part)
    return "".join(out_parts), changed


def _normalize_provenance(raw_prov: str) -> tuple[str, str, list[str]]:
    """Estrae `(papyrus_norm, location, text_categories)` dal campo `Provenienza`."""
    prov = re.sub(r"\s+", " ", (raw_prov or "")).strip()
    if not prov:
        return "PHerc.", "", []
    match = _PHERC_RE.search(prov)
    if not match:
        return prov, prov, []
    papyrus = f"PHerc. {match.group(1)}"
    # Rimuove il riferimento `PHerc. <n>` per isolare la colonna/frammento come `location`
    loc = _PHERC_RE.sub("", prov).strip(" ,;:-")
    cats = list(PAPYRUS_TO_TLG_CATEGORIES.get(papyrus, ["phil."]))
    return papyrus, loc, cats


def _infer_char_tolerance_hint(space_note: str) -> int:
    """Restituisce 1 se `Spazio in Lacuna` esprime incertezza/frazioni, 0 altrimenti."""
    low = (space_note or "").strip().lower()
    if not low:
        return 0
    uncertainty_markers = ("mezzo", "mezza", "/", "circa", " o ", "-")
    return 1 if any(m in low for m in uncertainty_markers) else 0


def _normalize_motivation_tags(raw_motivation: str) -> list[str]:
    """Normalizza i tag di motivazione filologica in etichette canoniche."""
    low = (raw_motivation or "").strip().lower()
    if not low:
        return []
    tags: list[str] = []
    checks = (
        ("spazio", ("spazio",)),
        ("grammatica", ("grammatic",)),
        ("sintassi", ("sintatt", "sintass")),
        ("paleografia", ("paleograf",)),
        ("attestazioni", ("attestaz", "parallel")),
        ("contesto", ("contest", "macro")),
    )
    for canonical, needles in checks:
        if any(n in low for n in needles):
            tags.append(canonical)
    return tags


def _classify_gap_policy(context_with_gap: str) -> str:
    """Classifica la lacuna target in `'word'`, `'suffix'` o `'default'`."""
    try:
        meta = extract_lacuna_metadata(context_with_gap)
    except Exception:
        return "default"
    if not meta["is_partial_word"]:
        return "word"
    if meta["word_prefix"] and not meta["word_suffix"]:
        return "suffix"
    return "default"


def _clean_editorial_brackets(text: str) -> tuple[str, bool]:
    """Rimuove parentesi quadre residue non appartenenti alla lacuna target (es. `Πλά[τ]ων`)."""
    cleaned = text.replace("[", "").replace("]", "")
    return cleaned, cleaned != text


def _disambiguate_and_mask_fragment(
    raw_frag: str,
    gold_c: str,
    gold_w: str,
) -> tuple[str, int, list[str]]:
    """
    Converte il frammento testuale da notazione `*...*` / `*<testo>*` / `..` a `[...]`,
    gestendo eventuali contesti multi-lacuna e ripulendo parentesi quadre residue.
    """
    flags: list[str] = []
    frag = re.sub(r"\s+", " ", (raw_frag or "").replace("\r\n", " ").replace("\n", " ")).strip()
    frag, had_brackets = _clean_editorial_brackets(frag)
    if had_brackets:
        flags.append("editorial_brackets_cleaned")

    star_matches = list(_STAR_ANY_RE.finditer(frag))
    if len(star_matches) == 1:
        m = star_matches[0]
        inner = m.group(1)
        if re.fullmatch(r"\.+", inner):
            n_dots = len(inner)
        else:
            # Caso in cui il gold è stato inserito inline fra asterischi (es. `*α ἕπεται*`)
            n_dots = max(1, _greek_char_len(inner))
            flags.append("inline_gold_masked")
        masked = frag[: m.start()] + "[" + ("." * n_dots) + "]" + frag[m.end() :]
        return masked, n_dots, flags

    if len(star_matches) > 1:
        # Disambigua quale lacuna corrisponde al gold confrontando con `Supplemento Parole` e lunghezza
        gold_w_norm = _norm_cmp(gold_w)
        gold_c_norm = _norm_cmp(gold_c)
        best_idx = 0
        best_score = -1.0
        for idx, m in enumerate(star_matches):
            n_dots = len(m.group(1)) if re.fullmatch(r"\.+", m.group(1)) else _greek_char_len(m.group(1))
            cand_text = frag[: m.start()] + gold_c + frag[m.end() :]
            cand_norm = _norm_cmp(cand_text)
            score = 0.0
            if gold_w_norm and gold_w_norm in cand_norm:
                score += 10.0
            if n_dots == len(gold_c_norm):
                score += 2.0
            if score > best_score:
                best_score = score
                best_idx = idx

        parts: list[str] = []
        cursor = 0
        target_dots = 1
        for idx, m in enumerate(star_matches):
            parts.append(frag[cursor : m.start()])
            if idx == best_idx:
                inner = m.group(1)
                target_dots = len(inner) if re.fullmatch(r"\.+", inner) else max(1, _greek_char_len(inner))
                parts.append("[" + ("." * target_dots) + "]")
            else:
                parts.append(f" {UNK_TOKEN} ")
            cursor = m.end()
        parts.append(frag[cursor:])
        masked = re.sub(r"\s+", " ", "".join(parts)).strip()
        flags.append("multi_lacuna_disambiguated")
        return masked, target_dots, flags

    # Nessuna coppia di asterischi: cerca gruppi di almeno 2 punti (es. `gs-0017`: `ἀ..`)
    bare_match = re.search(r"\.{2,}", frag)
    if bare_match:
        n_dots = len(bare_match.group(0))
        masked = frag[: bare_match.start()] + "[" + ("." * n_dots) + "]" + frag[bare_match.end() :]
        flags.append("bare_dots_converted")
        return masked, n_dots, flags

    return frag, 0, flags


def _extract_alternatives(
    raw_alt: str,
    word_prefix: str,
    word_suffix: str,
    gold_norms: set[str],
) -> list[str]:
    """
    Estrae i supplementi normalizzati da `Integrazioni plausibili alternative`.
    Se un'alternativa è scritta come parola intera comprensiva di `word_prefix`/`word_suffix`,
    rimuove gli affissi per renderla confrontabile con i supplementi predetti dai modelli.
    """
    if not raw_alt or not isinstance(raw_alt, str):
        return []

    raw_alt_fixed, _ = _fix_latin_homoglyphs(raw_alt.strip())
    # Se contiene una frase esplicativa in italiano (es. `gs-0197`), isola i token greci iniziali
    chunks = re.split(r"[,;/\n]+", raw_alt_fixed)
    pref_norm = _norm_cmp(word_prefix)
    suff_norm = _norm_cmp(word_suffix)

    results: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        # Scarta porzioni esplicative in italiano lasciando solo eventuali parole greche iniziali
        cleaned_chunk = re.sub(r"\([^)]*\)", " ", chunk).strip()
        greek_tokens: list[str] = []
        for tok in cleaned_chunk.split():
            if re.search(r"[a-zA-Z0-9]", tok):
                break
            t_clean = re.sub(r"[.,;:!?'\"()\[\]{}|—_`~«»<>\\/*+&^%$#@=0-9\-]", "", tok).strip()
            if t_clean and any(c.isalpha() for c in t_clean):
                greek_tokens.append(t_clean)
            elif greek_tokens:
                break
        if not greek_tokens:
            continue

        cand_norm = _norm_cmp(" ".join(greek_tokens))
        if not cand_norm:
            continue

        # Se l'alternativa include gli affissi della parola lacunosa, rimuovili
        if pref_norm and cand_norm.startswith(pref_norm) and len(cand_norm) > len(pref_norm):
            cand_norm = cand_norm[len(pref_norm) :]
        if suff_norm and cand_norm.endswith(suff_norm) and len(cand_norm) > len(suff_norm):
            cand_norm = cand_norm[: -len(suff_norm)]

        if cand_norm and cand_norm not in gold_norms and cand_norm not in seen:
            seen.add(cand_norm)
            results.append(cand_norm)
    return results


def _detect_gold_consistency_issue(
    masked_context: str,
    gold_targets: list[str],
    gold_w: str,
) -> str | None:
    """
    Rileva anomalie reali in `Supplemento Caretteri` confrontando l'inserimento nel contesto
    con `Supplemento Parole` (duplicazioni di bordo o refusi lessicali nel supplemento stesso),
    tollerando semplici refusi di trascrizione presenti solo in `Supplemento Parole`.
    """
    if not gold_targets or not gold_w:
        return None
    # Casi multi-gold con `/` (es. `gs-0021`) sono varianti esplicite già annotate
    if len(gold_targets) > 1:
        return None

    gold_c = gold_targets[0]
    gold_c_norm = _norm_cmp(gold_c)
    gold_w_norm = _norm_cmp(gold_w)
    if not gold_c_norm or not gold_w_norm:
        return None

    try:
        meta = extract_lacuna_metadata(masked_context)
    except Exception:
        return "invalid_lacuna_mask"

    pref_norm = _norm_cmp(meta["word_prefix"])
    suff_norm = _norm_cmp(meta["word_suffix"])
    recon_word_norm = f"{pref_norm}{gold_c_norm}{suff_norm}"

    # 1. Controlla duplicazione di parola intera sul bordo sinistro (es. `gs-0042`: `ἐν` + `εν τωι μυθωι`)
    gap_m = re.search(r"\[(\.+)\]", masked_context)
    if gap_m and not pref_norm and " " in gold_c.strip():
        left_ctx = masked_context[: gap_m.start()].strip()
        left_tok = _norm_cmp(left_ctx.split()[-1]) if left_ctx.split() else ""
        first_gold_tok = _norm_cmp(gold_c.strip().split()[0])
        if (
            len(left_tok) >= 2
            and first_gold_tok == left_tok
            and not gold_w_norm.startswith(left_tok)
        ):
            return f"left_context_duplication ({left_tok} + {gold_c})"

    # 2. Controlla duplicazione di carattere/sillaba al confine intra-parola (es. `gs-0025`, `gs-0111`, `gs-0148`, `gs-0167`)
    # Se `prefix + gold_c + suffix` ha un carattere ripetuto al confine rispetto a `gold_w` (es. `σκεεψιν` vs `σκεψιν`)
    if pref_norm and gold_c_norm.startswith(pref_norm[-1]):
        dedup_pref = f"{pref_norm}{gold_c_norm[1:]}{suff_norm}"
        if SequenceMatcher(None, dedup_pref, gold_w_norm).ratio() > SequenceMatcher(
            None, recon_word_norm, gold_w_norm
        ).ratio() and (
            dedup_pref == gold_w_norm or gold_w_norm in dedup_pref or dedup_pref in gold_w_norm
        ):
            return f"prefix_boundary_duplication ({pref_norm} + {gold_c})"

    if suff_norm and gold_c_norm.endswith(suff_norm[0]):
        dedup_suff = f"{pref_norm}{gold_c_norm[:-1]}{suff_norm}"
        if SequenceMatcher(None, dedup_suff, gold_w_norm).ratio() > SequenceMatcher(
            None, recon_word_norm, gold_w_norm
        ).ratio() and (
            dedup_suff == gold_w_norm or gold_w_norm in dedup_suff or dedup_suff in gold_w_norm
        ):
            return f"suffix_boundary_duplication ({gold_c} + {suff_norm})"

    # 3. Controlla congruenza diretta rispetto agli affissi attesi in `gold_w_norm`
    # (es. `gs-0164` `σ[ι]φια` vs `σοφία`, `gs-0188` `[αρ]αρ` vs `ἀτάρ`, `gs-0293` `περιγεν[εν]θαι` vs `περιγενέσθαι`, `gs-0288` `[ασ]ι` vs `πᾶσι`)
    if pref_norm and suff_norm and gold_w_norm.startswith(pref_norm) and gold_w_norm.endswith(suff_norm):
        expected_mid = gold_w_norm[len(pref_norm) : len(gold_w_norm) - len(suff_norm)]
        if expected_mid != gold_c_norm:
            return f"gold_mismatch_vs_word ({gold_c} vs {gold_w})"
        return None

    if not pref_norm and suff_norm and gold_w_norm.endswith(suff_norm):
        expected_pref = gold_w_norm[: len(gold_w_norm) - len(suff_norm)]
        if expected_pref and expected_pref != gold_c_norm:
            if expected_pref.endswith(gold_c_norm) and len(expected_pref) > len(gold_c_norm):
                return f"missing_prefix_in_gold ({gold_c} vs {gold_w})"
            return f"gold_mismatch_vs_word ({gold_c} vs {gold_w})"
        if expected_pref == gold_c_norm:
            return None

    if pref_norm and not suff_norm and gold_w_norm.startswith(pref_norm):
        expected_suff = gold_w_norm[len(pref_norm) :]
        if expected_suff and not expected_suff.startswith(gold_c_norm):
            return f"gold_mismatch_vs_word ({gold_c} vs {gold_w})"
        if expected_suff.startswith(gold_c_norm):
            return None

    # Se il contesto ricostruito con finestre vicine contiene `gold_w_norm`, allora è coerente
    if gap_m:
        full_recon_norm = _norm_cmp(
            masked_context[: gap_m.start()] + gold_c + masked_context[gap_m.end() :]
        )
        if gold_w_norm in full_recon_norm:
            return None

    if gold_c_norm in gold_w_norm:
        return None

    # Verifica residua se `gold_c_norm` e `gold_w_norm` non hanno sovrapposizione né prefisso/suffisso corrispondente:
    # es. `gs-0081`: `prefix="επαγω"`, `gold_c="ξεργαζω"`, `gold_w="επαγωγασ"`
    if pref_norm and len(pref_norm) >= 3 and gold_w_norm.startswith(pref_norm[:3]) and gold_c_norm not in gold_w_norm:
        return f"gold_mismatch_vs_word ({gold_c} vs {gold_w})"
    if suff_norm and len(suff_norm) >= 3 and gold_w_norm.endswith(suff_norm[-3:]) and gold_c_norm not in gold_w_norm:
        return f"gold_mismatch_vs_word ({gold_c} vs {gold_w})"

    return None


@dataclass
class RagTestCase:
    """Singolo caso papirologico strutturato caricato da `rag-test-dataset.csv`."""

    case_id: str
    row_index: int
    difficulty: int | None
    papyrus: str
    location: str
    text_categories: list[str]
    x: str
    y: list[str]
    alternatives: list[str]
    gold_word: str
    gap_length_dots: int
    gap_length_gold: int
    char_tolerance_hint: int
    gap_type: str
    is_multi_word: bool
    space_note: str
    motivation_tags: list[str]
    paleography_note: str
    gold_reasoning: str
    gold_parallels: str
    macro_context_note: str
    quality_flags: list[str] = field(default_factory=list)
    quarantine_reason: str | None = None

    @property
    def gap_length(self) -> int:
        """Alias compatibile con `DevCase.gap_length`."""
        return self.gap_length_dots

    @property
    def corpus_id(self) -> str:
        """Alias compatibile con `DevCase.corpus_id`."""
        return self.papyrus

    @property
    def file_id(self) -> str:
        """Alias compatibile con `DevCase.file_id`."""
        return f"{self.case_id} | {self.location}" if self.location else self.case_id

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RagTestCase:
        return cls(**data)


def load_rag_test_dataset(
    csv_path: str | Path = "rag-test-dataset.csv",
    include_quarantined: bool = False,
) -> tuple[list[RagTestCase], dict[str, Any]]:
    """
    Carica e valida `rag-test-dataset.csv`, restituendo `(cases, audit_report)`.
    - Le righe vuote sono escluse e contate in `audit_report["skipped_empty"]`.
    - Le anomalie meccaniche (omoglifi latini, `*<testo>*`, `..`, doppia lacuna, parentesi residue,
      ID mancante) vengono sanate automaticamente e registrate in `audit_report["sanitized"]`.
    - Le righe prive di gold canonico o con incongruenze reali in `Supplemento Caretteri` vengono
      poste in quarantena (`audit_report["quarantined"]`) ed escluse di default salvo `include_quarantined=True`.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"File CSV non trovato: '{path}'.")

    df = pd.read_csv(path)
    valid_cases: list[RagTestCase] = []
    quarantined_cases: list[RagTestCase] = []
    quarantined_records: list[dict[str, Any]] = []
    sanitized_records: list[dict[str, Any]] = []
    skipped_empty_ids: list[str] = []
    seen_case_ids: dict[str, int] = {}

    for row_idx, row in df.iterrows():
        raw_id = row.get("ID")
        has_id = pd.notna(raw_id) and str(raw_id).strip() != ""
        base_case_id = str(raw_id).strip() if has_id else f"gs-row-{row_idx + 1}"
        occ = seen_case_ids.get(base_case_id, 0) + 1
        seen_case_ids[base_case_id] = occ
        is_duplicate_id = occ > 1
        case_id = f"{base_case_id}#{occ}" if is_duplicate_id else base_case_id

        raw_frag = row.get("Frammento Testuale")
        frag_str = "" if pd.isna(raw_frag) else str(raw_frag).strip()
        if not frag_str:
            skipped_empty_ids.append(case_id)
            continue

        raw_diff = row.get("Difficoltà")
        difficulty: int | None = int(float(raw_diff)) if pd.notna(raw_diff) else None

        raw_prov = "" if pd.isna(row.get("Provenienza")) else str(row.get("Provenienza"))
        papyrus, location, text_categories = _normalize_provenance(raw_prov)

        raw_gc = row.get("Supplemento Caretteri")
        gold_c_orig = "" if pd.isna(raw_gc) else str(raw_gc).strip()
        raw_gw = row.get("Supplemento Parole")
        gold_w = "" if pd.isna(raw_gw) else str(raw_gw).strip()
        raw_alt = row.get("Integrazioni plausibili alternative")
        alt_str = "" if pd.isna(raw_alt) else str(raw_alt).strip()

        space_note = "" if pd.isna(row.get("Spazio in Lacuna")) else str(row.get("Spazio in Lacuna")).strip()
        # Supporta sia l'intestazione corretta `Fenomeni Paleografici` sia il vecchio refuso `Fenomeno Paleografici`
        raw_paleo = row.get("Fenomeni Paleografici")
        if pd.isna(raw_paleo):
            raw_paleo = row.get("Fenomeno Paleografici")
        paleo_note = "" if pd.isna(raw_paleo) else str(raw_paleo).strip()
        gold_reasoning = "" if pd.isna(row.get("Grammatica e Sintassi")) else str(row.get("Grammatica e Sintassi")).strip()
        gold_parallels = "" if pd.isna(row.get("Attestazione e Luoghi Paralleli")) else str(row.get("Attestazione e Luoghi Paralleli")).strip()
        macro_note = "" if pd.isna(row.get("Confronto con il contesto micro e macro della fonte")) else str(row.get("Confronto con il contesto micro e macro della fonte")).strip()
        raw_motiv = "" if pd.isna(row.get("Motivazione Principale per la scelta")) else str(row.get("Motivazione Principale per la scelta")).strip()

        flags: list[str] = []
        if not has_id:
            flags.append("synthetic_id")
        if is_duplicate_id:
            flags.append("duplicate_id_disambiguated")

        frag_str, fixed_frag_latin = _fix_latin_homoglyphs_in_greek_text(frag_str)
        if fixed_frag_latin:
            flags.append("fragment_latin_homoglyph_fixed")
        gold_w, fixed_gw_latin = _fix_latin_homoglyphs_in_greek_text(gold_w)
        if fixed_gw_latin:
            flags.append("gold_word_latin_homoglyph_fixed")

        # Gestione righe prive di gold canonico
        if not gold_c_orig:
            if difficulty is None and not alt_str:
                q_reason = "missing_gold_and_difficulty"
            elif alt_str:
                q_reason = "open_alternatives_only"
            else:
                q_reason = "empty_gold"
            masked_x, n_dots, mask_flags = _disambiguate_and_mask_fragment(frag_str, "", gold_w)
            flags.extend(mask_flags)
            q_case = RagTestCase(
                case_id=case_id,
                row_index=int(row_idx),
                difficulty=difficulty,
                papyrus=papyrus,
                location=location,
                text_categories=text_categories,
                x=masked_x,
                y=[],
                alternatives=[],
                gold_word=gold_w,
                gap_length_dots=n_dots,
                gap_length_gold=0,
                char_tolerance_hint=_infer_char_tolerance_hint(space_note),
                gap_type=_classify_gap_policy(masked_x),
                is_multi_word=False,
                space_note=space_note,
                motivation_tags=_normalize_motivation_tags(raw_motiv),
                paleography_note=paleo_note,
                gold_reasoning=gold_reasoning,
                gold_parallels=gold_parallels,
                macro_context_note=macro_note,
                quality_flags=flags,
                quarantine_reason=q_reason,
            )
            quarantined_cases.append(q_case)
            quarantined_records.append(
                {
                    "case_id": case_id,
                    "row_index": int(row_idx),
                    "difficulty": difficulty,
                    "papyrus": papyrus,
                    "location": location,
                    "fragment": frag_str,
                    "gold_chars": gold_c_orig,
                    "gold_word": gold_w,
                    "alternatives": alt_str,
                    "reason": q_reason,
                }
            )
            continue

        # Normalizzazione omoglifi latini e gestione eventuale doppio gold con `/`
        gold_c_fixed, fixed_latin = _fix_latin_homoglyphs(gold_c_orig)
        if fixed_latin:
            flags.append("latin_homoglyph_fixed")

        if "/" in gold_c_fixed:
            gold_targets = [p.strip() for p in gold_c_fixed.split("/") if p.strip()]
            flags.append("multi_gold_slash")
        else:
            gold_targets = [gold_c_fixed]

        masked_x, n_dots, mask_flags = _disambiguate_and_mask_fragment(
            frag_str, gold_targets[0], gold_w
        )
        flags.extend(mask_flags)

        try:
            meta = extract_lacuna_metadata(masked_x)
            w_pref = meta["word_prefix"]
            w_suff = meta["word_suffix"]
        except Exception:
            w_pref, w_suff = "", ""

        gold_norms_set = {_norm_cmp(g) for g in gold_targets if _norm_cmp(g)}
        alternatives = _extract_alternatives(alt_str, w_pref, w_suff, gold_norms_set)
        is_multi_word = any(" " in g.strip() for g in gold_targets)
        gap_length_gold = max((_greek_char_len(g) for g in gold_targets), default=n_dots)

        # Verifica congruenza tra `Supplemento Caretteri` e contesto / `Supplemento Parole`
        quarantine_reason = _detect_gold_consistency_issue(masked_x, gold_targets, gold_w)
        if difficulty is None and quarantine_reason is None:
            quarantine_reason = "missing_difficulty"

        case_obj = RagTestCase(
            case_id=case_id,
            row_index=int(row_idx),
            difficulty=difficulty,
            papyrus=papyrus,
            location=location,
            text_categories=text_categories,
            x=masked_x,
            y=gold_targets,
            alternatives=alternatives,
            gold_word=gold_w,
            gap_length_dots=n_dots,
            gap_length_gold=gap_length_gold,
            char_tolerance_hint=_infer_char_tolerance_hint(space_note),
            gap_type=_classify_gap_policy(masked_x),
            is_multi_word=is_multi_word,
            space_note=space_note,
            motivation_tags=_normalize_motivation_tags(raw_motiv),
            paleography_note=paleo_note,
            gold_reasoning=gold_reasoning,
            gold_parallels=gold_parallels,
            macro_context_note=macro_note,
            quality_flags=flags,
            quarantine_reason=quarantine_reason,
        )

        if flags:
            sanitized_records.append(
                {
                    "case_id": case_id,
                    "difficulty": difficulty,
                    "flags": list(flags),
                    "gold_chars_orig": gold_c_orig,
                    "gold_chars_sanitized": " / ".join(gold_targets),
                }
            )

        if quarantine_reason is not None:
            quarantined_cases.append(case_obj)
            quarantined_records.append(
                {
                    "case_id": case_id,
                    "row_index": int(row_idx),
                    "difficulty": difficulty,
                    "papyrus": papyrus,
                    "location": location,
                    "fragment": frag_str,
                    "gold_chars": gold_c_orig,
                    "gold_word": gold_w,
                    "alternatives": alt_str,
                    "reason": quarantine_reason,
                }
            )
            if include_quarantined:
                valid_cases.append(case_obj)
        else:
            valid_cases.append(case_obj)

    audit_report = {
        "source_csv": str(path),
        "total_rows": int(len(df)),
        "skipped_empty_count": len(skipped_empty_ids),
        "skipped_empty_ids": skipped_empty_ids,
        "valid_count": len(valid_cases) if not include_quarantined else len(valid_cases) - len(quarantined_cases),
        "returned_count": len(valid_cases),
        "sanitized_count": len(sanitized_records),
        "sanitized": sanitized_records,
        "quarantined_count": len(quarantined_records),
        "quarantined": quarantined_records,
        "by_difficulty": dict(sorted(Counter(c.difficulty for c in valid_cases).items(), key=lambda x: str(x[0]))),
        "by_papyrus": dict(Counter(c.papyrus for c in valid_cases)),
        "by_gap_type": dict(Counter(c.gap_type for c in valid_cases)),
        "multi_word_count": sum(1 for c in valid_cases if c.is_multi_word),
        "with_alternatives_count": sum(1 for c in valid_cases if c.alternatives),
    }
    return valid_cases, audit_report


def _stratified_sample_by_papyrus(
    pool: list[RagTestCase],
    target_n: int,
    rng: random.Random,
) -> list[RagTestCase]:
    """Campiona `target_n` casi preservando proporzionalmente la distribuzione dei papiri."""
    if target_n <= 0:
        return []
    if len(pool) <= target_n:
        return list(pool)

    by_pap: dict[str, list[RagTestCase]] = defaultdict(list)
    for c in sorted(pool, key=lambda x: x.case_id):
        by_pap[c.papyrus].append(c)

    total = len(pool)
    allocations: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for pap in sorted(by_pap.keys()):
        exact = (len(by_pap[pap]) / total) * target_n
        base = int(exact)
        allocations[pap] = base
        assigned += base
        remainders.append((exact - base, pap))

    # Distribuisce i resti secondo la parte frazionaria più alta (metodo Hamilton)
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _, pap in remainders[: max(0, target_n - assigned)]:
        if allocations[pap] < len(by_pap[pap]):
            allocations[pap] += 1

    sampled: list[RagTestCase] = []
    for pap in sorted(by_pap.keys()):
        group = list(by_pap[pap])
        rng.shuffle(group)
        sampled.extend(group[: allocations[pap]])

    return sorted(sampled, key=lambda c: c.case_id)


def sample_balanced_subset(
    cases: list[RagTestCase],
    target_size: int = 250,
    seed: int = 42,
) -> tuple[list[RagTestCase], dict[str, Any]]:
    """
    Costruisce un subset riproducibile di `target_size` casi uniformemente distribuiti per difficoltà:
    - Se `Difficoltà 3` ha meno di `target_size // 3` casi, li include tutti e ripartisce
      equamente la quota rimanente tra `Difficoltà 1` e `Difficoltà 2` (con stratificazione per papiro).
    """
    if target_size <= 0 or len(cases) <= target_size:
        ordered = sorted(cases, key=lambda c: (c.difficulty or 99, c.case_id))
        summary = {
            "target_size": target_size,
            "actual_size": len(ordered),
            "seed": seed,
            "counts_by_difficulty": dict(Counter(c.difficulty for c in ordered)),
            "counts_by_papyrus": dict(Counter(c.papyrus for c in ordered)),
            "counts_by_gap_type": dict(Counter(c.gap_type for c in ordered)),
            "multi_word_count": sum(1 for c in ordered if c.is_multi_word),
        }
        return ordered, summary

    rng = random.Random(seed)
    by_diff: dict[int, list[RagTestCase]] = {1: [], 2: [], 3: []}
    for c in cases:
        if c.difficulty in by_diff:
            by_diff[c.difficulty].append(c)

    # Prende tutti i casi di Difficoltà 3 fino a esaurimento o quota `target_size // 3`
    d3_pool = sorted(by_diff[3], key=lambda c: c.case_id)
    if len(d3_pool) <= target_size // 3:
        d3_selected = list(d3_pool)
    else:
        d3_selected = _stratified_sample_by_papyrus(d3_pool, target_size // 3, rng)

    remaining = max(0, target_size - len(d3_selected))
    n1 = remaining // 2
    n2 = remaining - n1

    d1_selected = _stratified_sample_by_papyrus(by_diff[1], min(n1, len(by_diff[1])), rng)
    d2_selected = _stratified_sample_by_papyrus(by_diff[2], min(n2, len(by_diff[2])), rng)

    selected = sorted(
        d1_selected + d2_selected + d3_selected,
        key=lambda c: (c.difficulty or 99, c.case_id),
    )

    summary = {
        "target_size": target_size,
        "actual_size": len(selected),
        "seed": seed,
        "counts_by_difficulty": {
            str(d): sum(1 for c in selected if c.difficulty == d) for d in (1, 2, 3)
        },
        "counts_by_papyrus": dict(sorted(Counter(c.papyrus for c in selected).items())),
        "counts_by_gap_type": dict(sorted(Counter(c.gap_type for c in selected).items())),
        "multi_word_count": sum(1 for c in selected if c.is_multi_word),
    }
    return selected, summary


def save_subset_manifest(
    manifest_path: str | Path,
    cases: list[RagTestCase],
    subset_summary: dict[str, Any],
    audit_report: dict[str, Any] | None = None,
) -> Path:
    """Salva su JSON il manifest fisso del subset campionato per garantire confronti identici."""
    out = Path(manifest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "subset_summary": subset_summary,
        "audit_summary": {
            k: audit_report[k]
            for k in (
                "source_csv",
                "total_rows",
                "skipped_empty_count",
                "valid_count",
                "sanitized_count",
                "quarantined_count",
            )
            if audit_report and k in audit_report
        },
        "case_ids": [c.case_id for c in cases],
        "cases": [c.to_dict() for c in cases],
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_subset_manifest(
    manifest_path: str | Path,
) -> tuple[list[RagTestCase], dict[str, Any]]:
    """Ricarica un subset precedentemente salvato dal suo manifest JSON."""
    path = Path(manifest_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = [RagTestCase.from_dict(item) for item in payload.get("cases", [])]
    return cases, payload.get("subset_summary", {})


def _compute_file_sha256(path: Path) -> str:
    """Calcola l'impronta SHA-256 del file CSV sorgente per tracciare la versione dello split."""
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_split_bucket_summary(cases: Sequence[RagTestCase]) -> dict[str, Any]:
    """Costruisce il riepilogo statistico di uno split (`train` o `test`)."""
    motivation_counts = Counter(
        tag for c in cases for tag in (c.motivation_tags or [])
    )
    return {
        "size": len(cases),
        "counts_by_difficulty": {
            str(d): sum(1 for c in cases if c.difficulty == d)
            for d in sorted({c.difficulty for c in cases if c.difficulty is not None})
        },
        "counts_by_papyrus": dict(sorted(Counter(c.papyrus for c in cases).items())),
        "counts_by_gap_type": dict(sorted(Counter(c.gap_type for c in cases).items())),
        "counts_by_motivation": dict(sorted(motivation_counts.items())),
        "multi_word_count": sum(1 for c in cases if c.is_multi_word),
        "with_alternatives_count": sum(1 for c in cases if c.alternatives),
    }


def _allocate_strata_quotas(
    strata: dict[tuple[Any, ...], list[RagTestCase]],
    target_n: int,
    ensure_test_remainder: bool = False,
) -> dict[tuple[Any, ...], int]:
    """
    Ripartisce `target_n` sui gruppi stratificati con il metodo Hamilton dei resti maggiori,
    preservando almeno un elemento per il test set nei gruppi con >= 2 casi quando richiesto.
    """
    total = sum(len(items) for items in strata.values())
    if target_n <= 0 or total == 0:
        return {k: 0 for k in strata}

    max_per_stratum = {
        k: (max(0, len(items) - 1) if ensure_test_remainder and len(items) >= 2 else len(items))
        for k, items in strata.items()
    }
    if sum(max_per_stratum.values()) < target_n:
        max_per_stratum = {k: len(items) for k, items in strata.items()}

    allocations: dict[tuple[Any, ...], int] = {}
    remainders: list[tuple[float, tuple[Any, ...]]] = []
    assigned = 0

    for key in sorted(strata.keys(), key=lambda item: tuple(str(x) for x in item)):
        cap = max_per_stratum[key]
        exact = (len(strata[key]) / total) * target_n
        base = min(cap, int(exact))
        allocations[key] = base
        assigned += base
        remainders.append((exact - base, key))

    remainders.sort(key=lambda item: (-item[0], tuple(str(x) for x in item[1])))
    remaining = max(0, target_n - assigned)
    while remaining > 0:
        progressed = False
        for _, key in remainders:
            if remaining <= 0:
                break
            if allocations[key] < max_per_stratum[key]:
                allocations[key] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    return allocations


def _select_stratum_with_tag_coverage(
    pool: Sequence[RagTestCase],
    quota: int,
    rng: random.Random,
    global_tag_counts: Counter[str],
    train_tag_counts: Counter[str],
) -> list[RagTestCase]:
    """
    Seleziona `quota` casi dallo strato privilegiando la copertura dei tag di ragionamento
    sotto-rappresentati nel train set (mantenendo la casualità deterministica a parità).
    """
    if quota <= 0 or not pool:
        return []
    candidates = list(pool)
    rng.shuffle(candidates)
    if quota >= len(candidates):
        for c in candidates:
            for tag in c.motivation_tags or []:
                train_tag_counts[tag] += 1
        return candidates

    selected: list[RagTestCase] = []
    remaining = list(candidates)
    for _ in range(quota):
        best_idx = 0
        best_score = (-1.0, 0)
        for idx, cand in enumerate(remaining):
            tags = cand.motivation_tags or []
            # Premia i casi con tag rari o non ancora coperti nel train set
            rarity_gain = sum(
                1.0 / (1.0 + train_tag_counts[t]) + 0.25 / max(1, global_tag_counts[t])
                for t in tags
            )
            score = (round(rarity_gain, 9), len(tags))
            if score > best_score:
                best_score = score
                best_idx = idx
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        for tag in chosen.motivation_tags or []:
            train_tag_counts[tag] += 1
    return selected


def has_greek_substring_overlap(
    norm_a: str,
    norm_b: str,
    min_chars: int = 25,
) -> bool:
    """
    Restituisce True se due testi greci compattati (`_norm_cmp`) condividono almeno una
    sottostringa contigua di `min_chars` lettere (rilevamento overlap tra finestre della stessa colonna).
    """
    if not norm_a or not norm_b or min_chars <= 0:
        return False
    if len(norm_a) < min_chars or len(norm_b) < min_chars:
        return False
    shorter, longer = (norm_a, norm_b) if len(norm_a) <= len(norm_b) else (norm_b, norm_a)
    step = 4 if len(shorter) >= min_chars + 4 else 1
    for i in range(0, len(shorter) - min_chars + 1, step):
        if shorter[i : i + min_chars] in longer:
            return True
    # Verifica anche l'ultima finestra terminale in caso `step > 1` non la copra esattamente
    return shorter[-min_chars:] in longer


def build_case_context_clusters(
    cases: Sequence[RagTestCase],
    min_shared_chars: int = 25,
) -> list[list[RagTestCase]]:
    """
    Raggruppa via Union-Find i casi appartenenti alla stessa colonna `(papyrus, location)`
    o a finestre testuali sovrapposte (>= `min_shared_chars` lettere greche contigue sul medesimo papiro).
    """
    ordered = sorted(cases, key=lambda c: (c.papyrus, c.location, c.difficulty or 99, c.case_id))
    n = len(ordered)
    if n == 0:
        return []

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    # 1. Raggruppamento diretto per `(papyrus, location)` non vuoto
    by_loc: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, c in enumerate(ordered):
        loc_clean = (c.location or "").strip()
        if loc_clean:
            by_loc[(c.papyrus, loc_clean)].append(idx)
    for idxs in by_loc.values():
        for j in idxs[1:]:
            _union(idxs[0], j)

    # 2. Raggruppamento per sovrapposizione di sottostringhe greche anche cross-papiro
    # (rotoli diversi possono conservare copie parallele della stessa opera, es. PHerc. 1021 e PHerc. 164)
    norms = [_norm_cmp(c.x) for c in ordered]
    for ia in range(n):
        for ib in range(ia + 1, n):
            if _find(ia) == _find(ib):
                continue
            if has_greek_substring_overlap(norms[ia], norms[ib], min_chars=min_shared_chars):
                _union(ia, ib)

    groups: dict[int, list[RagTestCase]] = defaultdict(list)
    for idx, c in enumerate(ordered):
        groups[_find(idx)].append(c)

    clusters = [
        sorted(grp, key=lambda c: (c.difficulty or 99, c.case_id))
        for grp in groups.values()
    ]
    clusters.sort(key=lambda grp: (grp[0].papyrus, grp[0].location, grp[0].case_id))
    return clusters


def _select_clusters_for_papyrus(
    pap_clusters: Sequence[list[RagTestCase]],
    target_cases: int,
    rng: random.Random,
    global_tag_counts: Counter[str],
    train_tag_counts: Counter[str],
    diff_global_ratios: dict[int, float],
    train_diff_counts: Counter[int],
) -> list[list[RagTestCase]]:
    """
    Seleziona greedy un sottoinsieme di cluster interi (preservando almeno 1 cluster per il test)
    che avvicina `target_cases`, bilancia la distribuzione di difficoltà e massimizza la
    copertura dei tag di ragionamento rari nello split train.
    """
    pool = list(pap_clusters)
    rng.shuffle(pool)
    if len(pool) <= 1 or target_cases <= 0:
        return []

    # Ordina i candidati lasciando sempre almeno il cluster più piccolo/ultimo al test set
    selected: list[list[RagTestCase]] = []
    remaining = list(pool)
    current_train_n = 0

    while len(remaining) > 1 and current_train_n < target_cases:
        best_idx = -1
        best_score = -1e9
        for idx, cl in enumerate(remaining):
            cl_n = len(cl)
            # Evita di sforare eccessivamente la quota se abbiamo già almeno un cluster in questo papiro
            new_n = current_train_n + cl_n
            if selected and new_n > target_cases + max(3, cl_n // 2):
                continue

            # Guadagno su rarità tag di ragionamento + bilanciamento difficoltà
            cl_tags = {tag for c in cl for tag in (c.motivation_tags or [])}
            rarity_gain = sum(
                1.0 / (1.0 + train_tag_counts[t]) + 0.25 / max(1, global_tag_counts[t])
                for t in cl_tags
            )
            diff_bonus = 0.0
            total_tr_so_far = sum(train_diff_counts.values()) + cl_n
            for d_val in (1, 2, 3):
                c_d = sum(1 for c in cl if c.difficulty == d_val)
                if c_d and diff_global_ratios.get(d_val, 0.0) > 0:
                    exp_d = diff_global_ratios[d_val] * total_tr_so_far
                    diff_bonus -= abs((train_diff_counts[d_val] + c_d) - exp_d) * 0.15

            fit_penalty = abs(target_cases - new_n) * 0.08
            score = rarity_gain + diff_bonus - fit_penalty
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx < 0:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        current_train_n += len(chosen)
        for c in chosen:
            for tag in c.motivation_tags or []:
                train_tag_counts[tag] += 1
            if c.difficulty in (1, 2, 3):
                train_diff_counts[int(c.difficulty)] += 1

        if current_train_n >= target_cases:
            break

    return selected


def _audit_split_leakage(
    train_cases: Sequence[RagTestCase],
    test_cases: Sequence[RagTestCase],
    min_shared_chars: int = 25,
) -> tuple[int, int]:
    """Verifica l'eventuale condivisione di `(papyrus, location)` o sottostringhe greche (anche cross-papiro) fra train e test."""
    train_locs = {(c.papyrus, c.location) for c in train_cases if (c.location or "").strip()}
    shared_locs = sum(
        1 for c in test_cases if (c.location or "").strip() and (c.papyrus, c.location) in train_locs
    )
    train_norms = [_norm_cmp(c.x) for c in train_cases]
    leak_sub = 0
    for te in test_cases:
        te_norm = _norm_cmp(te.x)
        if any(
            has_greek_substring_overlap(te_norm, tr_norm, min_chars=min_shared_chars)
            for tr_norm in train_norms
        ):
            leak_sub += 1
    return shared_locs, leak_sub


def split_rag_test_dataset(
    cases: Sequence[RagTestCase],
    train_ratio: float = 0.25,
    train_size: int | None = None,
    test_size: int | None = None,
    seed: int = 42,
    group_disjoint: bool = True,
    min_shared_chars: int = 25,
    test_stratification: Literal["proportional", "balanced_difficulty"] = "proportional",
) -> tuple[list[RagTestCase], list[RagTestCase], dict[str, Any]]:
    """
    Divide deterministicamente `cases` in `(train_cases, test_cases, split_summary)`:
    - Con `group_disjoint=True` (default), raggruppa prima i casi per colonna/finestra
      testuale (`build_case_context_clusters`) così che nessuna colonna o sottostringa greca
      (`>= min_shared_chars`, anche cross-papiro) sia condivisa fra `train` (ICL/Dev) e `test`.
    - Con `group_disjoint=False` (o se esiste un solo cluster), effettua lo split stratificato
      a livello di singola riga `(difficoltà, papiro)` massimizzando la copertura dei tag.
    - Quando `test_size` è impostato, campiona dal pool `test` secondo `test_stratification`
      (`'proportional'` per `(difficoltà, papiro)` oppure `'balanced_difficulty'` 1/3 per difficoltà).
    """
    ordered_cases = sorted(cases, key=lambda c: (c.difficulty or 99, c.papyrus, c.case_id))
    total = len(ordered_cases)
    if total < 2:
        raise ValueError("Servono almeno 2 casi validi per generare uno split train/test disgiunto.")

    if train_size is not None:
        n_train = int(train_size)
    else:
        clamped_ratio = max(0.01, min(0.95, float(train_ratio)))
        n_train = int(round(total * clamped_ratio))
    n_train = max(1, min(total - 1, n_train))

    rng = random.Random(seed)
    clusters = build_case_context_clusters(ordered_cases, min_shared_chars=min_shared_chars) if group_disjoint else []
    use_group = bool(group_disjoint and len(clusters) >= 2)

    train_clusters_count = 0
    test_clusters_count = 0

    if use_group:
        # I papiri che compaiono in un solo cluster (es. PHerc. 164) restano interamente nel test set
        # come sonda OOD insieme a eventuali cluster misti che li contengono (zero leakage cross-papiro).
        pap_cluster_counts: Counter[str] = Counter()
        for cl in clusters:
            for p in {c.papyrus for c in cl}:
                pap_cluster_counts[p] += 1
        single_cluster_papyri = {p for p, cnt in pap_cluster_counts.items() if cnt < 2}

        by_pap_clusters: dict[str, list[list[RagTestCase]]] = defaultdict(list)
        forced_test_clusters: list[list[RagTestCase]] = []
        for cl in clusters:
            cl_papyri = {c.papyrus for c in cl}
            if cl_papyri & single_cluster_papyri:
                forced_test_clusters.append(cl)
                continue
            dom_pap = sorted(Counter(c.papyrus for c in cl).items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            by_pap_clusters[dom_pap].append(cl)

        eligible_papyri = [p for p, cl_list in sorted(by_pap_clusters.items()) if len(cl_list) >= 2]
        eligible_total = sum(len(c) for p in eligible_papyri for c in by_pap_clusters[p])
        eff_ratio = n_train / max(1, eligible_total) if eligible_total > 0 else (n_train / total)

        global_tag_counts = Counter(tag for c in ordered_cases for tag in (c.motivation_tags or []))
        train_tag_counts: Counter[str] = Counter()
        diff_global_ratios = {
            d: sum(1 for c in ordered_cases if c.difficulty == d) / total
            for d in (1, 2, 3)
        }
        train_diff_counts: Counter[int] = Counter()

        train_clusters: list[list[RagTestCase]] = []
        test_clusters: list[list[RagTestCase]] = list(forced_test_clusters)

        # 1. I papiri con un solo cluster residuo restano interamente nel test set
        for pap, cl_list in sorted(by_pap_clusters.items()):
            if len(cl_list) < 2:
                test_clusters.extend(cl_list)

        # 2. Per i papiri con >= 2 cluster, assegna quote proporzionali mantenendo almeno 1 cluster nel test
        pap_quotas: dict[str, int] = {}
        for pap in eligible_papyri:
            pap_n = sum(len(c) for c in by_pap_clusters[pap])
            pap_quotas[pap] = max(1, int(round(pap_n * eff_ratio)))

        for pap in eligible_papyri:
            cl_list = by_pap_clusters[pap]
            chosen_cls = _select_clusters_for_papyrus(
                cl_list,
                target_cases=pap_quotas[pap],
                rng=rng,
                global_tag_counts=global_tag_counts,
                train_tag_counts=train_tag_counts,
                diff_global_ratios=diff_global_ratios,
                train_diff_counts=train_diff_counts,
            )
            chosen_sigs = {tuple(c.case_id for c in cl) for cl in chosen_cls}
            train_clusters.extend(chosen_cls)
            for cl in cl_list:
                if tuple(c.case_id for c in cl) not in chosen_sigs:
                    test_clusters.append(cl)

        # Se per qualche ragione nessun cluster è stato selezionato, forza almeno il cluster più piccolo
        if not train_clusters and len(test_clusters) >= 2:
            test_clusters.sort(key=len)
            train_clusters.append(test_clusters.pop(0))

        train_selected = [c for cl in train_clusters for c in cl]
        test_pool = [c for cl in test_clusters for c in cl]

        # Se richiesto `train_size` esplicito e la quota greedy è leggermente inferiore, aggiungi altri
        # cluster interi preservando almeno 1 cluster nel test per ogni papiro, poi rifila esattamente a `n_train`.
        if train_size is not None and len(train_selected) < n_train:
            forced_sigs = {tuple(c.case_id for c in cl) for cl in forced_test_clusters}
            test_by_pap: dict[str, list[list[RagTestCase]]] = defaultdict(list)
            for cl in test_clusters:
                if tuple(c.case_id for c in cl) in forced_sigs:
                    continue
                dom_pap = sorted(Counter(c.papyrus for c in cl).items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                test_by_pap[dom_pap].append(cl)
            extra_candidates: list[list[RagTestCase]] = []
            for pap, cl_list in sorted(test_by_pap.items()):
                if len(cl_list) >= 2:
                    for cl in cl_list[:-1]:
                        extra_candidates.append(cl)
            extra_candidates.sort(key=len)
            moved_sigs: set[tuple[str, ...]] = set()
            for cl in extra_candidates:
                if len(train_selected) >= n_train:
                    break
                train_clusters.append(cl)
                train_selected.extend(cl)
                moved_sigs.add(tuple(c.case_id for c in cl))
            if moved_sigs:
                test_clusters = [
                    cl for cl in test_clusters if tuple(c.case_id for c in cl) not in moved_sigs
                ]
                test_pool = [c for cl in test_clusters for c in cl]

        # Se richiesto `train_size` esplicito, rifila solo il train senza mai spostare casi di quel cluster nel test
        if train_size is not None and len(train_selected) > n_train:
            rng.shuffle(train_selected)
            train_selected = train_selected[:n_train]

        train_clusters_count = len(train_clusters)
        test_clusters_count = len(test_clusters)
    else:
        strata: dict[tuple[int, str], list[RagTestCase]] = defaultdict(list)
        for c in ordered_cases:
            strata[(int(c.difficulty or 99), str(c.papyrus or "PHerc."))].append(c)

        quotas = _allocate_strata_quotas(strata, n_train, ensure_test_remainder=True)
        global_tag_counts = Counter(tag for c in ordered_cases for tag in (c.motivation_tags or []))
        train_tag_counts = Counter()

        train_selected = []
        test_pool = []
        for key in sorted(strata.keys()):
            group = strata[key]
            q = quotas[key]
            chosen = _select_stratum_with_tag_coverage(
                group,
                quota=q,
                rng=rng,
                global_tag_counts=global_tag_counts,
                train_tag_counts=train_tag_counts,
            )
            chosen_ids = {c.case_id for c in chosen}
            train_selected.extend(chosen)
            test_pool.extend(c for c in group if c.case_id not in chosen_ids)

    if test_size is not None and 0 < int(test_size) < len(test_pool):
        if test_stratification == "balanced_difficulty":
            test_selected, _ = sample_balanced_subset(
                test_pool,
                target_size=int(test_size),
                seed=seed,
            )
        else:
            test_strata: dict[tuple[int, str], list[RagTestCase]] = defaultdict(list)
            for c in test_pool:
                test_strata[(int(c.difficulty or 99), str(c.papyrus or "PHerc."))].append(c)
            test_quotas = _allocate_strata_quotas(test_strata, int(test_size), ensure_test_remainder=False)
            test_selected = []
            for key in sorted(test_strata.keys()):
                grp = list(test_strata[key])
                rng.shuffle(grp)
                test_selected.extend(grp[: test_quotas[key]])
    else:
        test_selected = list(test_pool)

    train_sorted = sorted(train_selected, key=lambda c: (c.difficulty or 99, c.case_id))
    test_sorted = sorted(test_selected, key=lambda c: (c.difficulty or 99, c.case_id))

    train_ids = {c.case_id for c in train_sorted}
    test_ids = {c.case_id for c in test_sorted}
    assert train_ids.isdisjoint(test_ids), "Rilevato overlap tra split train e test."

    shared_locs, leak_sub = _audit_split_leakage(train_sorted, test_sorted, min_shared_chars=min_shared_chars)

    split_summary = {
        "total_valid_cases": total,
        "seed": seed,
        "group_disjoint": use_group,
        "min_shared_chars": min_shared_chars,
        "num_clusters": len(clusters) if use_group else total,
        "train_clusters": train_clusters_count if use_group else len(train_sorted),
        "test_clusters": test_clusters_count if use_group else len(test_sorted),
        "shared_locations_count": shared_locs,
        "context_substring_leak_count": leak_sub,
        "train_ratio": round(len(train_sorted) / total, 4),
        "requested_train_ratio": float(train_ratio),
        "requested_train_size": train_size,
        "requested_test_size": test_size,
        "test_stratification": test_stratification,
        "train": _build_split_bucket_summary(train_sorted),
        "test": _build_split_bucket_summary(test_sorted),
    }
    return train_sorted, test_sorted, split_summary


def split_train_val_cases(
    train_cases: Sequence[RagTestCase],
    val_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[list[RagTestCase], list[RagTestCase]]:
    """
    Suddivide il training set in `(inner_train, inner_val)` stratificati per difficoltà
    per prevenire overfitting delle istruzioni durante l'ottimizzazione MIPROv2/GEPA.
    """
    ordered = sorted(train_cases, key=lambda c: (c.difficulty or 99, c.case_id))
    if len(ordered) < 8 or val_ratio <= 0.0:
        return ordered, []

    clamped_val = max(0.1, min(0.5, float(val_ratio)))
    inner_train, inner_val, _ = split_rag_test_dataset(
        ordered,
        train_ratio=1.0 - clamped_val,
        seed=seed + 101,
        group_disjoint=False,
    )
    return inner_train, inner_val


def save_split_manifest(
    manifest_path: str | Path,
    train_cases: Sequence[RagTestCase],
    test_cases: Sequence[RagTestCase],
    split_summary: dict[str, Any],
    audit_report: dict[str, Any] | None = None,
    csv_path: str | Path | None = None,
) -> Path:
    """Persiste su JSON lo split train/test disgiunto con hash SHA-256 del CSV sorgente."""
    train_ids = {c.case_id for c in train_cases}
    test_ids = {c.case_id for c in test_cases}
    if not train_ids.isdisjoint(test_ids):
        raise ValueError("Impossibile salvare il manifest: train e test condividono alcuni case_id.")

    out = Path(manifest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    source_path = Path(csv_path) if csv_path else (
        Path(audit_report["source_csv"]) if audit_report and audit_report.get("source_csv") else None
    )
    payload = {
        "version": 1,
        "source_csv": str(source_path) if source_path else None,
        "csv_sha256": _compute_file_sha256(source_path) if source_path else "",
        "split_summary": split_summary,
        "audit_summary": {
            k: audit_report[k]
            for k in (
                "source_csv",
                "total_rows",
                "skipped_empty_count",
                "valid_count",
                "sanitized_count",
                "quarantined_count",
            )
            if audit_report and k in audit_report
        },
        "train_case_ids": [c.case_id for c in train_cases],
        "test_case_ids": [c.case_id for c in test_cases],
        "train_cases": [c.to_dict() for c in train_cases],
        "test_cases": [c.to_dict() for c in test_cases],
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_split_manifest(
    manifest_path: str | Path,
) -> tuple[list[RagTestCase], list[RagTestCase], dict[str, Any]]:
    """Ricarica uno split train/test versionato da manifest JSON verificandone la disgiunzione."""
    path = Path(manifest_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    train_cases = [RagTestCase.from_dict(item) for item in payload.get("train_cases", [])]
    test_cases = [RagTestCase.from_dict(item) for item in payload.get("test_cases", [])]
    train_ids = {c.case_id for c in train_cases}
    test_ids = {c.case_id for c in test_cases}
    if not train_ids.isdisjoint(test_ids):
        raise ValueError(f"Manifest corrotto '{path}': overlap rilevato tra train e test.")
    metadata = {
        "version": payload.get("version", 1),
        "source_csv": payload.get("source_csv"),
        "csv_sha256": payload.get("csv_sha256", ""),
        "split_summary": payload.get("split_summary", {}),
        "audit_summary": payload.get("audit_summary", {}),
    }
    return train_cases, test_cases, metadata


def format_rag_test_audit_markdown(
    audit_report: dict[str, Any],
    subset_summary: dict[str, Any] | None = None,
    split_summary: dict[str, Any] | None = None,
) -> str:
    """Formatta in Markdown il report di audit e la tabella dei casi da correggere."""
    lines = [
        f"# Audit Qualità Dataset (`{audit_report.get('source_csv', 'rag-test-dataset.csv')}`)",
        "",
        "## 1. Riepilogo Generale",
        "",
        f"- **Righe totali nel CSV**: `{audit_report.get('total_rows', 0)}`",
        f"- **Righe vuote escluse**: `{audit_report.get('skipped_empty_count', 0)}`",
        f"- **Casi sanati meccanicamente**: `{audit_report.get('sanitized_count', 0)}`",
        f"- **Casi in quarantena (da correggere / senza gold canonico)**: `{audit_report.get('quarantined_count', 0)}`",
        f"- **Casi validi utilizzabili**: `{audit_report.get('valid_count', 0)}`",
        f"- **Distribuzione validi per difficoltà**: `{audit_report.get('by_difficulty', {})}`",
        f"- **Distribuzione validi per papiro**: `{audit_report.get('by_papyrus', {})}`",
        f"- **Casi multi-parola (tra i validi)**: `{audit_report.get('multi_word_count', 0)}`",
        "",
    ]

    if split_summary:
        tr_sum = split_summary.get("train") or {}
        te_sum = split_summary.get("test") or {}
        test_cap_lbl = (
            f" (campionamento `{split_summary.get('test_stratification', 'proportional')}`, target `{split_summary.get('requested_test_size')}`)"
            if split_summary.get("requested_test_size")
            else ""
        )
        lines.extend(
            [
                "## 2. Split Stratificato Group-Disjoint (ICL/Dev vs Test)",
                "",
                f"- **Modalità Group-Disjoint**: `{split_summary.get('group_disjoint', False)}` (`{split_summary.get('num_clusters', 0)}` cluster totali: `{split_summary.get('train_clusters', 0)}` ICL/Dev, `{split_summary.get('test_clusters', 0)}` Test)",
                f"- **Overlap colonne condivise**: `{split_summary.get('shared_locations_count', 0)}` | **Overlap sottostringhe (>= {split_summary.get('min_shared_chars', 25)} car.)**: `{split_summary.get('context_substring_leak_count', 0)}`",
                f"- **Split ICL/Dev (`train`)**: `{tr_sum.get('size', 0)}` casi ({split_summary.get('train_ratio', 0.0) * 100:.1f}%) — Difficoltà: `{tr_sum.get('counts_by_difficulty', {})}` — Multi-parola: `{tr_sum.get('multi_word_count', 0)}`",
                f"- **Split Valutazione (`test`)**{test_cap_lbl}: `{te_sum.get('size', 0)}` casi — Difficoltà: `{te_sum.get('counts_by_difficulty', {})}` — Papiri: `{te_sum.get('counts_by_papyrus', {})}` — Multi-parola: `{te_sum.get('multi_word_count', 0)}`",
                "",
            ]
        )
    elif subset_summary:
        lines.extend(
            [
                "## 2. Subset Stratificato Bloccato",
                "",
                f"- **Dimensione subset**: `{subset_summary.get('actual_size', 0)}` (target `{subset_summary.get('target_size', 0)}`, seed `{subset_summary.get('seed', 42)}`)",
                f"- **Difficoltà nel subset**: `{subset_summary.get('counts_by_difficulty', {})}`",
                f"- **Papiri nel subset**: `{subset_summary.get('counts_by_papyrus', {})}`",
                f"- **Tipologie lacuna nel subset**: `{subset_summary.get('counts_by_gap_type', {})}`",
                f"- **Casi multi-parola nel subset**: `{subset_summary.get('multi_word_count', 0)}`",
                "",
            ]
        )

    quarantined = audit_report.get("quarantined") or []
    lines.extend(
        [
            "## 3. Casi Quarantenati / Da Correggere nel CSV",
            "",
            "| ID | Diff. | Provenienza | Contesto (estratto) | `Supplemento Caretteri` | `Supplemento Parole` | Motivo |",
            "| :--- | :---: | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for item in quarantined:
        frag_short = str(item.get("fragment") or "").replace("\n", " ").replace("|", "/")
        if len(frag_short) > 65:
            frag_short = frag_short[:62] + "..."
        loc = f"{item.get('papyrus', '')} {item.get('location', '')}".strip()
        gc = str(item.get("gold_chars") or "—").replace("|", "/")
        gw = str(item.get("gold_word") or "—").replace("|", "/")
        reason = str(item.get("reason") or "").replace("|", "/")
        diff_str = str(item.get("difficulty") if item.get("difficulty") is not None else "—")
        lines.append(
            f"| `{item.get('case_id')}` | {diff_str} | {loc or '—'} | `{frag_short}` | `{gc}` | `{gw}` | `{reason}` |"
        )

    sanitized = audit_report.get("sanitized") or []
    if sanitized:
        lines.extend(
            [
                "",
                "## 4. Casi Sanati Automaticamente al Caricamento",
                "",
                "| ID | Diff. | Interventi applicati | Gold originale | Gold normalizzato |",
                "| :--- | :---: | :--- | :--- | :--- |",
            ]
        )
        for item in sanitized:
            flags_str = ", ".join(item.get("flags") or [])
            diff_str = str(item.get("difficulty") if item.get("difficulty") is not None else "—")
            lines.append(
                f"| `{item.get('case_id')}` | {diff_str} | `{flags_str}` | `{item.get('gold_chars_orig', '')}` | `{item.get('gold_chars_sanitized', '')}` |"
            )

    return "\n".join(lines)
