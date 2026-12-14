"""
Moduli componibili DSPy (`dspy.Module`) per il Text-Infilling in Greco Antico tramite RAG.

Implementa `GreekRAGInfiller`, che orchestra:
1. L'estrazione dei vincoli papirologici della lacuna (`min_chars`, `max_chars`,
   `word_prefix` e/o `word_suffix`).
2. Il recupero ibrido dei passi paralleli (*loci similes*) tramite `GreekHybridRetriever`.
3. La generazione ragionata (`dspy.ChainOfThought(GreekInfillingSignature)`).
4. La verifica deterministica dei vincoli di lunghezza e alfabeto greco, con attivazione
   condizionata del predittore di correzione (`dspy.Predict(ConstraintRefinementSignature)`).
"""

from __future__ import annotations

import logging
import re
import typing
import unicodedata

import dspy

from backend.core import UNK_TOKEN
from backend.core.preprocess import (
    normalize_greek,
    process_editorial_marks,
    strip_diacritics,
)
from models.rag.categories import (
    DEFAULT_TEXT_CATEGORY_PROMPT,
    format_text_category_for_prompt,
    normalize_text_categories,
)
from models.rag.retriever import (
    GreekHybridRetriever,
    highlight_attestation_in_passage,
    parse_passage_metadata,
)
from models.rag.signatures import (
    ConstraintRefinementSignature,
    CorpusAttestation,
    EditorialGreekCandidate,
    GreekCandidate,
    GreekInfillingSignature,
    InfillingOnlyCandidate,
    PromptProfile,
    UnsteeredGreekCandidate,
    format_gap_constraints,
    get_infilling_signature,
    resolve_prompt_profile,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

TARGET_LACUNA_REGEX = re.compile(r"\[(\.+|\-+)\]")
AFFIX_LACUNA_REGEX = re.compile(r"((?:[^\W\d_][\u0300-\u036f]*)*)\[(\.+|\-+)\]((?:[^\W\d_][\u0300-\u036f]*)*)")


def extract_lacuna_metadata(
    text: str,
    n_chars: int | tuple[int, int] | None = None,
    char_tolerance: int = 0,
) -> dict[str, typing.Any]:
    """
    Analizza un contesto con lacuna `[...]` o `[---]`:
    - Isola la prima lacuna come target e converte eventuali lacune secondarie in `<UNK>`.
    - Estrae `min_chars`, `max_chars`, `center_chars`.
    - Estrae `word_prefix` e/o `word_suffix` se la lacuna è interna a una parola.
    """
    text = unicodedata.normalize("NFC", text) if text else ""
    parts = re.split(r"(\[.*?\])", text)
    cleaned_loose_dots = "".join(
        re.sub(r"\.{2,}", f" {UNK_TOKEN} ", part) if i % 2 == 0 else part
        for i, part in enumerate(parts)
    )
    processed = process_editorial_marks(cleaned_loose_dots, preserve_lacunae=True)

    match = TARGET_LACUNA_REGEX.search(processed)
    if not match:
        raise ValueError("Nessuna lacuna target `[...]` o `[---]` trovata nel testo.")

    extracted_len = len(match.group(1))
    if n_chars is None:
        min_chars = max(1, extracted_len - char_tolerance)
        max_chars = extracted_len + char_tolerance
        center_chars = extracted_len
    elif isinstance(n_chars, (tuple, list)):
        min_chars = max(1, int(n_chars[0]))
        max_chars = max(min_chars, int(n_chars[1]))
        center_chars = (min_chars + max_chars) // 2
    else:
        min_chars = max(1, int(n_chars) - char_tolerance)
        max_chars = int(n_chars) + char_tolerance
        center_chars = int(n_chars)

    # Estrazione prefisso e/o suffisso adiacenti alla prima lacuna
    word_prefix = ""
    word_suffix = ""
    affix_match = AFFIX_LACUNA_REGEX.search(processed)
    if affix_match and affix_match.start(2) == match.start(1):
        word_prefix = affix_match.group(1)
        word_suffix = affix_match.group(3)
        if word_prefix.upper() == "UNK" or UNK_TOKEN in word_prefix:
            word_prefix = ""
        if word_suffix.upper() == "UNK" or UNK_TOKEN in word_suffix:
            word_suffix = ""

    # Normalizzazione delle lacune secondarie a <UNK>, preservando la prima lacuna target
    prefix_ctx = processed[: match.start()]
    target_repr = f"[{'.' * center_chars}]"
    suffix_ctx = processed[match.end() :]

    suffix_ctx = TARGET_LACUNA_REGEX.sub(f" {UNK_TOKEN} ", suffix_ctx)
    suffix_ctx = re.sub(r"\.{2,}", f" {UNK_TOKEN} ", suffix_ctx)
    normalized_context = f"{prefix_ctx}{target_repr}{suffix_ctx}"
    normalized_context = re.sub(r"\s+", " ", normalized_context).strip()

    return {
        "context_with_gap": normalized_context,
        "min_chars": min_chars,
        "max_chars": max_chars,
        "center_chars": center_chars,
        "word_prefix": word_prefix,
        "word_suffix": word_suffix,
        "is_partial_word": bool(word_prefix or word_suffix),
    }


def _greek_char_len(text: str) -> int:
    """Calcola la lunghezza papirologica in caratteri base (senza diacritici né spazi)."""
    return len(re.sub(r"[\s\u200B-\u200D\uFEFF]+", "", strip_diacritics(text or "")))


def sanitize_greek_supplement(
    raw_supplement: str,
    word_prefix: str = "",
    word_suffix: str = "",
    min_chars: int = 1,
    max_chars: int = 20,
) -> str:
    """
    Pulisce un supplemento proposto dall'LLM:
    - Rimuove parentesi quadre, virgolette, punteggiatura e spiegazioni metatestuali.
    - Preserva sequenze multi-parola interamente in greco (es. lacune multi-parola in scriptio continua).
    - Scarta candidati con caratteri latini o numerici.
    - Se l'LLM ha accidentalmente restituito l'intera parola ricostruita includendo
      `word_prefix` e/o `word_suffix`, rimuove gli affissi ridondanti per isolare la lacuna.
    """
    if not raw_supplement or not isinstance(raw_supplement, str):
        return ""

    s = raw_supplement.strip()
    s = re.sub(r"^[\[\(\{«\"'`]+|[\]\)\}»\"'`]+$", "", s).strip()
    s = s.replace("##", "").replace("Ġ", "").replace("Ċ", "").strip()

    # Tronca eventuali glosse o spiegazioni dopo delimitatori metatestuali
    s = re.split(r"(?:[:—;,\(\[]|\s+-\s+)", s, maxsplit=1)[0].strip()

    # Preserva tutti i token consecutivi puramente greci, fermandosi al primo token spurio (latino/numerico)
    kept_tokens: list[str] = []
    for raw_tok in s.split():
        if re.search(r"[a-zA-Z0-9]", raw_tok):
            break
        clean_tok = re.sub(r"[.,;:!?'\"()\[\]{}|—_`~«»<>\\/*+&^%$#@=0-9\-]", "", raw_tok).strip()
        if not clean_tok or not any(c.isalpha() for c in clean_tok):
            if kept_tokens:
                break
            continue
        kept_tokens.append(clean_tok)

    s = " ".join(kept_tokens).strip()
    if not s or not any(c.isalpha() for c in s):
        return ""

    # Gestione rimozione affissi se l'LLM ha restituito la parola intera invece del solo supplemento
    base_s = normalize_greek(s, case_folding="fold", strip_diacritics_flag=True)
    base_s_compact = re.sub(r"[\s\u200B-\u200D\uFEFF]+", "", base_s)
    base_prefix = (
        normalize_greek(word_prefix, case_folding="fold", strip_diacritics_flag=True)
        if word_prefix
        else ""
    )
    base_suffix = (
        normalize_greek(word_suffix, case_folding="fold", strip_diacritics_flag=True)
        if word_suffix
        else ""
    )

    if len(base_s_compact) > max_chars and (base_prefix or base_suffix):
        # Allineiamo la rimozione sui caratteri base privi di diacritici e spazi
        s_nobase = re.sub(r"[\s\u200B-\u200D\uFEFF]+", "", strip_diacritics(s))
        start_cut = 0
        end_cut = len(s_nobase)
        if base_prefix and base_s_compact.startswith(base_prefix):
            start_cut = len(base_prefix)
        if (
            base_suffix
            and base_s_compact.endswith(base_suffix)
            and (end_cut - start_cut) > len(base_suffix)
        ):
            end_cut = len(s_nobase) - len(base_suffix)
        trimmed = s_nobase[start_cut:end_cut]
        if min_chars <= _greek_char_len(trimmed) <= max_chars:
            s = trimmed

    return s


def coerce_dspy_candidates(raw_candidates: typing.Any) -> list[GreekCandidate]:
    """
    Converte in modo resiliente l'output `candidates` del predittore DSPy
    (che può essere `list[GreekCandidate]`, `list[dict]`, `list[str]` o `str`)
    in una lista tipizzata di `GreekCandidate`.
    """
    if not raw_candidates:
        return []

    if isinstance(raw_candidates, str):
        # Fallback se un modello piccolo restituisce una lista separata da virgole o righe
        tokens = [
            t.strip()
            for t in re.split(r"[,;\n]+", raw_candidates)
            if t.strip()
        ]
        return [
            GreekCandidate(
                supplement=t,
                confidence=max(0.1, 1.0 - idx * 0.05),
            )
            for idx, t in enumerate(tokens)
        ]

    coerced: list[GreekCandidate] = []
    if isinstance(raw_candidates, (list, tuple)):
        for idx, item in enumerate(raw_candidates):
            default_conf = max(0.05, 1.0 - idx * 0.04)
            if isinstance(item, GreekCandidate):
                coerced.append(item)
            elif isinstance(item, (EditorialGreekCandidate, UnsteeredGreekCandidate)):
                coerced.append(
                    GreekCandidate(
                        supplement=item.supplement,
                        confidence=item.confidence,
                        rationale=item.justification,
                        attestations=list(item.attestations or []),
                    )
                )
            elif isinstance(item, InfillingOnlyCandidate):
                coerced.append(
                    GreekCandidate(
                        supplement=item.supplement,
                        confidence=item.confidence,
                    )
                )
            elif isinstance(item, dict):
                supp = str(
                    item.get("supplement")
                    or item.get("token_str")
                    or item.get("candidate")
                    or item.get("text")
                    or ""
                )
                conf = float(item.get("confidence", item.get("score", default_conf)))
                conf = min(1.0, max(0.0, conf))
                rationale = str(
                    item.get("rationale")
                    or item.get("justification")
                    or item.get("explanation")
                    or item.get("reasoning")
                    or ""
                ).strip()
                raw_atts = item.get("attestations") or []
                atts = [
                    a if isinstance(a, CorpusAttestation) else CorpusAttestation(**a)
                    for a in raw_atts
                    if isinstance(a, (CorpusAttestation, dict))
                ]
                if supp:
                    coerced.append(
                        GreekCandidate(
                            supplement=supp,
                            confidence=conf,
                            rationale=rationale,
                            attestations=atts,
                        )
                    )
            elif isinstance(item, str):
                coerced.append(GreekCandidate(supplement=item, confidence=default_conf))
    return coerced


def extract_parallel_attestations(
    context_with_gap: str,
    retrieved_passages: list[str],
    min_chars: int,
    max_chars: int,
    word_prefix: str = "",
    word_suffix: str = "",
) -> list[GreekCandidate]:
    """
    Ispeziona i passi paralleli (*loci similes*) recuperati da TLG/MAAT per estrarre
    attestazioni lessicali dirette che soddisfano i vincoli morfologici (`word_prefix`
    e/o `word_suffix` o parole adiacenti alla lacuna) e la lunghezza `[min_chars, max_chars]`.
    """
    if not retrieved_passages:
        return []

    base_prefix = (
        normalize_greek(word_prefix, case_folding="fold", strip_diacritics_flag=True)
        if word_prefix
        else ""
    )
    base_suffix = (
        normalize_greek(word_suffix, case_folding="fold", strip_diacritics_flag=True)
        if word_suffix
        else ""
    )

    # Individua la parola immediatamente a sinistra e a destra della lacuna nel contesto
    gap_match = TARGET_LACUNA_REGEX.search(context_with_gap)
    left_neighbor = ""
    right_neighbor = ""
    if gap_match:
        left_part = context_with_gap[: gap_match.start()]
        right_part = context_with_gap[gap_match.end() :]
        if word_prefix and left_part.endswith(word_prefix):
            left_part = left_part[: -len(word_prefix)]
        if word_suffix and right_part.startswith(word_suffix):
            right_part = right_part[len(word_suffix) :]

        left_words = [
            normalize_greek(w, case_folding="fold", strip_diacritics_flag=True)
            for w in re.findall(r"[^\W\d_]+", left_part)
            if w.upper() != "UNK"
        ]
        right_words = [
            normalize_greek(w, case_folding="fold", strip_diacritics_flag=True)
            for w in re.findall(r"[^\W\d_]+", right_part)
            if w.upper() != "UNK"
        ]
        if left_words:
            left_neighbor = left_words[-1]
        if right_words:
            right_neighbor = right_words[0]

    extracted: list[GreekCandidate] = []
    seen_supps: set[str] = set()

    def _add_candidate(
        supp: str,
        surface_form: str,
        target_norm_str: str,
        clean_p: str,
        p_meta: dict[str, str],
        conf: float,
        rationale: str,
    ) -> None:
        if not supp or supp in seen_supps:
            return
        seen_supps.add(supp)
        loc_label = (
            f"{p_meta['corpus_id']} | {p_meta['source_id']}"
            if p_meta.get("source_id")
            else p_meta.get("corpus_id", "corpus")
        )
        att_item = CorpusAttestation(
            corpus_id=p_meta["corpus_id"],
            source_id=p_meta["source_id"],
            attested_form=surface_form,
            passage=clean_p,
            highlighted_passage=highlight_attestation_in_passage(
                clean_p, surface_form, target_norm_str
            ),
            doc_freq=1,
            source_type="retrieved_passage",
        )
        extracted.append(
            GreekCandidate(
                supplement=supp,
                confidence=conf,
                rationale=rationale.format(loc_label=loc_label),
                attestations=[att_item],
            )
        )

    for p_idx, raw_passage in enumerate(retrieved_passages):
        p_meta = parse_passage_metadata(raw_passage)
        clean_p = p_meta["passage"]
        words = [
            w for w in re.findall(r"[^\W\d_]+", clean_p)
            if not re.search(r"[a-zA-Z0-9]", w)
        ]
        norm_words = [
            normalize_greek(w, case_folding="fold", strip_diacritics_flag=True)
            for w in words
        ]
        n_words = len(norm_words)

        for w_idx, norm_w in enumerate(norm_words):
            surface_w = words[w_idx]
            # Caso 1: Lacuna intra-parola singola con prefisso e/o suffisso
            if base_prefix or base_suffix:
                if base_prefix and not norm_w.startswith(base_prefix):
                    continue
                if base_suffix and not norm_w.endswith(base_suffix):
                    continue
                start_i = len(base_prefix)
                end_i = len(norm_w) - len(base_suffix) if base_suffix else len(norm_w)
                if end_i <= start_i:
                    continue
                supp = norm_w[start_i:end_i]
                if min_chars <= len(supp) <= max_chars:
                    neighbor_bonus = 0.0
                    if left_neighbor and w_idx > 0 and norm_words[w_idx - 1] == left_neighbor:
                        neighbor_bonus += 0.15
                    if right_neighbor and w_idx + 1 < n_words and norm_words[w_idx + 1] == right_neighbor:
                        neighbor_bonus += 0.15
                    conf = min(0.95, max(0.35, 0.75 - p_idx * 0.05 + neighbor_bonus))
                    _add_candidate(
                        supp=supp,
                        surface_form=surface_w,
                        target_norm_str=norm_w,
                        clean_p=clean_p,
                        p_meta=p_meta,
                        conf=conf,
                        rationale=(
                            f"Integra la forma **{surface_w}** attestata direttamente nel passo parallelo "
                            f"[{{loc_label}}] e rispetta il vincolo di {len(supp)} lettere."
                        ),
                    )
            # Caso 2: Lacuna inter-parola singola affiancata da left_neighbor o right_neighbor
            else:
                if not (min_chars <= len(norm_w) <= max_chars):
                    continue
                left_match = bool(left_neighbor and w_idx > 0 and norm_words[w_idx - 1] == left_neighbor)
                right_match = bool(
                    right_neighbor and w_idx + 1 < n_words and norm_words[w_idx + 1] == right_neighbor
                )
                if left_match or right_match:
                    conf = 0.85 if (left_match and right_match) else max(0.30, 0.65 - p_idx * 0.05)
                    _add_candidate(
                        supp=norm_w,
                        surface_form=surface_w,
                        target_norm_str=norm_w,
                        clean_p=clean_p,
                        p_meta=p_meta,
                        conf=conf,
                        rationale=(
                            f"Parola **{surface_w}** attestata in iunctura contestuale nel passo parallelo "
                            f"[{{loc_label}}] e conforme alla lacuna di {len(norm_w)} lettere."
                        ),
                    )

        # Caso 3: Span multi-parola adiacenti (2..4 parole intra-parola, 2..3 inter-parola)
        if max_chars >= 2 and n_words >= 2:
            if base_prefix and base_suffix:
                p_len, s_len = len(base_prefix), len(base_suffix)
                for i in range(n_words - 1):
                    if len(norm_words[i]) <= p_len or not norm_words[i].startswith(base_prefix):
                        continue
                    rem_first = len(norm_words[i]) - p_len
                    if rem_first > max_chars:
                        continue
                    mid_chars = 0
                    for j in range(i + 1, min(n_words, i + 4)):
                        if j > i + 1:
                            mid_chars += len(norm_words[j - 1])
                            if rem_first + mid_chars >= max_chars:
                                break
                        if len(norm_words[j]) <= s_len or not norm_words[j].endswith(base_suffix):
                            continue
                        gap_len = rem_first + mid_chars + (len(norm_words[j]) - s_len)
                        if min_chars <= gap_len <= max_chars:
                            span_norm = " ".join(norm_words[i : j + 1])
                            span_surface = " ".join(words[i : j + 1])
                            supp = span_norm[p_len : len(span_norm) - s_len].strip()
                            if " " not in supp:
                                continue
                            n_bonus = 0.0
                            if left_neighbor and i > 0 and norm_words[i - 1] == left_neighbor:
                                n_bonus += 0.12
                            if right_neighbor and j + 1 < n_words and norm_words[j + 1] == right_neighbor:
                                n_bonus += 0.12
                            conf = min(0.94, max(0.40, 0.72 - p_idx * 0.05 + n_bonus))
                            _add_candidate(
                                supp=supp,
                                surface_form=span_surface,
                                target_norm_str=span_norm,
                                clean_p=clean_p,
                                p_meta=p_meta,
                                conf=conf,
                                rationale=(
                                    f"Ricostruisce la sequenza **{span_surface}** attestata nel passo parallelo "
                                    f"[{{loc_label}}] ({gap_len} lettere)."
                                ),
                            )
            elif base_prefix:
                p_len = len(base_prefix)
                for i in range(n_words - 1):
                    if len(norm_words[i]) <= p_len or not norm_words[i].startswith(base_prefix):
                        continue
                    acc_chars = len(norm_words[i]) - p_len
                    if acc_chars >= max_chars:
                        continue
                    for j in range(i + 1, min(n_words, i + 4)):
                        acc_chars += len(norm_words[j])
                        if acc_chars > max_chars:
                            break
                        if acc_chars < min_chars:
                            continue
                        left_ok = bool(left_neighbor and i > 0 and norm_words[i - 1] == left_neighbor)
                        right_ok = bool(right_neighbor and j + 1 < n_words and norm_words[j + 1] == right_neighbor)
                        if right_neighbor and not right_ok and not left_ok:
                            continue
                        if not right_neighbor and not left_ok:
                            continue
                        span_norm = " ".join(norm_words[i : j + 1])
                        span_surface = " ".join(words[i : j + 1])
                        supp = span_norm[p_len:].strip()
                        if " " not in supp:
                            continue
                        conf = min(0.92, max(0.38, 0.68 - p_idx * 0.05 + (0.12 if left_ok else 0.0) + (0.12 if right_ok else 0.0)))
                        _add_candidate(
                            supp=supp,
                            surface_form=span_surface,
                            target_norm_str=span_norm,
                            clean_p=clean_p,
                            p_meta=p_meta,
                            conf=conf,
                            rationale=(
                                f"Ricostruisce la sequenza **{span_surface}** attestata nel passo parallelo "
                                f"[{{loc_label}}] ({acc_chars} lettere)."
                            ),
                        )
            elif base_suffix:
                s_len = len(base_suffix)
                for j in range(1, n_words):
                    if len(norm_words[j]) <= s_len or not norm_words[j].endswith(base_suffix):
                        continue
                    acc_chars = len(norm_words[j]) - s_len
                    if acc_chars >= max_chars:
                        continue
                    for i in range(j - 1, max(-1, j - 4), -1):
                        acc_chars += len(norm_words[i])
                        if acc_chars > max_chars:
                            break
                        if acc_chars < min_chars:
                            continue
                        left_ok = bool(left_neighbor and i > 0 and norm_words[i - 1] == left_neighbor)
                        right_ok = bool(right_neighbor and j + 1 < n_words and norm_words[j + 1] == right_neighbor)
                        if left_neighbor and not left_ok and not (right_ok or s_len >= 4):
                            continue
                        if not left_neighbor and not right_ok and s_len < 4:
                            continue
                        span_norm = " ".join(norm_words[i : j + 1])
                        span_surface = " ".join(words[i : j + 1])
                        supp = span_norm[: len(span_norm) - s_len].strip()
                        if " " not in supp:
                            continue
                        conf = min(0.92, max(0.38, 0.66 - p_idx * 0.05 + (0.14 if left_ok else 0.0) + (0.10 if right_ok else 0.0)))
                        _add_candidate(
                            supp=supp,
                            surface_form=span_surface,
                            target_norm_str=span_norm,
                            clean_p=clean_p,
                            p_meta=p_meta,
                            conf=conf,
                            rationale=(
                                f"Ricostruisce la sequenza **{span_surface}** attestata nel passo parallelo "
                                f"[{{loc_label}}] ({acc_chars} lettere)."
                            ),
                        )
            else:
                for i in range(n_words - 1):
                    left_ok = bool(left_neighbor and i > 0 and norm_words[i - 1] == left_neighbor)
                    acc_chars = len(norm_words[i])
                    if acc_chars >= max_chars:
                        continue
                    for j in range(i + 1, min(n_words, i + 3)):
                        acc_chars += len(norm_words[j])
                        if acc_chars > max_chars:
                            break
                        if acc_chars < min_chars:
                            continue
                        right_ok = bool(right_neighbor and j + 1 < n_words and norm_words[j + 1] == right_neighbor)
                        if not (left_ok or right_ok):
                            continue
                        span_norm = " ".join(norm_words[i : j + 1])
                        span_surface = " ".join(words[i : j + 1])
                        conf = 0.85 if (left_ok and right_ok) else max(0.32, 0.62 - p_idx * 0.05)
                        _add_candidate(
                            supp=span_norm,
                            surface_form=span_surface,
                            target_norm_str=span_norm,
                            clean_p=clean_p,
                            p_meta=p_meta,
                            conf=conf,
                            rationale=(
                                f"Sequenza **{span_surface}** attestata in iunctura contestuale nel passo parallelo "
                                f"[{{loc_label}}] ({acc_chars} lettere)."
                            ),
                        )

    return extracted


class GreekRAGInfiller(dspy.Module):
    """
    Modulo DSPy principale per il Text-Infilling in Greco Antico assistito da RAG.

    Nel costruttore `__init__` istanzia e registra i predittori basati sulle Signature
    (`self.generate_infill` e `self.refine_infill`), permettendo agli ottimizzatori DSPy
    (`BootstrapFewShot`, `MIPROv2`) di compilarne automaticamente le istruzioni e gli
    esempi few-shot (`demos`).
    """

    def __init__(
        self,
        retriever: GreekHybridRetriever | None = None,
        top_k_passages: int = 5,
        enable_refinement: bool = True,
        default_exclude_query_overlap: bool = False,
        prompt_profile: PromptProfile = "default",
        icl_bank: typing.Any | None = None,
        icl_k_demos: int = 0,
    ) -> None:
        super().__init__()
        self.retriever = retriever
        self.top_k_passages = top_k_passages
        self.enable_refinement = enable_refinement
        self.default_exclude_query_overlap = default_exclude_query_overlap
        self.prompt_profile: PromptProfile = resolve_prompt_profile(prompt_profile)
        self.icl_bank = icl_bank
        self.icl_k_demos = max(0, int(icl_k_demos))

        # Seleziona la Signature coerente con il profilo prompt richiesto (`default`, `editorial`,
        # `infilling_only`, `unsteered`), mantenendo invariato `ConstraintRefinementSignature`.
        self.generate_infill = dspy.Predict(get_infilling_signature(self.prompt_profile))
        self.refine_infill = dspy.Predict(ConstraintRefinementSignature)

    def __deepcopy__(self, memo: dict[int, typing.Any]) -> GreekRAGInfiller:
        # Preserva `retriever` e `icl_bank` come riferimenti read-only condivisi per evitare
        # duplicazioni in RAM/VRAM di indici ed embedding gs-GreBerta durante `GEPA` / `MIPROv2`.
        import copy

        copied = GreekRAGInfiller(
            retriever=self.retriever,
            top_k_passages=self.top_k_passages,
            enable_refinement=self.enable_refinement,
            default_exclude_query_overlap=self.default_exclude_query_overlap,
            prompt_profile=self.prompt_profile,
            icl_bank=self.icl_bank,
            icl_k_demos=self.icl_k_demos,
        )
        copied.generate_infill = copy.deepcopy(self.generate_infill, memo)
        copied.refine_infill = copy.deepcopy(self.refine_infill, memo)
        return copied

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
        demos: list[dict[str, typing.Any]] | None = None,
        case_id: str | None = None,
        papyrus: str | None = None,
        location: str | None = None,
    ) -> dspy.Prediction:
        # 1. Estrazione automatica dei vincoli se non specificati esplicitamente
        meta = extract_lacuna_metadata(context_with_gap)
        clean_context = meta["context_with_gap"]
        req_min = meta["min_chars"] if min_chars is None else int(min_chars)
        req_max = meta["max_chars"] if max_chars is None else int(max_chars)
        w_prefix = meta["word_prefix"] if word_prefix is None else word_prefix
        w_suffix = meta["word_suffix"] if word_suffix is None else word_suffix
        eff_exclude_overlap = (
            self.default_exclude_query_overlap
            if exclude_query_overlap is None
            else bool(exclude_query_overlap)
        )

        # Normalizza le eventuali categorie <cla> in codici canonici e le espande per l'LLM;
        # se assenti o neutre, usa la dicitura neutra senza invocazioni aggiuntive all'LLM.
        if text_category is None or (
            isinstance(text_category, str)
            and text_category.strip() in {"", DEFAULT_TEXT_CATEGORY_PROMPT}
        ):
            normalized_categories: list[str] = []
            text_category_prompt = DEFAULT_TEXT_CATEGORY_PROMPT
        else:
            normalized_categories = normalize_text_categories(text_category)
            text_category_prompt = format_text_category_for_prompt(normalized_categories)

        # Normalizza i candidati scartati dal filologo (senza diacritici e case-folded)
        # per poterli filtrare deterministicamente anche se l'LLM li ripropone con accenti diversi.
        rejected_norm_set: set[str] = {
            normalize_greek(r.strip(), case_folding="fold", strip_diacritics_flag=True)
            for r in (rejected_candidates or [])
            if r and r.strip()
        }

        gap_constraints_str = format_gap_constraints(
            min_chars=req_min,
            max_chars=req_max,
            word_prefix=w_prefix,
            word_suffix=w_suffix,
            human_feedback=human_feedback,
            rejected_candidates=rejected_candidates,
        )

        # 2. Retrieval Ibrido dei passi paralleli (loci similes) da TLG e MAAT
        retrieved_passages: list[str] = []
        all_retrieved_passages: list[str] = []
        retrieved_multi_spans: list[dict[str, typing.Any]] = []
        if self.retriever is not None:
            try:
                ret_pred = self.retriever(
                    query=clean_context,
                    k=self.top_k_passages,
                    word_prefix=w_prefix,
                    word_suffix=w_suffix,
                    exclude_query_overlap=eff_exclude_overlap,
                    min_chars=req_min,
                    max_chars=req_max,
                )
            except TypeError:
                ret_pred = self.retriever(
                    query=clean_context,
                    k=self.top_k_passages,
                    word_prefix=w_prefix,
                    word_suffix=w_suffix,
                    exclude_query_overlap=eff_exclude_overlap,
                )
            retrieved_passages = list(getattr(ret_pred, "passages", []) or [])
            all_retrieved_passages = list(
                getattr(ret_pred, "all_passages", None) or retrieved_passages
            )
            retrieved_multi_spans = list(getattr(ret_pred, "multi_word_spans", []) or [])

        # 3. Generazione Chain-of-Thought tramite la Signature attiva
        # Passa `demos` per singola chiamata (espliciti o estratti dinamicamente via k-NN
        # dall'Example Bank durante compilazione/valutazione) senza mutare lo stato condiviso.
        predict_kwargs: dict[str, typing.Any] = {
            "context_with_gap": clean_context,
            "text_category": text_category_prompt,
            "gap_constraints": gap_constraints_str,
            "retrieved_passages": retrieved_passages,
            "num_candidates": num_candidates,
        }
        eff_demos = demos
        if eff_demos is None and self.icl_bank is not None and self.icl_k_demos > 0:
            eff_demos, _ = self.icl_bank.select_demos(
                query_text=clean_context,
                min_chars=req_min,
                max_chars=req_max,
                word_prefix=w_prefix,
                word_suffix=w_suffix,
                text_categories=normalized_categories or None,
                k_demos=self.icl_k_demos,
                with_rag=bool(self.retriever is not None and self.top_k_passages > 0),
                exclude_case_ids={case_id} if case_id else None,
                exclude_papyrus_location=(papyrus, location) if (papyrus and location) else None,
            )
        if eff_demos is not None:
            if self.prompt_profile != "default":
                # Import lazy per evitare dipendenza circolare con `models.rag.icl`
                from models.rag.icl import adapt_demos_for_prompt_profile

                predict_kwargs["demos"] = adapt_demos_for_prompt_profile(eff_demos, self.prompt_profile)
            else:
                predict_kwargs["demos"] = eff_demos
        gen_pred = self.generate_infill(**predict_kwargs)

        raw_candidates = coerce_dspy_candidates(getattr(gen_pred, "candidates", []))
        # In modalità `infilling_only` sopprimiamo qualsiasi testo CoT di 1° livello in output
        reasoning = (
            ""
            if self.prompt_profile == "infilling_only"
            else (
                getattr(gen_pred, "philological_reasoning", None)
                or getattr(gen_pred, "editorial_note", None)
                or ""
            )
        )

        valid_candidates: list[GreekCandidate] = []
        invalid_candidates_desc: list[str] = [
            f"{r.strip()} (scartato dal filologo)"
            for r in (rejected_candidates or [])
            if r and r.strip()
        ]
        fallback_candidates: list[GreekCandidate] = []

        for cand in raw_candidates:
            sanitized = sanitize_greek_supplement(
                cand.supplement,
                word_prefix=w_prefix,
                word_suffix=w_suffix,
                min_chars=req_min,
                max_chars=req_max,
            )
            if not sanitized:
                continue
            norm_san = normalize_greek(sanitized, case_folding="fold", strip_diacritics_flag=True)
            if norm_san in rejected_norm_set:
                continue
            cand_len = _greek_char_len(sanitized)
            cleaned_cand = GreekCandidate(
                supplement=sanitized,
                confidence=cand.confidence,
                rationale=cand.rationale,
                attestations=list(cand.attestations or []),
            )
            if req_min <= cand_len <= req_max:
                valid_candidates.append(cleaned_cand)
            else:
                invalid_candidates_desc.append(f"{sanitized} ({cand_len} lettere)")
                fallback_candidates.append(cleaned_cand)

        # 4. Self-Refinement condizionato se nessun candidato (o troppo pochi) rispetta la lunghezza
        if (
            self.enable_refinement
            and invalid_candidates_desc
            and len(valid_candidates) < max(1, min(3, num_candidates))
        ):
            try:
                ref_pred = self.refine_infill(
                    context_with_gap=clean_context,
                    text_category=text_category_prompt,
                    gap_constraints=gap_constraints_str,
                    retrieved_passages=retrieved_passages,
                    previous_invalid_candidates=invalid_candidates_desc[:10],
                    num_candidates=num_candidates,
                )
                refined_raw = coerce_dspy_candidates(getattr(ref_pred, "candidates", []))
                for cand in refined_raw:
                    sanitized = sanitize_greek_supplement(
                        cand.supplement,
                        word_prefix=w_prefix,
                        word_suffix=w_suffix,
                        min_chars=req_min,
                        max_chars=req_max,
                    )
                    if not sanitized:
                        continue
                    norm_san = normalize_greek(sanitized, case_folding="fold", strip_diacritics_flag=True)
                    if norm_san in rejected_norm_set:
                        continue
                    cand_len = _greek_char_len(sanitized)
                    cleaned_cand = GreekCandidate(
                        supplement=sanitized,
                        confidence=cand.confidence,
                        rationale=cand.rationale,
                        attestations=list(cand.attestations or []),
                    )
                    if req_min <= cand_len <= req_max:
                        valid_candidates.append(cleaned_cand)
                    else:
                        fallback_candidates.append(cleaned_cand)
            except Exception:
                logger.exception("Errore durante la fase di self-refinement dei candidati")

        # 5. Integrazione con attestazioni dirette dai passi paralleli recuperati e dall'indice BM25 del corpus
        llm_norm_set: set[str] = {
            normalize_greek(c.supplement, case_folding="fold", strip_diacritics_flag=True)
            for c in valid_candidates
        }
        passage_attestations = extract_parallel_attestations(
            context_with_gap=clean_context,
            retrieved_passages=all_retrieved_passages or retrieved_passages,
            min_chars=req_min,
            max_chars=req_max,
            word_prefix=w_prefix,
            word_suffix=w_suffix,
        )
        passage_att_norm_set: set[str] = {
            normalize_greek(att.supplement, case_folding="fold", strip_diacritics_flag=True)
            for att in passage_attestations
        }

        index_attestation_cands: list[GreekCandidate] = []
        if (
            self.retriever is not None
            and self.top_k_passages > 0
            and hasattr(self.retriever, "lexical_index")
            and (w_prefix or w_suffix)
        ):
            try:
                idx_matches = self.retriever.lexical_index.match_affix_words(
                    word_prefix=w_prefix,
                    word_suffix=w_suffix,
                    min_gap_chars=req_min,
                    max_gap_chars=req_max,
                    top_n=max(num_candidates, 10),
                )
                for _full_w, idx_supp, doc_freq in idx_matches:
                    # Prior lessicale moderato per i candidati estratti dall'indice BM25 senza conferma LLM
                    idx_conf = min(0.68, 0.56 + 0.02 * min(doc_freq, 6))
                    idx_rationale = (
                        ""
                        if self.prompt_profile == "infilling_only"
                        else (
                            f"Ricostruisce la forma lessicale **{_full_w}** attestata in {doc_freq} "
                            f"{'documento' if doc_freq == 1 else 'documenti'} del corpus."
                        )
                    )
                    index_attestation_cands.append(
                        GreekCandidate(
                            supplement=idx_supp,
                            confidence=idx_conf,
                            rationale=idx_rationale,
                        )
                    )
            except Exception:
                logger.exception("Errore durante la ricerca nell'indice lessicale")

        for span_info in retrieved_multi_spans[: max(num_candidates, 8)]:
            mw_supp = str(span_info.get("supplement") or "").strip()
            mw_recon = str(span_info.get("reconstructed_span") or mw_supp).strip()
            mw_df = int(span_info.get("doc_freq", 1) or 1)
            if mw_supp:
                mw_conf = min(0.67, 0.54 + 0.02 * min(mw_df, 6))
                mw_rationale = (
                    ""
                    if self.prompt_profile == "infilling_only"
                    else (
                        f"Ricostruisce la sequenza multi-parola **{mw_recon}** attestata in {mw_df} "
                        f"{'documento' if mw_df == 1 else 'documenti'} del corpus."
                    )
                )
                index_attestation_cands.append(
                    GreekCandidate(
                        supplement=mw_supp,
                        confidence=mw_conf,
                        rationale=mw_rationale,
                    )
                )

        existing_by_norm: dict[str, GreekCandidate] = {}
        for c in valid_candidates:
            norm_c = normalize_greek(c.supplement, case_folding="fold", strip_diacritics_flag=True)
            if norm_c and norm_c not in existing_by_norm:
                existing_by_norm[norm_c] = c

        boosted_llm_norms: set[str] = set()
        index_only_norms: set[str] = set()

        for att in passage_attestations:
            norm_att = normalize_greek(att.supplement, case_folding="fold", strip_diacritics_flag=True)
            if not norm_att or norm_att in rejected_norm_set:
                continue
            if norm_att in existing_by_norm:
                existing = existing_by_norm[norm_att]
                if norm_att in llm_norm_set and norm_att not in boosted_llm_norms:
                    # Bonus sinergico quando un candidato proposto dall'LLM è anche attestato nei passi paralleli
                    existing.confidence = min(0.96, max(existing.confidence, att.confidence) + 0.06)
                    boosted_llm_norms.add(norm_att)
                if att.attestations and not existing.attestations:
                    existing.attestations = list(att.attestations)
                if self.prompt_profile != "infilling_only" and att.rationale and not existing.rationale:
                    existing.rationale = att.rationale
            else:
                if self.prompt_profile == "infilling_only":
                    att.rationale = ""
                valid_candidates.append(att)
                existing_by_norm[norm_att] = att

        for att in index_attestation_cands:
            norm_att = normalize_greek(att.supplement, case_folding="fold", strip_diacritics_flag=True)
            if not norm_att or norm_att in rejected_norm_set:
                continue
            if norm_att in existing_by_norm:
                existing = existing_by_norm[norm_att]
                if norm_att in llm_norm_set and norm_att not in boosted_llm_norms:
                    # Bonus sinergico quando un candidato proposto dall'LLM è confermato nell'indice del corpus
                    existing.confidence = min(0.96, max(existing.confidence, att.confidence) + 0.06)
                    boosted_llm_norms.add(norm_att)
                if self.prompt_profile != "infilling_only" and att.rationale and not existing.rationale:
                    existing.rationale = att.rationale
            else:
                if self.prompt_profile == "infilling_only":
                    att.rationale = ""
                valid_candidates.append(att)
                existing_by_norm[norm_att] = att
                # Traccia i supplementi introdotti solo da match_affix_words (senza LLM né loci similes)
                if norm_att not in passage_att_norm_set:
                    index_only_norms.add(norm_att)

        return dspy.Prediction(
            philological_reasoning=reasoning,
            candidates=valid_candidates,
            fallback_candidates=fallback_candidates,
            retrieved_passages=retrieved_passages,
            all_retrieved_passages=all_retrieved_passages,
            gap_constraints=gap_constraints_str,
            text_category=text_category_prompt,
            text_categories=normalized_categories,
            min_chars=req_min,
            max_chars=req_max,
            word_prefix=w_prefix,
            word_suffix=w_suffix,
            index_only_supplements=sorted(index_only_norms),
        )
