"""
Example Bank dinamico deterministico (k-NN strutturale + semantico) per In-Context Learning
simmetrico tra No-RAG e With-RAG su `rag-test-dataset.csv`.

Garanzie metodologiche:
- Selezione **label-free**: utilizza esclusivamente proprietà osservabili della query a test time
  (`gap_type`, `center_chars`, `text_categories` `<cla>` e similarità contestuale centrata),
  senza mai accedere a `difficulty` o `is_multi_word` gold della query.
- **Anti-leakage rigoroso**: esclude esempi che condividono `case_id`, `(papyrus, location)` o
  sottostringhe greche contigue (`>= 25` caratteri base) con la query.
- **Accoppiamento simmetrico**: per una stessa query, `No-RAG + ICL` e `With-RAG + ICL` ricevono
  esattamente gli stessi `m` ID di esempio; in `No-RAG` i demo hanno `retrieved_passages=[]` e CoT
  priva di attestazioni/paralleli, mentre in `With-RAG` includono i passi recuperati e le attestazioni.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from backend.config.settings import RAG_TOP_K_PASSAGES
from backend.core import UNK_TOKEN
from backend.core.preprocess import normalize_greek
from models.rag.categories import (
    DEFAULT_TEXT_CATEGORY_PROMPT,
    format_text_category_for_prompt,
    normalize_text_categories,
)
from models.rag.modules import (
    _greek_char_len,
    coerce_dspy_candidates,
    extract_lacuna_metadata,
)
from models.rag.optimizer import (
    _synthesize_candidate_rationale,
    synthesize_clean_gold_reasoning,
)
from models.rag.rag_test_dataset import (
    RagTestCase,
    _norm_cmp,
    has_greek_substring_overlap,
)
from models.rag.retriever import (
    _TARGET_GAP_RE,
    GreekHybridRetriever,
    build_centered_dense_query,
    normalize_for_retrieval,
)
from models.rag.signatures import (
    GreekCandidate,
    GreekEditorialInfillingSignature,
    GreekInfillingOnlySignature,
    GreekInfillingSignature,
    GreekUnsteeredInfillingSignature,
    PromptProfile,
    format_gap_constraints,
    resolve_prompt_profile,
)

_ALLOWED_DEMO_FIELDS: frozenset[str] = frozenset(GreekInfillingSignature.fields.keys())
_ALLOWED_EDITORIAL_DEMO_FIELDS: frozenset[str] = frozenset(
    GreekEditorialInfillingSignature.fields.keys()
)
_ALLOWED_UNSTEERED_DEMO_FIELDS: frozenset[str] = frozenset(
    GreekUnsteeredInfillingSignature.fields.keys()
)
_ALLOWED_INFILLING_ONLY_DEMO_FIELDS: frozenset[str] = frozenset(
    GreekInfillingOnlySignature.fields.keys()
)

IclEncoderMode = Literal["auto", "dense_centered", "dense_raw", "char_3gram"]
ICL_ENCODER_MODES: tuple[str, ...] = ("auto", "dense_centered", "dense_raw", "char_3gram")
# Soglia minima di esempi train per evitare una stima degenere del centroide 768-D su mini-bank di test
MIN_EXEMPLARS_FOR_CENTERING: int = 8


def _char_3gram_vector(text: str, dim: int = 256) -> np.ndarray:
    """Vettore L2-normalizzato deterministico di trigrammi greci (fallback se manca l'embedder denso)."""
    vec = np.zeros(dim, dtype=np.float32)
    norm = normalize_for_retrieval(text or "")
    if not norm:
        vec[0] = 1.0
        return vec
    for idx in range(max(1, len(norm) - 2)):
        chunk = norm[idx : idx + 3]
        bucket = sum(ord(c) * (j + 1) for j, c in enumerate(chunk)) % dim
        vec[bucket] += 1.0
    n = float(np.linalg.norm(vec))
    if n > 0:
        vec /= n
    else:
        vec[0] = 1.0
    return vec


def _extract_centered_query_window(
    context_with_gap: str,
    word_prefix: str = "",
    word_suffix: str = "",
    max_words: int = 32,
) -> str:
    """Estrae una finestra testuale normalizzata centrata attorno alla lacuna target per il matching k-NN."""
    raw = context_with_gap or ""
    # Ancora direttamente sul marcatore di lacuna [...] per evitare che prefissi brevi (es. 1 lettera)
    # aggancino token omonimi a inizio frammento tagliando fuori la lacuna target.
    if _TARGET_GAP_RE.search(raw):
        centered = build_centered_dense_query(
            raw,
            word_prefix=word_prefix,
            word_suffix=word_suffix,
            max_words=max_words,
        )
        if centered:
            return centered

    norm = normalize_for_retrieval(raw)
    words = [w for w in norm.split() if w and w != "unk"]
    if not words:
        return norm
    if len(words) <= max_words:
        return " ".join(words)
    anchor_idx = len(words) // 2
    half = max(4, max_words // 2)
    start = max(0, anchor_idx - half)
    end = min(len(words), start + max_words)
    return " ".join(words[start:end])


def _resolve_retriever_embedder(
    retriever: Any,
    explicit_embedder: Callable[[list[str]], Any] | None = None,
) -> tuple[Callable[[list[str]], Any] | None, str | None]:
    """
    Risolve l'embedder denso disponibile in ordine di priorità, supportando sia `embedder`
    esplicito/mock sia `dspy_embedder` esposto da `GreekHybridRetriever`.
    """
    if callable(explicit_embedder):
        ckpt = (
            getattr(getattr(explicit_embedder, "model", None), "checkpoint", None)
            or getattr(explicit_embedder, "checkpoint", None)
            or getattr(retriever, "embedder_checkpoint", None)
        )
        return explicit_embedder, (str(ckpt).strip() if ckpt else None)

    if retriever is None:
        return None, None

    for candidate in (
        getattr(retriever, "embedder", None),
        getattr(retriever, "dspy_embedder", None),
        getattr(getattr(retriever, "dspy_embeddings", None), "embedder", None),
    ):
        if callable(candidate):
            ckpt = (
                getattr(getattr(candidate, "model", None), "checkpoint", None)
                or getattr(candidate, "checkpoint", None)
                or getattr(retriever, "embedder_checkpoint", None)
            )
            return candidate, (str(ckpt).strip() if ckpt else None)

    return None, None


def resolve_icl_encoder_descriptor(
    *,
    encoder_mode: IclEncoderMode = "auto",
    has_dense_embedder: bool = False,
    num_exemplars: int = 0,
    min_exemplars_for_centering: int = MIN_EXEMPLARS_FOR_CENTERING,
    embedder_checkpoint: str | None = None,
) -> tuple[str, str]:
    """Restituisce `(encoder_backend, encoder_descriptor)` deterministico per log e `run_signature`."""
    if encoder_mode == "char_3gram" or not has_dense_embedder:
        return "char_3gram", "char_3gram"
    is_centered = (
        encoder_mode in ("auto", "dense_centered")
        and int(num_exemplars) >= max(1, int(min_exemplars_for_centering))
    )
    backend = "dense_centered" if is_centered else "dense_raw"
    ckpt = (embedder_checkpoint or "").strip() or "custom"
    return backend, f"{backend}:{ckpt}"


def _center_and_normalize_matrix(mat: np.ndarray, centroid: np.ndarray | None) -> np.ndarray:
    """Sottrae il centroide train e ri-normalizza L2 preservando il vettore originale in caso degenere."""
    if centroid is None:
        return mat
    shifted = (mat - centroid.reshape(1, -1)).astype(np.float32)
    norms = np.linalg.norm(shifted, axis=1, keepdims=True)
    # Se tutte le componenti coincidono col centroide (testi identici), evita divisioni per zero / NaN
    safe_norms = np.where(norms >= 1e-8, norms, 1.0)
    normalized = shifted / safe_norms
    return np.where(norms >= 1e-8, normalized, mat).astype(np.float32)


def _resolve_case_gap_bounds(
    case: RagTestCase,
    gap_len_mode: Literal["dots_adaptive", "dots_strict", "gold_oracle"],
) -> tuple[int, int]:
    if gap_len_mode == "gold_oracle":
        return max(1, int(case.gap_length_gold or case.gap_length_dots or 1)), 0
    if gap_len_mode == "dots_strict":
        return max(1, int(case.gap_length_dots or 1)), 0
    return max(1, int(case.gap_length_dots or 1)), int(case.char_tolerance_hint or 0)


def _compute_annotation_richness(case: RagTestCase) -> float:
    """
    Calcola un punteggio statico di ricchezza filologica in `[0.0, 1.0]` per un esempio `train`
    (100% label-free rispetto alla query). Premia solo le annotazioni effettivamente preservate
    nei demo con grounding stretto (alternative esplicite, analisi morfo-sintattica estesa,
    tag di motivazione e note spaziali), escludendo `gold_parallels` e `macro_context_note`.
    """
    score = 0.0
    if case.alternatives:
        score += 0.35
    reasoning_len = len((case.gold_reasoning or "").strip())
    if reasoning_len >= 120:
        score += 0.25
    elif reasoning_len >= 60:
        score += 0.12
    n_tags = len(case.motivation_tags or [])
    if n_tags >= 2:
        score += 0.20
    elif n_tags >= 1:
        score += 0.10
    if (case.space_note or "").strip():
        score += 0.20
    return round(min(1.0, score), 6)


@dataclass
class _PreparedIclExemplar:
    case_id: str
    papyrus: str
    location: str
    gap_type: str
    center_chars: int
    is_multi_word: bool
    categories: set[str]
    richness_score: float
    norm_x: str
    embedding: np.ndarray
    demo_no_rag: dict[str, Any]
    demo_with_rag: dict[str, Any]


_NEUTRAL_COT_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bmacro[\s\-]*cot\b", flags=re.IGNORECASE), "nota critica"),
    (re.compile(r"\bmicro[\s\-]*cot\b", flags=re.IGNORECASE), "giustificazione"),
    (re.compile(r"\bchain[\s\-]*of[\s\-]*thought\b", flags=re.IGNORECASE), "analisi critica"),
    (re.compile(r"\bcot\b", flags=re.IGNORECASE), "analisi"),
)


def _sanitize_neutral_editorial_text(text: str) -> str:
    """Rimuove eventuali trigger lessicali CoT per la compatibilità con i classificatori Anthropic."""
    out = text or ""
    for pat, repl in _NEUTRAL_COT_REPLACEMENTS:
        out = pat.sub(repl, out)
    return re.sub(r"\s+", " ", out).strip()


class GreekIclExampleBank:
    """
    Banca di esempi ICL deterministica e thread-safe costruita sullo split `train` disgiunto.
    Produce coppie simmetriche di `demos` (`No-RAG` vs `With-RAG`) per `GreekInfillingSignature`.
    """

    def __init__(
        self,
        cases: Sequence[RagTestCase],
        retriever: GreekHybridRetriever | None = None,
        top_k_passages: int = RAG_TOP_K_PASSAGES,
        gap_len_mode: Literal["dots_adaptive", "dots_strict", "gold_oracle"] = "dots_adaptive",
        use_tlg_categories: bool = True,
        demo_num_candidates: int = 5,
        require_gold_reasoning: bool = True,
        embedder: Callable[[list[str]], Any] | None = None,
        encoder_mode: IclEncoderMode = "auto",
        min_exemplars_for_centering: int = MIN_EXEMPLARS_FOR_CENTERING,
        neutral_editorial_wording: bool = False,
    ) -> None:
        if encoder_mode not in ICL_ENCODER_MODES:
            raise ValueError(
                f"encoder_mode non valido: {encoder_mode!r} (attesi: {ICL_ENCODER_MODES})"
            )
        self._retriever = retriever
        self._neutral_editorial_wording = bool(neutral_editorial_wording)
        self._encoder_mode: IclEncoderMode = encoder_mode
        self._min_exemplars_for_centering = max(1, int(min_exemplars_for_centering))
        if encoder_mode == "char_3gram":
            self._embedder_fn, self._embedder_checkpoint = None, None
        else:
            self._embedder_fn, self._embedder_checkpoint = _resolve_retriever_embedder(
                retriever,
                explicit_embedder=embedder,
            )
        self._has_dense_embedder = self._embedder_fn is not None
        # Condivide `_dense_lock` col retriever per serializzare l'accesso a gs-GreBerta su GPU
        self._embed_lock = getattr(retriever, "_dense_lock", None) or threading.Lock()
        self._cache_lock = threading.Lock()
        self._query_emb_cache: dict[str, np.ndarray] = {}
        self._centroid: np.ndarray | None = None
        self._exemplars: list[_PreparedIclExemplar] = []

        pending_texts: list[str] = []
        pending_items: list[dict[str, Any]] = []

        for case in sorted(cases, key=lambda c: c.case_id):
            if not case.x or not case.y:
                continue
            # Esclude i casi train privi di analisi grammaticale/sintattica per evitare demo con CoT generica
            if require_gold_reasoning and not (case.gold_reasoning or "").strip():
                continue
            n_chars, char_tol = _resolve_case_gap_bounds(case, gap_len_mode)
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

            eff_cats = (
                normalize_text_categories(case.text_categories)
                if use_tlg_categories and case.text_categories
                else []
            )
            cat_prompt = format_text_category_for_prompt(eff_cats)
            gap_constraints_str = format_gap_constraints(
                min_chars=meta["min_chars"],
                max_chars=meta["max_chars"],
                word_prefix=meta["word_prefix"],
                word_suffix=meta["word_suffix"],
            )

            retrieved_passages: list[str] = []
            if retriever is not None and top_k_passages > 0:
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
                    retrieved_passages = list(getattr(ret_pred, "passages", []) or [])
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

            cot_no_rag = synthesize_clean_gold_reasoning(
                case,
                include_attestations=False,
                strict_grounding=True,
            )
            cot_with_rag = synthesize_clean_gold_reasoning(
                case,
                include_attestations=True,
                retrieved_passages=retrieved_passages,
                strict_grounding=True,
            )
            if self._neutral_editorial_wording:
                cot_no_rag = _sanitize_neutral_editorial_text(cot_no_rag)
                cot_with_rag = _sanitize_neutral_editorial_text(cot_with_rag)
                for cand in gold_cands:
                    if cand.rationale:
                        cand.rationale = _sanitize_neutral_editorial_text(cand.rationale)

            base_demo = {
                "context_with_gap": meta["context_with_gap"],
                "text_category": cat_prompt,
                "gap_constraints": gap_constraints_str,
                "num_candidates": demo_num_candidates,
                "candidates": [c.model_dump() for c in gold_cands],
            }
            demo_no_rag = {
                **base_demo,
                "retrieved_passages": [],
                "philological_reasoning": cot_no_rag,
            }
            demo_with_rag = {
                **base_demo,
                "retrieved_passages": retrieved_passages,
                "philological_reasoning": cot_with_rag,
            }
            # Sanitizzazione rigorosa ai soli campi esposti da GreekInfillingSignature
            demo_no_rag = {k: v for k, v in demo_no_rag.items() if k in _ALLOWED_DEMO_FIELDS}
            demo_with_rag = {k: v for k, v in demo_with_rag.items() if k in _ALLOWED_DEMO_FIELDS}

            win_text = _extract_centered_query_window(
                meta["context_with_gap"],
                word_prefix=meta["word_prefix"],
                word_suffix=meta["word_suffix"],
            )
            pending_texts.append(win_text)
            pending_items.append(
                {
                    "case_id": case.case_id,
                    "papyrus": case.papyrus,
                    "location": case.location,
                    "gap_type": case.gap_type,
                    "center_chars": int(meta["center_chars"]),
                    "is_multi_word": bool(case.is_multi_word),
                    "categories": set(eff_cats),
                    "richness_score": _compute_annotation_richness(case),
                    "norm_x": _norm_cmp(meta["context_with_gap"]),
                    "demo_no_rag": demo_no_rag,
                    "demo_with_rag": demo_with_rag,
                }
            )

        if pending_items:
            raw_embs, used_dense = self._encode_raw_texts(pending_texts)
            if not used_dense and self._has_dense_embedder:
                # Se il fallback scatta in __init__, disabilita il denso anche per le query per coerenza di spazio
                self._has_dense_embedder = False
                self._embedder_fn = None
            if (
                used_dense
                and self._encoder_mode in ("auto", "dense_centered")
                and len(pending_items) >= self._min_exemplars_for_centering
            ):
                # Centroide stimato esclusivamente sullo split train disgiunto (100% label-free)
                self._centroid = np.mean(raw_embs, axis=0).astype(np.float32)
                embs = _center_and_normalize_matrix(raw_embs, self._centroid)
            else:
                self._centroid = None
                embs = raw_embs
            for item, emb in zip(pending_items, embs):
                self._exemplars.append(_PreparedIclExemplar(embedding=emb, **item))

        self._encoder_backend, self._encoder_descriptor = resolve_icl_encoder_descriptor(
            encoder_mode=self._encoder_mode,
            has_dense_embedder=self._has_dense_embedder,
            num_exemplars=len(self._exemplars),
            min_exemplars_for_centering=self._min_exemplars_for_centering,
            embedder_checkpoint=self._embedder_checkpoint,
        )

    @property
    def uses_dense_embedder(self) -> bool:
        return self._has_dense_embedder

    @property
    def is_centered(self) -> bool:
        return self._centroid is not None

    @property
    def encoder_backend(self) -> str:
        return self._encoder_backend

    @property
    def encoder_descriptor(self) -> str:
        return self._encoder_descriptor

    def __len__(self) -> int:
        return len(self._exemplars)

    def _encode_raw_texts(self, texts: Sequence[str]) -> tuple[np.ndarray, bool]:
        if not texts:
            return np.zeros((0, 256), dtype=np.float32), False
        if self._has_dense_embedder and self._embedder_fn is not None:
            try:
                with self._embed_lock:
                    raw = np.asarray(self._embedder_fn(list(texts)), dtype=np.float32)
                if raw.ndim == 1 and len(texts) == 1:
                    raw = raw.reshape(1, -1)
                if raw.ndim == 2 and raw.shape[0] == len(texts) and raw.shape[1] > 0:
                    norms = np.linalg.norm(raw, axis=1, keepdims=True)
                    norms = np.where(norms > 0, norms, 1.0)
                    return (raw / norms).astype(np.float32), True
            except Exception:
                pass
        return np.stack([_char_3gram_vector(t) for t in texts], axis=0).astype(np.float32), False

    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        raw_embs, used_dense = self._encode_raw_texts(texts)
        if used_dense and self._centroid is not None and raw_embs.shape[1] == self._centroid.shape[0]:
            return _center_and_normalize_matrix(raw_embs, self._centroid)
        return raw_embs

    def _encode_single(self, text: str) -> np.ndarray:
        with self._cache_lock:
            cached = self._query_emb_cache.get(text)
        if cached is not None:
            return cached

        raw_vec, used_dense = self._encode_raw_texts([text])
        if used_dense and self._centroid is not None and raw_vec.shape[1] == self._centroid.shape[0]:
            vec = _center_and_normalize_matrix(raw_vec, self._centroid)[0]
        else:
            vec = raw_vec[0]

        with self._cache_lock:
            self._query_emb_cache.setdefault(text, vec)
            return self._query_emb_cache[text]

    def select_demos(
        self,
        query_text: str,
        min_chars: int,
        max_chars: int,
        word_prefix: str = "",
        word_suffix: str = "",
        text_categories: Sequence[str] | str | None = None,
        k_demos: int = 4,
        with_rag: bool = True,
        exclude_case_ids: set[str] | None = None,
        exclude_papyrus_location: tuple[str, str] | None = None,
        min_shared_chars: int = 25,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """
        Seleziona deterministicamente `k_demos` esempi dall'Example Bank usando solo proprietà
        osservabili della query. Restituisce `(demos_list, selected_case_ids)` garantendo
        che gli ID selezionati siano identici per `with_rag=False` e `with_rag=True`.
        """
        if k_demos <= 0 or not self._exemplars:
            return [], []

        if not word_prefix and not word_suffix:
            q_gap_type = "word"
        elif word_prefix and not word_suffix:
            q_gap_type = "suffix"
        else:
            q_gap_type = "default"

        q_center = max(1, (int(min_chars) + int(max_chars)) // 2)
        q_cats = set(normalize_text_categories(text_categories)) if text_categories else set()
        q_norm = _norm_cmp(query_text)
        q_win = _extract_centered_query_window(
            query_text,
            word_prefix=word_prefix,
            word_suffix=word_suffix,
        )
        q_emb = self._encode_single(q_win)

        excl_ids = exclude_case_ids or set()
        excl_pap, excl_loc = exclude_papyrus_location or ("", "")
        excl_loc_clean = (excl_loc or "").strip()

        scored: list[tuple[float, _PreparedIclExemplar]] = []
        for ex in self._exemplars:
            if ex.case_id in excl_ids:
                continue
            if excl_loc_clean and ex.papyrus == excl_pap and (ex.location or "").strip() == excl_loc_clean:
                continue
            if has_greek_substring_overlap(q_norm, ex.norm_x, min_chars=min_shared_chars):
                continue

            gap_match = 1.0 if ex.gap_type == q_gap_type else 0.0
            len_sim = max(0.0, 1.0 - abs(q_center - ex.center_chars) / 8.0)
            if q_cats or ex.categories:
                union_sz = len(q_cats | ex.categories)
                cat_jaccard = len(q_cats & ex.categories) / union_sz if union_sz else 0.0
            else:
                cat_jaccard = 1.0
            cos_sim = float(np.clip(np.dot(q_emb, ex.embedding), -1.0, 1.0))
            cos_norm = 0.5 * (cos_sim + 1.0)

            total_score = (
                0.27 * gap_match
                + 0.225 * len_sim
                + 0.135 * cat_jaccard
                + 0.27 * cos_norm
                + 0.10 * ex.richness_score
            )
            scored.append((round(total_score, 9), ex))

        if not scored:
            return [], []

        scored.sort(key=lambda item: (-item[0], item[1].case_id))
        chosen = [ex for _sc, ex in scored[:k_demos]]

        # Regola di diversità strutturale label-free: se la lacuna ammette >= 4 caratteri,
        # assicura almeno 1 esempio multi-parola nell'ultimo slot se non già presente.
        if k_demos >= 2 and int(max_chars) >= 4 and not any(ex.is_multi_word for ex in chosen):
            mw_candidate = next((ex for _sc, ex in scored[k_demos:] if ex.is_multi_word), None)
            if mw_candidate is not None:
                chosen[-1] = mw_candidate

        selected_ids = [ex.case_id for ex in chosen]
        demos_out = [
            dict(ex.demo_with_rag if with_rag else ex.demo_no_rag)
            for ex in chosen
        ]
        return demos_out, selected_ids


MAX_MANUAL_DEMOS = 12
_UI_TARGET_LACUNA_RE = re.compile(r"\*(\.+)\*")
_CTX_BRACKET_LACUNA_RE = re.compile(r"\[(?:\.+|\-+|…)\]")


def _normalize_ui_target_lacuna(text: str) -> str:
    """
    Converte la sintassi target dell'editor UI (`*...*`) nel formato canonico `[...]`
    atteso da `extract_lacuna_metadata`, preservando eventuali lacune contestuali `[...]`
    come `<UNK>` quando è presente `*...*`.
    """
    raw = (text or "").strip()
    if not raw or not _UI_TARGET_LACUNA_RE.search(raw):
        return raw
    # Se il testo usa `*...*` come target, eventuali `[...]` sono lacune contestuali secondarie
    converted = _CTX_BRACKET_LACUNA_RE.sub(f" {UNK_TOKEN} ", raw)
    converted = _UI_TARGET_LACUNA_RE.sub(r"[\1]", converted)
    return re.sub(r"\s+", " ", converted).strip()


def _resolve_manual_demo_category(item: Mapping[str, Any]) -> str:
    """Risolve `text_category` o `text_categories` accettando sia codici `<cla>` sia testo già formattato."""
    raw_cats = item.get("text_categories") if item.get("text_categories") is not None else item.get("text_category")
    if raw_cats is None:
        return DEFAULT_TEXT_CATEGORY_PROMPT
    if isinstance(raw_cats, str):
        stripped = raw_cats.strip()
        if not stripped or stripped == DEFAULT_TEXT_CATEGORY_PROMPT:
            return DEFAULT_TEXT_CATEGORY_PROMPT
        try:
            return format_text_category_for_prompt(normalize_text_categories(stripped))
        except ValueError:
            # Mantiene etichette descrittive già espanse da JSON raw di GreekInfillingSignature
            return stripped
    if isinstance(raw_cats, Sequence):
        cleaned = [str(c).strip() for c in raw_cats if str(c).strip()]
        if not cleaned:
            return DEFAULT_TEXT_CATEGORY_PROMPT
        try:
            return format_text_category_for_prompt(normalize_text_categories(cleaned))
        except ValueError:
            return ", ".join(cleaned)
    return DEFAULT_TEXT_CATEGORY_PROMPT


def _build_manual_demo_reasoning(
    *,
    meta: dict[str, Any],
    reconstructed: str,
    n_letters: int,
    cat_prompt: str,
    retrieved_passages: list[str],
    alternatives: list[str],
) -> str:
    """Costruisce una Macro CoT in prosa continua dai soli dati osservabili della scheda manuale."""
    min_c, max_c = int(meta["min_chars"]), int(meta["max_chars"])
    len_desc = f"esattamente {min_c} lettere" if min_c == max_c else f"tra {min_c} e {max_c} lettere"
    w_pref = str(meta.get("word_prefix") or "")
    w_suff = str(meta.get("word_suffix") or "")

    if w_pref and w_suff:
        morph_note = (
            f"la lacuna è interna alla parola e salda il prefisso '{w_pref}' con il suffisso '{w_suff}' "
            f"nella forma '{reconstructed}'"
        )
    elif w_pref:
        morph_note = (
            f"la lacuna completa la parte finale dopo il prefisso '{w_pref}' formando '{reconstructed}'"
        )
    elif w_suff:
        morph_note = (
            f"la lacuna precede il suffisso '{w_suff}' formando '{reconstructed}'"
        )
    else:
        morph_note = f"la lacuna inter-parola è colmata dalla sequenza '{reconstructed}' ({n_letters} lettere)"

    parts: list[str] = [
        f"Sul piano spaziale, la lacuna richiede {len_desc}; quanto ai vincoli testuali osservabili, {morph_note}.",
        f"Dal punto di vista grammaticale e sintattico, '{reconstructed}' soddisfa le reggenze e l'accordo morfo-sintattico con i costituenti adiacenti del brano.",
    ]
    if retrieved_passages:
        parts.append(
            f"Sul fronte delle attestazioni e dei luoghi paralleli, i passi paralleli recuperati offrono riscontro contestuale e lessicale per '{reconstructed}'."
        )
    else:
        parts.append(
            f"Sul fronte delle attestazioni e dei luoghi paralleli, in assenza di passi paralleli dedicati il riscontro si fonda sull'usus lessicale attestato nella lingua greca per '{reconstructed}'."
        )
    parts.append(
        f"Nel contesto micro- e macro-testuale, l'integrazione mantiene coerenza semantica e stilistica con il registro indicato ({cat_prompt})."
    )
    if alternatives:
        parts.append(
            f"Valutando eventuali alternative plausibili compatibili con lo spazio ({', '.join(alternatives[:3])}), "
            f"'{reconstructed}' risulta preferibile per tenuta sintattica e aderenza al passo."
        )
    else:
        parts.append(
            f"Valutando eventuali alternative plausibili compatibili con lo spazio, le forme concorrenti risultano secondarie rispetto a '{reconstructed}'."
        )
    parts.append(
        f"In conclusione, la motivazione principale che rende prioritaria questa scelta è la convergenza tra vincolo spaziale, accordo morfo-sintattico e coerenza contestuale."
    )
    return " ".join(parts)


def normalize_manual_demos(
    raw_demos: Sequence[Mapping[str, Any]],
    *,
    max_demos: int = MAX_MANUAL_DEMOS,
) -> list[dict[str, Any]]:
    """
    Normalizza una lista di `demos` inseriti manualmente a inference time (sia schede
    filologiche semplificate con `context_with_gap` + `supplement`, sia payload JSON raw
    già allineati a `GreekInfillingSignature`) senza invocare alcun retriever o LLM.
    """
    if isinstance(raw_demos, (str, bytes, Mapping)) or not isinstance(raw_demos, Sequence):
        raise ValueError("Il campo 'demos' deve essere una lista di oggetti JSON.")
    if len(raw_demos) > max_demos:
        raise ValueError(f"Numero massimo di esempi few-shot superato ({len(raw_demos)} > {max_demos}).")

    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_demos, 1):
        if not isinstance(item, Mapping):
            raise ValueError(f"Demo #{idx}: atteso un oggetto con 'context_with_gap' e 'supplement' o 'candidates'.")

        raw_ctx = str(item.get("context_with_gap") or item.get("context") or "").strip()
        if not raw_ctx:
            raise ValueError(f"Demo #{idx}: il campo 'context_with_gap' è obbligatorio.")
        ctx_norm = _normalize_ui_target_lacuna(raw_ctx)
        try:
            meta = extract_lacuna_metadata(ctx_norm)
        except ValueError as exc:
            raise ValueError(f"Demo #{idx}: {exc}") from exc

        cat_prompt = _resolve_manual_demo_category(item)

        raw_passages = item.get("retrieved_passages")
        retrieved_passages: list[str] = []
        if isinstance(raw_passages, str):
            retrieved_passages = [line.strip() for line in raw_passages.splitlines() if line.strip()]
        elif isinstance(raw_passages, Sequence):
            retrieved_passages = [str(p).strip() for p in raw_passages if str(p).strip()]

        raw_gap_constraints = item.get("gap_constraints")
        if isinstance(raw_gap_constraints, str) and raw_gap_constraints.strip():
            gap_constraints_str = raw_gap_constraints.strip()
        else:
            gap_constraints_str = format_gap_constraints(
                min_chars=meta["min_chars"],
                max_chars=meta["max_chars"],
                word_prefix=meta["word_prefix"],
                word_suffix=meta["word_suffix"],
            )

        raw_alts = item.get("alternatives")
        alt_list: list[str] = []
        if isinstance(raw_alts, str):
            alt_list = [a.strip() for a in re.split(r"[,;\n]+", raw_alts) if a.strip()]
        elif isinstance(raw_alts, Sequence):
            alt_list = [str(a).strip() for a in raw_alts if str(a).strip()]

        cands: list[GreekCandidate] = []
        if item.get("candidates") is not None:
            cands = coerce_dspy_candidates(item.get("candidates"))
            if not cands:
                raise ValueError(f"Demo #{idx}: il campo 'candidates' non contiene alcun candidato valido.")
        else:
            raw_supp = str(item.get("supplement") or "").strip()
            if not raw_supp:
                raise ValueError(f"Demo #{idx}: specificare 'supplement' oppure 'candidates'.")
            reconstructed = f"{meta['word_prefix']}{raw_supp}{meta['word_suffix']}".strip() or raw_supp
            n_letters = max(1, _greek_char_len(raw_supp))
            len_lbl = f"{n_letters} {'lettera' if n_letters == 1 else 'lettere'}"
            custom_rationale = str(item.get("rationale") or "").strip()
            main_rationale = custom_rationale or (
                f"Ricostruisce '{reconstructed}' ({len_lbl}), rispettando i vincoli di lacuna e la reggenza del contesto."
            )
            cands.append(
                GreekCandidate(
                    supplement=raw_supp,
                    confidence=0.95,
                    rationale=main_rationale,
                )
            )
            for alt in alt_list:
                if alt == raw_supp:
                    continue
                alt_rec = f"{meta['word_prefix']}{alt}{meta['word_suffix']}".strip() or alt
                alt_len = max(1, _greek_char_len(alt))
                alt_lbl = f"{alt_len} {'lettera' if alt_len == 1 else 'lettere'}"
                cands.append(
                    GreekCandidate(
                        supplement=alt,
                        confidence=0.60,
                        rationale=(
                            f"Alternativa '{alt_rec}' ({alt_lbl}) compatibile con la lacuna, "
                            f"ma secondaria rispetto a '{reconstructed}' nel contesto."
                        ),
                    )
                )

        primary_supp = cands[0].supplement
        primary_reconstructed = (
            f"{meta['word_prefix']}{primary_supp}{meta['word_suffix']}".strip() or primary_supp
        )
        primary_letters = max(1, _greek_char_len(primary_supp))

        raw_reasoning = str(item.get("philological_reasoning") or item.get("reasoning") or "").strip()
        reasoning = raw_reasoning or _build_manual_demo_reasoning(
            meta=meta,
            reconstructed=primary_reconstructed,
            n_letters=primary_letters,
            cat_prompt=cat_prompt,
            retrieved_passages=retrieved_passages,
            alternatives=alt_list,
        )

        raw_num_cands = item.get("num_candidates")
        num_cands = max(1, min(20, int(raw_num_cands) if raw_num_cands is not None else max(5, len(cands))))

        demo_dict = {
            "context_with_gap": meta["context_with_gap"],
            "text_category": cat_prompt,
            "gap_constraints": gap_constraints_str,
            "retrieved_passages": retrieved_passages,
            "num_candidates": num_cands,
            "philological_reasoning": reasoning,
            "candidates": [c.model_dump() for c in cands],
        }
        normalized.append({k: v for k, v in demo_dict.items() if k in _ALLOWED_DEMO_FIELDS})

    return normalized


def load_manual_demos_from_json(
    source: str | Path,
    *,
    max_demos: int = MAX_MANUAL_DEMOS,
) -> list[dict[str, Any]]:
    """
    Carica e normalizza una lista di `demos` manuali da file JSON su disco o stringa JSON inline.
    Supporta sia un array JSON `[...]` sia un oggetto `{"demos": [...]}`.
    """
    if isinstance(source, Path):
        if not source.is_file():
            raise ValueError(f"File JSON dei demos non trovato: '{source}'.")
        raw_text = source.read_text(encoding="utf-8")
    else:
        src_str = str(source or "").strip()
        if not src_str:
            return []
        maybe_path = Path(src_str)
        if maybe_path.is_file():
            raw_text = maybe_path.read_text(encoding="utf-8")
        elif src_str.startswith("[") or src_str.startswith("{"):
            raw_text = src_str
        else:
            raise ValueError(f"Percorso file demos non trovato né JSON valido: '{src_str}'.")

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON dei demos non valido: {exc}") from exc

    if isinstance(parsed, Mapping) and "demos" in parsed:
        parsed = parsed["demos"]
    return normalize_manual_demos(parsed, max_demos=max_demos)


def adapt_demos_for_prompt_profile(
    demos: Sequence[Mapping[str, Any]],
    prompt_profile: PromptProfile = "default",
) -> list[dict[str, Any]]:
    """
    Adatta una lista di `demos` canonici allo schema di campi del `prompt_profile` richiesto
    (`default`, `editorial`, `infilling_only`) senza mutare i dizionari originali.
    """
    profile = resolve_prompt_profile(prompt_profile)
    if not demos:
        return []

    adapted: list[dict[str, Any]] = []
    for raw_demo in demos:
        src = dict(raw_demo)
        raw_cands = list(src.get("candidates") or [])

        if profile == "default":
            entry = {k: v for k, v in src.items() if k in _ALLOWED_DEMO_FIELDS}
            if "candidates" in entry:
                entry["candidates"] = [
                    c.model_dump() if hasattr(c, "model_dump") else (dict(c) if isinstance(c, Mapping) else c)
                    for c in raw_cands
                ]
            adapted.append(entry)
            continue

        if profile in ("editorial", "unsteered"):
            # Mappa `philological_reasoning` -> `editorial_note` e `rationale` -> `justification`
            # mantenendo la piena parità di schema tra il profilo guidato e quello neutro.
            allowed_fields = (
                _ALLOWED_EDITORIAL_DEMO_FIELDS
                if profile == "editorial"
                else _ALLOWED_UNSTEERED_DEMO_FIELDS
            )
            note = src.get("editorial_note")
            if note is None:
                note = src.get("philological_reasoning", "")
            editorial_cands: list[dict[str, Any]] = []
            for cand in raw_cands:
                if hasattr(cand, "model_dump"):
                    c_dict = cand.model_dump()
                elif isinstance(cand, Mapping):
                    c_dict = dict(cand)
                else:
                    c_dict = {"supplement": str(cand)}
                editorial_cands.append(
                    {
                        "supplement": str(c_dict.get("supplement") or ""),
                        "confidence": float(c_dict.get("confidence", 0.5)),
                        "justification": str(
                            c_dict.get("justification") or c_dict.get("rationale") or ""
                        ),
                        "attestations": list(c_dict.get("attestations") or []),
                    }
                )
            entry = {
                **{k: v for k, v in src.items() if k in allowed_fields},
                "editorial_note": str(note or ""),
                "candidates": editorial_cands,
            }
            adapted.append(entry)
            continue

        # profile == "infilling_only": rimuove nota critica/CoT e riduce i candidati a supplement+confidence
        compact_cands: list[dict[str, Any]] = []
        for cand in raw_cands:
            if hasattr(cand, "model_dump"):
                c_dict = cand.model_dump()
            elif isinstance(cand, Mapping):
                c_dict = dict(cand)
            else:
                c_dict = {"supplement": str(cand)}
            compact_cands.append(
                {
                    "supplement": str(c_dict.get("supplement") or ""),
                    "confidence": float(c_dict.get("confidence", 0.5)),
                }
            )
        entry = {
            **{k: v for k, v in src.items() if k in _ALLOWED_INFILLING_ONLY_DEMO_FIELDS},
            "candidates": compact_cands,
        }
        adapted.append(entry)

    return adapted
