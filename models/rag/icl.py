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

import re
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from backend.config.settings import RAG_TOP_K_PASSAGES
from backend.core.preprocess import normalize_greek
from models.rag.categories import format_text_category_for_prompt, normalize_text_categories
from models.rag.modules import _greek_char_len, extract_lacuna_metadata
from models.rag.optimizer import (
    _synthesize_candidate_rationale,
    synthesize_clean_gold_reasoning,
)
from models.rag.rag_test_dataset import (
    RagTestCase,
    _norm_cmp,
    has_greek_substring_overlap,
)
from models.rag.retriever import GreekHybridRetriever, normalize_for_retrieval
from models.rag.signatures import GreekCandidate, GreekInfillingSignature, format_gap_constraints

_ALLOWED_DEMO_FIELDS: frozenset[str] = frozenset(GreekInfillingSignature.fields.keys())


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
    norm = normalize_for_retrieval(context_with_gap or "")
    words = [w for w in norm.split() if w and w != "unk"]
    if not words:
        return norm
    if len(words) <= max_words:
        return " ".join(words)
    # Se presenti affissi, centra la ricerca attorno al token più vicino agli affissi
    pref_norm = normalize_for_retrieval(word_prefix) if word_prefix else ""
    suff_norm = normalize_for_retrieval(word_suffix) if word_suffix else ""
    anchor_idx = len(words) // 2
    for idx, w in enumerate(words):
        if (pref_norm and w.startswith(pref_norm)) or (suff_norm and w.endswith(suff_norm)):
            anchor_idx = idx
            break
    half = max(4, max_words // 2)
    start = max(0, anchor_idx - half)
    end = min(len(words), start + max_words)
    return " ".join(words[start:end])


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
    ) -> None:
        self._retriever = retriever
        self._has_dense_embedder = bool(
            retriever is not None and callable(getattr(retriever, "embedder", None))
        )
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
            embs = self._encode_texts(pending_texts)
            for item, emb in zip(pending_items, embs):
                self._exemplars.append(_PreparedIclExemplar(embedding=emb, **item))

    def __len__(self) -> int:
        return len(self._exemplars)

    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if self._has_dense_embedder and self._retriever is not None:
            try:
                raw = np.asarray(self._retriever.embedder(list(texts)), dtype=np.float32)
                if raw.ndim == 2 and raw.shape[0] == len(texts):
                    norms = np.linalg.norm(raw, axis=1, keepdims=True)
                    norms = np.where(norms > 0, norms, 1.0)
                    return raw / norms
            except Exception:
                pass
        return np.stack([_char_3gram_vector(t) for t in texts], axis=0)

    def _encode_single(self, text: str) -> np.ndarray:
        return self._encode_texts([text])[0]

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
