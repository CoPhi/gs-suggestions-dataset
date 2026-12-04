"""
Modulo di Indicizzazione e Retrieval Ibrido per Documenti in Greco Antico (`data/`).

Combina:
1. Retrieval Semantico Denso tramite `dspy.Embedder` e `dspy.Embeddings` (basato sui modelli
   BERT per il greco antico del progetto, es. `CNR-ILC/gs-GreBerta` o `bowphs/GreBerta`).
2. Retrieval Lessicale e Morfologico tramite BM25 Okapi su word token e character n-grammi
   del testo greco normalizzato (fondamentale per intercettare radici parziali `word_prefix`
   e `word_suffix` adiacenti alla lacuna `[...]`).
3. Fusione dei ranking tramite Reciprocal Rank Fusion (RRF) e filtro anti-data-leakage
   per evitare di recuperare il blocco identico al test case durante i benchmark.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pickle
import random
import re
import threading
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

import dspy
import numpy as np
import torch

from backend.config.settings import (
    DATA_PATH,
    RAG_DEFAULT_EMBEDDER,
    RAG_DEFAULT_MAX_PASSAGES,
    RAG_EXTRA_DATA_PATH,
    RAG_INDEX_DIR,
    RAG_TOP_K_PASSAGES,
)
from backend.core.cleaner import check_ab, load_abs
from backend.core.model_cache import shared_bert_cache
from backend.core.preprocess import (
    normalize_greek,
    process_editorial_marks,
    remove_punctuation,
    transpile,
)


def _has_faiss() -> bool:
    """Verifica se la libreria `faiss` è installata nell'ambiente corrente."""
    try:
        import faiss  # noqa: F401

        return True
    except ImportError:
        return False


_PASSAGE_HEADER_REGEX = re.compile(r"^\[Corpus:\s*([^\]|]+?)(?:\s*\|\s*([^\]]+?))?\]\s*(.*)$", re.DOTALL)


def _strip_passage_header(passage: str) -> str:
    """Rimuove eventuale intestazione `[Corpus: ...]` dal passaggio per il confronto testuale."""
    return re.sub(r"^\[Corpus:[^\]]*\]\s*", "", passage).strip()


def parse_passage_metadata(raw_passage: str) -> dict[str, str]:
    """
    Estrae i metadati bibliografici di provenienza dall'intestazione standard
    `[Corpus: <corpus_id> | <source_id>] <testo>` dei passaggi indicizzati nel RAG.
    """
    if not raw_passage:
        return {"corpus_id": "unknown", "source_id": "", "passage": "", "raw_passage": ""}

    match = _PASSAGE_HEADER_REGEX.match(raw_passage.strip())
    if match:
        corpus_id = (match.group(1) or "unknown").strip()
        source_id = (match.group(2) or "").strip()
        clean_text = (match.group(3) or "").strip()
        return {
            "corpus_id": corpus_id,
            "source_id": source_id,
            "passage": clean_text,
            "raw_passage": raw_passage.strip(),
        }

    return {
        "corpus_id": "corpus",
        "source_id": "",
        "passage": raw_passage.strip(),
        "raw_passage": raw_passage.strip(),
    }


def normalize_for_retrieval(text: str) -> str:
    """
    Normalizza una stringa in greco antico (rimuovendo lacune, markup editoriale,
    diacritici e punteggiatura) per il matching lessicale e il controllo di overlap.
    """
    cleaned = _strip_passage_header(text)
    cleaned = re.sub(r"\[(\.+|\-+)\]", " ", cleaned)
    cleaned = re.sub(r"\.{2,}", " ", cleaned)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = process_editorial_marks(cleaned, preserve_lacunae=False)
    cleaned = normalize_greek(
        cleaned,
        case_folding="fold",
        strip_diacritics_flag=True,
    )
    cleaned = remove_punctuation(cleaned, preserve_lacunae=False)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


_TARGET_GAP_RE = re.compile(r"\[(\.+|\-+)\]")
_LATIN_OR_DIGIT_REGEX = re.compile(r"[a-zA-Z0-9]")


def _extract_context_neighbors(
    query: str,
    word_prefix: str = "",
    word_suffix: str = "",
) -> tuple[str, str, list[str]]:
    """
    Estrae i token immediatamente adiacenti alla lacuna target (`left_neighbor`, `right_neighbor`)
    e la lista ordinata delle parole integre di contesto, escludendo eventuali monconi troncati
    (`word_prefix` / `word_suffix`) attaccati alla lacuna.
    """
    cleaned_q = _strip_passage_header(query or "")
    gap_match = _TARGET_GAP_RE.search(cleaned_q)
    if not gap_match:
        norm_all = normalize_for_retrieval(cleaned_q)
        words = [w for w in norm_all.split() if w and w.upper() != "UNK" and not _LATIN_OR_DIGIT_REGEX.search(w)]
        return (words[-1] if words else ""), "", words

    left_raw = cleaned_q[: gap_match.start()]
    right_raw = cleaned_q[gap_match.end() :]
    if word_prefix and left_raw.endswith(word_prefix):
        left_raw = left_raw[: -len(word_prefix)]
    if word_suffix and right_raw.startswith(word_suffix):
        right_raw = right_raw[len(word_suffix) :]

    left_norm = normalize_for_retrieval(left_raw)
    right_norm = normalize_for_retrieval(right_raw)
    left_words = [
        w for w in left_norm.split() if w and w != "unk" and not _LATIN_OR_DIGIT_REGEX.search(w)
    ]
    right_words = [
        w for w in right_norm.split() if w and w != "unk" and not _LATIN_OR_DIGIT_REGEX.search(w)
    ]

    left_neighbor = left_words[-1] if left_words else ""
    right_neighbor = right_words[0] if right_words else ""
    return left_neighbor, right_neighbor, left_words + right_words


def build_centered_dense_query(
    query: str,
    word_prefix: str = "",
    word_suffix: str = "",
    max_words: int = 120,
) -> str:
    """
    Costruisce una query densa centrata attorno alla lacuna (evitando che il troncamento a
    `max_length=256` tagli la zona target) e rimuove i frammenti troncati troppo corti (`<= 2`
    lettere base) adiacenti alla lacuna che introducono rumore nel mean-pooling di BERT.
    """
    cleaned_q = _strip_passage_header(query or "")
    gap_match = _TARGET_GAP_RE.search(cleaned_q)
    if not gap_match:
        return normalize_for_retrieval(cleaned_q)

    left_raw = cleaned_q[: gap_match.start()]
    right_raw = cleaned_q[gap_match.end() :]

    norm_pref = (
        normalize_greek(word_prefix, case_folding="fold", strip_diacritics_flag=True).strip()
        if word_prefix
        else ""
    )
    norm_suff = (
        normalize_greek(word_suffix, case_folding="fold", strip_diacritics_flag=True).strip()
        if word_suffix
        else ""
    )

    if word_prefix and left_raw.endswith(word_prefix):
        left_raw = left_raw[: -len(word_prefix)]
    if word_suffix and right_raw.startswith(word_suffix):
        right_raw = right_raw[len(word_suffix) :]

    left_words = [w for w in normalize_for_retrieval(left_raw).split() if w and w != "unk"]
    right_words = [w for w in normalize_for_retrieval(right_raw).split() if w and w != "unk"]

    # Preserva gli affissi solo se abbastanza lunghi da veicolare un morfema riconoscibile (>= 3 lettere)
    if len(norm_pref) >= 3:
        left_words.append(norm_pref)
    if len(norm_suff) >= 3:
        right_words.insert(0, norm_suff)

    half_budget = max(10, max_words // 2)
    centered = left_words[-half_budget:] + right_words[:half_budget]
    result = " ".join(centered).strip()
    return result or normalize_for_retrieval(cleaned_q)


def build_pseudo_completed_query(
    query: str,
    reconstructed_span: str,
    word_prefix: str = "",
    word_suffix: str = "",
    max_words: int = 120,
) -> str:
    """
    Genera una vista pseudo-completata sostituendo alla lacuna (e ai relativi affissi adiacenti)
    una forma ricostruita single/multi-word e centrando la finestra di contesto attorno allo span.
    """
    cleaned_q = _strip_passage_header(query or "")
    gap_match = _TARGET_GAP_RE.search(cleaned_q)
    if not gap_match:
        return normalize_for_retrieval(f"{cleaned_q} {reconstructed_span}")

    left_raw = cleaned_q[: gap_match.start()]
    right_raw = cleaned_q[gap_match.end() :]
    if word_prefix and left_raw.endswith(word_prefix):
        left_raw = left_raw[: -len(word_prefix)]
    if word_suffix and right_raw.startswith(word_suffix):
        right_raw = right_raw[len(word_suffix) :]

    left_words = [w for w in normalize_for_retrieval(left_raw).split() if w and w != "unk"]
    span_words = [w for w in normalize_for_retrieval(reconstructed_span).split() if w]
    right_words = [w for w in normalize_for_retrieval(right_raw).split() if w and w != "unk"]

    half_budget = max(10, max_words // 2)
    centered = left_words[-half_budget:] + span_words + right_words[:half_budget]
    return " ".join(centered).strip()


def extract_lexical_features(text: str, char_ngram_range: tuple[int, int] = (3, 5)) -> list[str]:
    """
    Estrae sia i word token greci sia gli n-grammi di caratteri (per catturare radici,
    prefissi e desinenze parziali attorno alle lacune intra-parola).
    """
    norm = normalize_for_retrieval(text)
    if not norm:
        return []

    words = [w for w in norm.split() if any(c.isalpha() for c in w)]
    features: list[str] = [f"w:{w}" for w in words]

    min_n, max_n = char_ngram_range
    for w in words:
        if len(w) < min_n:
            continue
        padded = f"^{w}$"
        for n in range(min_n, min(max_n + 1, len(padded) + 1)):
            for i in range(len(padded) - n + 1):
                features.append(f"c:{padded[i : i + n]}")

    return features


class _CSRPostingsView(Mapping[str, list[tuple[int, int]]]):
    """Vista read-only su `postings` CSR senza materializzare in RAM le tuple Python."""

    def __init__(self, index: "GreekLexicalBM25Index") -> None:
        self._index = index

    def __getitem__(self, term: str) -> list[tuple[int, int]]:
        tid = self._index.term_to_id.get(term)
        if tid is None:
            raise KeyError(term)
        return self._index._postings_for_id(tid)

    def get(self, term: str, default: Any = None) -> Any:
        tid = self._index.term_to_id.get(term)
        if tid is None:
            return default
        return self._index._postings_for_id(tid)

    def __contains__(self, term: object) -> bool:
        return term in self._index.term_to_id

    def __iter__(self) -> Iterator[str]:
        return iter(self._index.term_to_id)

    def __len__(self) -> int:
        return len(self._index.term_to_id)


class _CSRIdfView(Mapping[str, float]):
    """Vista read-only su `idf` CSR per compatibilità con chiamanti legacy."""

    def __init__(self, index: "GreekLexicalBM25Index") -> None:
        self._index = index

    def __getitem__(self, term: str) -> float:
        tid = self._index.term_to_id.get(term)
        if tid is None:
            raise KeyError(term)
        return float(self._index.idf_array[tid])

    def __iter__(self) -> Iterator[str]:
        return iter(self._index.term_to_id)

    def __len__(self) -> int:
        return len(self._index.term_to_id)


class GreekLexicalBM25Index:
    """
    Indice invertito BM25 Okapi su word token e character n-grammi per il greco antico.
    Archivia le posting list in formato CSR NumPy compatto (`indptr`, `posting_docs`, `posting_tfs`)
    riducendo drasticamente l'overhead di memoria dei dict di tuple Python.
    """

    def __init__(
        self,
        corpus: Sequence[str],
        k1: float = 1.5,
        b: float = 0.75,
        char_ngram_range: tuple[int, int] = (3, 5),
    ) -> None:
        self.k1 = k1
        self.b = b
        self.char_ngram_range = char_ngram_range
        self.num_docs = len(corpus)
        self.doc_lens: np.ndarray = np.zeros(self.num_docs, dtype=np.float32)
        self.avgdl: float = 1.0

        # Strutture CSR compatte al posto di dict[str, list[tuple[int, int]]]
        self.term_to_id: dict[str, int] = {}
        self.idf_array: np.ndarray = np.zeros(0, dtype=np.float32)
        self.indptr: np.ndarray = np.zeros(1, dtype=np.uint32)
        self.posting_docs: np.ndarray = np.zeros(0, dtype=np.uint32)
        self.posting_tfs: np.ndarray = np.zeros(0, dtype=np.uint16)
        self._word_terms: tuple[str, ...] = ()
        self._word_dfs: np.ndarray = np.zeros(0, dtype=np.uint32)

        if self.num_docs > 0:
            self._build(corpus)

    @property
    def postings(self) -> Mapping[str, list[tuple[int, int]]]:
        """Espone un mapping read-only compatibile con `.postings.get(...)` senza allocare milioni di tuple."""
        return _CSRPostingsView(self)

    @property
    def idf(self) -> Mapping[str, float]:
        """Espone un mapping read-only compatibile con `.idf.get(...)`."""
        return _CSRIdfView(self)

    def _postings_for_id(self, tid: int) -> list[tuple[int, int]]:
        start = int(self.indptr[tid])
        end = int(self.indptr[tid + 1])
        docs = self.posting_docs[start:end].tolist()
        tfs = self.posting_tfs[start:end].tolist()
        return list(zip(docs, tfs))

    def get_postings(self, term: str) -> list[tuple[int, int]]:
        """Restituisce la posting list `(doc_idx, tf)` per il termine richiesto."""
        tid = self.term_to_id.get(term)
        if tid is None:
            return []
        return self._postings_for_id(tid)

    def get_doc_freq(self, term: str) -> int:
        """Restituisce il numero di documenti in cui compare il termine."""
        tid = self.term_to_id.get(term)
        if tid is None:
            return 0
        return int(self.indptr[tid + 1] - self.indptr[tid])

    def _refresh_word_index(self) -> None:
        """Pre-estrae solo i word token (`w:`) e la relativa document frequency per `match_affix_words`."""
        word_list: list[str] = []
        df_list: list[int] = []
        for term, tid in self.term_to_id.items():
            if term.startswith("w:"):
                word_list.append(term[2:])
                df_list.append(int(self.indptr[tid + 1] - self.indptr[tid]))
        self._word_terms = tuple(word_list)
        self._word_dfs = np.asarray(df_list, dtype=np.uint32)

    def _init_from_postings_map(
        self,
        idf_map: Mapping[str, float],
        postings_map: Mapping[str, Sequence[tuple[int, int]]],
    ) -> None:
        """Compila gli array CSR NumPy a partire da un dizionario di posting list."""
        terms = list(postings_map.keys())
        num_terms = len(terms)
        self.term_to_id = {term: idx for idx, term in enumerate(terms)}
        self.idf_array = np.array(
            [float(idf_map.get(term, 0.0)) for term in terms],
            dtype=np.float32,
        )

        indptr = np.zeros(num_terms + 1, dtype=np.uint32)
        total_postings = 0
        max_doc = 0
        max_tf = 0
        for idx, term in enumerate(terms):
            plist = postings_map[term]
            indptr[idx] = total_postings
            total_postings += len(plist)
            for doc_idx, tf in plist:
                if doc_idx > max_doc:
                    max_doc = doc_idx
                if tf > max_tf:
                    max_tf = tf
        indptr[num_terms] = total_postings
        self.indptr = indptr

        doc_dtype = np.uint16 if max(self.num_docs, max_doc + 1) <= 65535 else np.uint32
        tf_dtype = np.uint16 if max_tf <= 65535 else np.uint32
        posting_docs = np.empty(total_postings, dtype=doc_dtype)
        posting_tfs = np.empty(total_postings, dtype=tf_dtype)

        cursor = 0
        for term in terms:
            plist = postings_map[term]
            if not plist:
                continue
            length = len(plist)
            posting_docs[cursor : cursor + length] = [d for d, _ in plist]
            posting_tfs[cursor : cursor + length] = [tf for _, tf in plist]
            cursor += length

        self.posting_docs = posting_docs
        self.posting_tfs = posting_tfs
        self._refresh_word_index()

    def _build(self, corpus: Sequence[str]) -> None:
        df: Counter[str] = Counter()
        tmp_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        total_len = 0

        for doc_idx, passage in enumerate(corpus):
            feats = extract_lexical_features(passage, self.char_ngram_range)
            doc_len = len(feats)
            self.doc_lens[doc_idx] = doc_len
            total_len += doc_len

            tf_counts = Counter(feats)
            for term, freq in tf_counts.items():
                df[term] += 1
                tmp_postings[term].append((doc_idx, freq))

        self.avgdl = max(1.0, total_len / max(1, self.num_docs))
        idf_map = {
            term: math.log(1.0 + (self.num_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            for term, doc_freq in df.items()
        }
        self._init_from_postings_map(idf_map=idf_map, postings_map=tmp_postings)
        del tmp_postings, idf_map, df

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        """Restituisce le coppie `(doc_idx, bm25_score)` ordinate per punteggio decrescente."""
        if self.num_docs == 0:
            return []

        query_feats = extract_lexical_features(query, self.char_ngram_range)
        if not query_feats:
            return []

        scores = np.zeros(self.num_docs, dtype=np.float32)
        query_terms = Counter(query_feats)
        k1 = self.k1
        b = self.b
        k1_plus_1 = k1 + 1.0
        c_base = k1 * (1.0 - b)
        c_dl = (k1 * b) / self.avgdl

        for term, q_weight in query_terms.items():
            tid = self.term_to_id.get(term)
            if tid is None:
                continue
            start = int(self.indptr[tid])
            end = int(self.indptr[tid + 1])
            if start >= end:
                continue

            # Diamo peso pieno ai token lessicali interi e peso ridotto agli n-grammi di caratteri
            term_multiplier = 1.0 if term.startswith("w:") else 0.35
            weight = float(self.idf_array[tid]) * term_multiplier * min(q_weight, 3)

            docs = self.posting_docs[start:end]
            tfs = self.posting_tfs[start:end].astype(np.float32)
            dl = self.doc_lens[docs]
            denom = np.maximum(tfs + c_base + c_dl * dl, 1e-9)
            deltas = (weight * (tfs * k1_plus_1) / denom).astype(np.float32)
            np.add.at(scores, docs, deltas)

        non_zero = np.flatnonzero(scores > 0)
        if len(non_zero) == 0:
            return []

        if len(non_zero) > top_k:
            top_local = np.argpartition(-scores[non_zero], top_k)[:top_k]
            candidate_indices = non_zero[top_local]
        else:
            candidate_indices = non_zero

        sorted_order = candidate_indices[np.argsort(-scores[candidate_indices])]
        return [(int(idx), float(scores[idx])) for idx in sorted_order[:top_k]]

    def match_affix_words(
        self,
        word_prefix: str = "",
        word_suffix: str = "",
        min_gap_chars: int = 1,
        max_gap_chars: int = 20,
        top_n: int = 10,
    ) -> list[tuple[str, str, int]]:
        """
        Cerca nel vocabolario indicizzato (`w:<word>`) le parole greche che iniziano con
        `word_prefix`, terminano con `word_suffix` e hanno una parte centrale di lunghezza
        compresa in `[min_gap_chars, max_gap_chars]`.

        Restituisce una lista di tuple `(parola_intera, supplemento_centrale, doc_freq)`
        ordinata per frequenza documentale decrescente.
        """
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
        if not base_prefix and not base_suffix:
            return []

        matches: list[tuple[str, str, int]] = []
        prefix_len = len(base_prefix)
        suffix_len = len(base_suffix)
        min_word_len = prefix_len + suffix_len + min_gap_chars
        max_word_len = prefix_len + suffix_len + max_gap_chars

        for idx, word in enumerate(self._word_terms):
            word_len = len(word)
            if word_len < min_word_len or word_len > max_word_len:
                continue
            if base_prefix and not word.startswith(base_prefix):
                continue
            if base_suffix and not word.endswith(base_suffix):
                continue
            # Esclude eventuali refusi con caratteri latini (es. 'o' latina invece di omicron)
            if _LATIN_OR_DIGIT_REGEX.search(word):
                continue

            end_idx = word_len - suffix_len if suffix_len > 0 else word_len
            supp = word[prefix_len:end_idx]
            if min_gap_chars <= len(supp) <= max_gap_chars:
                matches.append((word, supp, int(self._word_dfs[idx])))

        matches.sort(key=lambda item: item[2], reverse=True)
        return matches[:top_n]

    def match_affix_tokens(
        self,
        prefix: str = "",
        suffix: str = "",
        min_extra_chars: int = 0,
        max_extra_chars: int = 15,
        top_n: int = 120,
    ) -> list[tuple[str, int]]:
        """
        Restituisce i token `(parola, doc_freq)` del vocabolario che iniziano per `prefix`
        oppure terminano per `suffix` entro un budget di caratteri aggiuntivi, utilizzati come
        ancore selettive per il matching di span multi-parola senza ricostruire l'indice v2.
        """
        base_prefix = (
            normalize_greek(prefix, case_folding="fold", strip_diacritics_flag=True)
            if prefix
            else ""
        )
        base_suffix = (
            normalize_greek(suffix, case_folding="fold", strip_diacritics_flag=True)
            if suffix
            else ""
        )
        if not base_prefix and not base_suffix:
            return []

        matches: list[tuple[str, int]] = []
        anchor_len = len(base_prefix) if base_prefix else len(base_suffix)
        min_len = anchor_len + max(0, int(min_extra_chars))
        max_len = anchor_len + max(0, int(max_extra_chars))

        for idx, word in enumerate(self._word_terms):
            w_len = len(word)
            if w_len < min_len or w_len > max_len:
                continue
            if base_prefix and not word.startswith(base_prefix):
                continue
            if base_suffix and not word.endswith(base_suffix):
                continue
            if _LATIN_OR_DIGIT_REGEX.search(word):
                continue
            matches.append((word, int(self._word_dfs[idx])))

        matches.sort(key=lambda item: item[1], reverse=True)
        return matches[:top_n]

    def to_bytes(self) -> bytes:
        state = {
            "format_version": 2,
            "k1": self.k1,
            "b": self.b,
            "char_ngram_range": self.char_ngram_range,
            "num_docs": self.num_docs,
            "doc_lens": self.doc_lens,
            "avgdl": self.avgdl,
            "terms": list(self.term_to_id.keys()),
            "idf_array": self.idf_array,
            "indptr": self.indptr,
            "posting_docs": self.posting_docs,
            "posting_tfs": self.posting_tfs,
        }
        return zlib.compress(pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL))

    @classmethod
    def from_bytes(cls, raw: bytes) -> "GreekLexicalBM25Index":
        state = pickle.loads(zlib.decompress(raw))
        instance = cls.__new__(cls)
        instance.k1 = float(state["k1"])
        instance.b = float(state["b"])
        instance.char_ngram_range = tuple(state["char_ngram_range"])
        instance.num_docs = int(state["num_docs"])
        instance.doc_lens = np.asarray(state["doc_lens"], dtype=np.float32)
        instance.avgdl = float(state["avgdl"])

        if state.get("format_version") == 2:
            terms = state["terms"]
            instance.term_to_id = {term: idx for idx, term in enumerate(terms)}
            instance.idf_array = np.asarray(state["idf_array"], dtype=np.float32)
            instance.indptr = np.asarray(state["indptr"], dtype=np.uint32)
            instance.posting_docs = np.asarray(state["posting_docs"])
            instance.posting_tfs = np.asarray(state["posting_tfs"])
            instance._refresh_word_index()
        else:
            # Migrazione trasparente da payload legacy v1 (`postings` dict di tuple) a CSR NumPy
            instance._init_from_postings_map(
                idf_map=state["idf"],
                postings_map=state["postings"],
            )
            del state
            gc.collect()
        return instance


class GreekBertEmbedder:
    """
    Funzione di embedding basata sui modelli BERT greci del progetto (es. `CNR-ILC/gs-GreBerta`,
    `bowphs/GreBerta`, `pranaydeeps/Ancient-Greek-BERT`) compatibile con `dspy.Embedder`.
    Esegue mean-pooling sugli stati nascosti dell'ultimo layer pesati con `attention_mask`,
    condividendo il backbone in cache con il servizio di predizione MLM per evitare copie duplicate.
    """

    def __init__(
        self,
        checkpoint: str = RAG_DEFAULT_EMBEDDER,
        device: str | None = None,
        max_length: int = 256,
        fallback_checkpoint: str = "bowphs/GreBerta",
    ) -> None:
        self.checkpoint = checkpoint
        self.fallback_checkpoint = fallback_checkpoint
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        # Mantenuti solo per compatibilità con eventuali test che iniettano mock manuali
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer
        # Recupera dinamicamente dalla cache condivisa senza trattenere riferimenti forti
        # permanenti che impedirebbero l'eviction TTL dopo inattività.
        return shared_bert_cache.get_encoder_backbone(
            checkpoint=self.checkpoint,
            fallback_checkpoint=self.fallback_checkpoint,
            device=self.device,
        )

    def __call__(self, texts: list[str]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)

        encoder, tokenizer = self._ensure_loaded()
        try:
            target_device = next(encoder.parameters()).device
        except Exception:
            target_device = torch.device(self.device)

        norm_texts = [
            normalize_for_retrieval(t) or "unk"
            for t in texts
        ]

        encoded = tokenizer(
            norm_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(target_device)

        with torch.no_grad():
            outputs = encoder(**encoded)
            last_hidden = outputs.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).expand(last_hidden.size()).float()
            summed = torch.sum(last_hidden * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = summed / counts
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)

        return pooled.cpu().numpy().astype(np.float32)


DEFAULT_RAG_CORPUS_WEIGHTS: dict[str, float] = {
    "tlg": 0.65,
    "DCLP": 0.20,
    "DDbDP": 0.15,
}
_RAG_EXTRA_METADATA_FILES = frozenset({"tlg_author_map.json", "selection_import_report.json"})


def load_tlg_author_map(extra_dirs: Sequence[Path | str] | None = None) -> dict[str, str]:
    """
    Carica la mappa `file_id -> nome autore` (es. `tlg0012001.xml -> Homerus`) dai file
    `tlg_author_map.json` presenti nelle directory aggiuntive dedicate al RAG.
    """
    author_map: dict[str, str] = {}
    for raw_dir in extra_dirs or ():
        dir_path = Path(raw_dir)
        map_path = dir_path / "tlg_author_map.json"
        if not map_path.exists():
            continue
        try:
            payload = json.loads(map_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                for fid, author in payload.items():
                    if fid and isinstance(author, str) and author.strip():
                        author_map[str(fid)] = author.strip()
        except Exception as exc:
            print(f"[RAG Indexer] Attenzione: impossibile leggere '{map_path}': {exc}")
    return author_map


def load_rag_extra_blocks(
    extra_dirs: Sequence[Path | str] | None = None,
    corpus_set: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Carica i blocchi testuali aggiuntivi dedicati esclusivamente al RAG (es. `data/rag_corpora/tlg_rag_*.json`),
    senza toccare `load_abs()` né i corpus di addestramento BERT/N-gram/Ithaca.
    """
    corpus_set_fast = set(corpus_set) if corpus_set is not None else None
    blocks: list[dict[str, Any]] = []

    for raw_dir in extra_dirs or ():
        dir_path = Path(raw_dir)
        if not dir_path.exists() or not dir_path.is_dir():
            continue
        for json_path in sorted(dir_path.glob("*.json")):
            if json_path.name in _RAG_EXTRA_METADATA_FILES:
                continue
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                if not isinstance(payload, list):
                    continue
                for ab in payload:
                    if isinstance(ab, dict) and check_ab(ab, corpus_set_fast):
                        blocks.append(ab)
            except Exception as exc:
                print(f"[RAG Indexer] Attenzione: impossibile leggere '{json_path}': {exc}")
    return blocks


def _sanitize_header_part(value: str) -> str:
    """Rimuove delimitatori `[`, `]`, `|` dal label sorgente per preservare il parsing dell'header."""
    cleaned = re.sub(r"[\[\]|]+", " ", value)
    return re.sub(r"\s+", " ", cleaned).strip()


def _format_passage_source_label(
    ab: Mapping[str, Any],
    author_map: Mapping[str, str],
) -> str:
    """
    Compone l'etichetta sorgente per i passaggi RAG nel formato `Autore — Opera` (quando l'autore
    è disponibile e non è già incluso nel titolo), ricadendo altrimenti sul solo titolo/file_id.
    """
    file_id = str(ab.get("file_id") or "").strip()
    raw_title = _sanitize_header_part(str(ab.get("title") or file_id or ""))
    raw_author = _sanitize_header_part(
        str(ab.get("author") or author_map.get(file_id, "") or "")
    )

    if raw_author and raw_title and raw_author.lower() not in raw_title.lower():
        return f"{raw_author} — {raw_title}"
    return raw_title or raw_author


def _extract_chunks_from_block(
    ab: Mapping[str, Any],
    author_map: Mapping[str, str],
    max_chunk_words: int,
    min_chunk_words: int,
    include_metadata: bool,
) -> list[tuple[str, str]]:
    """
    Normalizza il testo di un blocco anonimo e lo suddivide in chunk `(norm_key, passaggio_formattato)`.
    """
    raw_text = ab.get("training_text") or ab.get("text") or ""
    if not raw_text:
        return []

    clean_text = transpile(
        raw_text,
        case_folding="none",
        normalize=True,
        strip_diacritics=False,
    )
    clean_text = re.sub(r"<UNK>", " ", clean_text, flags=re.IGNORECASE)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()
    if not clean_text:
        return []

    words = clean_text.split()
    if len(words) < min_chunk_words:
        return []

    corpus_id = str(ab.get("corpus_id") or "unknown")
    source_label = _format_passage_source_label(ab, author_map)

    chunks: list[tuple[str, str]] = []
    for start in range(0, len(words), max_chunk_words):
        chunk_words = words[start : start + max_chunk_words]
        if len(chunk_words) < min_chunk_words:
            continue
        chunk_str = " ".join(chunk_words)
        norm_key = normalize_for_retrieval(chunk_str)
        if len(norm_key.split()) < min_chunk_words:
            continue
        if include_metadata:
            header = f"[Corpus: {corpus_id}" + (f" | {source_label}] " if source_label else "] ")
            chunks.append((norm_key, header + chunk_str))
        else:
            chunks.append((norm_key, chunk_str))
    return chunks


def _compute_corpus_quotas(
    ordered_cids: Sequence[str],
    total_budget: int,
    corpus_weights: Mapping[str, float],
) -> dict[str, int]:
    """
    Ripartisce `total_budget` tra i corpora presenti usando `corpus_weights` rinormalizzati.
    """
    if not ordered_cids or total_budget <= 0:
        return {}
    if len(ordered_cids) == 1:
        return {ordered_cids[0]: total_budget}

    raw_weights = {
        cid: max(0.0, float(corpus_weights.get(cid, 0.10)))
        for cid in ordered_cids
    }
    weight_sum = sum(raw_weights.values())
    if weight_sum <= 0:
        raw_weights = {cid: 1.0 for cid in ordered_cids}
        weight_sum = float(len(ordered_cids))

    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0
    for cid in ordered_cids:
        exact = total_budget * (raw_weights[cid] / weight_sum)
        base = int(math.floor(exact))
        quotas[cid] = base
        allocated += base
        remainders.append((exact - base, cid))

    # Distribuisce gli eventuali arrotondamenti residui sui corpora col resto decimale maggiore
    remainders.sort(key=lambda item: item[0], reverse=True)
    for idx in range(total_budget - allocated):
        _, cid = remainders[idx % len(remainders)]
        quotas[cid] += 1
    return quotas


def build_rag_corpus_from_data(
    corpus_set: list[str] | None = None,
    budget: int | None = None,
    max_passages: int | None = None,
    max_chunk_words: int = 100,
    min_chunk_words: int = 4,
    include_metadata: bool = True,
    blocks_override: list[dict[str, Any]] | None = None,
    extra_data_dirs: Sequence[Path | str] | None = None,
    use_default_extra_dirs: bool = True,
    corpus_weights: Mapping[str, float] | None = None,
    stratify_by_work: bool = True,
) -> list[str]:
    """
    Costruisce la lista di passaggi in greco antico da indicizzare per il RAG
    a partire dai file `tlg_*.json` e `maat_*.json` nella directory `data/` e dagli eventuali
    corpora dedicati al RAG (`data/rag_corpora/`).

    Quando `max_passages` impone un tetto e `stratify_by_work=True`, applica un campionamento
    stratificato a due livelli (Corpus -> Opera -> Chunk) per garantire copertura di tutte le
    opere distinte (es. tutte le opere filosofiche e poetico-retoriche TLG) oltre a DCLP/DDbDP.
    """
    if blocks_override is not None:
        raw_blocks = list(blocks_override)
        resolved_extra_dirs = list(extra_data_dirs) if extra_data_dirs else []
        author_map = load_tlg_author_map(resolved_extra_dirs)
    else:
        raw_blocks = load_abs(corpus_set=corpus_set, budget=budget)
        if extra_data_dirs is not None:
            resolved_extra_dirs = list(extra_data_dirs)
        elif use_default_extra_dirs and RAG_EXTRA_DATA_PATH.exists():
            resolved_extra_dirs = [RAG_EXTRA_DATA_PATH]
        else:
            resolved_extra_dirs = []

        author_map = load_tlg_author_map(resolved_extra_dirs)
        extra_blocks = load_rag_extra_blocks(resolved_extra_dirs, corpus_set=corpus_set)
        if extra_blocks:
            # Evita doppioni nel caso la stessa opera compaia sia in `data/tlg_*.json` sia negli shard extra
            existing_keys = {
                (str(ab.get("corpus_id") or "unknown"), str(ab.get("file_id") or ""))
                for ab in raw_blocks
                if ab.get("file_id")
            }
            for eb in extra_blocks:
                key = (str(eb.get("corpus_id") or "unknown"), str(eb.get("file_id") or ""))
                if key[1] and key in existing_keys:
                    continue
                raw_blocks.append(eb)

    passages: list[str] = []
    seen_normalized: set[str] = set()

    if max_passages is not None and stratify_by_work and len(raw_blocks) > 1:
        rng = random.Random(42)
        by_corpus_work: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for idx, ab in enumerate(raw_blocks):
            cid = str(ab.get("corpus_id") or "unknown")
            work_key = str(ab.get("file_id") or ab.get("title") or ab.get("id") or f"blk_{idx}")
            by_corpus_work[cid][work_key].append(ab)

        ordered_cids = sorted(
            by_corpus_work.keys(),
            key=lambda c: (0 if c == "tlg" else 1 if c == "DCLP" else 2, c),
        )
        weights = dict(DEFAULT_RAG_CORPUS_WEIGHTS)
        if corpus_weights:
            weights.update(corpus_weights)
        quotas = _compute_corpus_quotas(ordered_cids, max_passages, weights)

        # Prepara code round-robin per opera: in ogni giro ogni opera cede al più 1 chunk valido,
        # così tutte le opere (anche i frammenti brevi) ricevono almeno un passaggio prima che
        # opere molto lunghe consumino più quote.
        work_queues: dict[str, list[tuple[str, list[dict[str, Any]], list[tuple[str, str]]]]] = {}
        for cid in ordered_cids:
            work_keys = sorted(by_corpus_work[cid].keys())
            rng.shuffle(work_keys)
            queue: list[tuple[str, list[dict[str, Any]], list[tuple[str, str]]]] = []
            for wk in work_keys:
                w_blocks = list(by_corpus_work[cid][wk])
                rng.shuffle(w_blocks)
                queue.append((wk, w_blocks, []))
            work_queues[cid] = queue

        def _pop_next_chunk_for_work(
            w_blocks: list[dict[str, Any]],
            chunk_buf: list[tuple[str, str]],
        ) -> str | None:
            while True:
                while chunk_buf:
                    norm_key, formatted = chunk_buf.pop(0)
                    if norm_key not in seen_normalized:
                        seen_normalized.add(norm_key)
                        return formatted
                if not w_blocks:
                    return None
                next_ab = w_blocks.pop()
                chunk_buf.extend(
                    _extract_chunks_from_block(
                        next_ab,
                        author_map=author_map,
                        max_chunk_words=max_chunk_words,
                        min_chunk_words=min_chunk_words,
                        include_metadata=include_metadata,
                    )
                )

        def _drain_corpus(cid: str, target_count: int) -> int:
            collected = 0
            active = work_queues[cid]
            while active and collected < target_count and len(passages) < max_passages:
                next_active: list[tuple[str, list[dict[str, Any]], list[tuple[str, str]]]] = []
                for wk, w_blocks, chunk_buf in active:
                    if collected >= target_count or len(passages) >= max_passages:
                        next_active.append((wk, w_blocks, chunk_buf))
                        continue
                    passage = _pop_next_chunk_for_work(w_blocks, chunk_buf)
                    if passage is not None:
                        passages.append(passage)
                        collected += 1
                    if w_blocks or chunk_buf:
                        next_active.append((wk, w_blocks, chunk_buf))
                active = next_active
            work_queues[cid] = active
            return collected

        for cid in ordered_cids:
            _drain_corpus(cid, quotas.get(cid, 0))

        # Se un corpus aveva meno passaggi della sua quota, redistribuisce il budget residuo
        # sugli altri corpora che hanno ancora opere/chunk disponibili.
        while len(passages) < max_passages:
            remaining = max_passages - len(passages)
            progressed = False
            for cid in ordered_cids:
                if not work_queues[cid] or len(passages) >= max_passages:
                    continue
                taken = _drain_corpus(cid, remaining)
                if taken > 0:
                    progressed = True
                    remaining = max_passages - len(passages)
            if not progressed:
                break

        return passages

    for ab in raw_blocks:
        for norm_key, formatted in _extract_chunks_from_block(
            ab,
            author_map=author_map,
            max_chunk_words=max_chunk_words,
            min_chunk_words=min_chunk_words,
            include_metadata=include_metadata,
        ):
            if norm_key in seen_normalized:
                continue
            seen_normalized.add(norm_key)
            passages.append(formatted)
            if max_passages is not None and len(passages) >= max_passages:
                return passages

    return passages


def _is_overlapping_leakage(query_norm: str, passage_norm: str, threshold: float = 0.85) -> bool:
    """
    Rileva se un passaggio recuperato coincide sostanzialmente con il contesto di test
    (data leakage), calcolando la frazione di token del contesto presenti nel passaggio.
    """
    if not query_norm or not passage_norm:
        return False
    if query_norm in passage_norm or passage_norm in query_norm:
        if min(len(query_norm), len(passage_norm)) >= 25:
            return True

    q_tokens = [t for t in query_norm.split() if len(t) > 2]
    p_tokens = set(t for t in passage_norm.split() if len(t) > 2)
    if len(q_tokens) < 4 or not p_tokens:
        return False

    overlap = sum(1 for t in q_tokens if t in p_tokens) / len(q_tokens)
    return overlap >= threshold


def _find_contiguous_span_surface(
    clean_passage: str,
    target_tokens: Sequence[str],
) -> tuple[int, int, str] | None:
    """
    Individua in `clean_passage` la prima sequenza contigua di parole che coincide (a meno
    di spiriti, accenti e maiuscole/minuscole) con `target_tokens`, restituendo `(start, end, surface)`.
    """
    if not clean_passage or not target_tokens:
        return None
    matches = list(re.finditer(r"[^\W\d_]+", clean_passage))
    n_tok = len(target_tokens)
    if len(matches) < n_tok:
        return None

    norm_words = [
        normalize_greek(m.group(0), case_folding="fold", strip_diacritics_flag=True)
        for m in matches
    ]
    for idx in range(len(norm_words) - n_tok + 1):
        if norm_words[idx : idx + n_tok] == list(target_tokens):
            start_c = matches[idx].start()
            end_c = matches[idx + n_tok - 1].end()
            return start_c, end_c, clean_passage[start_c:end_c]
    return None


@lru_cache(maxsize=1024)
def _get_cached_passage_index(
    raw_p: str,
) -> tuple[
    dict[str, str],
    str,
    str,
    tuple[tuple[int, int, str], ...],
    tuple[str, ...],
    frozenset[str],
]:
    """
    Normalizza e indicizza una sola volta un passaggio recuperato (`raw_p`), evitando
    ripetute scansioni regex e chiamate a `normalize_greek` per ciascun candidato.
    """
    meta = parse_passage_metadata(raw_p)
    clean_p = meta["passage"]
    if not clean_p:
        return meta, "", "", (), (), frozenset()
    p_norm = normalize_for_retrieval(clean_p)
    spans = tuple((m.start(), m.end(), m.group(0)) for m in re.finditer(r"[^\W\d_]+", clean_p))
    norm_words = tuple(
        normalize_greek(surf, case_folding="fold", strip_diacritics_flag=True)
        for _, _, surf in spans
    )
    token_set = frozenset(w for w in norm_words if w)
    return meta, clean_p, p_norm, spans, norm_words, token_set


def _find_surface_from_cached(
    clean_p: str,
    spans: tuple[tuple[int, int, str], ...],
    norm_words: tuple[str, ...],
    token_set: frozenset[str],
    target_norm: str,
    target_tokens: list[str],
    is_multi_word: bool,
) -> str:
    """Individua rapidamente la forma superficiale nel passaggio sfruttando il rifiuto O(1) via token set."""
    if not clean_p or not token_set:
        return ""
    if not is_multi_word:
        if target_norm not in token_set:
            return ""
        for (_s, _e, surf), nw in zip(spans, norm_words):
            if nw == target_norm:
                return surf
        return ""
    if not all(tok in token_set for tok in target_tokens):
        return ""
    n_tok = len(target_tokens)
    if len(norm_words) < n_tok:
        return ""
    target_tuple = tuple(target_tokens)
    for idx in range(len(norm_words) - n_tok + 1):
        if norm_words[idx : idx + n_tok] == target_tuple:
            start_c = spans[idx][0]
            end_c = spans[idx + n_tok - 1][1]
            return clean_p[start_c:end_c]
    return ""


def highlight_attestation_in_passage(
    passage: str,
    attested_form: str = "",
    target_norm: str = "",
) -> str:
    """
    Evidenzia in grassetto Markdown (`**...**`) tutte le occorrenze della forma greca
    (singola parola o sequenza multi-parola) attestata all'interno di `passage`, preservando
    la grafia e i diacritici originali del chunk.
    """
    if not passage:
        return ""

    norm_target = target_norm or (
        normalize_greek(attested_form, case_folding="fold", strip_diacritics_flag=True)
        if attested_form
        else ""
    )
    norm_target = re.sub(r"[\u200B-\u200D\uFEFF]+", "", norm_target)
    norm_target = re.sub(r"\s+", " ", norm_target).strip()
    if not norm_target:
        return passage

    # Evita di ri-avvolgere token già racchiusi tra **...**
    if attested_form and f"**{attested_form}**" in passage:
        return passage

    if " " not in norm_target:
        def _replace_word(match: re.Match[str]) -> str:
            word = match.group(0)
            w_norm = normalize_greek(word, case_folding="fold", strip_diacritics_flag=True)
            if w_norm == norm_target:
                return f"**{word}**"
            return word

        return re.sub(r"[^\W\d_]+", _replace_word, passage)

    # Evidenziazione multi-parola contigua preservando eventuali elisioni o punteggiatura intermedia
    target_tokens = norm_target.split()
    matches = list(re.finditer(r"[^\W\d_]+", passage))
    n_tok = len(target_tokens)
    if len(matches) < n_tok:
        return passage

    norm_words = [
        normalize_greek(m.group(0), case_folding="fold", strip_diacritics_flag=True)
        for m in matches
    ]
    out_parts: list[str] = []
    cursor = 0
    idx = 0
    while idx <= len(norm_words) - n_tok:
        if norm_words[idx : idx + n_tok] == target_tokens:
            span_start = matches[idx].start()
            span_end = matches[idx + n_tok - 1].end()
            out_parts.append(passage[cursor:span_start])
            out_parts.append(f"**{passage[span_start:span_end]}**")
            cursor = span_end
            idx += n_tok
        else:
            idx += 1
    out_parts.append(passage[cursor:])
    return "".join(out_parts)


def resolve_candidate_attestations(
    supplement: str,
    word_prefix: str = "",
    word_suffix: str = "",
    retrieved_passages: Sequence[str] | None = None,
    retriever: "GreekHybridRetriever | None" = None,
    max_attestations: int = 3,
    exclude_query: str = "",
) -> list[dict[str, Any]]:
    """
    Risolve dove un supplemento suggerito (ricostruito come `word_prefix + supplement + word_suffix`)
    è attestato nella collezione di documenti del corpus definita per il RAG:
    1. Ispeziona prioritariamente i passi paralleli recuperati (`retrieved_passages`) per la query.
    2. Interroga l'indice invertito `GreekLexicalBM25Index` sull'intero corpus indicizzato
       (`retriever.corpus`) per individuare i documenti che attestano la forma (singola o multi-parola).
    """
    if not supplement or not isinstance(supplement, str):
        return []

    reconstructed = f"{word_prefix}{supplement}{word_suffix}"
    target_norm = normalize_greek(
        reconstructed,
        case_folding="fold",
        strip_diacritics_flag=True,
    )
    target_norm = re.sub(r"[\u200B-\u200D\uFEFF]+", "", target_norm)
    target_norm = re.sub(r"\s+", " ", target_norm).strip()
    if not target_norm:
        return []

    query_norm = normalize_for_retrieval(exclude_query) if exclude_query else ""
    target_tokens = target_norm.split()
    is_multi_word = len(target_tokens) > 1

    # Determina i documenti candidati e la frequenza documentale globale nel corpus
    postings_list: list[tuple[int, int]] = []
    candidate_doc_ids: list[int] = []
    global_doc_freq = 0

    if retriever is not None and hasattr(retriever, "lexical_index"):
        lex_idx = retriever.lexical_index
        if not is_multi_word:
            if hasattr(lex_idx, "get_postings"):
                postings_list = lex_idx.get_postings(f"w:{target_norm}")
            else:
                postings_list = list(lex_idx.postings.get(f"w:{target_norm}", ()))
            candidate_doc_ids = [int(doc_idx) for doc_idx, _tf in postings_list]
            global_doc_freq = len(postings_list)
        else:
            # Per sequenze multi-parola interseca le posting list partendo dal token più raro
            token_doc_sets: list[list[int]] = []
            for tok in target_tokens:
                if hasattr(lex_idx, "get_postings"):
                    plist = lex_idx.get_postings(f"w:{tok}")
                else:
                    plist = list(lex_idx.postings.get(f"w:{tok}", ()))
                if not plist:
                    token_doc_sets = []
                    break
                token_doc_sets.append([int(d) for d, _tf in plist])
            if token_doc_sets:
                token_doc_sets.sort(key=len)
                common_docs = set(token_doc_sets[0])
                for doc_list in token_doc_sets[1:]:
                    common_docs.intersection_update(doc_list)
                    if not common_docs:
                        break
                candidate_doc_ids = sorted(common_docs)

    attestations: list[dict[str, Any]] = []
    seen_passages: set[str] = set()

    # Per il caso multi-parola verifica la reale frequenza di adiacenza su una finestra limitata
    # dei documenti candidati per evitare scansioni O(candidati * 500) sull'intero corpus.
    verified_corpus_hits: list[tuple[int, str, dict[str, str], str, str]] = []
    if is_multi_word and retriever is not None and candidate_doc_ids:
        max_mw_scan = max(48, max_attestations * 16)
        max_mw_hits = max(max_attestations * 4, 12)
        for doc_idx in candidate_doc_ids[:max_mw_scan]:
            if doc_idx < 0 or doc_idx >= len(retriever.corpus):
                continue
            raw_p = retriever.corpus[doc_idx]
            meta, clean_p, p_norm, spans, norm_words, token_set = _get_cached_passage_index(raw_p)
            if not clean_p:
                continue
            surface_w = _find_surface_from_cached(
                clean_p, spans, norm_words, token_set, target_norm, target_tokens, True
            )
            if not surface_w:
                continue
            if query_norm and _is_overlapping_leakage(query_norm, p_norm):
                continue
            verified_corpus_hits.append((doc_idx, surface_w, meta, clean_p, p_norm))
            if len(verified_corpus_hits) >= max_mw_hits:
                break
        global_doc_freq = len(verified_corpus_hits)

    # 1. Attestazioni dirette nei passi paralleli recuperati per il contesto corrente
    for raw_p in retrieved_passages or ():
        meta, clean_p, p_norm, spans, norm_words, token_set = _get_cached_passage_index(raw_p)
        if not clean_p:
            continue
        surface_w = _find_surface_from_cached(
            clean_p, spans, norm_words, token_set, target_norm, target_tokens, is_multi_word
        )
        if not surface_w or p_norm in seen_passages:
            continue
        if query_norm and _is_overlapping_leakage(query_norm, p_norm):
            continue
        seen_passages.add(p_norm)
        attestations.append(
            {
                "corpus_id": meta["corpus_id"],
                "source_id": meta["source_id"],
                "attested_form": surface_w,
                "passage": clean_p,
                "highlighted_passage": highlight_attestation_in_passage(
                    clean_p, surface_w, target_norm
                ),
                "doc_freq": max(1, global_doc_freq),
                "source_type": "retrieved_passage",
            }
        )
        if len(attestations) >= max_attestations:
            return attestations

    # 2. Attestazioni nell'indice invertito dell'intera collezione di documenti (corpus)
    if is_multi_word:
        for _doc_idx, surface_w, meta, clean_p, p_norm in verified_corpus_hits:
            if p_norm in seen_passages:
                continue
            seen_passages.add(p_norm)
            attestations.append(
                {
                    "corpus_id": meta["corpus_id"],
                    "source_id": meta["source_id"],
                    "attested_form": surface_w,
                    "passage": clean_p,
                    "highlighted_passage": highlight_attestation_in_passage(
                        clean_p, surface_w, target_norm
                    ),
                    "doc_freq": max(1, global_doc_freq),
                    "source_type": "corpus_index",
                }
            )
            if len(attestations) >= max_attestations:
                break
    elif retriever is not None and postings_list:
        for doc_idx, _tf in postings_list:
            if doc_idx < 0 or doc_idx >= len(retriever.corpus):
                continue
            raw_p = retriever.corpus[doc_idx]
            meta, clean_p, p_norm, spans, norm_words, token_set = _get_cached_passage_index(raw_p)
            if not clean_p or p_norm in seen_passages:
                continue
            if query_norm and _is_overlapping_leakage(query_norm, p_norm):
                continue
            surface_w = (
                _find_surface_from_cached(
                    clean_p, spans, norm_words, token_set, target_norm, target_tokens, False
                )
                or reconstructed
            )
            seen_passages.add(p_norm)
            attestations.append(
                {
                    "corpus_id": meta["corpus_id"],
                    "source_id": meta["source_id"],
                    "attested_form": surface_w,
                    "passage": clean_p,
                    "highlighted_passage": highlight_attestation_in_passage(
                        clean_p, surface_w, target_norm
                    ),
                    "doc_freq": max(1, global_doc_freq),
                    "source_type": "corpus_index",
                }
            )
            if len(attestations) >= max_attestations:
                break

    return attestations


class GreekHybridRetriever:
    """
    Retriever Ibrido per il Greco Antico che combina:
    - `dspy.Embeddings` (Dense Semantic Search tramite `dspy.Embedder`)
    - `GreekLexicalBM25Index` (BM25 su word token e character n-grammi)
    tramite Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        corpus: list[str],
        embedder: dspy.Embedder | Callable[[list[str]], np.ndarray] | None = None,
        embedder_checkpoint: str = RAG_DEFAULT_EMBEDDER,
        k: int = RAG_TOP_K_PASSAGES,
        lexical_weight: float = 0.55,
        semantic_weight: float = 0.45,
        rrf_k: int = 60,
        enable_dense: bool = True,
        dspy_embeddings: dspy.Embeddings | None = None,
        lexical_index: GreekLexicalBM25Index | None = None,
        embedder_batch_size: int = 32,
        span_weight: float = 0.25,
        dense_hypothesis_weight: float = 0.40,
        max_dense_hypotheses: int = 3,
        enable_multi_word: bool = True,
    ) -> None:
        if not corpus:
            raise ValueError("Il corpus per GreekHybridRetriever non può essere vuoto.")

        self.corpus = corpus if isinstance(corpus, list) else list(corpus)
        self.k = k
        self.lexical_weight = lexical_weight
        self.semantic_weight = semantic_weight
        self.rrf_k = rrf_k
        self.enable_dense = enable_dense
        self.embedder_checkpoint = embedder_checkpoint
        self.embedder_batch_size = max(1, int(embedder_batch_size))
        self.span_weight = float(span_weight)
        self.dense_hypothesis_weight = float(dense_hypothesis_weight)
        self.max_dense_hypotheses = max(0, int(max_dense_hypotheses))
        self.enable_multi_word = bool(enable_multi_word)
        # Serializza la mutazione di `dspy_embeddings.k` e il forward PyTorch/tokenizer durante l'esecuzione multi-thread
        self._dense_lock = threading.Lock()
        # Cache lazy thread-safe delle parole normalizzate per documento (evita rebuild dell'indice v2)
        self._doc_words_cache: dict[int, tuple[str, ...]] = {}
        self._doc_words_lock = threading.Lock()

        self.lexical_index = (
            lexical_index
            if lexical_index is not None
            else GreekLexicalBM25Index(self.corpus)
        )

        self.dspy_embedder: dspy.Embedder | None = None
        self.dspy_embeddings: dspy.Embeddings | None = None

        if self.enable_dense:
            if isinstance(embedder, dspy.Embedder):
                self.dspy_embedder = embedder
            elif callable(embedder):
                self.dspy_embedder = dspy.Embedder(
                    embedder, batch_size=self.embedder_batch_size, caching=False
                )
            else:
                bert_fn = GreekBertEmbedder(checkpoint=embedder_checkpoint)
                # Batch ridotto (`embedder_batch_size=32`) per contenere il picco VRAM su GPU da 4 GB
                self.dspy_embedder = dspy.Embedder(
                    bert_fn, batch_size=self.embedder_batch_size, caching=False
                )

            if dspy_embeddings is not None:
                self.dspy_embeddings = dspy_embeddings
            else:
                # Se faiss non è installato, alziamo brute_force_threshold per usare np.einsum
                bf_threshold = 20_000 if _has_faiss() else len(self.corpus) + 100
                self.dspy_embeddings = dspy.Embeddings(
                    corpus=self.corpus,
                    embedder=self.dspy_embedder,
                    k=max(self.k * 4, 20),
                    brute_force_threshold=bf_threshold,
                    normalize=True,
                )

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> "GreekHybridRetriever":
        """
        Restituisce `self` durante `copy.deepcopy` (usato da `dspy.MIPROv2` / `BaseModule.deepcopy`).
        """
        # Evita di clonare indici read-only voluminosi e il thread worker `Unbatchify`
        # interno a `dspy.Embeddings` (non picklabile: causerebbe warning e AttributeError in __del__).
        if memo is not None:
            memo[id(self)] = self
        return self

    def _get_doc_norm_words(self, doc_idx: int) -> tuple[str, ...]:
        """Restituisce in modo lazy e thread-safe i token greci normalizzati del documento `doc_idx`."""
        cache = getattr(self, "_doc_words_cache", None)
        lock = getattr(self, "_doc_words_lock", None)
        if cache is not None:
            if lock is not None:
                with lock:
                    cached = cache.get(doc_idx)
            else:
                cached = cache.get(doc_idx)
            if cached is not None:
                return cached

        if doc_idx < 0 or doc_idx >= len(self.corpus):
            return ()
        clean_p = _strip_passage_header(self.corpus[doc_idx])
        norm_p = normalize_for_retrieval(clean_p)
        words = tuple(
            w for w in norm_p.split() if w and not _LATIN_OR_DIGIT_REGEX.search(w)
        )
        if cache is not None:
            if lock is not None:
                with lock:
                    # Limita la cache in RAM per evitare crescita indefinita in processi long-running
                    if len(cache) >= 8192:
                        cache.clear()
                    cache[doc_idx] = words
            else:
                cache[doc_idx] = words
        return words

    def _collect_anchor_doc_pool(
        self,
        prefix: str = "",
        suffix: str = "",
        max_extra_chars: int = 12,
        max_tokens: int = 80,
        max_postings_total: int = 2500,
    ) -> set[int]:
        """Raccoglie l'insieme dei `doc_idx` dalle posting list CSR per un'ancora prefix/suffix."""
        if not hasattr(self.lexical_index, "match_affix_tokens"):
            return set()
        # Evita espansioni globali su prefissi/suffissi di 1 sola lettera (migliaia di parole)
        if len(prefix or suffix) < 2:
            return set()
        tokens = self.lexical_index.match_affix_tokens(
            prefix=prefix,
            suffix=suffix,
            min_extra_chars=0,
            max_extra_chars=max_extra_chars,
            top_n=max_tokens,
        )
        docs: set[int] = set()
        for word, _df in tokens:
            plist = self.lexical_index.get_postings(f"w:{word}")
            for d_idx, _tf in plist:
                docs.add(int(d_idx))
            if len(docs) >= max_postings_total:
                break
        return docs

    def find_multi_word_spans(
        self,
        query: str,
        word_prefix: str = "",
        word_suffix: str = "",
        min_chars: int = 2,
        max_chars: int = 12,
        exclude_query_overlap: bool = False,
        max_span_words: int = 4,
        max_candidate_docs: int = 400,
        top_n: int = 15,
    ) -> list[dict[str, Any]]:
        """
        Cerca sull'indice v2 esistente (zero-rebuild) sequenze contigue di 2..4 parole
        compatibili con i vincoli della lacuna (`both`, `prefix_only`, `suffix_only`, `neither`),
        ancorando la selezione dei documenti sul vincolo più selettivo nelle posting list CSR.
        """
        if not self.corpus or max_chars < 2:
            return []

        base_prefix = (
            normalize_greek(word_prefix, case_folding="fold", strip_diacritics_flag=True).strip()
            if word_prefix
            else ""
        )
        base_suffix = (
            normalize_greek(word_suffix, case_folding="fold", strip_diacritics_flag=True).strip()
            if word_suffix
            else ""
        )
        left_neighbor, right_neighbor, context_words = _extract_context_neighbors(
            query, word_prefix=word_prefix, word_suffix=word_suffix
        )
        query_norm = normalize_for_retrieval(query)
        distinctive_ctx = {w for w in context_words if len(w) >= 3}

        # Costruzione dei pool ancorati alle posting list CSR esistenti
        prefix_docs = self._collect_anchor_doc_pool(prefix=base_prefix, max_extra_chars=max_chars)
        suffix_docs = self._collect_anchor_doc_pool(suffix=base_suffix, max_extra_chars=max_chars)
        left_docs = (
            {int(d) for d, _tf in self.lexical_index.get_postings(f"w:{left_neighbor}")}
            if left_neighbor and hasattr(self.lexical_index, "get_postings")
            else set()
        )
        right_docs = (
            {int(d) for d, _tf in self.lexical_index.get_postings(f"w:{right_neighbor}")}
            if right_neighbor and hasattr(self.lexical_index, "get_postings")
            else set()
        )

        # Selezione gerarchica delle ancore: Priorità 1 = intersezione di due ancore indipendenti,
        # Priorità 2 = pool morfologico principale (o vicino più selettivo) fino a `max_candidate_docs`,
        # così da non scartare mai match paralleli validi quando l'altro pool contiene solo overlap/leakage.
        primary_inter: set[int] = set()
        secondary_pool: set[int] = set()
        if base_prefix and base_suffix:
            if prefix_docs and suffix_docs:
                primary_inter = prefix_docs & suffix_docs
                secondary_pool = prefix_docs if len(prefix_docs) <= len(suffix_docs) else suffix_docs
            else:
                secondary_pool = prefix_docs or suffix_docs
        elif base_prefix:
            if prefix_docs and right_docs:
                primary_inter = prefix_docs & right_docs
                secondary_pool = right_docs if len(right_docs) <= len(prefix_docs) else prefix_docs
            else:
                secondary_pool = prefix_docs or right_docs
        elif base_suffix:
            if suffix_docs and left_docs:
                primary_inter = suffix_docs & left_docs
                secondary_pool = suffix_docs if suffix_docs else left_docs
            else:
                secondary_pool = suffix_docs or left_docs
        else:
            if left_docs and right_docs:
                primary_inter = left_docs & right_docs
                secondary_pool = left_docs if len(left_docs) <= len(right_docs) else right_docs
            else:
                secondary_pool = left_docs or right_docs

        # Ordina dando precedenza ai documenti che compaiono anche nel pool BM25 del contesto
        bm25_ctx_results = self.lexical_index.search(query, top_k=max_candidate_docs)
        bm25_ctx_order = [int(d) for d, _s in bm25_ctx_results]
        bm25_ctx_rank = {d: idx for idx, d in enumerate(bm25_ctx_order)}

        candidate_doc_ids: list[int] = []
        seen_cand_docs: set[int] = set()
        for pool in (primary_inter, secondary_pool):
            if not pool or len(candidate_doc_ids) >= max_candidate_docs:
                continue
            ordered_pool = sorted(
                (d for d in pool if d not in seen_cand_docs),
                key=lambda d: (bm25_ctx_rank.get(d, max_candidate_docs + 1), d),
            )
            for d in ordered_pool:
                candidate_doc_ids.append(d)
                seen_cand_docs.add(d)
                if len(candidate_doc_ids) >= max_candidate_docs:
                    break

        if not candidate_doc_ids:
            candidate_doc_ids = bm25_ctx_order[:max_candidate_docs]

        agg: dict[str, dict[str, Any]] = {}
        eff_max_words = max_span_words if (base_prefix or base_suffix) else min(3, max_span_words)

        def _record_match(
            supp: str,
            reconstructed_span: str,
            doc_idx: int,
            neighbor_score: float,
            ctx_overlap: float,
        ) -> None:
            if not supp or " " not in supp or _LATIN_OR_DIGIT_REGEX.search(supp):
                return
            entry = agg.get(supp)
            if entry is None:
                agg[supp] = {
                    "supplement": supp,
                    "reconstructed_span": reconstructed_span,
                    "doc_indices": [doc_idx],
                    "doc_set": {doc_idx},
                    "neighbor_score": neighbor_score,
                    "max_ctx_overlap": ctx_overlap,
                }
            else:
                if doc_idx not in entry["doc_set"]:
                    entry["doc_set"].add(doc_idx)
                    entry["doc_indices"].append(doc_idx)
                if neighbor_score > entry["neighbor_score"]:
                    entry["neighbor_score"] = neighbor_score
                if ctx_overlap > entry["max_ctx_overlap"]:
                    entry["max_ctx_overlap"] = ctx_overlap

        for doc_idx in candidate_doc_ids:
            doc_words = self._get_doc_norm_words(doc_idx)
            n_words = len(doc_words)
            if n_words < 2:
                continue
            if exclude_query_overlap and query_norm:
                if _is_overlapping_leakage(query_norm, " ".join(doc_words)):
                    continue

            if distinctive_ctx:
                doc_word_set = set(doc_words)
                ctx_overlap = sum(1 for w in distinctive_ctx if w in doc_word_set) / len(distinctive_ctx)
            else:
                ctx_overlap = 0.0

            # 1. Profilo `both` (prefix + suffix)
            if base_prefix and base_suffix:
                p_len = len(base_prefix)
                s_len = len(base_suffix)
                for i in range(n_words - 1):
                    w_first = doc_words[i]
                    if len(w_first) <= p_len or not w_first.startswith(base_prefix):
                        continue
                    rem_first_len = len(w_first) - p_len
                    if rem_first_len > max_chars:
                        continue
                    mid_chars = 0
                    for j in range(i + 1, min(n_words, i + eff_max_words)):
                        if j > i + 1:
                            mid_chars += len(doc_words[j - 1])
                            if rem_first_len + mid_chars >= max_chars:
                                break
                        w_last = doc_words[j]
                        if len(w_last) <= s_len or not w_last.endswith(base_suffix):
                            continue
                        rem_last_len = len(w_last) - s_len
                        gap_len = rem_first_len + mid_chars + rem_last_len
                        if min_chars <= gap_len <= max_chars:
                            recon = " ".join(doc_words[i : j + 1])
                            supp = recon[p_len : len(recon) - s_len].strip()
                            left_ok = bool(left_neighbor and i > 0 and doc_words[i - 1] == left_neighbor)
                            right_ok = bool(right_neighbor and j + 1 < n_words and doc_words[j + 1] == right_neighbor)
                            n_score = (0.35 if left_ok else 0.0) + (0.35 if right_ok else 0.0)
                            _record_match(supp, recon, doc_idx, n_score, ctx_overlap)

            # 2. Profilo `prefix_only`
            elif base_prefix:
                p_len = len(base_prefix)
                for i in range(n_words - 1):
                    w_first = doc_words[i]
                    if len(w_first) <= p_len or not w_first.startswith(base_prefix):
                        continue
                    rem_first_len = len(w_first) - p_len
                    if rem_first_len >= max_chars:
                        continue
                    acc_chars = rem_first_len
                    for j in range(i + 1, min(n_words, i + eff_max_words)):
                        acc_chars += len(doc_words[j])
                        if acc_chars > max_chars:
                            break
                        if acc_chars < min_chars:
                            continue
                        left_ok = bool(left_neighbor and i > 0 and doc_words[i - 1] == left_neighbor)
                        right_ok = bool(right_neighbor and j + 1 < n_words and doc_words[j + 1] == right_neighbor)
                        # Richiede ancoraggio sul vicino opposto o forte segnale contestuale per evitare rumore
                        if right_neighbor and not right_ok and not (left_ok and ctx_overlap >= 0.25):
                            continue
                        if not right_neighbor and not left_ok and ctx_overlap < 0.25:
                            continue
                        recon = " ".join(doc_words[i : j + 1])
                        supp = recon[p_len:].strip()
                        n_score = (0.35 if left_ok else 0.0) + (0.45 if right_ok else 0.0)
                        _record_match(supp, recon, doc_idx, n_score, ctx_overlap)

            # 3. Profilo `suffix_only`
            elif base_suffix:
                s_len = len(base_suffix)
                for j in range(1, n_words):
                    w_last = doc_words[j]
                    if len(w_last) <= s_len or not w_last.endswith(base_suffix):
                        continue
                    rem_last_len = len(w_last) - s_len
                    if rem_last_len >= max_chars:
                        continue
                    acc_chars = rem_last_len
                    for i in range(j - 1, max(-1, j - eff_max_words), -1):
                        acc_chars += len(doc_words[i])
                        if acc_chars > max_chars:
                            break
                        if acc_chars < min_chars:
                            continue
                        left_ok = bool(left_neighbor and i > 0 and doc_words[i - 1] == left_neighbor)
                        right_ok = bool(right_neighbor and j + 1 < n_words and doc_words[j + 1] == right_neighbor)
                        # Suffissi lunghi e rari (es. -ελεγχεισ) restano validi anche senza match esatto del vicino sinistro
                        if left_neighbor and not left_ok and not (right_ok or s_len >= 5):
                            continue
                        if not left_neighbor and not right_ok and s_len < 4 and ctx_overlap < 0.25:
                            continue
                        recon = " ".join(doc_words[i : j + 1])
                        supp = recon[: len(recon) - s_len].strip()
                        n_score = (0.45 if left_ok else 0.0) + (0.35 if right_ok else 0.0)
                        _record_match(supp, recon, doc_idx, n_score, ctx_overlap)

            # 4. Profilo `neither` (senza affissi, ancorato a left_neighbor / right_neighbor)
            else:
                if not left_neighbor and not right_neighbor:
                    continue
                for i in range(n_words - 1):
                    left_ok = bool(left_neighbor and i > 0 and doc_words[i - 1] == left_neighbor)
                    if left_neighbor and not left_ok and not right_neighbor:
                        continue
                    acc_chars = len(doc_words[i])
                    if acc_chars >= max_chars:
                        continue
                    for j in range(i + 1, min(n_words, i + eff_max_words)):
                        acc_chars += len(doc_words[j])
                        if acc_chars > max_chars:
                            break
                        if acc_chars < min_chars:
                            continue
                        right_ok = bool(right_neighbor and j + 1 < n_words and doc_words[j + 1] == right_neighbor)
                        if not (left_ok or right_ok):
                            continue
                        if left_neighbor and right_neighbor and not (left_ok and right_ok) and ctx_overlap < 0.20:
                            continue
                        recon = " ".join(doc_words[i : j + 1])
                        n_score = (0.40 if left_ok else 0.0) + (0.40 if right_ok else 0.0)
                        _record_match(recon, recon, doc_idx, n_score, ctx_overlap)

        ranked: list[dict[str, Any]] = []
        for entry in agg.values():
            doc_freq = len(entry["doc_indices"])
            rank_score = (
                entry["neighbor_score"]
                + 0.45 * entry["max_ctx_overlap"]
                + min(0.30, 0.08 * math.log1p(doc_freq))
            )
            ranked.append(
                {
                    "supplement": entry["supplement"],
                    "reconstructed_span": entry["reconstructed_span"],
                    "doc_indices": entry["doc_indices"],
                    "doc_freq": doc_freq,
                    "neighbor_score": entry["neighbor_score"],
                    "max_ctx_overlap": entry["max_ctx_overlap"],
                    "rank_score": float(rank_score),
                }
            )

        ranked.sort(key=lambda item: (item["rank_score"], item["doc_freq"]), reverse=True)
        return ranked[:top_n]

    def prepare_query_plan(
        self,
        query: str,
        word_prefix: str = "",
        word_suffix: str = "",
        min_chars: int | None = None,
        max_chars: int | None = None,
        exclude_query_overlap: bool = False,
    ) -> dict[str, Any]:
        """
        Costruisce il piano di interrogazione condiviso tra runtime (`forward`) e benchmark IR:
        - Espansione single-word (`match_affix_words`) con il reale range `[min_chars, max_chars]`.
        - Attivazione adattiva del Dual-Path multi-parola (`find_multi_word_spans`).
        - Query lessicale BM25 arricchita (`enriched_query`).
        - Multi-View Dense Queries (`[base_centered, *pseudo_completed_hypotheses]`).
        - Ranking documentale per il 3° canale RRF adattivo (`span_doc_ranking`, `eff_span_weight`).
        """
        gap_match = _TARGET_GAP_RE.search(query or "")
        default_g = len(gap_match.group(1)) if gap_match else None
        min_g = max(1, int(min_chars)) if min_chars is not None else (default_g if default_g is not None else 1)
        max_g = max(min_g, int(max_chars)) if max_chars is not None else (default_g if default_g is not None else 15)
        center_g = default_g if default_g is not None else ((min_g + max_g) // 2)

        # Cerca prima sulla lunghezza puntuale per evitare che forme off-by-1 più frequenti
        # (sotto tolleranza ±1) sovrastino i target single-word esatti in BM25 e Tier 1.
        single_word_matches: list[tuple[str, str, int]] = []
        if word_prefix or word_suffix:
            single_word_matches = self.lexical_index.match_affix_words(
                word_prefix=word_prefix,
                word_suffix=word_suffix,
                min_gap_chars=center_g,
                max_gap_chars=center_g,
                top_n=5,
            )
            if not single_word_matches and (min_g < center_g or max_g > center_g):
                single_word_matches = self.lexical_index.match_affix_words(
                    word_prefix=word_prefix,
                    word_suffix=word_suffix,
                    min_gap_chars=min_g,
                    max_gap_chars=max_g,
                    top_n=5,
                )

        multi_word_spans: list[dict[str, Any]] = []
        if getattr(self, "enable_multi_word", True) and max_g >= 2:
            # Attiva sempre se nessun candidato single-word soddisfa i vincoli; sui casi ambigui (>= 3 lettere)
            # cerca anche possibili sequenze multi-parola assegnando un peso prudente nel 3° canale RRF.
            if len(single_word_matches) == 0 or max_g >= 3:
                multi_word_spans = self.find_multi_word_spans(
                    query=query,
                    word_prefix=word_prefix,
                    word_suffix=word_suffix,
                    min_chars=min_g,
                    max_chars=max_g,
                    exclude_query_overlap=exclude_query_overlap,
                )

        # Costruzione query lessicale BM25: preserva l'espansione single-word se presente,
        # integrando le parole degli span multi-parola quando il single-word è assente o scarso.
        affix_parts: list[str] = [part for part in (word_prefix, word_suffix) if part]
        if single_word_matches:
            affix_parts.extend(w for w, _supp, _df in single_word_matches)
            if len(single_word_matches) <= 2 and multi_word_spans:
                for span in multi_word_spans[:2]:
                    if span["neighbor_score"] > 0 or span["max_ctx_overlap"] >= 0.25:
                        affix_parts.extend(span["reconstructed_span"].split())
        elif multi_word_spans:
            for span in multi_word_spans[:5]:
                affix_parts.extend(span["reconstructed_span"].split())

        seen_parts: set[str] = set()
        dedup_parts: list[str] = []
        for p in affix_parts:
            if p and p not in seen_parts:
                seen_parts.add(p)
                dedup_parts.append(p)
        affix_hint = " ".join(dedup_parts)
        enriched_query = f"{query} {affix_hint}".strip()
        query_norm = normalize_for_retrieval(query)

        # Costruzione Multi-View Dense Queries (contesto centrato + fino a 3 ipotesi completate)
        base_dense = build_centered_dense_query(
            query=query,
            word_prefix=word_prefix,
            word_suffix=word_suffix,
        ) or query_norm or enriched_query

        hyp_spans: list[str] = []
        max_hyps = int(getattr(self, "max_dense_hypotheses", 3))
        if max_hyps > 0:
            if single_word_matches and not multi_word_spans:
                hyp_spans = [w for w, _supp, _df in single_word_matches[:max_hyps]]
            elif not single_word_matches and multi_word_spans:
                hyp_spans = [s["reconstructed_span"] for s in multi_word_spans[:max_hyps]]
            elif single_word_matches and multi_word_spans:
                # Mix bilanciato nei casi ambigui
                hyp_spans.append(single_word_matches[0][0])
                hyp_spans.append(multi_word_spans[0]["reconstructed_span"])
                for w, _s, _df in single_word_matches[1:]:
                    if len(hyp_spans) < max_hyps:
                        hyp_spans.append(w)

        dense_queries: list[str] = [base_dense]
        seen_dq = {base_dense}
        for hyp in hyp_spans[:max_hyps]:
            pseudo_q = build_pseudo_completed_query(
                query=query,
                reconstructed_span=hyp,
                word_prefix=word_prefix,
                word_suffix=word_suffix,
            )
            if pseudo_q and pseudo_q not in seen_dq:
                seen_dq.add(pseudo_q)
                dense_queries.append(pseudo_q)

        # Costruzione ranking documentale per il 3° canale RRF adattivo
        doc_best_score: dict[int, float] = {}
        for span in multi_word_spans:
            s_score = float(span["rank_score"])
            for d_idx in span["doc_indices"]:
                if s_score > doc_best_score.get(d_idx, -1.0):
                    doc_best_score[d_idx] = s_score
        span_doc_ranking = [
            d_idx
            for d_idx, _sc in sorted(doc_best_score.items(), key=lambda x: x[1], reverse=True)
        ]

        base_span_w = float(getattr(self, "span_weight", 0.25))
        if not span_doc_ranking or base_span_w <= 0:
            eff_span_weight = 0.0
        elif not single_word_matches:
            eff_span_weight = base_span_w
        else:
            eff_span_weight = 0.35 * base_span_w

        return {
            "enriched_query": enriched_query,
            "query_norm": query_norm,
            "dense_queries": dense_queries,
            "single_word_matches": single_word_matches,
            "multi_word_spans": multi_word_spans,
            "span_doc_ranking": span_doc_ranking,
            "eff_span_weight": eff_span_weight,
            "min_chars": min_g,
            "max_chars": max_g,
        }

    def _search_dense_multi_view(
        self,
        dense_queries: Sequence[str],
        top_k: int,
    ) -> list[int]:
        """
        Esegue il retrieval denso fondendo in un unico mini-batch il vettore della query centrata
        con le eventuali viste pseudo-completate, preservando la compatibilità con indici mock.
        """
        if not dense_queries or self.dspy_embeddings is None:
            return []

        dense_lock = getattr(self, "_dense_lock", None)

        def _run_locked() -> list[int]:
            self.dspy_embeddings.k = top_k
            corpus_emb = getattr(self.dspy_embeddings, "corpus_embeddings", None)
            embedder_fn = getattr(self.dspy_embeddings, "embedder", None)
            rerank_fn = getattr(self.dspy_embeddings, "_rerank_and_predict", None)
            if (
                len(dense_queries) > 1
                and callable(embedder_fn)
                and callable(rerank_fn)
                and isinstance(corpus_emb, np.ndarray)
                and corpus_emb.ndim == 2
                and corpus_emb.shape[0] == len(self.corpus)
            ):
                q_embs = np.asarray(embedder_fn(list(dense_queries)), dtype=np.float32)
                if q_embs.ndim == 2 and q_embs.shape[0] >= 2:
                    norms = np.maximum(np.linalg.norm(q_embs, axis=1, keepdims=True), 1e-10)
                    q_normed = q_embs / norms
                    w_h = min(0.8, max(0.0, float(getattr(self, "dense_hypothesis_weight", 0.40))))
                    hyp_mean = np.mean(q_normed[1:], axis=0)
                    fused = (1.0 - w_h) * q_normed[0] + w_h * hyp_mean
                    f_norm = max(float(np.linalg.norm(fused)), 1e-10)
                    fused_mat = (fused / f_norm).reshape(1, -1).astype(np.float32)
                    faiss_idx = getattr(self.dspy_embeddings, "index", None)
                    faiss_fn = getattr(self.dspy_embeddings, "_faiss_search", None)
                    pids = (
                        faiss_fn(fused_mat, top_k * 10)
                        if (faiss_idx is not None and callable(faiss_fn))
                        else None
                    )
                    res = rerank_fn(fused_mat, pids)
                    return [int(i) for i in res[0][1]]

            dense_pred = self.dspy_embeddings(dense_queries[0])
            return [int(i) for i in dense_pred.indices]

        if dense_lock is not None:
            with dense_lock:
                return _run_locked()
        return _run_locked()

    def __call__(
        self,
        query: str,
        k: int | None = None,
        word_prefix: str = "",
        word_suffix: str = "",
        exclude_query_overlap: bool = False,
        min_chars: int | None = None,
        max_chars: int | None = None,
    ) -> dspy.Prediction:
        return self.forward(
            query=query,
            k=k,
            word_prefix=word_prefix,
            word_suffix=word_suffix,
            exclude_query_overlap=exclude_query_overlap,
            min_chars=min_chars,
            max_chars=max_chars,
        )

    def forward(
        self,
        query: str,
        k: int | None = None,
        word_prefix: str = "",
        word_suffix: str = "",
        exclude_query_overlap: bool = False,
        min_chars: int | None = None,
        max_chars: int | None = None,
    ) -> dspy.Prediction:
        """
        Esegue la ricerca ibrida sul corpus greco e restituisce un `dspy.Prediction`
        con campi `passages`, `indices`, `scores` e `multi_word_spans`.
        """
        top_k = k or self.k
        candidate_pool_size = min(len(self.corpus), max(top_k * 5, 25))

        plan = self.prepare_query_plan(
            query=query,
            word_prefix=word_prefix,
            word_suffix=word_suffix,
            min_chars=min_chars,
            max_chars=max_chars,
            exclude_query_overlap=exclude_query_overlap,
        )
        enriched_query = plan["enriched_query"]
        query_norm = plan["query_norm"]

        rrf_scores: dict[int, float] = defaultdict(float)

        # 1. Ranking Lessicale BM25 + Character N-grams
        if self.lexical_weight > 0:
            lex_results = self.lexical_index.search(enriched_query, top_k=candidate_pool_size)
            for rank_idx, (doc_idx, _score) in enumerate(lex_results):
                rrf_scores[doc_idx] += self.lexical_weight / (self.rrf_k + rank_idx + 1)

            # 3° Canale RRF adattivo per match esatti di span multi-parola
            eff_span_weight = plan["eff_span_weight"]
            if eff_span_weight > 0 and plan["span_doc_ranking"]:
                for rank_idx, doc_idx in enumerate(plan["span_doc_ranking"][:candidate_pool_size]):
                    rrf_scores[int(doc_idx)] += eff_span_weight / (self.rrf_k + rank_idx + 1)

        # 2. Ranking Semantico Denso Multi-View tramite dspy.Embeddings
        if self.enable_dense and self.dspy_embeddings is not None and self.semantic_weight > 0:
            dense_indices = self._search_dense_multi_view(
                dense_queries=plan["dense_queries"],
                top_k=candidate_pool_size,
            )
            for rank_idx, doc_idx in enumerate(dense_indices):
                rrf_scores[int(doc_idx)] += self.semantic_weight / (self.rrf_k + rank_idx + 1)

        # Fallback nel caso in cui nessun termine lessicale corrisponda e dense sia disabilitato
        if not rrf_scores:
            for idx in range(min(top_k, len(self.corpus))):
                rrf_scores[idx] = 1.0 / (self.rrf_k + idx + 1)

        sorted_candidates = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)

        # Raccoglie tutti i loci similes validi emersi dal pool ibrido (BM25 + GreBerta RRF)
        # per renderli consultabili su richiesta nel menù di approfondimento del frontend,
        # mantenendo in `passages` i soli `top_k` più rilevanti inviati nel prompt dell'LLM.
        all_passages: list[str] = []
        all_indices: list[int] = []
        all_scores: list[float] = []

        for doc_idx, score in sorted_candidates:
            passage = self.corpus[doc_idx]
            if exclude_query_overlap:
                passage_norm = normalize_for_retrieval(passage)
                if _is_overlapping_leakage(query_norm, passage_norm):
                    continue

            all_passages.append(passage)
            all_indices.append(doc_idx)
            all_scores.append(float(score))
            if len(all_passages) >= candidate_pool_size:
                break

        return dspy.Prediction(
            passages=all_passages[:top_k],
            indices=all_indices[:top_k],
            scores=all_scores[:top_k],
            all_passages=all_passages,
            all_indices=all_indices,
            all_scores=all_scores,
            multi_word_spans=plan["multi_word_spans"],
        )

    def find_attestations(
        self,
        supplement: str,
        word_prefix: str = "",
        word_suffix: str = "",
        retrieved_passages: Sequence[str] | None = None,
        max_attestations: int = 3,
        exclude_query: str = "",
    ) -> list[dict[str, Any]]:
        """
        Individua i documenti del corpus che attestano direttamente la parola o il
        supplemento proposto, restituendo per ciascuna attestazione l'identificativo
        del corpus (`corpus_id`), il documento/opera (`source_id`), la forma greca
        attestata (`attested_form`), la frequenza nel corpus (`doc_freq`) e l'estratto (`passage`).
        """
        return resolve_candidate_attestations(
            supplement=supplement,
            word_prefix=word_prefix,
            word_suffix=word_suffix,
            retrieved_passages=retrieved_passages,
            retriever=self,
            max_attestations=max_attestations,
            exclude_query=exclude_query,
        )

    def save(self, path: str | Path) -> None:
        """Salva su disco l'indice ibrido (`dspy.Embeddings` + `GreekLexicalBM25Index`)."""
        index_dir = Path(path)
        index_dir.mkdir(parents=True, exist_ok=True)

        corpus_dist: Counter[str] = Counter()
        tlg_sources: set[str] = set()
        for raw_p in self.corpus:
            p_meta = parse_passage_metadata(raw_p)
            cid = p_meta["corpus_id"]
            corpus_dist[cid] += 1
            if cid.lower() == "tlg" and p_meta["source_id"]:
                tlg_sources.add(p_meta["source_id"])

        meta = {
            "k": self.k,
            "lexical_weight": self.lexical_weight,
            "semantic_weight": self.semantic_weight,
            "rrf_k": self.rrf_k,
            "enable_dense": self.enable_dense,
            "embedder_checkpoint": self.embedder_checkpoint,
            "corpus_size": len(self.corpus),
            "corpus_distribution": dict(sorted(corpus_dist.items())),
            "unique_tlg_sources": len(tlg_sources),
        }
        (index_dir / "hybrid_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (index_dir / "lexical_bm25.pkl.zlib").write_bytes(self.lexical_index.to_bytes())

        if self.enable_dense and self.dspy_embeddings is not None:
            self.dspy_embeddings.save(str(index_dir / "dense_dspy"))
        else:
            (index_dir / "corpus.json").write_text(
                json.dumps(self.corpus, ensure_ascii=False), encoding="utf-8"
            )

    @classmethod
    def from_saved(
        cls,
        path: str | Path,
        embedder: dspy.Embedder | Callable[[list[str]], np.ndarray] | None = None,
    ) -> "GreekHybridRetriever":
        """Carica un `GreekHybridRetriever` precedentemente salvato su disco."""
        index_dir = Path(path)
        meta_path = index_dir / "hybrid_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Indice ibrido RAG non trovato in '{index_dir}'.")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        lexical_index = GreekLexicalBM25Index.from_bytes(
            (index_dir / "lexical_bm25.pkl.zlib").read_bytes()
        )

        enable_dense = bool(meta.get("enable_dense", True))
        embedder_checkpoint = meta.get("embedder_checkpoint", RAG_DEFAULT_EMBEDDER)

        dspy_embedder: dspy.Embedder | None = None
        dspy_embeddings: dspy.Embeddings | None = None

        if enable_dense and (index_dir / "dense_dspy").exists():
            if isinstance(embedder, dspy.Embedder):
                dspy_embedder = embedder
            elif callable(embedder):
                dspy_embedder = dspy.Embedder(embedder, batch_size=64, caching=False)
            else:
                bert_fn = GreekBertEmbedder(checkpoint=embedder_checkpoint)
                dspy_embedder = dspy.Embedder(bert_fn, batch_size=64, caching=False)

            dspy_embeddings = dspy.Embeddings.from_saved(
                str(index_dir / "dense_dspy"), dspy_embedder
            )
            corpus = (
                dspy_embeddings.corpus
                if isinstance(dspy_embeddings.corpus, list)
                else list(dspy_embeddings.corpus)
            )
        else:
            corpus = json.loads((index_dir / "corpus.json").read_text(encoding="utf-8"))

        return cls(
            corpus=corpus,
            embedder=dspy_embedder,
            embedder_checkpoint=embedder_checkpoint,
            k=int(meta.get("k", RAG_TOP_K_PASSAGES)),
            lexical_weight=float(meta.get("lexical_weight", 0.55)),
            semantic_weight=float(meta.get("semantic_weight", 0.45)),
            rrf_k=int(meta.get("rrf_k", 60)),
            enable_dense=enable_dense,
            dspy_embeddings=dspy_embeddings,
            lexical_index=lexical_index,
        )


_DEFAULT_RETRIEVER_CACHE: dict[str, GreekHybridRetriever] = {}
_RETRIEVER_LOCK = threading.Lock()


def get_or_build_default_retriever(
    index_dir: str | Path = RAG_INDEX_DIR,
    embedder_checkpoint: str = RAG_DEFAULT_EMBEDDER,
    enable_dense: bool = True,
    max_passages: int = 5000,
    corpus_set: list[str] | None = None,
) -> GreekHybridRetriever | None:
    """
    Restituisce il `GreekHybridRetriever` dalla cache in memoria o da disco (`index_dir`).
    Se l'indice su disco non esiste ma `data/` contiene i JSON dei corpora, costruisce
    un indice rapido sui blocchi disponibili.
    """
    cache_key = f"{Path(index_dir).resolve()}::{embedder_checkpoint}::{enable_dense}"
    if cache_key in _DEFAULT_RETRIEVER_CACHE:
        return _DEFAULT_RETRIEVER_CACHE[cache_key]

    with _RETRIEVER_LOCK:
        if cache_key in _DEFAULT_RETRIEVER_CACHE:
            return _DEFAULT_RETRIEVER_CACHE[cache_key]

        for candidate_dir in (Path(index_dir), Path("checkpoints/rag_index")):
            if (candidate_dir / "hybrid_meta.json").exists():
                retriever = GreekHybridRetriever.from_saved(candidate_dir)
                _DEFAULT_RETRIEVER_CACHE[cache_key] = retriever
                return retriever

        if DATA_PATH.exists() and any(DATA_PATH.glob("*.json")):
            passages = build_rag_corpus_from_data(
                corpus_set=corpus_set,
                max_passages=max_passages,
            )
            if passages:
                retriever = GreekHybridRetriever(
                    corpus=passages,
                    embedder_checkpoint=embedder_checkpoint,
                    enable_dense=enable_dense,
                )
                _DEFAULT_RETRIEVER_CACHE[cache_key] = retriever
                return retriever

    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Costruzione e salvataggio dell'indice ibrido DSPy RAG sui corpora in data/ (TLG e MAAT)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(RAG_INDEX_DIR),
        help=f"Directory di destinazione dell'indice (default: {RAG_INDEX_DIR})",
    )
    parser.add_argument(
        "--corpora",
         nargs="*",
        default=None,
        help="Lista opzionale di corpus_id da includere (es. tlg DCLP DDbDP EDH). Default: tutti.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="Percentuale opzionale (1-100) di blocchi da campionare da data/.",
    )
    parser.add_argument(
        "--max-passages",
        type=int,
        default=RAG_DEFAULT_MAX_PASSAGES,
        help=f"Numero massimo di passaggi da indicizzare (default: {RAG_DEFAULT_MAX_PASSAGES}).",
    )
    parser.add_argument(
        "--extra-data-dir",
        type=str,
        default=str(RAG_EXTRA_DATA_PATH),
        help=(
            "Directory opzionale contenente corpora aggiuntivi dedicati al RAG "
            f"(default: {RAG_EXTRA_DATA_PATH}; passare 'none' per disabilitare)."
        ),
    )
    parser.add_argument(
        "--embedder",
        type=str,
        default=RAG_DEFAULT_EMBEDDER,
        help=f"Modello Hugging Face per gli embedding densi (default: {RAG_DEFAULT_EMBEDDER}).",
    )
    parser.add_argument(
        "--embedder-batch-size",
        type=int,
        default=32,
        help="Dimensione batch per il calcolo degli embedding BERT (default: 32).",
    )
    parser.add_argument(
        "--tlg-weight",
        type=float,
        default=DEFAULT_RAG_CORPUS_WEIGHTS["tlg"],
        help="Quota relativa per il corpus TLG nel campionamento stratificato (default: 0.65).",
    )
    parser.add_argument(
        "--dclp-weight",
        type=float,
        default=DEFAULT_RAG_CORPUS_WEIGHTS["DCLP"],
        help="Quota relativa per il corpus DCLP nel campionamento stratificato (default: 0.20).",
    )
    parser.add_argument(
        "--ddbdp-weight",
        type=float,
        default=DEFAULT_RAG_CORPUS_WEIGHTS["DDbDP"],
        help="Quota relativa per il corpus DDbDP nel campionamento stratificato (default: 0.15).",
    )
    parser.add_argument(
        "--no-stratify",
        action="store_true",
        help="Disabilita il campionamento stratificato per opera/corpus.",
    )
    parser.add_argument(
        "--lexical-only",
        action="store_true",
        help="Costruisce solo l'indice lessicale BM25 + char n-grams (senza calcolare embedding BERT).",
    )
    args = parser.parse_args()

    extra_dirs: list[Path] | None = None
    if args.extra_data_dir and args.extra_data_dir.strip().lower() != "none":
        extra_dirs = [Path(args.extra_data_dir)]
    else:
        extra_dirs = []

    print(f"[RAG Indexer] Estrazione passaggi da '{DATA_PATH}' (extra={extra_dirs})...")
    passages = build_rag_corpus_from_data(
        corpus_set=args.corpora,
        budget=args.budget,
        max_passages=args.max_passages,
        extra_data_dirs=extra_dirs,
        use_default_extra_dirs=False,
        corpus_weights={
            "tlg": args.tlg_weight,
            "DCLP": args.dclp_weight,
            "DDbDP": args.ddbdp_weight,
        },
        stratify_by_work=not args.no_stratify,
    )
    if not passages:
        raise RuntimeError(f"Nessun passaggio valido trovato in '{DATA_PATH}'.")

    dist: Counter[str] = Counter()
    tlg_works: set[str] = set()
    for p in passages:
        pm = parse_passage_metadata(p)
        dist[pm["corpus_id"]] += 1
        if pm["corpus_id"].lower() == "tlg" and pm["source_id"]:
            tlg_works.add(pm["source_id"])

    print(
        f"[RAG Indexer] Indicizzazione di {len(passages)} passaggi "
        f"(distribuzione={dict(sorted(dist.items()))}, opere TLG uniche={len(tlg_works)}, "
        f"dense={not args.lexical_only}, embedder={args.embedder}, batch={args.embedder_batch_size})..."
    )
    retriever = GreekHybridRetriever(
        corpus=passages,
        embedder_checkpoint=args.embedder,
        enable_dense=not args.lexical_only,
        embedder_batch_size=args.embedder_batch_size,
    )
    retriever.save(args.output_dir)
    print(f"[RAG Indexer] Indice salvato con successo in '{args.output_dir}'.")


if __name__ == "__main__":
    main()
