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


_LATIN_OR_DIGIT_REGEX = re.compile(r"[a-zA-Z0-9]")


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


def highlight_attestation_in_passage(
    passage: str,
    attested_form: str = "",
    target_norm: str = "",
) -> str:
    """
    Evidenzia in grassetto Markdown (`**...**`) tutte le occorrenze della forma greca
    attestata all'interno dell'estratto testuale (`passage`), confrontando i token in modo
    insensibile a spiriti, accenti e maiuscole/minuscole ma preservando la grafia originale del chunk.
    """
    if not passage:
        return ""

    norm_target = target_norm or (
        normalize_greek(attested_form, case_folding="fold", strip_diacritics_flag=True)
        if attested_form
        else ""
    )
    norm_target = re.sub(r"[\s\u200B-\u200D\uFEFF]", "", norm_target).strip()
    if not norm_target:
        return passage

    def _replace_word(match: re.Match[str]) -> str:
        word = match.group(0)
        w_norm = normalize_greek(word, case_folding="fold", strip_diacritics_flag=True)
        if w_norm == norm_target:
            return f"**{word}**"
        return word

    # Evita di ri-avvolgere token già racchiusi tra **...**
    if f"**{attested_form}**" in passage and attested_form:
        return passage
    return re.sub(r"[^\W\d_]+", _replace_word, passage)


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
       (`retriever.corpus`) per individuare i documenti che attestano la forma lessicale.
    """
    if not supplement or not isinstance(supplement, str):
        return []

    reconstructed = f"{word_prefix}{supplement}{word_suffix}"
    target_norm = normalize_greek(
        reconstructed,
        case_folding="fold",
        strip_diacritics_flag=True,
    )
    target_norm = re.sub(r"[\s\u200B-\u200D\uFEFF]", "", target_norm).strip()
    if not target_norm:
        return []

    query_norm = normalize_for_retrieval(exclude_query) if exclude_query else ""

    # Determina la frequenza documentale globale nel corpus se l'indice BM25 è disponibile
    postings_list: list[tuple[int, int]] = []
    if retriever is not None and hasattr(retriever, "lexical_index"):
        lex_idx = retriever.lexical_index
        if hasattr(lex_idx, "get_postings"):
            postings_list = lex_idx.get_postings(f"w:{target_norm}")
        else:
            postings_list = list(lex_idx.postings.get(f"w:{target_norm}", ()))
    global_doc_freq = len(postings_list)

    attestations: list[dict[str, Any]] = []
    seen_passages: set[str] = set()

    def _find_surface_word(clean_passage: str) -> str:
        for w in re.findall(r"[^\W\d_]+", clean_passage):
            w_norm = normalize_greek(w, case_folding="fold", strip_diacritics_flag=True)
            if w_norm == target_norm:
                return w
        return ""

    # 1. Attestazioni dirette nei passi paralleli recuperati per il contesto corrente
    for raw_p in retrieved_passages or ():
        meta = parse_passage_metadata(raw_p)
        clean_p = meta["passage"]
        if not clean_p:
            continue
        p_norm = normalize_for_retrieval(clean_p)
        if query_norm and _is_overlapping_leakage(query_norm, p_norm):
            continue
        surface_w = _find_surface_word(clean_p)
        if surface_w and p_norm not in seen_passages:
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
    if retriever is not None and postings_list:
        for doc_idx, _tf in postings_list:
            if doc_idx < 0 or doc_idx >= len(retriever.corpus):
                continue
            raw_p = retriever.corpus[doc_idx]
            meta = parse_passage_metadata(raw_p)
            clean_p = meta["passage"]
            p_norm = normalize_for_retrieval(clean_p)
            if not clean_p or p_norm in seen_passages:
                continue
            if query_norm and _is_overlapping_leakage(query_norm, p_norm):
                continue
            surface_w = _find_surface_word(clean_p) or reconstructed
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
        # Serializza la mutazione di `dspy_embeddings.k` e il forward PyTorch/tokenizer durante l'esecuzione multi-thread
        self._dense_lock = threading.Lock()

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

    def __call__(
        self,
        query: str,
        k: int | None = None,
        word_prefix: str = "",
        word_suffix: str = "",
        exclude_query_overlap: bool = False,
    ) -> dspy.Prediction:
        return self.forward(
            query=query,
            k=k,
            word_prefix=word_prefix,
            word_suffix=word_suffix,
            exclude_query_overlap=exclude_query_overlap,
        )

    def forward(
        self,
        query: str,
        k: int | None = None,
        word_prefix: str = "",
        word_suffix: str = "",
        exclude_query_overlap: bool = False,
    ) -> dspy.Prediction:
        """
        Esegue la ricerca ibrida sul corpus greco e restituisce un `dspy.Prediction`
        con campi `passages`, `indices` e `scores`.
        """
        top_k = k or self.k
        candidate_pool_size = min(len(self.corpus), max(top_k * 5, 25))

        # Costruiamo la query arricchita con prefisso e/o suffisso della parola lacunosa
        # ed espandiamo i termini lessicali compatibili con il pattern morfologico nel corpus
        affix_parts = [part for part in (word_prefix, word_suffix) if part]
        if word_prefix or word_suffix:
            gap_match = re.search(r"\[(\.+|\-+)\]", query)
            min_g = len(gap_match.group(1)) if gap_match else 1
            max_g = min_g if gap_match else 15
            expanded = self.lexical_index.match_affix_words(
                word_prefix=word_prefix,
                word_suffix=word_suffix,
                min_gap_chars=min_g,
                max_gap_chars=max_g,
                top_n=5,
            )
            affix_parts.extend(w for w, _supp, _df in expanded)
        affix_hint = " ".join(affix_parts)
        enriched_query = f"{query} {affix_hint}".strip()
        query_norm = normalize_for_retrieval(query)

        rrf_scores: dict[int, float] = defaultdict(float)

        # 1. Ranking Lessicale BM25 + Character N-grams
        if self.lexical_weight > 0:
            lex_results = self.lexical_index.search(enriched_query, top_k=candidate_pool_size)
            for rank_idx, (doc_idx, _score) in enumerate(lex_results):
                rrf_scores[doc_idx] += self.lexical_weight / (self.rrf_k + rank_idx + 1)

        # 2. Ranking Semantico Denso tramite dspy.Embeddings
        if self.enable_dense and self.dspy_embeddings is not None and self.semantic_weight > 0:
            # Protegge la mutazione di `dspy_embeddings.k` e il forward PyTorch/tokenizer in esecuzione multi-thread
            dense_lock = getattr(self, "_dense_lock", None)
            if dense_lock is not None:
                with dense_lock:
                    self.dspy_embeddings.k = candidate_pool_size
                    dense_pred = self.dspy_embeddings(query_norm or enriched_query)
            else:
                self.dspy_embeddings.k = candidate_pool_size
                dense_pred = self.dspy_embeddings(query_norm or enriched_query)
            for rank_idx, doc_idx in enumerate(dense_pred.indices):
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
