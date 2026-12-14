"""
Pipeline di Inferenza Unificata per il Text-Infilling tramite DSPy RAG (`fill_mask_rag`).

Espone una firma compatibile con `fill_mask` (BERT) e `fill_mask_ithaca` (Ithaca),
restituendo una lista ordinata di tuple `(supplemento_normalizzato, score)` e
supportando opzionalmente la restituzione dei dettagli di ragionamento filologico
e dei passi paralleli recuperati.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Literal, Sequence

import dspy
from dspy.adapters.chat_adapter import adapter_fallback_scope
from dspy.utils.callback import BaseCallback
from dspy.utils.exceptions import AdapterParseError
from dspy.utils.usage_tracker import UsageTracker
import torch

from backend.config.settings import (
    RAG_DEFAULT_BACKEND,
    RAG_DEFAULT_EMBEDDER,
    RAG_DEFAULT_LM,
    RAG_INDEX_DIR,
    RAG_TOP_K_PASSAGES,
)
from backend.core import UNK_TOKEN
from backend.core.model_cache import shared_bert_cache
from backend.core.preprocess import (
    normalize_greek,
    process_editorial_marks,
    remove_punctuation,
    strip_diacritics,
)
from models.bert.finetuning import get_model_config
from models.bert.inference.predict import fill_mask
from models.bert.inference.vocab import (
    check_tlg_attestation_detailed,
    get_normalized_vocab,
    normalize_for_tlg_lookup,
)
from models.rag.categories import (
    format_text_category_for_prompt,
    normalize_text_categories,
)
from models.rag.conversation_logging import (
    ConversationTraceRecorder,
    is_conversation_logging_enabled,
)
from models.rag.icl import (
    _ALLOWED_DEMO_FIELDS,
    _ALLOWED_EDITORIAL_DEMO_FIELDS,
    _ALLOWED_UNSTEERED_DEMO_FIELDS,
    load_manual_demos_from_json,
    normalize_manual_demos,
)
from models.rag.llm_logging import (
    DSPyLM15WireLogger,
    _extract_lm15_response_meta,
    is_wire_logging_enabled,
    log_llm_fallback_event,
    log_llm_skipped_event,
)
from models.rag.lm import (
    LMRefusalError,
    LMTruncatedOutputError,
    build_dspy_lm,
    estimate_fallback_token_cost_usd,
    get_fallback_dspy_lms,
    is_frontier_execution,
    is_hf_api_unavailable,
    is_hf_permission_or_auth_error,
    is_ollama_model_within_ram_budget,
    mark_hf_api_unavailable,
    resolve_dspy_cache_enabled,
    resolve_frontier_reasoning_effort,
)
from models.rag.modules import (
    GreekRAGInfiller,
    _greek_char_len,
    extract_lacuna_metadata,
    extract_parallel_attestations,
    sanitize_greek_supplement,
)
from models.rag.retriever import (
    GreekHybridRetriever,
    get_or_build_default_retriever,
    resolve_candidate_attestations,
)
from models.rag.signatures import (
    PROMPT_PROFILES,
    GreekCandidate,
    PromptProfile,
    format_gap_constraints,
    resolve_prompt_profile,
)

_COMPILED_MODULE_CACHE: dict[str, GreekRAGInfiller] = {}
_COMPILED_PROGRAM_STATE_CACHE: dict[tuple[str, int], dict[str, Any]] = {}
_COMPILED_PROGRAM_STATE_LOCK = threading.Lock()
# Condivide la cache LRU unificata con SuggestionsService e GreekBertEmbedder per evitare copie duplicate in RAM
_LOCAL_MLM_CACHE = shared_bert_cache.cache
# Temperatura softmax calibrata per amplificare il distacco percentuale dei candidati con doppia attestazione
RAG_SOFTMAX_TEMPERATURE: float = 0.28


def calibrate_candidate_attestation_score(
    base_score: float,
    is_tlg_attested: bool,
    attestations: list[dict[str, Any]] | None,
    is_index_only: bool = False,
    apply_unattested_penalty: bool = True,
) -> tuple[float, int]:
    """
    Calibra lo score di un candidato combinando il punteggio contestuale del modello
    con una gerarchia di evidenza documentaria a 4 livelli:
      - Tier 1: doppia attestazione TLG (`tlg.wl.gz`) + passi paralleli contestuali (`retrieved_passage`).
      - Tier 2: doppia attestazione TLG + indice globale dei corpora (`corpus_index`, pesato per `doc_freq`),
                riducendo il delta se il candidato proviene solo da `match_affix_words`.
      - Tier 3: attestazione singola (solo corpus del retriever oppure solo lessico TLG).
      - Tier 4: nessuna attestazione (congettura non attestata).
    Restituisce `(calibrated_score, attestation_tier)`.
    """
    atts = attestations or []
    has_retriever_att = bool(atts)
    has_passage_att = any(
        str(a.get("source_type", "")) == "retrieved_passage" for a in atts
    )
    max_doc_freq = max(
        (int(a.get("doc_freq", 1) or 1) for a in atts),
        default=0,
    )
    doc_freq_bonus = (
        min(0.12, 0.03 * math.log1p(max_doc_freq)) if max_doc_freq > 0 else 0.0
    )

    if is_tlg_attested and has_passage_att:
        # Tier 1: convergenza tra lessico TLG e loci similes recuperati per il contesto
        delta = 0.35 + doc_freq_bonus
        tier = 1
    elif is_tlg_attested and has_retriever_att:
        # Tier 2: doppia attestazione TLG + indice globale del corpus; evita il doppio conteggio
        # per i candidati proposti solo per affisso senza conferma contestuale BERT/LLM.
        if is_index_only:
            delta = 0.06 + 0.5 * doc_freq_bonus
        else:
            delta = 0.22 + doc_freq_bonus
        tier = 2
    elif is_tlg_attested or has_retriever_att:
        # Tier 3: evidenza su un solo fronte (solo corpus papirologico o solo wordlist TLG)
        if has_retriever_att:
            delta = (0.15 if has_passage_att else 0.08) + 0.5 * doc_freq_bonus
        else:
            delta = 0.05
        tier = 3
    else:
        # Tier 4: forma priva di riscontri sia nel TLG sia nei corpora indicizzati
        delta = -0.20 if apply_unattested_penalty else 0.0
        tier = 4

    return float(base_score + delta), tier


def _load_compiled_program_state_cached(ckpt_path: Path) -> dict[str, Any]:
    """Carica e memorizza in cache thread-safe lo stato JSON di un programma DSPy compilato."""
    resolved = str(ckpt_path.resolve())
    mtime_ns = ckpt_path.stat().st_mtime_ns
    cache_key = (resolved, mtime_ns)
    with _COMPILED_PROGRAM_STATE_LOCK:
        cached = _COMPILED_PROGRAM_STATE_CACHE.get(cache_key)
        if cached is not None:
            return cached
        state = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if len(_COMPILED_PROGRAM_STATE_CACHE) >= 8:
            _COMPILED_PROGRAM_STATE_CACHE.clear()
        _COMPILED_PROGRAM_STATE_CACHE[cache_key] = state
        return state


def _adapt_compiled_demos_for_no_rag(infiller: GreekRAGInfiller) -> None:
    """
    Quando un programma DSPy compilato viene usato in modalità No-RAG (`top_k_passages=0`),
    svuota `retrieved_passages` nei `demos` caricati e rimuove eventuali frasi sui passi
    paralleli dalla CoT di esempio per mantenere puramente parametrico il confronto No-RAG.
    """
    # Supporta sia le vecchie etichette chiave-valore sia la forma discorsiva continua
    _parallel_sentence_re = re.compile(
        r"attestazioni(?:\s+e\s+luoghi\s+paralleli)?\s*:|"
        r"sul fronte delle attestazioni|"
        r"luoghi paralleli|"
        r"passi paralleli|"
        r"loci paralleli|"
        r"loci similes|"
        r"retrieved_passages",
        flags=re.IGNORECASE,
    )
    for predictor in infiller.predictors():
        demos = getattr(predictor, "demos", None)
        if not demos:
            continue
        adapted_demos: list[dict[str, Any]] = []
        for demo in demos:
            demo_dict = dict(demo.toDict()) if hasattr(demo, "toDict") else dict(demo)
            if "retrieved_passages" in demo_dict:
                demo_dict["retrieved_passages"] = []
            reasoning = demo_dict.get("philological_reasoning")
            if isinstance(reasoning, str) and reasoning:
                sentences = re.split(r"(?<=[.!?])\s+", reasoning.strip())
                kept_sentences = [s for s in sentences if s and not _parallel_sentence_re.search(s)]
                cleaned_cot = " ".join(kept_sentences) if kept_sentences else reasoning
                demo_dict["philological_reasoning"] = re.sub(r"\s+", " ", cleaned_cot).strip()
            adapted_demos.append(demo_dict)
        predictor.demos = adapted_demos


def _load_or_create_infiller(
    retriever: GreekHybridRetriever | None,
    top_k_passages: int = RAG_TOP_K_PASSAGES,
    compiled_program_path: str | Path | None = None,
    enable_refinement: bool = True,
    prompt_profile: PromptProfile = "default",
) -> GreekRAGInfiller:
    infiller = GreekRAGInfiller(
        retriever=retriever,
        top_k_passages=top_k_passages,
        enable_refinement=enable_refinement,
        prompt_profile=prompt_profile,
    )
    if compiled_program_path:
        ckpt_path = Path(compiled_program_path)
        if ckpt_path.exists():
            state = _load_compiled_program_state_cached(ckpt_path)
            # Carica da una deep copy in memoria evitando riletture/parsing JSON a ogni chiamata
            infiller.load_state(copy.deepcopy(state))
            if retriever is None or top_k_passages <= 0:
                _adapt_compiled_demos_for_no_rag(infiller)
    return infiller


def is_bert_checkpoint(checkpoint: str) -> bool:
    """
    Verifica se il checkpoint identifica un modello Masked Language Model BERT greco
    (es. 'CNR-ILC/gs-GreBerta', 'CNR-ILC/gs-aristoBERTo', 'CNR-ILC/gs-Logion',
    'bowphs/GreBerta', 'Jacobo/aristoBERTo', 'cabrooks/LOGION-50k_wordpiece',
    'pranaydeeps/Ancient-Greek-BERT'), distinguendolo dagli LLM causali/instruct.
    """
    clean = (checkpoint or "").strip().lower()
    if clean.startswith(("openai/", "anthropic/", "gemini/", "openrouter/")):
        return False
    for prefix in ("huggingface/", "local/"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
    if any(
        llm_kw in clean
        for llm_kw in ("qwen", "llama", "gemma", "deepseek", "mistral", "ithaca", "claude", "gpt-", "gemini")
    ):
        return False
    return any(
        bert_kw in clean
        for bert_kw in (
            "greberta",
            "aristoberto",
            "logion",
            "ancient-greek-bert",
            "bert",
        )
    )


def is_ithaca_checkpoint(checkpoint: str) -> bool:
    """
    Verifica se il checkpoint identifica un modello BigBird character-level Ithaca
    (es. `'CNR-ILC/gs-ithaca-tlg'` o percorso locale `checkpoint_tlg.pkl`).
    """
    clean = (checkpoint or "").strip().lower()
    if not clean or clean.startswith(("openai/", "anthropic/", "gemini/", "openrouter/")):
        return False
    for prefix in ("huggingface/", "local/"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
    if any(
        llm_kw in clean
        for llm_kw in ("qwen", "llama", "gemma", "deepseek", "mistral", "claude", "gpt-", "gemini")
    ):
        return False
    return "ithaca" in clean


def is_local_neuro_lexical_checkpoint(checkpoint: str) -> bool:
    """Restituisce True se il checkpoint esegue la pipeline neuro-lessicale locale (BERT o Ithaca)."""
    return is_bert_checkpoint(checkpoint) or is_ithaca_checkpoint(checkpoint)


class _CaseUsageTracker(UsageTracker):
    """
    Tracker isolato per singola invocazione di `fill_mask_rag`, capace di distinguere
    le chiamate effettive (`add_usage`) dai cache hit di DSPy e di propagare al parent tracker.
    """

    def __init__(self, parent_tracker: UsageTracker | None = None) -> None:
        super().__init__()
        self._parent_tracker = parent_tracker
        self.live_calls: int = 0
        self.last_usage: dict[str, Any] | None = None

    def add_usage(self, lm: str, usage_entry: dict[str, Any]) -> None:
        self.live_calls += 1
        self.last_usage = self._flatten_usage_entry(usage_entry or {})
        super().add_usage(lm, usage_entry)
        if self._parent_tracker is not None:
            try:
                self._parent_tracker.add_usage(lm, usage_entry)
            except Exception:
                pass


class _InvocationUsageCollector(BaseCallback):
    """
    Callback leggero thread-safe che raccoglie token (input/output/total) e costo USD
    per tutte le chiamate LLM eseguite all'interno di una singola invocazione `fill_mask_rag`.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, dict[str, Any]] = {}
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.total_tokens: int = 0
        self.cost_usd: float = 0.0
        self.lm_calls: int = 0
        self.cache_hits: int = 0
        self._active_tracker: _CaseUsageTracker | None = None
        self.last_stop_reason: str | None = None
        self.last_finish_reason: str | None = None
        self.last_stop_details: dict[str, Any] | None = None
        self.last_provider_request_id: str | None = None
        self.last_refusal: dict[str, Any] | None = None
        self.last_truncation: dict[str, Any] | None = None

    def on_lm_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        history = getattr(instance, "history", None)
        start_hist_len = len(history) if isinstance(history, list) else 0
        start_hist_uuid = (
            history[-1].get("uuid")
            if isinstance(history, list) and history and isinstance(history[-1], dict)
            else None
        )
        tracker = self._active_tracker
        start_live_calls = tracker.live_calls if tracker is not None else None
        model_name = getattr(instance, "model", None) or getattr(instance, "model_id", None) or "unknown"
        req_messages = inputs.get("messages") if isinstance(inputs, dict) else None
        with self._lock:
            self._pending[call_id] = {
                "instance": instance,
                "model": str(model_name),
                "start_hist_len": start_hist_len,
                "start_hist_uuid": start_hist_uuid,
                "start_live_calls": start_live_calls,
                "messages": req_messages,
            }

    @staticmethod
    def _match_history_entry(
        instance: Any,
        start_hist_uuid: str | None,
        start_hist_len: int,
        outputs: Any,
        requested_messages: Any = None,
    ) -> dict[str, Any] | None:
        history = getattr(instance, "history", None)
        if not isinstance(history, list) or not history:
            return None

        recent: list[dict[str, Any]] = []
        if start_hist_uuid is not None:
            for entry in reversed(history):
                if isinstance(entry, dict) and entry.get("uuid") == start_hist_uuid:
                    break
                if isinstance(entry, dict):
                    recent.append(entry)
            recent.reverse()
        elif len(history) > start_hist_len:
            recent = [e for e in history[start_hist_len:] if isinstance(e, dict)]

        if not recent:
            return None

        if outputs is not None:
            out_list = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
            if requested_messages is not None:
                for entry in reversed(recent):
                    if entry.get("outputs") == out_list and entry.get("messages") == requested_messages:
                        return entry
            for entry in reversed(recent):
                if entry.get("outputs") == out_list:
                    return entry

        # Con più worker concorrenti sulla stessa istanza LM evitiamo di leggere l'entry di un altro thread
        if len(recent) == 1:
            return recent[0]
        return None

    def on_lm_end(
        self,
        call_id: str,
        outputs: dict[str, Any] | None,
        exception: BaseException | None = None,
    ) -> None:
        with self._lock:
            pending = self._pending.pop(call_id, None)
            self.last_refusal = None
            self.last_truncation = None
        if pending is None:
            return

        tracker = self._active_tracker
        cache_hit = False
        usage: dict[str, Any] = {}
        if exception is None and tracker is not None and pending["start_live_calls"] is not None:
            cache_hit = tracker.live_calls == pending["start_live_calls"]
            if not cache_hit and tracker.last_usage:
                usage = dict(tracker.last_usage)

        hist_entry = (
            self._match_history_entry(
                pending["instance"],
                pending["start_hist_uuid"],
                pending["start_hist_len"],
                outputs,
                requested_messages=pending.get("messages"),
            )
            if exception is None
            else None
        )
        if not usage and hist_entry is not None and isinstance(hist_entry.get("usage"), dict):
            usage = dict(hist_entry["usage"])

        in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))

        # Estrae metadati provider (stop_reason, stop_details, finish_reason) per distinguere
        # refusal ToS o troncamenti max_tokens da normali errori di formattazione ChatAdapter.
        finish_reason: str | None = None
        stop_reason: str | None = None
        stop_details: dict[str, Any] | None = None
        provider_req_id: str | None = None
        if hist_entry is not None:
            raw_resp = hist_entry.get("response")
            lm15_meta = _extract_lm15_response_meta(raw_resp)
            if lm15_meta is not None:
                finish_reason = lm15_meta.get("finish_reason")
                stop_reason = lm15_meta.get("stop_reason")
                raw_sd = lm15_meta.get("stop_details")
                stop_details = raw_sd if isinstance(raw_sd, dict) else None
                provider_req_id = lm15_meta.get("provider_request_id")
                if not usage and isinstance(lm15_meta.get("usage"), dict):
                    u_m = lm15_meta["usage"]
                    in_tok = int(u_m.get("input_tokens") or in_tok or 0)
                    out_tok = int(u_m.get("output_tokens") or out_tok or 0)
                    tot_tok = int(u_m.get("total_tokens") or (in_tok + out_tok))
            elif raw_resp is not None:
                choices = getattr(raw_resp, "choices", None)
                if choices is None and isinstance(raw_resp, dict):
                    choices = raw_resp.get("choices")
                if choices:
                    c0 = choices[0]
                    finish_reason = (
                        getattr(c0, "finish_reason", None)
                        if not isinstance(c0, dict)
                        else c0.get("finish_reason")
                    )
                provider_req_id = getattr(raw_resp, "id", None) if not isinstance(raw_resp, dict) else raw_resp.get("id")

        # I cache hit DSPy non generano spesa API effettiva: azzeriamo il costo fatturato
        call_cost = 0.0
        if exception is None and not cache_hit:
            raw_cost = hist_entry.get("cost") if hist_entry is not None else None
            if isinstance(raw_cost, (int, float)) and raw_cost >= 0:
                call_cost = float(raw_cost)
            elif in_tok > 0 or out_tok > 0:
                try:
                    import litellm

                    prompt_cost, completion_cost = litellm.cost_per_token(
                        model=pending["model"],
                        prompt_tokens=in_tok,
                        completion_tokens=out_tok,
                    )
                    est = float(prompt_cost or 0.0) + float(completion_cost or 0.0)
                    if est > 0:
                        call_cost = est
                except Exception:
                    call_cost = 0.0
                if call_cost <= 0.0:
                    low_model = str(pending["model"] or "").strip().lower()
                    if not low_model.startswith(("ollama", "local/")):
                        call_cost = estimate_fallback_token_cost_usd(
                            pending["model"],
                            in_tok,
                            out_tok,
                        )

        with self._lock:
            self.lm_calls += 1
            if cache_hit:
                self.cache_hits += 1
            else:
                self.input_tokens += in_tok
                self.output_tokens += out_tok
                self.total_tokens += tot_tok
                self.cost_usd += call_cost
            self.last_finish_reason = finish_reason
            self.last_stop_reason = stop_reason
            self.last_stop_details = stop_details
            self.last_provider_request_id = provider_req_id
            if finish_reason == "content_filter" or stop_reason == "refusal":
                sd = stop_details or {}
                self.last_refusal = {
                    "category": sd.get("category"),
                    "explanation": sd.get("explanation"),
                    "stop_reason": stop_reason or "refusal",
                    "request_id": provider_req_id,
                    "usage": dict(usage),
                }
            elif finish_reason == "length" or stop_reason in ("max_tokens", "model_context_window_exceeded"):
                hist_kwargs = (hist_entry or {}).get("kwargs") or {}
                inst_kwargs = getattr(pending["instance"], "kwargs", None) or {}
                max_tok = hist_kwargs.get("max_tokens") or inst_kwargs.get("max_tokens")
                self.last_truncation = {
                    "stop_reason": stop_reason or "max_tokens",
                    "max_tokens": int(max_tok) if max_tok is not None else None,
                    "output_tokens": out_tok,
                    "request_id": provider_req_id,
                    "usage": dict(usage),
                }

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
                "cost_usd": round(self.cost_usd, 6),
                "lm_calls": self.lm_calls,
                "cache_hits": self.cache_hits,
            }


class SafeGreekChatAdapter(dspy.ChatAdapter):
    """
    Sottoclasse di `dspy.ChatAdapter` che intercetta `AdapterParseError` prima del fallback
    automatico verso `JSONAdapter`: se la risposta è fallita per `stop_reason='refusal'` o
    `stop_reason='max_tokens'`, solleva subito `LMRefusalError` / `LMTruncatedOutputError`
    evitando di raddoppiare le chiamate rifiutate o troncate.
    """

    def __init__(self, usage_collector: _InvocationUsageCollector, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._usage_collector = usage_collector

    def _raise_if_blocked_or_truncated(self) -> None:
        refusal = self._usage_collector.last_refusal
        if refusal is not None:
            cat = refusal.get("category") or "refusal"
            expl = refusal.get("explanation") or ""
            req_id = refusal.get("request_id")
            raise LMRefusalError(
                f"Provider refusal ({cat})"
                + (f" [request_id={req_id}]" if req_id else "")
                + (f": {expl}" if expl else ""),
                category=refusal.get("category"),
                explanation=expl or None,
                request_id=req_id,
                usage=self._usage_collector.summary(),
            )
        trunc = self._usage_collector.last_truncation
        if trunc is not None:
            req_id = trunc.get("request_id")
            out_tok = trunc.get("output_tokens")
            max_tok = trunc.get("max_tokens")
            raise LMTruncatedOutputError(
                f"Output troncato per max_tokens (stop_reason={trunc.get('stop_reason')}, "
                f"output_tokens={out_tok}, max_tokens={max_tok})"
                + (f" [request_id={req_id}]" if req_id else ""),
                max_tokens=max_tok,
                output_tokens=out_tok,
                request_id=req_id,
                usage=self._usage_collector.summary(),
            )

    def __call__(
        self,
        lm: dspy.BaseLM,
        lm_kwargs: dict[str, Any],
        signature: type[dspy.Signature],
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        with adapter_fallback_scope() as progress:
            try:
                parsed = super(dspy.ChatAdapter, self).__call__(lm, lm_kwargs, signature, demos, inputs)
            except AdapterParseError:
                self._raise_if_blocked_or_truncated()
                from dspy.adapters.json_adapter import JSONAdapter

                if progress.emitted or isinstance(self, JSONAdapter) or not self.use_json_adapter_fallback:
                    raise
                return self._make_json_adapter_fallback()(lm, lm_kwargs, signature, demos, inputs)
        # Blocca anche eventuali refusal parziali che abbiano superato il parsing dei campi
        if self._usage_collector.last_refusal is not None:
            self._raise_if_blocked_or_truncated()
        return parsed


@contextlib.contextmanager
def _lm_invocation_context(
    lm: dspy.BaseLM,
    usage_collector: _InvocationUsageCollector,
    trace_recorder: ConversationTraceRecorder | None = None,
    attempt: str = "primary",
) -> Iterator[None]:
    """Attiva `dspy.context` combinando tracking token/costi, wire-logging `lm15`, adapter sicuro e trace conversazionale."""
    if trace_recorder is not None:
        with trace_recorder.make_dspy_context(lm, attempt=attempt):
            existing_callbacks = list(dspy.settings.get("callbacks", []) or [])
            parent_tracker = getattr(dspy.settings, "usage_tracker", None)
            tracker = _CaseUsageTracker(parent_tracker=parent_tracker)
            usage_collector._active_tracker = tracker
            extra_cbs: list[Any] = [usage_collector]
            if is_wire_logging_enabled() and not any(isinstance(cb, DSPyLM15WireLogger) for cb in existing_callbacks):
                extra_cbs.append(DSPyLM15WireLogger(usage_tracker=tracker))
            ctx_kwargs: dict[str, Any] = {
                "callbacks": [*existing_callbacks, *extra_cbs],
                "usage_tracker": tracker,
            }
            cur_adapter = dspy.settings.get("adapter")
            if cur_adapter is None or type(cur_adapter) is dspy.ChatAdapter:
                ctx_kwargs["adapter"] = SafeGreekChatAdapter(usage_collector=usage_collector)
            with dspy.context(**ctx_kwargs):
                yield
    else:
        existing_callbacks = list(dspy.settings.get("callbacks", []) or [])
        parent_tracker = getattr(dspy.settings, "usage_tracker", None)
        tracker = _CaseUsageTracker(parent_tracker=parent_tracker)
        usage_collector._active_tracker = tracker
        extra_cbs = [usage_collector]
        if is_wire_logging_enabled() and not any(isinstance(cb, DSPyLM15WireLogger) for cb in existing_callbacks):
            extra_cbs.append(DSPyLM15WireLogger(usage_tracker=tracker))
        ctx_kwargs = {
            "lm": lm,
            "callbacks": [*existing_callbacks, *extra_cbs],
            "usage_tracker": tracker,
        }
        cur_adapter = dspy.settings.get("adapter")
        if cur_adapter is None or type(cur_adapter) is dspy.ChatAdapter:
            ctx_kwargs["adapter"] = SafeGreekChatAdapter(usage_collector=usage_collector)
        with dspy.context(**ctx_kwargs):
            yield


def _get_cached_mlm(checkpoint: str) -> tuple[Any, Any]:
    """
    Carica o recupera dalla cache condivisa in-process il modello Masked Language Model greco
    (es. `CNR-ILC/gs-GreBerta`) utilizzato per il motore neuro-lessicale locale.
    """
    return shared_bert_cache.get_or_load_mlm(checkpoint)


def _normalize_supplement_key(
    text: str,
    case_folding: Literal["upper", "lower", "fold", "none"] = "fold",
    strip_diacritics_flag: bool = True,
) -> str:
    """
    Normalizza un supplemento greco preservando lo spazio singolo interno
    per i candidati multi-parola (es. `'ον τε'`) ed eliminando i caratteri zero-width.
    """
    norm = normalize_greek(
        text,
        case_folding=case_folding,
        strip_diacritics_flag=strip_diacritics_flag,
    )
    norm = re.sub(r"[\u200B-\u200D\uFEFF]+", "", norm)
    return re.sub(r"\s+", " ", norm).strip()


def _compact_supplement_key(text: str) -> str:
    """Chiave compatta priva di spazi per deduplicazione e filtri HITL."""
    return re.sub(r"[\s\u200B-\u200D\uFEFF]+", "", text or "").strip()


def _score_candidates_with_mlm_pll(
    context_with_gap: str,
    candidates: list[str],
    mlm_model: Any,
    mlm_tokenizer: Any,
    word_prefix: str = "",
    word_suffix: str = "",
    checkpoint: str = "",
    max_candidates: int = 16,
    max_masked_tokens_per_cand: int = 6,
) -> dict[str, float]:
    """
    Valuta in un unico mini-batch l'accordo morfo-sintattico contestuale dei candidati
    multi-parola tramite Pseudo-Log-Likelihood (PLL) sul modello BERT MLM già caricato in RAM.
    Restituisce una mappa `{candidato: score_normalizzato_0_1}` (oppure `{}` se non applicabile).
    """
    selected = [c for c in candidates if c and isinstance(c, str)][:max_candidates]
    if not selected or mlm_model is None or mlm_tokenizer is None:
        return {}

    mask_id = getattr(mlm_tokenizer, "mask_token_id", None)
    if mask_id is None:
        return {}

    try:
        device = next(mlm_model.parameters()).device
    except Exception:
        device = torch.device("cpu")

    try:
        config = get_model_config(checkpoint) if checkpoint else {
            "remove_punct": True,
            "strip_diacritics": True,
            "case_folding": "lower",
        }
    except Exception:
        config = {
            "remove_punct": True,
            "strip_diacritics": True,
            "case_folding": "lower",
        }

    proc_ctx = context_with_gap or ""
    unk_tkn = getattr(mlm_tokenizer, "unk_token", None) or UNK_TOKEN
    if unk_tkn != UNK_TOKEN:
        proc_ctx = proc_ctx.replace(UNK_TOKEN, unk_tkn)
    proc_ctx = process_editorial_marks(proc_ctx, preserve_lacunae=True)
    proc_ctx = normalize_greek(
        proc_ctx,
        case_folding=config.get("case_folding", "upper"),
        strip_diacritics_flag=config.get("strip_diacritics", True),
    )
    if config.get("remove_punct"):
        proc_ctx = remove_punctuation(proc_ctx, preserve_lacunae=True)

    gap_match = re.search(r"\[(\.+|\-+)\]", proc_ctx)
    if not gap_match:
        return {}

    prefix_ctx = proc_ctx[: gap_match.start()]
    suffix_ctx = proc_ctx[gap_match.end() :]
    prefix_ctx = re.sub(r"\[(\.+|\-+)\]", f" {unk_tkn} ", prefix_ctx)
    prefix_ctx = re.sub(r"(?<!\.)\.{2,}(?!\.)", f" {unk_tkn} ", prefix_ctx)
    suffix_ctx = re.sub(r"\[(\.+|\-+)\]", f" {unk_tkn} ", suffix_ctx)
    suffix_ctx = re.sub(r"(?<!\.)\.{2,}(?!\.)", f" {unk_tkn} ", suffix_ctx)

    norm_cands: list[str] = []
    for cand in selected:
        nc = normalize_greek(
            cand,
            case_folding=config.get("case_folding", "upper"),
            strip_diacritics_flag=config.get("strip_diacritics", True),
        )
        norm_cands.append(nc)

    raw_max_len = getattr(mlm_tokenizer, "model_max_length", 512)
    try:
        max_len = int(raw_max_len)
    except Exception:
        max_len = 512
    if max_len > 10000 or max_len < 16:
        max_len = 512
    max_body = max_len - 2

    cls_id = getattr(mlm_tokenizer, "cls_token_id", None)
    if cls_id is None:
        cls_id = 101
    sep_id = getattr(mlm_tokenizer, "sep_token_id", None)
    if sep_id is None:
        sep_id = 102
    pad_id = getattr(mlm_tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = 0

    gap_start_char = len(prefix_ctx)
    is_fast = bool(getattr(mlm_tokenizer, "is_fast", False))

    # Costruisce un unico mini-batch di sequenze mascherate Leave-One-Out per tutti i candidati
    batch_seqs: list[list[int]] = []
    batch_meta: list[tuple[str, list[tuple[int, int]]]] = []
    max_batch_rows = 48

    for raw_cand, norm_cand in zip(selected, norm_cands):
        completed_text = f"{prefix_ctx}{norm_cand}{suffix_ctx}"
        try:
            if is_fast:
                enc = mlm_tokenizer(
                    completed_text,
                    add_special_tokens=False,
                    truncation=False,
                    return_offsets_mapping=True,
                )
                full_ids = list(enc["input_ids"])
                offsets = list(enc["offset_mapping"])
                gap_end_char = gap_start_char + len(norm_cand)
                cand_token_idxs = [
                    idx
                    for idx, (s_off, e_off) in enumerate(offsets)
                    if not (s_off == 0 and e_off == 0)
                    and max(int(s_off), gap_start_char) < min(int(e_off), gap_end_char)
                ]
            else:
                full_ids = list(mlm_tokenizer(completed_text, add_special_tokens=False)["input_ids"])
                pref_only_ctx = prefix_ctx[: len(prefix_ctx) - len(word_prefix)] if word_prefix and prefix_ctx.endswith(normalize_greek(word_prefix, case_folding=config.get("case_folding", "lower"), strip_diacritics_flag=config.get("strip_diacritics", True))) else prefix_ctx
                suff_only_ctx = suffix_ctx[len(word_suffix) :] if word_suffix and suffix_ctx.startswith(normalize_greek(word_suffix, case_folding=config.get("case_folding", "lower"), strip_diacritics_flag=config.get("strip_diacritics", True))) else suffix_ctx
                pref_ids = list(mlm_tokenizer(pref_only_ctx, add_special_tokens=False)["input_ids"]) if pref_only_ctx.strip() else []
                suff_ids = list(mlm_tokenizer(suff_only_ctx, add_special_tokens=False)["input_ids"]) if suff_only_ctx.strip() else []
                end_cand_idx = max(len(pref_ids) + 1, len(full_ids) - len(suff_ids))
                cand_token_idxs = list(range(len(pref_ids), min(len(full_ids), end_cand_idx)))
        except Exception:
            continue

        if not full_ids or not cand_token_idxs:
            continue

        # Centra la finestra attorno allo span del candidato se supera il limite del modello
        if len(full_ids) > max_body:
            center = (cand_token_idxs[0] + cand_token_idxs[-1]) // 2
            w_start = max(0, center - max_body // 2)
            w_end = w_start + max_body
            if w_end > len(full_ids):
                w_end = len(full_ids)
                w_start = max(0, w_end - max_body)
            full_ids = full_ids[w_start:w_end]
            cand_token_idxs = [i - w_start for i in cand_token_idxs if w_start <= i < w_end]
            if not cand_token_idxs:
                continue

        seq_with_special = [cls_id] + full_ids + [sep_id]
        shifted_idxs = [i + 1 for i in cand_token_idxs[:max_masked_tokens_per_cand]]
        if not shifted_idxs:
            continue

        # Se lo span è lungo (> 4 token) o il budget batch è stretto, maschera l'intero span in 1 riga
        use_single_joint = len(shifted_idxs) > 4 or (len(batch_seqs) + len(shifted_idxs) > max_batch_rows)
        if use_single_joint:
            if len(batch_seqs) >= max_batch_rows:
                break
            masked_seq = list(seq_with_special)
            pairs: list[tuple[int, int]] = []
            for pos in shifted_idxs:
                pairs.append((pos, int(masked_seq[pos])))
                masked_seq[pos] = int(mask_id)
            batch_seqs.append(masked_seq)
            batch_meta.append((raw_cand, pairs))
        else:
            for pos in shifted_idxs:
                masked_seq = list(seq_with_special)
                true_id = int(masked_seq[pos])
                masked_seq[pos] = int(mask_id)
                batch_seqs.append(masked_seq)
                batch_meta.append((raw_cand, [(pos, true_id)]))

    if not batch_seqs:
        return {}

    max_seq_len = max(len(s) for s in batch_seqs)
    padded_ids: list[list[int]] = []
    attn_masks: list[list[int]] = []
    for seq in batch_seqs:
        pad_n = max_seq_len - len(seq)
        padded_ids.append(seq + [int(pad_id)] * pad_n)
        attn_masks.append([1] * len(seq) + [0] * pad_n)

    try:
        input_tensor = torch.tensor(padded_ids, dtype=torch.long, device=device)
        mask_tensor = torch.tensor(attn_masks, dtype=torch.long, device=device)
        mlm_model.eval()
        with torch.no_grad():
            outputs = mlm_model(input_ids=input_tensor, attention_mask=mask_tensor)
            logits = getattr(outputs, "logits", None)
            if logits is None:
                return {}
            log_probs = torch.log_softmax(logits, dim=-1)

        raw_pll_sums: dict[str, float] = {}
        raw_pll_counts: dict[str, int] = {}
        for row_idx, (raw_cand, pairs) in enumerate(batch_meta):
            for pos, true_id in pairs:
                lp = float(log_probs[row_idx, pos, true_id].item())
                raw_pll_sums[raw_cand] = raw_pll_sums.get(raw_cand, 0.0) + lp
                raw_pll_counts[raw_cand] = raw_pll_counts.get(raw_cand, 0) + 1
    except Exception:
        return {}

    mean_pll = {
        c: raw_pll_sums[c] / max(1, raw_pll_counts[c])
        for c in raw_pll_sums
    }
    if not mean_pll:
        return {}

    vals = list(mean_pll.values())
    min_v = min(vals)
    max_v = max(vals)
    if max_v - min_v > 1e-6:
        return {c: float((v - min_v) / (max_v - min_v)) for c, v in mean_pll.items()}
    # Con un solo candidato o valori identici mappa tramite sigmoide centrata su -4.0
    return {
        c: float(1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, (v + 4.0) * 0.5)))))
        for c, v in mean_pll.items()
    }


def _build_neuro_lexical_rag_prediction(
    context_with_gap: str,
    min_chars: int,
    max_chars: int,
    word_prefix: str,
    word_suffix: str,
    num_candidates: int,
    retriever: GreekHybridRetriever | None,
    top_k_passages: int,
    exclude_query_overlap: bool,
    embedder_checkpoint: str,
    fallback_reason: str = "",
) -> dspy.Prediction:
    """
    Motore di fallback RAG neuro-lessicale eseguito interamente in-process quando il
    backend LLM esterno non è raggiungibile (es. `HF_TOKEN` privo del permesso
    'Make calls to Inference Providers' oppure server locale Ollama non disponibile / in OOM).

    Combina:
    1. Il recupero ibrido dei passi paralleli (*loci similes*) tramite `GreekHybridRetriever`.
    2. L'estrazione delle attestazioni dirette dai passi recuperati e dall'indice BM25 del corpus.
    3. La decodifica condizionata HCB Beam Search del modello MLM greco (`CNR-ILC/gs-GreBerta`).
    """
    gap_constraints_str = format_gap_constraints(
        min_chars=min_chars,
        max_chars=max_chars,
        word_prefix=word_prefix,
        word_suffix=word_suffix,
    )

    retrieved_passages: list[str] = []
    all_retrieved_passages: list[str] = []
    retrieved_multi_spans: list[dict[str, Any]] = []
    if retriever is not None and top_k_passages > 0:
        try:
            try:
                ret_pred = retriever(
                    query=context_with_gap,
                    k=top_k_passages,
                    word_prefix=word_prefix,
                    word_suffix=word_suffix,
                    exclude_query_overlap=exclude_query_overlap,
                    min_chars=min_chars,
                    max_chars=max_chars,
                )
            except TypeError:
                ret_pred = retriever(
                    query=context_with_gap,
                    k=top_k_passages,
                    word_prefix=word_prefix,
                    word_suffix=word_suffix,
                    exclude_query_overlap=exclude_query_overlap,
                )
            retrieved_passages = list(getattr(ret_pred, "passages", []) or [])
            all_retrieved_passages = list(
                getattr(ret_pred, "all_passages", None) or retrieved_passages
            )
            retrieved_multi_spans = list(getattr(ret_pred, "multi_word_spans", []) or [])
        except Exception:
            retrieved_passages = []
            all_retrieved_passages = []
            retrieved_multi_spans = []

    if (
        not retrieved_multi_spans
        and retriever is not None
        and max_chars >= 2
        and hasattr(retriever, "find_multi_word_spans")
    ):
        try:
            retrieved_multi_spans = retriever.find_multi_word_spans(
                query=context_with_gap,
                word_prefix=word_prefix,
                word_suffix=word_suffix,
                min_chars=min_chars,
                max_chars=max_chars,
                exclude_query_overlap=exclude_query_overlap,
            )
        except Exception:
            retrieved_multi_spans = []

    # 1. Attestazioni dirette nei passi paralleli recuperati
    passage_attestations = extract_parallel_attestations(
        context_with_gap=context_with_gap,
        retrieved_passages=all_retrieved_passages or retrieved_passages,
        min_chars=min_chars,
        max_chars=max_chars,
        word_prefix=word_prefix,
        word_suffix=word_suffix,
    )

    # 2. Attestazioni lessicali dall'indice BM25 per lacune intra-parola (prefisso/suffisso)
    index_attestations: list[tuple[str, str, int]] = []
    if retriever is not None and hasattr(retriever, "lexical_index") and (word_prefix or word_suffix):
        try:
            index_attestations = retriever.lexical_index.match_affix_words(
                word_prefix=word_prefix,
                word_suffix=word_suffix,
                min_gap_chars=min_chars,
                max_gap_chars=max_chars,
                top_n=max(num_candidates, 10),
            )
        except Exception:
            index_attestations = []

    cand_scores: dict[str, float] = {}
    cand_rationales: dict[str, str] = {}
    attested_forms_info: list[str] = []
    passage_att_norms: set[str] = set()
    index_only_norms: set[str] = set()

    for att in passage_attestations:
        san = sanitize_greek_supplement(
            att.supplement,
            word_prefix=word_prefix,
            word_suffix=word_suffix,
            min_chars=min_chars,
            max_chars=max_chars,
        )
        if san:
            norm_san = _normalize_supplement_key(san, case_folding="fold", strip_diacritics_flag=True)
            cand_scores[san] = max(cand_scores.get(san, 0.0), float(att.confidence))
            passage_att_norms.add(_compact_supplement_key(norm_san))
            if att.rationale:
                cand_rationales[san] = att.rationale

    affix_specificity = len(strip_diacritics(word_prefix)) + len(strip_diacritics(word_suffix))
    for full_word, supp, doc_freq in index_attestations:
        san = sanitize_greek_supplement(
            supp,
            word_prefix=word_prefix,
            word_suffix=word_suffix,
            min_chars=min_chars,
            max_chars=max_chars,
        )
        if san:
            norm_san = _normalize_supplement_key(san, case_folding="fold", strip_diacritics_flag=True)
            compact_san = _compact_supplement_key(norm_san)
            # Manteniamo un prior lessicale moderato per le forme trovate solo per affisso
            # nell'indice BM25, così che non prevalgano sui candidati confermati dal modello BERT.
            if affix_specificity >= 3:
                freq_conf = min(0.68, 0.56 + 0.025 * math.log1p(doc_freq))
            else:
                freq_conf = min(0.62, 0.52 + 0.02 * math.log1p(doc_freq))
            cand_scores[san] = max(cand_scores.get(san, 0.0), freq_conf)
            if compact_san not in passage_att_norms:
                index_only_norms.add(compact_san)
            cand_rationales.setdefault(
                san,
                f"Ricostruisce la forma **{full_word}** attestata in {doc_freq} "
                f"{'documento' if doc_freq == 1 else 'documenti'} del corpus e rispetta il vincolo di {_greek_char_len(san)} lettere.",
            )
            if len(attested_forms_info) < 3:
                attested_forms_info.append(f"**{full_word}** (supplemento **{san}**, {doc_freq} occorrenze nel corpus)")

    # 2b. Integra gli span multi-parola individuati dal Dual-Path del retriever
    for span_info in retrieved_multi_spans:
        raw_mw = str(span_info.get("supplement") or "").strip()
        if not raw_mw:
            continue
        san = sanitize_greek_supplement(
            raw_mw,
            word_prefix=word_prefix,
            word_suffix=word_suffix,
            min_chars=min_chars,
            max_chars=max_chars,
        )
        if not san:
            continue
        norm_san = _normalize_supplement_key(san, case_folding="fold", strip_diacritics_flag=True)
        compact_san = _compact_supplement_key(norm_san)
        doc_freq = int(span_info.get("doc_freq", 1) or 1)
        n_score = float(span_info.get("neighbor_score", 0.0) or 0.0)
        ctx_ov = float(span_info.get("max_ctx_overlap", 0.0) or 0.0)
        span_conf = min(0.70, 0.54 + 0.14 * n_score + 0.12 * ctx_ov + 0.02 * math.log1p(doc_freq))
        cand_scores[san] = max(cand_scores.get(san, 0.0), span_conf)
        if compact_san not in passage_att_norms:
            index_only_norms.add(compact_san)
        recon_span = str(span_info.get("reconstructed_span") or f"{word_prefix}{san}{word_suffix}").strip()
        cand_rationales.setdefault(
            san,
            f"Ricostruisce la sequenza multi-parola **{recon_span}** attestata in {doc_freq} "
            f"{'documento' if doc_freq == 1 else 'documenti'} del corpus ({_greek_char_len(san)} lettere).",
        )
        if len(attested_forms_info) < 3:
            attested_forms_info.append(f"**{recon_span}** (supplemento **{san}**, {doc_freq} occorrenze nel corpus)")

    # 3. Completamento contestuale tramite HCB Beam Search (BERT MLM o Ithaca BigBird)
    use_ithaca = is_ithaca_checkpoint(embedder_checkpoint)
    bert_short_name = (
        embedder_checkpoint.split("/")[-1]
        if "/" in embedder_checkpoint
        else embedder_checkpoint
    )
    fallback_candidates: list[GreekCandidate] = []
    try:
        if use_ithaca:
            # Import lazy per evitare il caricamento del runtime JAX quando si usano solo modelli BERT/LLM
            from models.ithaca.inference.predict import (
                fill_mask_ithaca,
                score_candidates_ithaca_pll,
            )

            # A differenza di BERT MLM (1-3 subword), Ithaca decodifica carattere-per-carattere:
            # evitare K=40 / beam=44 che raddoppia linearmente i forward pass BigBird senza benefici sul Top-K.
            ithaca_k = min(max(num_candidates, 12), 20)
            ithaca_beam = min(max(12, num_candidates), 20)
            mlm_raw = fill_mask_ithaca(
                text=context_with_gap,
                checkpoint=embedder_checkpoint,
                K=ithaca_k,
                beam_size=ithaca_beam,
            )
            mlm_model, mlm_tokenizer = None, None
        else:
            mlm_model, mlm_tokenizer = _get_cached_mlm(embedder_checkpoint)
            mlm_raw = fill_mask(
                text=context_with_gap,
                model=mlm_model,
                tokenizer=mlm_tokenizer,
                checkpoint=embedder_checkpoint,
                n_chars=(min_chars, max_chars),
                K=max(num_candidates * 2, 15),
                normalize_probs=False,
            )
        norm_to_cand_key: dict[str, str] = {
            _compact_supplement_key(_normalize_supplement_key(k, case_folding="fold", strip_diacritics_flag=True)): k
            for k in cand_scores
        }
        valid_rank = 0
        fb_rank = 0
        for raw_supp, _log_p in mlm_raw:
            if not isinstance(raw_supp, str):
                continue
            san = sanitize_greek_supplement(
                raw_supp,
                word_prefix=word_prefix,
                word_suffix=word_suffix,
                min_chars=min_chars,
                max_chars=max_chars,
            )
            if not san:
                continue
            cand_len = _greek_char_len(san)
            if min_chars <= cand_len <= max_chars:
                mlm_conf = max(0.25, 0.84 - 0.05 * valid_rank)
                valid_rank += 1
                norm_san = _normalize_supplement_key(san, case_folding="fold", strip_diacritics_flag=True)
                compact_san = _compact_supplement_key(norm_san)
                existing_key = san if san in cand_scores else norm_to_cand_key.get(compact_san)
                if existing_key is not None:
                    # La conferma contestuale del modello locale promuove il candidato fuori dal gruppo index-only
                    index_only_norms.discard(compact_san)
                    cand_scores[existing_key] = min(
                        0.96, max(cand_scores[existing_key], mlm_conf) + 0.08
                    )
                    if existing_key in cand_rationales:
                        cand_rationales[existing_key] = (
                            f"{cand_rationales[existing_key]} Confermato anche dalla distribuzione contestuale {bert_short_name}."
                        )
                else:
                    cand_scores[san] = mlm_conf
                    norm_to_cand_key[compact_san] = san
                    full_rec = f"{word_prefix}{san}{word_suffix}"
                    cand_rationales[san] = (
                        f"Completa la forma **{full_rec}** ({cand_len} lettere) con elevata probabilità "
                        f"morfologico-contestuale secondo il modello {bert_short_name}."
                    )
            else:
                fb_conf = max(0.10, 0.45 - 0.04 * fb_rank)
                fb_rank += 1
                fallback_candidates.append(GreekCandidate(supplement=san, confidence=fb_conf))

        # 3b. Rescoring contestuale (Masked PLL) sui candidati multi-parola per valutare
        # l'accordo morfo-sintattico col contesto senza alterare la decodifica HCB.
        multi_word_cands = [
            c for c, _sc in sorted(cand_scores.items(), key=lambda item: item[1], reverse=True)
            if " " in c
        ][:16]
        if multi_word_cands:
            if use_ithaca:
                pll_scores = score_candidates_ithaca_pll(
                    context_with_gap=context_with_gap,
                    candidates=multi_word_cands,
                    checkpoint=embedder_checkpoint,
                )
            else:
                pll_scores = _score_candidates_with_mlm_pll(
                    context_with_gap=context_with_gap,
                    candidates=multi_word_cands,
                    mlm_model=mlm_model,
                    mlm_tokenizer=mlm_tokenizer,
                    word_prefix=word_prefix,
                    word_suffix=word_suffix,
                    checkpoint=embedder_checkpoint,
                )
            for mw_cand, pll_norm in pll_scores.items():
                if mw_cand not in cand_scores:
                    continue
                prior_sc = cand_scores[mw_cand]
                compact_mw = _compact_supplement_key(
                    _normalize_supplement_key(mw_cand, case_folding="fold", strip_diacritics_flag=True)
                )
                # Mantiene `is_index_only=True` per gli span non attestati nei `retrieved_passages`,
                # evitando che ricevano il pieno bonus Tier 2 (+0.22) sopra i candidati single-word HCB.
                if compact_mw in passage_att_norms:
                    blended = min(0.94, 0.65 * prior_sc + 0.35 * (0.35 + 0.60 * pll_norm))
                else:
                    blended = min(0.72, 0.70 * prior_sc + 0.30 * (0.30 + 0.45 * pll_norm))
                cand_scores[mw_cand] = blended
                if pll_norm >= 0.65:
                    if mw_cand in cand_rationales and bert_short_name not in cand_rationales[mw_cand]:
                        cand_rationales[mw_cand] = (
                            f"{cand_rationales[mw_cand]} Accordo contestuale validato via PLL da {bert_short_name}."
                        )
    except Exception:
        pass

    valid_candidates = [
        GreekCandidate(
            supplement=supp,
            confidence=conf,
            rationale=cand_rationales.get(supp, ""),
        )
        for supp, conf in sorted(cand_scores.items(), key=lambda item: item[1], reverse=True)
    ]

    # Costruzione del ragionamento filologico strutturato (CoT di 1° livello)
    len_desc = (
        f"{min_chars} caratteri"
        if min_chars == max_chars
        else f"{min_chars}-{max_chars} caratteri"
    )
    if word_prefix or word_suffix:
        morph_desc = (
            f"Lacuna intra-parola di {len_desc} con struttura morfologica "
            f"'{word_prefix}[{'·' * min_chars}]{word_suffix}'."
        )
    else:
        morph_desc = f"Lacuna inter-parola di {len_desc}."

    attestation_desc = (
        f" Attestazioni lessicali riscontrate nell'indice dei corpora antichi: {', '.join(attested_forms_info)}."
        if attested_forms_info
        else f" Recuperati {len(retrieved_passages)} passi paralleli (loci similes) prioritari su {len(all_retrieved_passages)} trovati nei corpora TLG/MAAT."
    )
    top_supp_preview = (
        ", ".join(
            f"**{word_prefix}{c.supplement}{word_suffix}** (**{c.supplement}**)"
            if (word_prefix or word_suffix)
            else f"**{c.supplement}**"
            for c in valid_candidates[:3]
        )
        if valid_candidates
        else "nessun candidato di lunghezza esatta"
    )
    engine_desc = (
        f"Retrieval Ibrido BM25+GreBerta + {bert_short_name} (Ithaca HCB)"
        if use_ithaca
        else f"Retrieval Ibrido BM25+{bert_short_name} + HCB Beam Search"
    )
    reasoning = (
        f"{morph_desc}{attestation_desc} "
        f"Sintesi filologica eseguita in modalità neuro-lessicale locale "
        f"({engine_desc}{f' per fallback automatico da {fallback_reason}' if fallback_reason else ''}): "
        f"supplementi prioritari {top_supp_preview}."
    )

    return dspy.Prediction(
        philological_reasoning=reasoning,
        candidates=valid_candidates,
        fallback_candidates=fallback_candidates,
        retrieved_passages=retrieved_passages,
        all_retrieved_passages=all_retrieved_passages,
        gap_constraints=gap_constraints_str,
        min_chars=min_chars,
        max_chars=max_chars,
        word_prefix=word_prefix,
        word_suffix=word_suffix,
        index_only_supplements=sorted(index_only_norms),
    )


def fill_mask_rag(
    text: str,
    checkpoint: str = RAG_DEFAULT_LM,
    lm: dspy.BaseLM | None = None,
    backend: Literal["auto", "hf_api", "local", "openai_compatible", "cloud_api", "neuro_lexical"] = RAG_DEFAULT_BACKEND,
    retriever: GreekHybridRetriever | None = None,
    use_default_retriever: bool = True,
    index_dir: str | Path = RAG_INDEX_DIR,
    embedder_checkpoint: str = RAG_DEFAULT_EMBEDDER,
    top_k_passages: int = RAG_TOP_K_PASSAGES,
    compiled_program_path: str | Path | None = None,
    n_chars: int | tuple[int, int] | None = None,
    char_tolerance: int = 0,
    K: int = 20,
    case_folding: Literal["upper", "lower", "fold", "none"] = "fold",
    strip_diacritics_flag: bool = True,
    normalize_probs: bool = True,
    use_vocab_filter: bool = False,
    vocab_path: str | None = None,
    exclude_query_overlap: bool = False,
    enable_refinement: bool = True,
    return_details: bool = False,
    allow_local_fallback: bool | None = None,
    human_feedback: str = "",
    rejected_candidates: list[str] | None = None,
    session_id: str | None = None,
    model_id: str | None = None,
    text_categories: str | Sequence[str] | None = None,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    demos: list[dict[str, Any]] | None = None,
    enable_lexicon_calibration: bool | None = None,
    prompt_profile: PromptProfile | None = None,
    generate_cot: bool | None = None,
    use_cache: bool | None = None,
) -> list[tuple[str, float]] | tuple[list[tuple[str, float]], dict[str, Any]]:
    """
    Esegue il text-infilling su un testo greco contenente una lacuna `[...]` o `[---]`
    utilizzando il modulo DSPy `GreekRAGInfiller` o il motore neuro-lessicale locale (BERT + RAG).

    Args:
        text: Frammento in greco antico con almeno una lacuna `[...]` o `[---]`.
        checkpoint: Modello LLM open o cloud con prefisso provider (es. `'Qwen/Qwen2.5-72B-Instruct'`,
                    `'anthropic/claude-opus-4-6'`, `'openai/gpt-5.4'`, `'gemini/gemini-2.5-pro'`)
                    oppure modello BERT greco (`'CNR-ILC/gs-GreBerta'`, `'CNR-ILC/gs-aristoBERTo'`, `'CNR-ILC/gs-Logion'`).
        lm: Istanza opzionale `dspy.BaseLM` già configurata (es. per test con `DummyLM`).
        backend: Modalità di esecuzione (`'auto'`, `'hf_api'`, `'local'`, `'openai_compatible'`, `'cloud_api'`, `'neuro_lexical'`).
        retriever: Istanza opzionale di `GreekHybridRetriever`.
        use_default_retriever: Se True e `retriever` è None, carica l'indice di default da `index_dir` o `data/`.
        index_dir: Percorso all'indice ibrido su disco.
        embedder_checkpoint: Checkpoint BERT greco per il retriever denso.
        top_k_passages: Numero di passi paralleli da recuperare.
        compiled_program_path: Percorso opzionale al file `.json` prodotto dall'ottimizzatore DSPy.
        n_chars: Lunghezza attesa della lacuna (intero o tupla `(min, max)`). Se None, dedotta dai puntini.
        char_tolerance: Tolleranza in caratteri attorno a `n_chars`.
        K: Numero massimo di suggerimenti da restituire.
        case_folding: Modalità di normalizzazione del case sull'output (`'fold'`, `'lower'`, `'upper'`, `'none'`).
        strip_diacritics_flag: Se True, rimuove i diacritici dai candidati restituiti.
        normalize_probs: Se True, normalizza i punteggi finali con softmax affinché sommino a 1.0.
        use_vocab_filter: Se True, filtra le parole ricostruite tramite il dizionario greco TLG (`tlg.wl.gz` o `vocab_path`).
        vocab_path: Percorso opzionale a una wordlist greca personalizzata.
        exclude_query_overlap: Se True, attiva il filtro anti-data-leakage nel retriever (utile nei benchmark).
        enable_refinement: Se True, attiva il passo di correzione `ConstraintRefinementSignature`.
        return_details: Se True, restituisce `(candidates, details_dict)` con `philological_reasoning` e `retrieved_passages`.

    Returns:
        Lista di tuple `(supplemento, score)` (oppure tupla `(lista_candidati, dettagli)` se `return_details=True`).
    """
    t0 = time.perf_counter()
    is_frontier = is_frontier_execution(checkpoint, backend)
    resolved_prompt_profile = resolve_prompt_profile(
        prompt_profile,
        generate_cot,
        is_frontier=is_frontier,
    )
    resolved_reasoning_effort = resolve_frontier_reasoning_effort(
        checkpoint=checkpoint,
        backend=backend,
        reasoning_effort=reasoning_effort,
    )
    resolved_use_cache = resolve_dspy_cache_enabled(use_cache, default=True)
    meta = extract_lacuna_metadata(text, n_chars=n_chars, char_tolerance=char_tolerance)
    min_chars = meta["min_chars"]
    max_chars = meta["max_chars"]
    center_chars = meta["center_chars"]
    word_prefix = meta["word_prefix"]
    word_suffix = meta["word_suffix"]

    normalized_categories = normalize_text_categories(text_categories)
    text_category_prompt = format_text_category_for_prompt(normalized_categories)

    active_retriever = retriever
    if active_retriever is None and use_default_retriever and top_k_passages > 0:
        try:
            active_retriever = get_or_build_default_retriever(
                index_dir=index_dir,
                embedder_checkpoint=embedder_checkpoint,
            )
        except Exception:
            active_retriever = None

    # Se il modello selezionato a priori è un checkpoint locale BERT o Ithaca (o il backend è 'neuro_lexical')
    # e non è stato iniettato un LM mock esplicito, esegue direttamente la pipeline
    # neuro-lessicale locale (Retrieval Ibrido BM25+GreBerta + HCB Beam Search con il modello scelto)
    # senza tentare la connessione a provider LLM esterni.
    is_explicit_neuro_lexical = (lm is None) and (
        backend == "neuro_lexical" or is_local_neuro_lexical_checkpoint(checkpoint)
    )
    trace_recorder: ConversationTraceRecorder | None = None
    usage_collector = _InvocationUsageCollector()
    effective_demos: list[dict[str, Any]] | None = None
    effective_backend = backend
    effective_model = str(getattr(lm, "model", None) or checkpoint)
    trace_status = "ok"
    fallback_triggered = False

    if is_explicit_neuro_lexical:
        target_mlm_ckpt = (
            checkpoint if is_local_neuro_lexical_checkpoint(checkpoint) else embedder_checkpoint
        )
        effective_backend = "neuro_lexical"
        effective_model = target_mlm_ckpt
        pred = _build_neuro_lexical_rag_prediction(
            context_with_gap=meta["context_with_gap"],
            min_chars=min_chars,
            max_chars=max_chars,
            word_prefix=word_prefix,
            word_suffix=word_suffix,
            num_candidates=K,
            retriever=active_retriever,
            top_k_passages=top_k_passages,
            exclude_query_overlap=exclude_query_overlap,
            embedder_checkpoint=target_mlm_ckpt,
            fallback_reason="",
        )
    else:
        # Di default abilita il fallback resiliente quando non è stato iniettato un LM mock esplicito
        should_fallback = (
            (lm is None) if allow_local_fallback is None else bool(allow_local_fallback)
        )

        active_lm = lm or dspy.settings.lm
        if active_lm is None:
            build_kwargs: dict[str, Any] = {
                "checkpoint": checkpoint,
                "backend": backend,
                "cache": resolved_use_cache,
            }
            if resolved_reasoning_effort is not None:
                build_kwargs["reasoning_effort"] = resolved_reasoning_effort
            if max_tokens is not None:
                build_kwargs["max_tokens"] = max_tokens
            active_lm = build_dspy_lm(**build_kwargs)

        if demos is not None:
            # Se tutti i demo hanno già i campi completi di GreekInfillingSignature, evita
            # ri-normalizzazioni non necessarie e si limita alla sanitizzazione delle chiavi.
            already_formatted = all(
                isinstance(d, dict)
                and "context_with_gap" in d
                and "gap_constraints" in d
                and "candidates" in d
                and "supplement" not in d
                for d in demos
            )
            if already_formatted:
                allowed_union = (
                    _ALLOWED_DEMO_FIELDS
                    | _ALLOWED_EDITORIAL_DEMO_FIELDS
                    | _ALLOWED_UNSTEERED_DEMO_FIELDS
                )
                effective_demos = [
                    {k: v for k, v in d.items() if k in allowed_union}
                    for d in demos
                ]
            else:
                effective_demos = normalize_manual_demos(demos)

        effective_model = str(getattr(active_lm, "model", None) or checkpoint)
        if is_conversation_logging_enabled():
            # Il recorder viene istanziato solo per le esecuzioni DSPy con LLM
            # (escludendo i run neuro_lexical a priori) quando il flag opt-in è attivo.
            trace_recorder = ConversationTraceRecorder(
                session_id=session_id,
                model_id=model_id,
                checkpoint=checkpoint,
                requested_backend=backend,
                input_payload={
                    "raw_text": text,
                    "context_with_gap": meta["context_with_gap"],
                    "min_chars": min_chars,
                    "max_chars": max_chars,
                    "word_prefix": word_prefix,
                    "word_suffix": word_suffix,
                    "K": K,
                    "top_k_passages": top_k_passages,
                    "compiled_program_path": str(compiled_program_path) if compiled_program_path else None,
                    "enable_refinement": enable_refinement,
                    "use_vocab_filter": use_vocab_filter,
                    "exclude_query_overlap": exclude_query_overlap,
                    "human_feedback": human_feedback or "",
                    "rejected_candidates": list(rejected_candidates or []),
                    "text_categories": normalized_categories,
                    "text_category": text_category_prompt,
                    "demos_count": len(effective_demos or []),
                    "prompt_profile": resolved_prompt_profile,
                    "reasoning_effort": resolved_reasoning_effort,
                },
            )

        infiller = _load_or_create_infiller(
            retriever=active_retriever,
            top_k_passages=top_k_passages,
            compiled_program_path=compiled_program_path,
            enable_refinement=enable_refinement,
            prompt_profile=resolved_prompt_profile,
        )

        infill_kwargs = {
            "context_with_gap": meta["context_with_gap"],
            "min_chars": min_chars,
            "max_chars": max_chars,
            "word_prefix": word_prefix,
            "word_suffix": word_suffix,
            "num_candidates": K,
            "exclude_query_overlap": exclude_query_overlap,
            "human_feedback": human_feedback or "",
            "rejected_candidates": rejected_candidates,
            "text_category": normalized_categories,
        }
        if effective_demos is not None:
            infill_kwargs["demos"] = effective_demos

        lm_model_name = str(getattr(active_lm, "model", "") or "")
        try:
            if (
                should_fallback
                and lm_model_name.startswith("huggingface/")
                and is_hf_api_unavailable()
            ):
                skip_reason = "HF_TOKEN non dispone dei permessi per Hugging Face Inference Providers (circuit-breaker attivo)"
                log_llm_skipped_event(lm_model_name, skip_reason)
                if trace_recorder is not None:
                    trace_recorder.record_fallback(lm_model_name, "fallback_check", skip_reason, kind="skipped")
                raise RuntimeError(skip_reason)
            if should_fallback and lm_model_name.startswith(("ollama/", "ollama_chat/")):
                ram_ok, ram_reason = is_ollama_model_within_ram_budget(lm_model_name)
                if not ram_ok:
                    log_llm_skipped_event(lm_model_name, ram_reason)
                    if trace_recorder is not None:
                        trace_recorder.record_fallback(lm_model_name, "fallback_check", ram_reason, kind="skipped")
                    raise RuntimeError(ram_reason)

            with _lm_invocation_context(
                active_lm,
                usage_collector=usage_collector,
                trace_recorder=trace_recorder,
                attempt="primary",
            ):
                pred = infiller(**infill_kwargs)
        except Exception as primary_exc:
            # Il circuit-breaker HF riguarda esclusivamente il router Hugging Face e non deve
            # bloccare chiamate successive verso provider cloud come OpenAI/Anthropic/Gemini.
            if lm_model_name.startswith("huggingface/") and is_hf_permission_or_auth_error(primary_exc):
                mark_hf_api_unavailable()

            if not should_fallback:
                # Allega i consumi reali bruciati prima dell'errore per la contabilità budget di evaluation.py
                try:
                    setattr(primary_exc, "_gs_usage_summary", usage_collector.summary())
                except Exception:
                    pass
                if trace_recorder is not None:
                    trace_recorder.finalize_and_write(
                        effective_backend=effective_backend,
                        effective_model=effective_model,
                        status="error",
                        error=f"{type(primary_exc).__name__}: {primary_exc}",
                    )
                raise

            # 1. Tenta eventuali runtime LLM alternativi disponibili in locale (es. Ollama compatibile con la RAM)
            pred = None
            for fb_lm in get_fallback_dspy_lms(checkpoint=checkpoint, backend=backend):
                try:
                    fb_model_name = str(getattr(fb_lm, "model", "") or "ollama")
                    log_llm_fallback_event(checkpoint, fb_model_name, str(primary_exc))
                    if trace_recorder is not None:
                        trace_recorder.record_fallback(
                            checkpoint,
                            fb_model_name,
                            str(primary_exc),
                            kind="fallback_ollama",
                        )
                    with _lm_invocation_context(
                        fb_lm,
                        usage_collector=usage_collector,
                        trace_recorder=trace_recorder,
                        attempt=f"fallback_ollama:{fb_model_name}",
                    ):
                        pred = infiller(**infill_kwargs)
                    effective_model = fb_model_name
                    effective_backend = "ollama"
                    trace_status = "fallback_ollama"
                    fallback_triggered = True
                    break
                except Exception as fb_exc:
                    if trace_recorder is not None:
                        trace_recorder.record_fallback(
                            str(getattr(fb_lm, "model", "") or "ollama"),
                            "next_fallback",
                            f"{type(fb_exc).__name__}: {fb_exc}",
                            kind="fallback_error",
                        )
                    continue

            # 2. Se nessun LLM generativo esterno è raggiungibile/autorizzato, degrada al motore
            # neuro-lessicale locale (Retrieval Ibrido BM25+GreBerta + HCB Beam Search in-process)
            if pred is None:
                if is_hf_permission_or_auth_error(primary_exc):
                    reason_label = f"{checkpoint} [permessi HF_TOKEN Inference Providers assenti]"
                elif "richiede più RAM" in str(primary_exc):
                    reason_label = f"{checkpoint} [{primary_exc}]"
                else:
                    reason_label = f"{checkpoint} [runtime LLM non disponibile]"
                log_llm_fallback_event(
                    checkpoint,
                    f"neuro_lexical ({embedder_checkpoint})",
                    reason_label,
                )
                if trace_recorder is not None:
                    trace_recorder.record_fallback(
                        checkpoint,
                        f"neuro_lexical ({embedder_checkpoint})",
                        reason_label,
                        kind="fallback_neuro_lexical",
                    )
                effective_model = embedder_checkpoint
                effective_backend = "neuro_lexical"
                trace_status = "fallback_neuro_lexical"
                fallback_triggered = True
                pred = _build_neuro_lexical_rag_prediction(
                    context_with_gap=meta["context_with_gap"],
                    min_chars=min_chars,
                    max_chars=max_chars,
                    word_prefix=word_prefix,
                    word_suffix=word_suffix,
                    num_candidates=K,
                    retriever=active_retriever,
                    top_k_passages=top_k_passages,
                    exclude_query_overlap=exclude_query_overlap,
                    embedder_checkpoint=embedder_checkpoint,
                    fallback_reason=reason_label,
                )

    vocab = get_normalized_vocab(vocab_path) if use_vocab_filter else None
    if not vocab:
        use_vocab_filter = False

    # Uniamo candidati validi (priorità True) e candidati fallback (priorità False),
    # preservando il rationale di secondo livello (CoT puntuale) fornito per ciascun supplemento.
    scored_pool: list[tuple[str, float, bool, str]] = []
    for idx, cand in enumerate(getattr(pred, "candidates", []) or []):
        base_len = _greek_char_len(cand.supplement)
        len_penalty = -0.05 * abs(base_len - center_chars) if center_chars > 0 else 0.0
        rank_Decay = -0.02 * idx
        score = float(cand.confidence) + len_penalty + rank_Decay
        cand_rationale = str(getattr(cand, "rationale", "") or "").strip()
        scored_pool.append((cand.supplement, score, True, cand_rationale))

    for idx, cand in enumerate(getattr(pred, "fallback_candidates", []) or []):
        base_len = _greek_char_len(cand.supplement)
        len_penalty = -0.15 * abs(base_len - center_chars) if center_chars > 0 else 0.0
        rank_decay = -0.03 * idx
        score = float(cand.confidence) + len_penalty + rank_decay - 0.5
        cand_rationale = str(getattr(cand, "rationale", "") or "").strip()
        scored_pool.append((cand.supplement, score, False, cand_rationale))

    scored_pool.sort(key=lambda x: (x[2], x[1]), reverse=True)

    # Costruisce l'insieme compatto dei candidati scartati dal filologo (matchando sia
    # forme spaziate 'ον τε' sia forme compatte 'οντε') per escluderli deterministicamente.
    rejected_compact_set: set[str] = {
        _compact_supplement_key(
            _normalize_supplement_key(
                r.strip(),
                case_folding=case_folding,
                strip_diacritics_flag=strip_diacritics_flag,
            )
        )
        for r in (rejected_candidates or [])
        if r and r.strip()
    }

    raw_index_only = getattr(pred, "index_only_supplements", None) or ()
    index_only_compact_set: set[str] = {
        _compact_supplement_key(
            _normalize_supplement_key(
                str(s),
                case_folding=case_folding,
                strip_diacritics_flag=strip_diacritics_flag,
            )
        )
        for s in raw_index_only
        if s
    }

    seen_compact: dict[str, int] = {}
    dedup_pool: list[tuple[str, float, bool]] = []
    raw_rationales_by_norm: dict[str, str] = {}

    for raw_supp, score, is_valid_len, raw_rationale in scored_pool:
        norm_key = _normalize_supplement_key(
            raw_supp,
            case_folding=case_folding,
            strip_diacritics_flag=strip_diacritics_flag,
        )
        compact_key = _compact_supplement_key(norm_key)
        if not norm_key or not compact_key or compact_key in rejected_compact_set:
            continue

        if use_vocab_filter and vocab is not None:
            reconstructed = f"{word_prefix}{raw_supp}{word_suffix}"
            if " " in reconstructed:
                tokens_recon = [normalize_for_tlg_lookup(tok) for tok in reconstructed.split() if tok.strip()]
                if not tokens_recon or not all(tok in vocab for tok in tokens_recon):
                    continue
            else:
                norm_recon = normalize_for_tlg_lookup(reconstructed)
                if norm_recon not in vocab:
                    continue

        if raw_rationale and norm_key not in raw_rationales_by_norm:
            raw_rationales_by_norm[norm_key] = raw_rationale

        if compact_key not in seen_compact:
            seen_compact[compact_key] = len(dedup_pool)
            dedup_pool.append((norm_key, float(score), bool(is_valid_len)))
        elif " " in norm_key:
            # Preferisce la variante leggibile con spazio singolo se in precedenza era entrata la forma compatta
            prev_idx = seen_compact[compact_key]
            prev_key, prev_score, prev_valid = dedup_pool[prev_idx]
            if " " not in prev_key:
                dedup_pool[prev_idx] = (norm_key, max(prev_score, float(score)), prev_valid)
                if raw_rationale:
                    raw_rationales_by_norm.setdefault(norm_key, raw_rationale)

    retrieved_passages_list = list(getattr(pred, "retrieved_passages", []) or [])
    all_retrieved_passages_list = list(
        getattr(pred, "all_retrieved_passages", None) or retrieved_passages_list
    )
    raw_reasoning = (
        ""
        if resolved_prompt_profile == "infilling_only"
        else str(getattr(pred, "philological_reasoning", "") or "").strip()
    )
    # Preserva la nota critica grezza prodotta dal modello prima dell'arricchimento post-hoc con le citazioni del corpus
    raw_llm_reasoning = raw_reasoning
    raw_candidate_rationales: dict[str, str] = {}

    # Calibriamo gli score in base alle attestazioni (TLG + Retriever) solo quando la modalità RAG
    # (o `enable_lexicon_calibration=True`) è attiva, mantenendo il ranking puramente parametrico in No-RAG.
    passages_for_attestation = all_retrieved_passages_list or retrieved_passages_list
    has_retriever_context = active_retriever is not None or bool(passages_for_attestation)
    should_calibrate_lexicon = (
        has_retriever_context
        if enable_lexicon_calibration is None
        else bool(enable_lexicon_calibration)
    )
    tlg_vocab = vocab if vocab is not None else get_normalized_vocab(vocab_path)

    precomputed_atts: dict[str, list[dict[str, Any]]] = {}
    precomputed_tlg: dict[str, dict[str, Any]] = {}
    calibrated_pool: list[tuple[str, float, bool]] = []

    for norm_key, base_score, is_valid_len in dedup_pool:
        atts = (
            resolve_candidate_attestations(
                supplement=norm_key,
                word_prefix=word_prefix,
                word_suffix=word_suffix,
                retrieved_passages=passages_for_attestation,
                retriever=active_retriever,
                max_attestations=3,
            )
            if has_retriever_context
            else []
        )

        # Intercetta l'attestazione TLG parola-per-parola sia dal lessico TLG sia dai documenti RAG recuperati
        tlg_detail = check_tlg_attestation_detailed(
            supplement=norm_key,
            word_prefix=word_prefix,
            word_suffix=word_suffix,
            vocab=tlg_vocab,
        )
        lex_attested = bool(tlg_detail["tlg_attested"])
        recon_word = str(tlg_detail["reconstructed_word"])
        corpus_tlg_attested = any(
            str(a.get("corpus_id", "")).strip().lower().startswith("tlg")
            for a in atts
        )
        if corpus_tlg_attested and atts and atts[0].get("attested_form"):
            att_form_raw = str(atts[0]["attested_form"])
            att_tokens_norm = " ".join(
                t
                for t in (
                    normalize_for_tlg_lookup(tok)
                    for tok in re.split(r"\s+", att_form_raw.strip())
                    if tok
                )
                if t
            )
            recon_tokens_norm = " ".join(
                t
                for t in (
                    normalize_for_tlg_lookup(tok)
                    for tok in re.split(r"\s+", recon_word.strip())
                    if tok
                )
                if t
            )
            if att_tokens_norm and att_tokens_norm == recon_tokens_norm:
                recon_word = att_form_raw.lower()

        is_tlg_attested = bool(lex_attested or corpus_tlg_attested)
        calibrated_score, att_tier = calibrate_candidate_attestation_score(
            base_score=base_score,
            is_tlg_attested=is_tlg_attested,
            attestations=atts,
            is_index_only=(_compact_supplement_key(norm_key) in index_only_compact_set),
            apply_unattested_penalty=bool(tlg_vocab or has_retriever_context),
        )
        effective_score = calibrated_score if should_calibrate_lexicon else float(base_score)

        precomputed_atts[norm_key] = atts
        precomputed_tlg[norm_key] = {
            "tlg_attested": is_tlg_attested,
            "reconstructed_word": recon_word,
            "attestation_tier": att_tier,
            "word_attestations": tlg_detail.get("word_attestations", []),
        }
        calibrated_pool.append((norm_key, effective_score, is_valid_len))

    calibrated_pool.sort(key=lambda item: (item[2], item[1]), reverse=True)
    unique_candidates: list[tuple[str, float]] = [
        (norm_key, float(cal_score))
        for norm_key, cal_score, _is_valid_len in calibrated_pool[:K]
    ]

    if normalize_probs and unique_candidates:
        max_s = max(s for _, s in unique_candidates)
        temp = RAG_SOFTMAX_TEMPERATURE if RAG_SOFTMAX_TEMPERATURE > 0 else 1.0
        unnorm = [math.exp((s - max_s) / temp) for _, s in unique_candidates]
        total = sum(unnorm) or 1.0
        unique_candidates = [
            (item, float(p / total))
            for (item, _), p in zip(unique_candidates, unnorm)
        ]

    if return_details:
        # Risolve per ciascun suggerimento restituito:
        # 1) le attestazioni puntuali nella collezione di documenti (corpus) con la forma in grassetto (**...**);
        # 2) l'attestazione lessicale nell'intero TLG (riutilizzando i dati calcolati in pre-ranking);
        # 3) il ragionamento di 2° livello (CoT specifica per il singolo suggerimento),
        #    soppresso insieme alle note di sintesi in modalità `infilling_only`.
        candidate_attestations: dict[str, list[dict[str, Any]]] = {}
        candidate_rationales: dict[str, str] = {}
        tlg_attestations: dict[str, dict[str, Any]] = {}
        suppress_cot_output = resolved_prompt_profile == "infilling_only"

        for cand_supp, _cand_score in unique_candidates:
            atts = precomputed_atts.get(cand_supp, [])
            if atts:
                candidate_attestations[cand_supp] = atts

            tlg_info = precomputed_tlg.get(
                cand_supp,
                {
                    "tlg_attested": False,
                    "reconstructed_word": cand_supp.lower(),
                    "attestation_tier": 4,
                },
            )
            is_tlg_attested = bool(tlg_info.get("tlg_attested", False))
            tlg_attestations[cand_supp] = tlg_info
            tlg_attestations[cand_supp.lower()] = tlg_info

            if suppress_cot_output:
                continue

            base_rationale = raw_rationales_by_norm.get(cand_supp, "").strip()
            if base_rationale and cand_supp not in raw_candidate_rationales:
                raw_candidate_rationales[cand_supp] = base_rationale
            supp_len = _greek_char_len(cand_supp)
            reconstructed_word = f"{word_prefix}{cand_supp}{word_suffix}"
            if not base_rationale:
                if word_prefix or word_suffix:
                    base_rationale = (
                        f"Completa la parola greca **{reconstructed_word}** integrando "
                        f"la lacuna con **{cand_supp}** ({supp_len} {'lettera' if supp_len == 1 else 'lettere'})."
                    )
                else:
                    base_rationale = (
                        f"Supplemento **{cand_supp}** ({supp_len} {'lettera' if supp_len == 1 else 'lettere'}) "
                        f"plausibile per sintassi, morfologia e coerenza semantica col contesto."
                    )

            if atts:
                first_att = atts[0]
                loc_label = (
                    f"{first_att['corpus_id']} | {first_att['source_id']}"
                    if first_att.get("source_id")
                    else str(first_att.get("corpus_id", "corpus"))
                )
                att_form = first_att.get("attested_form") or reconstructed_word
                doc_freq = first_att.get("doc_freq", 1)
                if is_tlg_attested:
                    att_note = (
                        f"Forma **{att_form}** con doppia attestazione "
                        f"(lessico TLG e corpus [{loc_label}], "
                        f"{doc_freq} {'documento' if doc_freq == 1 else 'documenti'})."
                    )
                else:
                    att_note = (
                        f"Forma **{att_form}** attestata nel corpus [{loc_label}] "
                        f"({doc_freq} {'documento' if doc_freq == 1 else 'documenti'})."
                    )
                if loc_label not in base_rationale:
                    base_rationale = f"{base_rationale} {att_note}".strip()
                else:
                    if f"**{att_form}**" not in base_rationale and att_form in base_rationale:
                        base_rationale = base_rationale.replace(att_form, f"**{att_form}**", 1)
                    if is_tlg_attested and "doppia attestazione" not in base_rationale:
                        base_rationale = (
                            f"{base_rationale} Confermata anche dal lessico TLG (doppia attestazione)."
                        ).strip()

            candidate_rationales[cand_supp] = base_rationale

        # Se i suggerimenti principali sono attestati nel corpus (e CoT visibile attiva), arricchisce anche la CoT di 1° livello
        # con il riferimento bibliografico esplicito e la forma attestata evidenziata in grassetto (**...**).
        if candidate_attestations and not suppress_cot_output:
            att_summaries: list[str] = []
            for cand_supp, _cand_score in unique_candidates[:3]:
                atts = candidate_attestations.get(cand_supp, [])
                if not atts:
                    continue
                first_att = atts[0]
                loc_label = (
                    f"{first_att['corpus_id']} | {first_att['source_id']}"
                    if first_att.get("source_id")
                    else str(first_att.get("corpus_id", "corpus"))
                )
                att_form = first_att.get("attested_form") or cand_supp
                att_summaries.append(
                    f"**{att_form}** (supplemento **{cand_supp}**) "
                    f"attestato in [{loc_label}] ({first_att.get('doc_freq', 1)} doc. nel corpus)"
                )
            if att_summaries:
                citation_note = f"Attestazioni nel corpus: {'; '.join(att_summaries)}."
                if "Attestazioni nel corpus:" not in raw_reasoning:
                    raw_reasoning = (
                        f"{raw_reasoning} {citation_note}".strip()
                        if raw_reasoning
                        else citation_note
                    )

        if trace_recorder is not None:
            trace_recorder.set_retrieval(retrieved_passages_list, all_retrieved_passages_list)
            trace_recorder.finalize_and_write(
                effective_backend=effective_backend,
                effective_model=effective_model,
                status=trace_status,
                candidates=unique_candidates,
                philological_reasoning=raw_reasoning,
            )

        details = {
            "philological_reasoning": raw_reasoning,
            "raw_llm_reasoning": raw_llm_reasoning,
            "retrieved_passages": retrieved_passages_list,
            "all_retrieved_passages": all_retrieved_passages_list,
            "candidate_attestations": candidate_attestations,
            "candidate_rationales": candidate_rationales,
            "raw_candidate_rationales": raw_candidate_rationales,
            "tlg_attestations": tlg_attestations,
            "gap_constraints": getattr(pred, "gap_constraints", ""),
            "text_category": text_category_prompt,
            "text_categories": normalized_categories,
            "min_chars": min_chars,
            "max_chars": max_chars,
            "word_prefix": word_prefix,
            "word_suffix": word_suffix,
            "effective_backend": effective_backend,
            "effective_model": effective_model,
            "fallback_triggered": fallback_triggered,
            "trace_id": trace_recorder.trace_id if trace_recorder is not None else None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "usage": usage_collector.summary(),
            "demos_count": len(effective_demos or []),
            "prompt_profile": resolved_prompt_profile,
            "reasoning_effort": resolved_reasoning_effort,
            "stop_reason": usage_collector.last_stop_reason,
            "finish_reason": usage_collector.last_finish_reason,
            "lexicon_calibrated": should_calibrate_lexicon,
            "uncalibrated_candidates": [
                [norm_key, round(float(base_score), 6), bool(is_valid_len)]
                for norm_key, base_score, is_valid_len in dedup_pool[: max(K * 2, 40)]
            ],
        }
        return unique_candidates, details

    if trace_recorder is not None:
        trace_recorder.set_retrieval(retrieved_passages_list, all_retrieved_passages_list)
        trace_recorder.finalize_and_write(
            effective_backend=effective_backend,
            effective_model=effective_model,
            status=trace_status,
            candidates=unique_candidates,
            philological_reasoning=raw_reasoning,
        )

    return unique_candidates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inferenza interattiva di Text-Infilling in Greco Antico tramite DSPy RAG."
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Contesto in greco antico contenente una lacuna `[...]` (es. 'Ἆρες Ἆρες βροτολοιγὲ μιαιφόνε τειχεσιβ[....]')",
    )
    parser.add_argument(
        "--lm",
        type=str,
        default=RAG_DEFAULT_LM,
        help=f"Modello LLM Hugging Face (default: {RAG_DEFAULT_LM})",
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
        choices=["none", "minimal", "low", "medium", "high"],
        help="Livello opzionale di reasoning/thinking per modelli cloud di frontiera (default 'medium')",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Numero massimo di token generati dall'LLM",
    )
    parser.add_argument(
        "--top-k-passages",
        type=int,
        default=RAG_TOP_K_PASSAGES,
        help="Numero di passi paralleli da recuperare dai corpora",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Numero di supplementi candidati da restituire",
    )
    parser.add_argument(
        "--compiled-path",
        type=str,
        default=None,
        help="Percorso opzionale al modulo DSPy compilato (.json)",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default=None,
        help="Identificativo di sessione opzionale per correlare la traccia nei log JSONL",
    )
    parser.add_argument(
        "--category",
        "--categories",
        nargs="*",
        default=None,
        help="Una o più categorie TLG <cla> del testo lacunoso (es. phil. epic. rhet.)",
    )
    parser.add_argument(
        "--demos-json",
        type=str,
        default=None,
        help="Percorso a file JSON o stringa JSON inline con esempi few-shot manuali (demos) da iniettare a inference time",
    )
    parser.add_argument(
        "--prompt-profile",
        type=str,
        default=None,
        choices=list(PROMPT_PROFILES),
        help="Profilo prompt per la generazione: 'default' (CoT), 'editorial' (nota critica senza trigger CoT), 'infilling_only' (solo candidati; default automatico per modelli di frontiera)",
    )
    cot_group = parser.add_mutually_exclusive_group()
    cot_group.add_argument(
        "--cot",
        dest="generate_cot",
        action="store_true",
        default=None,
        help="Abilita esplicitamente la stampa/generazione della CoT visibile (override del default 'infilling_only' sui modelli di frontiera)",
    )
    cot_group.add_argument(
        "--no-cot",
        dest="generate_cot",
        action="store_false",
        help="Disattiva la generazione della CoT/nota critica visibile (seleziona 'infilling_only')",
    )
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--cache",
        dest="use_cache",
        action="store_true",
        default=None,
        help="Abilita esplicitamente la cache risposte di DSPy (default in inferenza interattiva)",
    )
    cache_group.add_argument(
        "--no-cache",
        dest="use_cache",
        action="store_false",
        help="Disattiva la cache risposte di DSPy forzando chiamate live al provider",
    )
    args = parser.parse_args()

    manual_demos = load_manual_demos_from_json(args.demos_json) if args.demos_json else None

    preds, details = fill_mask_rag(
        text=args.text,
        checkpoint=args.lm,
        backend=args.backend,
        top_k_passages=args.top_k_passages,
        compiled_program_path=args.compiled_path,
        K=args.k,
        return_details=True,
        session_id=args.session_id,
        text_categories=args.category,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        demos=manual_demos,
        prompt_profile=args.prompt_profile,
        generate_cot=args.generate_cot,
        use_cache=args.use_cache,
    )

    if manual_demos:
        print(f"\n=== Few-Shot Manuali Iniettati ({len(manual_demos)}) ===")

    if details.get("text_categories"):
        print("\n=== Categoria TLG (<cla>) ===")
        print(details["text_category"])

    print("\n=== Vincoli Papirologici Estratti ===")
    print(details["gap_constraints"])

    print(f"\n=== Passi Paralleli Recuperati ({len(details['retrieved_passages'])}) ===")
    for idx, p in enumerate(details["retrieved_passages"], 1):
        print(f"  [{idx}] {p[:180]}...")

    if details["philological_reasoning"]:
        print("\n=== Ragionamento Filologico (Chain-of-Thought) ===")
        print(details["philological_reasoning"])

    cand_atts = details.get("candidate_attestations") or {}
    print(f"\n=== Top-{len(preds)} Supplementi Proposti ===")
    for rank, (supp, score) in enumerate(preds, 1):
        atts = cand_atts.get(supp, [])
        if atts:
            loc = (
                f"{atts[0]['corpus_id']} | {atts[0]['source_id']}"
                if atts[0].get("source_id")
                else atts[0].get("corpus_id", "corpus")
            )
            att_str = f" | Attestato in [{loc}]: '{atts[0].get('attested_form', supp)}' ({atts[0].get('doc_freq', 1)} doc.)"
        else:
            att_str = ""
        print(f"  {rank:2d}. {supp:<15} (score: {score:.4f}){att_str}")

    usage_info = details.get("usage") or {}
    if usage_info.get("total_tokens", 0) > 0:
        print(
            f"\n[Usage] tokens={usage_info.get('total_tokens', 0)} "
            f"(in={usage_info.get('input_tokens', 0)}, out={usage_info.get('output_tokens', 0)}) | "
            f"cost=${usage_info.get('cost_usd', 0.0):.6f} | "
            f"latency={details.get('latency_ms', 0.0):.1f} ms"
        )


if __name__ == "__main__":
    main()
