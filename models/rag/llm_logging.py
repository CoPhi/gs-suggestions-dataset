"""
Logging osservabile delle chiamate ai provider LLM remoti (Hugging Face Router,
server OpenAI-compatible come vLLM/TGI) effettuate tramite LiteLLM/DSPy.

Hugging Face non espone uno stato asincrono per le richieste di inferenza: la
chiamata è sincrona e il provider comunica solo l'esito HTTP (es. 200, 401,
403, 429, 503) insieme agli header di risposta (request-id, rate limit,
provider effettivo). Questo modulo intercetta gli eventi LiteLLM e li traduce
in righe di log leggibili, utili per capire se una richiesta è in corso, se è
riuscita e con quali consumi di token, oppure perché è fallita.

Configurazione tramite variabili d'ambiente (tutte opzionali):

- ``RAG_LLM_LOG_DEST``: ``stdout`` (default), ``stderr``, ``file``, ``both``, ``off``.
- ``RAG_LLM_LOG_FILE``: percorso del file (default ``logs/llm_calls.log``).
- ``RAG_LLM_LOG_LEVEL``: livello logging (default ``INFO``).
- ``RAG_LLM_LOG_HEADERS``: ``safe`` (default), ``all``, ``none`` per gli header HTTP.
- ``RAG_LLM_LOG_PROMPTS``: ``true`` per includere un'anteprima dei messaggi.

Le credenziali (``api_key``, header ``Authorization``, cookie e token) non
vengono mai scritte nei log.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

try:
    from dspy.utils.callback import BaseCallback as _DSPyBaseCallback
except ImportError:  # pragma: no cover

    class _DSPyBaseCallback:  # type: ignore[no-redef]
        pass

LOGGER_NAME = "gs.llm"
DEFAULT_LOG_FILE = Path("logs/llm_calls.log")
DEFAULT_WIRE_LOG_FILE = Path("logs/llm_wire_calls.jsonl")
FALLBACK_WIRE_LOG_FILE = Path("eval/results/logs/llm_wire_calls.jsonl")
DEFAULT_WIRE_MAX_BYTES = 20 * 1024 * 1024  # 20 MiB prima della rotazione
DEFAULT_WIRE_BACKUP_COUNT = 5

# Header di risposta potenzialmente interessanti per diagnosticare una chiamata
# remota (rate limit, routing del provider, richiesta correlata). In modalità
# "safe" vengono loggati solo questi; in modalità "all" tutti quelli non sensibili.
_INTERESTING_HEADER_PREFIXES = (
    "x-ratelimit",
    "x-request",
    "x-correlation",
    "x-inference",
    "x-hf",
    "x-provider",
    "x-model",
    "request-id",
    "anthropic-",
    "retry-after",
    "server-timing",
    "cf-ray",
    "via",
    "x-served-by",
    "x-cache",
)

# Frammenti che indicano header/credenziali da non loggare in nessun caso.
_SENSITIVE_HEADER_FRAGMENTS = (
    "authorization",
    "cookie",
    "token",
    "secret",
    "api-key",
    "apikey",
    "x-amz-security",
)

_HANDLER_MARKER = "_gs_llm_call_logging_handler"
_HF_MAX_RETRIES_FILTER_MARKER = "_gs_hf_max_retries_filter"
_HF_TRANSFORMATION_LOGGER_NAME = "litellm.llms.huggingface.chat.transformation"
_configured = False
_callback_installed = False
_configure_lock = threading.Lock()

_WIRE_SENSITIVE_EXACT = frozenset(
    {
        "token",
        "api_key",
        "apikey",
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "password",
        "passwd",
        "secret",
        "x-api-key",
    }
)
_WIRE_SENSITIVE_SUBSTRINGS = (
    "api_key",
    "apikey",
    "authorization",
    "secret",
    "cookie",
    "password",
)
_WIRE_SENSITIVE_SUFFIXES = ("_token", "-token", "_apikey", "-apikey")

_wire_lock = threading.Lock()
_wire_handler: RotatingFileHandler | None = None
_wire_handler_path: Path | None = None
_wire_warned_fallback = False
_wire_warned_error = False
_pending_pre_calls: OrderedDict[str, dict[str, Any]] = OrderedDict()
_pending_pre_calls_lock = threading.Lock()


class _IgnoreHfMaxRetriesFilter(logging.Filter):
    """Sopprime il warning innocuo di LiteLLM su `max_retries` per il provider Hugging Face."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "`max_retries` is not supported. It will be ignored." not in record.getMessage()


def _install_litellm_warning_filters() -> None:
    """Registra in modo idempotente il filtro sui warning ripetitivi di LiteLLM/HF."""
    hf_logger = logging.getLogger(_HF_TRANSFORMATION_LOGGER_NAME)
    if not any(getattr(flt, _HF_MAX_RETRIES_FILTER_MARKER, False) for flt in hf_logger.filters):
        flt = _IgnoreHfMaxRetriesFilter()
        setattr(flt, _HF_MAX_RETRIES_FILTER_MARKER, True)
        hf_logger.addFilter(flt)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on", "si", "sì")


def _resolve_level() -> int:
    raw = (os.getenv("RAG_LLM_LOG_LEVEL") or "INFO").strip().upper()
    try:
        return int(raw)
    except ValueError:
        return getattr(logging, raw, logging.INFO)


def _resolve_destination() -> str:
    dest = (os.getenv("RAG_LLM_LOG_DEST") or "stdout").strip().lower()
    aliases = {
        "console": "stdout",
        "out": "stdout",
        "none": "off",
        "disabled": "off",
        "disable": "off",
        "false": "off",
        "0": "off",
    }
    return aliases.get(dest, dest)


def _resolve_header_mode() -> str:
    mode = (os.getenv("RAG_LLM_LOG_HEADERS") or "safe").strip().lower()
    return mode if mode in ("safe", "all", "none") else "safe"


def is_wire_logging_enabled() -> bool:
    """Restituisce True se il logging JSONL wire-level delle chiamate LLM è abilitato."""
    if _resolve_destination() == "off":
        return False
    return _env_bool("RAG_LLM_WIRE_LOG_ENABLED", default=True)


def resolve_wire_log_file() -> Path:
    """Restituisce il percorso del file JSONL wire-level da leggere o configurare."""
    explicit = (os.getenv("RAG_LLM_WIRE_LOG_FILE") or "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.exists() or not FALLBACK_WIRE_LOG_FILE.exists():
            return p
        return FALLBACK_WIRE_LOG_FILE
    if DEFAULT_WIRE_LOG_FILE.exists():
        return DEFAULT_WIRE_LOG_FILE
    if FALLBACK_WIRE_LOG_FILE.exists():
        return FALLBACK_WIRE_LOG_FILE
    return DEFAULT_WIRE_LOG_FILE


def _is_wire_sensitive_key(key: str) -> bool:
    low = key.lower().strip()
    if low in _WIRE_SENSITIVE_EXACT or low.endswith(_WIRE_SENSITIVE_SUFFIXES):
        return True
    return any(frag in low for frag in _WIRE_SENSITIVE_SUBSTRINGS)


def _sanitize_wire_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return _sanitize_wire_value(value.model_dump())
        except Exception:
            pass
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            ks = str(k)
            if _is_wire_sensitive_key(ks):
                continue
            out[ks] = _sanitize_wire_value(v)
        return out
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_wire_value(item) for item in value]
    return str(value)


def _extract_raw_response_text(response_obj: Any) -> tuple[str | None, str | None]:
    """Estrae `(content, reasoning_content)` dalla risposta grezza di LiteLLM/provider."""
    if response_obj is None:
        return None, None
    choices = getattr(response_obj, "choices", None)
    if choices is None and isinstance(response_obj, dict):
        choices = response_obj.get("choices")
    if not choices:
        return None, None
    first = choices[0]
    msg = getattr(first, "message", None) if not isinstance(first, dict) else first.get("message")
    if msg is None:
        text = getattr(first, "text", None) if not isinstance(first, dict) else first.get("text")
        return (str(text) if text is not None else None), None
    content = getattr(msg, "content", None) if not isinstance(msg, dict) else msg.get("content")
    reasoning = (
        getattr(msg, "reasoning_content", None)
        if not isinstance(msg, dict)
        else msg.get("reasoning_content")
    )
    return (
        str(content) if content is not None else None,
        str(reasoning) if reasoning is not None else None,
    )


def _is_litellm_response(response_obj: Any) -> bool:
    """Restituisce True se `response_obj` è una risposta OpenAI/LiteLLM dotata di `choices`."""
    if response_obj is None:
        return False
    if isinstance(response_obj, (tuple, list)):
        return bool(response_obj) and _is_litellm_response(response_obj[0])
    if isinstance(response_obj, dict):
        return "choices" in response_obj and response_obj.get("choices") is not None
    return getattr(response_obj, "choices", None) is not None


def _extract_lm15_response_meta(response_obj: Any) -> dict[str, Any] | None:
    """
    Estrae metadati normalizzati (`provider_request_id`, `finish_reason`, `stop_reason`,
    `stop_details`, `usage`, `raw_response_text`, `reasoning_content`) da una risposta
    nativa DSPy 3.4 `lm15.Response` (usata da `anthropic/`, `openai/`, `gemini/`).
    Restituisce None se `response_obj` è una risposta LiteLLM (`choices`) o non riconosciuta.
    """
    if response_obj is None:
        return None
    is_tuple_replay = False
    resp = response_obj
    if isinstance(response_obj, (tuple, list)):
        if not response_obj:
            return None
        resp = response_obj[0]
        is_tuple_replay = True

    if _is_litellm_response(resp):
        return None

    def _get(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    message = _get(resp, "message")
    provider_data = _get(resp, "provider_data")
    finish_reason = _get(resp, "finish_reason")
    if message is None and finish_reason is None and provider_data is None:
        return None

    pd_dict = provider_data if isinstance(provider_data, dict) else {}
    provider_req_id = _get(resp, "id") or pd_dict.get("id")
    resp_model = _get(resp, "model") or pd_dict.get("model")
    stop_reason = pd_dict.get("stop_reason")
    stop_details = pd_dict.get("stop_details")

    usage_obj = _get(resp, "usage")
    usage_dict: dict[str, Any] = {}
    if usage_obj is not None:
        for u_key in (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "reasoning_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
        ):
            u_val = _get(usage_obj, u_key)
            if u_val is not None:
                usage_dict[u_key] = int(u_val)
        if (
            "total_tokens" not in usage_dict
            and "input_tokens" in usage_dict
            and "output_tokens" in usage_dict
        ):
            usage_dict["total_tokens"] = usage_dict["input_tokens"] + usage_dict["output_tokens"]

    raw_texts: list[str] = []
    reasoning_texts: list[str] = []
    parts = _get(message, "parts") if message is not None else None
    if parts:
        for part in parts:
            ptype = _get(part, "type")
            ptext = _get(part, "text")
            if ptype == "thinking" or type(part).__name__ == "ThinkingPart":
                if ptext:
                    reasoning_texts.append(str(ptext))
            elif ptype == "text" or type(part).__name__ == "TextPart":
                if ptext is not None:
                    raw_texts.append(str(ptext))

    return {
        "provider_request_id": str(provider_req_id) if provider_req_id else None,
        "response_model": str(resp_model) if resp_model else None,
        "finish_reason": str(finish_reason) if finish_reason else None,
        "stop_reason": str(stop_reason) if stop_reason else None,
        "stop_details": _sanitize_wire_value(stop_details) if stop_details is not None else None,
        "usage": usage_dict,
        "raw_response_text": "".join(raw_texts) if raw_texts else None,
        "reasoning_content": "".join(reasoning_texts) if reasoning_texts else None,
        "is_tuple_replay": is_tuple_replay,
    }


def _get_or_create_wire_handler(explicit_path: Path | None = None) -> RotatingFileHandler | None:
    """Restituisce un RotatingFileHandler scrivibile con fallback automatico su `eval/results/logs/`."""
    global _wire_handler, _wire_handler_path, _wire_warned_fallback, _wire_warned_error
    raw_target = explicit_path or Path(
        (os.getenv("RAG_LLM_WIRE_LOG_FILE") or "").strip() or DEFAULT_WIRE_LOG_FILE
    ).expanduser()

    if _wire_handler is not None and _wire_handler_path in (
        raw_target.resolve(),
        FALLBACK_WIRE_LOG_FILE.resolve(),
    ):
        return _wire_handler

    candidates = [raw_target]
    if raw_target.resolve() != FALLBACK_WIRE_LOG_FILE.resolve():
        candidates.append(FALLBACK_WIRE_LOG_FILE)

    for idx, cand in enumerate(candidates):
        try:
            resolved = cand.resolve()
            resolved.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                resolved,
                maxBytes=DEFAULT_WIRE_MAX_BYTES,
                backupCount=DEFAULT_WIRE_BACKUP_COUNT,
                encoding="utf-8",
            )
            if _wire_handler is not None:
                try:
                    _wire_handler.close()
                except Exception:
                    pass
            _wire_handler = handler
            _wire_handler_path = resolved
            if idx > 0 and not _wire_warned_fallback:
                _wire_warned_fallback = True
                print(
                    f"[gs.llm] Directory log '{raw_target}' non scrivibile; "
                    f"uso il fallback '{resolved}'.",
                    file=sys.stderr,
                )
            return handler
        except (PermissionError, OSError):
            continue
        except Exception as exc:
            if not _wire_warned_error:
                _wire_warned_error = True
                print(f"[gs.llm] Errore apertura wire log '{cand}': {exc}", file=sys.stderr)
            return None

    if not _wire_warned_error:
        _wire_warned_error = True
        print(
            f"[gs.llm] Impossibile scrivere il wire log JSONL né in '{raw_target}' "
            f"né in '{FALLBACK_WIRE_LOG_FILE}'.",
            file=sys.stderr,
        )
    return None


def _write_wire_jsonl_record(record: dict[str, Any], log_path: Path | None = None) -> None:
    """Scrive una riga JSONL wire-level in modo thread-safe senza propagare eccezioni."""
    if not is_wire_logging_enabled():
        return
    line = json.dumps(_sanitize_wire_value(record), ensure_ascii=False, default=str)
    with _wire_lock:
        handler = _get_or_create_wire_handler(log_path)
        if handler is None:
            return
        try:
            log_rec = logging.LogRecord(
                name="gs.llm.wire",
                level=logging.INFO,
                pathname=__file__,
                lineno=0,
                msg=line,
                args=(),
                exc_info=None,
            )
            handler.emit(log_rec)
            handler.flush()
        except Exception:
            pass


def _remove_our_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass


def _build_handlers(dest: str, level: int) -> list[logging.Handler]:
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handlers: list[logging.Handler] = []

    if dest in ("stdout", "both"):
        stdout_handler = logging.StreamHandler(sys.stdout)
        stdout_handler.setLevel(level)
        stdout_handler.setFormatter(formatter)
        setattr(stdout_handler, _HANDLER_MARKER, True)
        handlers.append(stdout_handler)
    elif dest == "stderr":
        stderr_handler = logging.StreamHandler(sys.stderr)
        stderr_handler.setLevel(level)
        stderr_handler.setFormatter(formatter)
        setattr(stderr_handler, _HANDLER_MARKER, True)
        handlers.append(stderr_handler)

    if dest in ("file", "both"):
        log_path = Path(os.getenv("RAG_LLM_LOG_FILE") or DEFAULT_LOG_FILE).expanduser()
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            # Rotazione locale per evitare che un file di log cresca indefinitamente
            # durante sessioni di inferenza prolungate.
            file_handler: logging.Handler = RotatingFileHandler(
                log_path,
                maxBytes=5 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            setattr(file_handler, _HANDLER_MARKER, True)
            handlers.append(file_handler)
        except Exception as exc:
            print(
                f"[gs.llm] Impossibile aprire il file di log '{log_path}' ({exc}); "
                "uso lo standard output.",
                file=sys.stderr,
            )
            if not handlers:
                fallback_handler = logging.StreamHandler(sys.stdout)
                fallback_handler.setLevel(level)
                fallback_handler.setFormatter(formatter)
                setattr(fallback_handler, _HANDLER_MARKER, True)
                handlers.append(fallback_handler)

    return handlers


def configure_llm_logging(force: bool = False) -> logging.Logger:
    """
    Configura (una sola volta) il logger dedicato ``gs.llm``.

    Args:
        force: Ricostruisce gli handler anche se la configurazione è già attiva
               (usato nei test o per applicare a caldo nuove variabili d'ambiente).

    Returns:
        Il logger configurato. Se ``RAG_LLM_LOG_DEST=off`` restituisce un logger
        silenzioso, così le chiamate di inferenza non producono output aggiuntivo.
    """
    global _configured

    logger = logging.getLogger(LOGGER_NAME)
    with _configure_lock:
        if _configured and not force:
            return logger

        _remove_our_handlers(logger)
        level = _resolve_level()
        dest = _resolve_destination()

        logger.setLevel(level)
        # Evita la duplicazione sul root logger (es. uvicorn) quando si logga su stdout.
        logger.propagate = False

        if dest == "off":
            logger.disabled = True
            null_handler = logging.NullHandler()
            setattr(null_handler, _HANDLER_MARKER, True)
            logger.addHandler(null_handler)
            _configured = True
            return logger

        logger.disabled = False
        handlers = _build_handlers(dest, level)
        if not handlers:
            logger.disabled = True
            null_handler = logging.NullHandler()
            setattr(null_handler, _HANDLER_MARKER, True)
            logger.addHandler(null_handler)
        else:
            for handler in handlers:
                logger.addHandler(handler)

        _configured = True

    if not logger.disabled:
        logger.info(
            "LLM call logging enabled | dest=%s | level=%s | headers=%s | prompts=%s",
            dest,
            logging.getLevelName(level),
            _resolve_header_mode(),
            _env_bool("RAG_LLM_LOG_PROMPTS", default=False),
        )
    return logger


def _safe_headers(source: Any, mode: str | None = None) -> dict[str, str]:
    """Estrae gli header HTTP da ``httpx.Headers``/dict, escludendo i segreti."""
    if not source or mode == "none":
        return {}

    mode = mode or _resolve_header_mode()
    try:
        items = source.items() if hasattr(source, "items") else dict(source).items()
    except Exception:
        return {}

    selected: dict[str, str] = {}
    for raw_key, raw_value in items:
        key = str(raw_key).lower()
        if any(fragment in key for fragment in _SENSITIVE_HEADER_FRAGMENTS):
            continue
        if mode == "safe" and not key.startswith(_INTERESTING_HEADER_PREFIXES):
            continue
        try:
            value = str(raw_value)
        except Exception:
            continue
        selected[key] = value[:200]
    return selected


def _elapsed_seconds(start_time: Any, end_time: Any) -> float | None:
    if isinstance(start_time, datetime) and isinstance(end_time, datetime):
        return max(0.0, (end_time - start_time).total_seconds())
    return None


def _truncate(value: Any, limit: int = 800) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else f"{text[:limit]}…"


def _messages_preview(messages: Any, limit: int = 240) -> str:
    if not messages:
        return ""
    try:
        last = messages[-1]
    except Exception:
        return ""
    content = last.get("content") if isinstance(last, dict) else getattr(last, "content", None)
    if not isinstance(content, str):
        content = str(content or "")
    return _truncate(content, limit=limit)


def _infer_provider(model: str | None) -> str:
    if not model or "/" not in model:
        return "unknown"
    provider = model.split("/", 1)[0]
    if provider == "huggingface":
        return "huggingface (HF Router)"
    return provider


def _endpoint(model: str | None, api_base: str | None) -> str:
    if api_base:
        return api_base
    if not model:
        return "default"
    if model.startswith("huggingface/"):
        return "https://router.huggingface.co"
    if model.startswith("openai/"):
        return "https://api.openai.com"
    if model.startswith("anthropic/"):
        return "https://api.anthropic.com"
    if model.startswith("gemini/"):
        return "https://generativelanguage.googleapis.com"
    if model.startswith("openrouter/"):
        return "https://openrouter.ai"
    return "default"


def _usage_fields(response_obj: Any) -> dict[str, Any]:
    usage = getattr(response_obj, "usage", None)
    if usage is None and isinstance(response_obj, dict):
        usage = response_obj.get("usage")
    if usage is None:
        return {}
    return {
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def _finish_reason(response_obj: Any) -> str | None:
    choices = getattr(response_obj, "choices", None)
    if choices is None and isinstance(response_obj, dict):
        choices = response_obj.get("choices")
    if not choices:
        return None
    first = choices[0]
    return getattr(first, "finish_reason", None) if not isinstance(first, dict) else first.get("finish_reason")


class HuggingFaceCallLogger:
    """
    Callback LiteLLM che registra inizio, esito e latenza delle chiamate remote.

    Implementa volutamente solo gli hook sincroni: LiteLLM esegue i callback
    sincroni anche per le richieste asincrone, evitando righe duplicate.
    """

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(LOGGER_NAME)

    def log_pre_api_call(self, model: Any, messages: Any, kwargs: dict[str, Any]) -> None:
        try:
            params = kwargs.get("litellm_params") or {}
            req_model = str(model or kwargs.get("model") or "")
            provider = str(params.get("custom_llm_provider") or _infer_provider(req_model))
            endpoint = _endpoint(req_model, params.get("api_base"))
            request_id = (
                kwargs.get("litellm_call_id")
                or params.get("litellm_call_id")
                or kwargs.get("id")
            )
            fields: list[str] = [
                f"model={_truncate(req_model, 120)}",
                f"provider={_truncate(provider, 80)}",
                f"endpoint={_truncate(endpoint, 160)}",
            ]
            if request_id:
                fields.append(f"request_id={request_id}")
            if params.get("timeout") is not None:
                fields.append(f"timeout={params['timeout']}")
            if kwargs.get("num_retries") is not None:
                fields.append(f"max_retries={kwargs['num_retries']}")
            if kwargs.get("stream") or params.get("stream"):
                fields.append("stream=true")
            if kwargs.get("temperature") is not None:
                fields.append(f"temperature={kwargs['temperature']}")
            if kwargs.get("max_tokens") is not None:
                fields.append(f"max_tokens={kwargs['max_tokens']}")
            if _env_bool("RAG_LLM_LOG_PROMPTS", default=False):
                preview = _messages_preview(messages)
                if preview:
                    fields.append(f'prompt_preview="{preview}"')
            self.logger.info("HF/LLM request start | %s", " | ".join(fields))

            if request_id and not self.logger.disabled and is_wire_logging_enabled():
                req_params = {
                    k: kwargs.get(k)
                    for k in ("temperature", "max_tokens", "reasoning_effort", "top_p", "num_retries")
                    if kwargs.get(k) is not None
                }
                if params.get("timeout") is not None:
                    req_params["timeout"] = params.get("timeout")
                if kwargs.get("stream") or params.get("stream"):
                    req_params["stream"] = True
                with _pending_pre_calls_lock:
                    _pending_pre_calls[str(request_id)] = {
                        "requested_model": req_model,
                        "provider": provider,
                        "endpoint": endpoint,
                        "wire_messages": _sanitize_wire_value(messages) if messages is not None else None,
                        "request_params": _sanitize_wire_value(req_params),
                    }
                    if len(_pending_pre_calls) > 512:
                        _pending_pre_calls.popitem(last=False)
        except Exception:
            # Il logging non deve mai interrompere l'inferenza.
            pass

    def log_success_event(
        self,
        kwargs: dict[str, Any],
        response_obj: Any,
        start_time: Any,
        end_time: Any,
    ) -> None:
        try:
            params = kwargs.get("litellm_params") or {}
            hidden = getattr(response_obj, "_hidden_params", None) or {}
            elapsed = _elapsed_seconds(start_time, end_time)
            call_id = kwargs.get("litellm_call_id") or params.get("litellm_call_id")
            provider_req_id = getattr(response_obj, "id", None)
            request_id = provider_req_id or call_id
            fields: list[str] = ["status=200"]
            if elapsed is not None:
                fields.append(f"elapsed={elapsed:.3f}s")
            if request_id:
                fields.append(f"request_id={request_id}")
            model = getattr(response_obj, "model", None) or kwargs.get("model")
            if model:
                fields.append(f"model={_truncate(model, 120)}")
            finish_reason = _finish_reason(response_obj)
            if finish_reason:
                fields.append(f"finish_reason={finish_reason}")
            usage = _usage_fields(response_obj)
            for key in ("input_tokens", "output_tokens", "total_tokens"):
                if usage.get(key) is not None:
                    fields.append(f"{key}={usage[key]}")
            cost = hidden.get("response_cost") if isinstance(hidden, dict) else None
            if cost is not None:
                fields.append(f"cost_usd={cost:.6f}")
            if kwargs.get("cache_hit"):
                fields.append("cache_hit=true")
            headers = _safe_headers(
                kwargs.get("response_headers")
                or (hidden.get("additional_headers") if isinstance(hidden, dict) else getattr(hidden, "additional_headers", None))
                or (hidden.get("headers") if isinstance(hidden, dict) else getattr(hidden, "headers", None))
            )
            if headers:
                fields.append(f"headers={headers}")
            self.logger.info("HF/LLM request success | %s", " | ".join(fields))

            if not self.logger.disabled and is_wire_logging_enabled():
                pre = None
                if call_id:
                    with _pending_pre_calls_lock:
                        pre = _pending_pre_calls.pop(str(call_id), None)
                wire_messages = (
                    (pre or {}).get("wire_messages")
                    if (pre and pre.get("wire_messages") is not None)
                    else _sanitize_wire_value(kwargs.get("messages"))
                )
                msg_list = wire_messages if isinstance(wire_messages, list) else []
                prompt_chars = sum(
                    len(str(m.get("content", ""))) if isinstance(m, dict) else len(str(m))
                    for m in msg_list
                )
                req_model = (pre or {}).get("requested_model") or str(kwargs.get("model") or model or "")
                provider = (pre or {}).get("provider") or str(
                    params.get("custom_llm_provider") or _infer_provider(req_model)
                )
                endpoint = (pre or {}).get("endpoint") or _endpoint(req_model, params.get("api_base"))
                raw_text, reasoning_text = _extract_raw_response_text(response_obj)
                _write_wire_jsonl_record(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "event": "success",
                        "request_id": str(call_id or request_id or ""),
                        "provider_request_id": str(provider_req_id) if provider_req_id else None,
                        "requested_model": req_model,
                        "response_model": str(model) if model else req_model,
                        "provider": provider,
                        "endpoint": endpoint,
                        "status_code": 200,
                        "elapsed_ms": round(elapsed * 1000.0, 2) if elapsed is not None else None,
                        "finish_reason": finish_reason,
                        "usage": usage,
                        "cost_usd": float(cost) if cost is not None else None,
                        "cache_hit": bool(kwargs.get("cache_hit", False)),
                        "request_params": (pre or {}).get("request_params") or {},
                        "response_headers": headers,
                        "wire_messages": wire_messages,
                        "wire_message_count": len(msg_list),
                        "wire_prompt_chars": prompt_chars,
                        "raw_response_text": raw_text,
                        "reasoning_content": reasoning_text,
                        "error_type": None,
                        "error": None,
                    }
                )
        except Exception:
            pass

    def log_failure_event(
        self,
        kwargs: dict[str, Any],
        response_obj: Any,
        start_time: Any,
        end_time: Any,
    ) -> None:
        try:
            exc = kwargs.get("exception") or response_obj
            elapsed = _elapsed_seconds(start_time, end_time)
            exc_resp = getattr(exc, "response", None)
            status_code = (
                getattr(exc, "status_code", None)
                or getattr(exc, "status", None)
                or getattr(exc_resp, "status_code", None)
            )
            fields: list[str] = []
            if status_code is not None:
                fields.append(f"status={status_code}")
            if elapsed is not None:
                fields.append(f"elapsed={elapsed:.3f}s")
            fields.append(f"error_type={type(exc).__name__}")
            error_message = getattr(exc, "message", None) or exc
            fields.append(f'error="{_truncate(error_message)}"')
            params = kwargs.get("litellm_params") or {}
            request_id = kwargs.get("litellm_call_id") or params.get("litellm_call_id")
            if request_id:
                fields.append(f"request_id={request_id}")
            headers = _safe_headers(
                getattr(exc, "headers", None)
                or getattr(exc_resp, "headers", None)
                or kwargs.get("response_headers")
            )
            if headers:
                fields.append(f"headers={headers}")
            self.logger.warning("HF/LLM request failure | %s", " | ".join(fields))

            if not self.logger.disabled and is_wire_logging_enabled():
                pre = None
                if request_id:
                    with _pending_pre_calls_lock:
                        pre = _pending_pre_calls.pop(str(request_id), None)
                wire_messages = (
                    (pre or {}).get("wire_messages")
                    if (pre and pre.get("wire_messages") is not None)
                    else _sanitize_wire_value(kwargs.get("messages"))
                )
                msg_list = wire_messages if isinstance(wire_messages, list) else []
                prompt_chars = sum(
                    len(str(m.get("content", ""))) if isinstance(m, dict) else len(str(m))
                    for m in msg_list
                )
                req_model = (pre or {}).get("requested_model") or str(kwargs.get("model") or "")
                provider = (pre or {}).get("provider") or str(
                    params.get("custom_llm_provider") or _infer_provider(req_model)
                )
                endpoint = (pre or {}).get("endpoint") or _endpoint(req_model, params.get("api_base"))
                _write_wire_jsonl_record(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "event": "failure",
                        "request_id": str(request_id or ""),
                        "provider_request_id": None,
                        "requested_model": req_model,
                        "response_model": None,
                        "provider": provider,
                        "endpoint": endpoint,
                        "status_code": status_code,
                        "elapsed_ms": round(elapsed * 1000.0, 2) if elapsed is not None else None,
                        "finish_reason": None,
                        "usage": {},
                        "cost_usd": None,
                        "cache_hit": False,
                        "request_params": (pre or {}).get("request_params") or {},
                        "response_headers": headers,
                        "wire_messages": wire_messages,
                        "wire_message_count": len(msg_list),
                        "wire_prompt_chars": prompt_chars,
                        "raw_response_text": None,
                        "reasoning_content": None,
                        "error_type": type(exc).__name__,
                        "error": str(error_message),
                    }
                )
        except Exception:
            pass


class DSPyLM15WireLogger(_DSPyBaseCallback):
    """
    Callback DSPy per registrare in `llm_wire_calls.jsonl` le chiamate ai modelli cloud
    di frontiera (`anthropic/`, `openai/`, `gemini/`) eseguite tramite il motore nativo
    `lm15` di DSPy 3.4, che bypassa gli hook di LiteLLM (`HuggingFaceCallLogger`).
    """

    def __init__(
        self,
        logger: logging.Logger | None = None,
        *,
        log_path: Path | None = None,
        usage_tracker: Any = None,
    ) -> None:
        self.logger = logger or configure_llm_logging()
        self.log_path = log_path
        self.usage_tracker = usage_tracker
        self._lock = threading.Lock()
        self._pending: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _match_history_entry(
        instance: Any,
        start_hist_uuid: str | None,
        start_hist_len: int,
        outputs: Any,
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
            for entry in reversed(recent):
                if entry.get("outputs") == out_list:
                    return entry
        if len(recent) == 1:
            return recent[0]
        return None

    def on_lm_start(self, call_id: str, instance: Any, inputs: dict[str, Any]) -> None:
        try:
            if not is_wire_logging_enabled():
                return
            history = getattr(instance, "history", None)
            start_hist_len = len(history) if isinstance(history, list) else 0
            start_hist_uuid = (
                history[-1].get("uuid")
                if isinstance(history, list) and history and isinstance(history[-1], dict)
                else None
            )
            req_model = str(getattr(instance, "model", None) or getattr(instance, "model_id", None) or "")
            raw_inputs = inputs if isinstance(inputs, dict) else {}
            inst_kwargs = getattr(instance, "kwargs", None) or {}
            merged_params: dict[str, Any] = {}
            for src in (inst_kwargs, raw_inputs, raw_inputs.get("kwargs") or {}):
                if isinstance(src, dict):
                    for k in ("temperature", "max_tokens", "max_completion_tokens", "reasoning_effort", "top_p", "timeout", "stream"):
                        if src.get(k) is not None:
                            merged_params[k] = src[k]

            api_base = None
            if isinstance(inst_kwargs, dict):
                api_base = inst_kwargs.get("api_base") or inst_kwargs.get("base_url")

            messages = raw_inputs.get("messages")
            if messages is None and raw_inputs.get("prompt") is not None:
                messages = [{"role": "user", "content": raw_inputs.get("prompt")}]

            with self._lock:
                self._pending[call_id] = {
                    "t0": time.perf_counter(),
                    "instance": instance,
                    "requested_model": req_model,
                    "api_base": api_base,
                    "engine_spec": getattr(instance, "_engine_spec", "auto"),
                    "start_hist_len": start_hist_len,
                    "start_hist_uuid": start_hist_uuid,
                    "start_live_calls": getattr(self.usage_tracker, "live_calls", None)
                    if self.usage_tracker is not None
                    else None,
                    "wire_messages": _sanitize_wire_value(messages) if messages is not None else None,
                    "request_params": _sanitize_wire_value(merged_params),
                }
        except Exception:
            pass

    def on_lm_end(
        self,
        call_id: str,
        outputs: dict[str, Any] | None,
        exception: BaseException | None = None,
    ) -> None:
        try:
            with self._lock:
                pending = self._pending.pop(call_id, None)
            if pending is None or not is_wire_logging_enabled():
                return

            elapsed_ms = round((time.perf_counter() - pending["t0"]) * 1000.0, 2)
            req_model = pending["requested_model"]
            api_base = pending.get("api_base")
            hist_entry = (
                self._match_history_entry(
                    pending["instance"],
                    pending["start_hist_uuid"],
                    pending["start_hist_len"],
                    outputs,
                )
                if exception is None
                else None
            )
            raw_resp = hist_entry.get("response") if hist_entry else None
            if _is_litellm_response(raw_resp):
                # Già registrato da HuggingFaceCallLogger tramite gli hook LiteLLM
                return

            lm15_meta = _extract_lm15_response_meta(raw_resp) if raw_resp is not None else None
            is_cloud_native = (
                pending.get("engine_spec") != "litellm"
                and not api_base
                and req_model.startswith(("anthropic/", "openai/", "gemini/"))
            )
            if lm15_meta is None and not (exception is not None and is_cloud_native):
                return

            provider = _infer_provider(req_model)
            endpoint = _endpoint(req_model, api_base)
            wire_messages = pending.get("wire_messages")
            if wire_messages is None and hist_entry and hist_entry.get("messages") is not None:
                wire_messages = _sanitize_wire_value(hist_entry.get("messages"))
            msg_list = wire_messages if isinstance(wire_messages, list) else []
            prompt_chars = sum(
                len(str(m.get("content", ""))) if isinstance(m, dict) else len(str(m))
                for m in msg_list
            )

            if exception is not None:
                status_code = getattr(exception, "status_code", None) or getattr(exception, "status", None)
                err_msg = getattr(exception, "message", None) or str(exception)
                if not self.logger.disabled:
                    self.logger.warning(
                        'LM15 request failure | model=%s | provider=%s | elapsed=%.3fs | error_type=%s | error="%s"',
                        _truncate(req_model, 120),
                        _truncate(provider, 80),
                        elapsed_ms / 1000.0,
                        type(exception).__name__,
                        _truncate(err_msg, 300),
                    )
                _write_wire_jsonl_record(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "event": "failure",
                        "request_id": str(call_id),
                        "provider_request_id": getattr(exception, "request_id", None),
                        "requested_model": req_model,
                        "response_model": None,
                        "provider": provider,
                        "endpoint": endpoint,
                        "status_code": status_code,
                        "elapsed_ms": elapsed_ms,
                        "finish_reason": None,
                        "stop_reason": None,
                        "stop_details": None,
                        "usage": {},
                        "cost_usd": None,
                        "cache_hit": False,
                        "request_params": pending.get("request_params") or {},
                        "response_headers": _safe_headers(getattr(exception, "headers", None)),
                        "wire_messages": wire_messages,
                        "wire_message_count": len(msg_list),
                        "wire_prompt_chars": prompt_chars,
                        "raw_response_text": None,
                        "reasoning_content": None,
                        "error_type": type(exception).__name__,
                        "error": str(err_msg),
                    },
                    log_path=self.log_path,
                )
                return

            assert lm15_meta is not None
            cache_hit = False
            if self.usage_tracker is not None and pending.get("start_live_calls") is not None:
                cache_hit = getattr(self.usage_tracker, "live_calls", None) == pending["start_live_calls"]
            elif lm15_meta.get("is_tuple_replay"):
                cache_hit = True

            usage = dict(lm15_meta.get("usage") or {})
            if not usage and hist_entry and isinstance(hist_entry.get("usage"), dict):
                hu = hist_entry["usage"]
                in_t = hu.get("prompt_tokens") or hu.get("input_tokens")
                out_t = hu.get("completion_tokens") or hu.get("output_tokens")
                tot_t = hu.get("total_tokens")
                if in_t is not None:
                    usage["input_tokens"] = int(in_t)
                if out_t is not None:
                    usage["output_tokens"] = int(out_t)
                if tot_t is not None:
                    usage["total_tokens"] = int(tot_t)

            cost_usd = 0.0 if cache_hit else (hist_entry.get("cost") if hist_entry else None)
            resp_model = lm15_meta.get("response_model") or (hist_entry.get("response_model") if hist_entry else None) or req_model
            provider_req_id = lm15_meta.get("provider_request_id")
            finish_reason = lm15_meta.get("finish_reason")
            stop_reason = lm15_meta.get("stop_reason")
            stop_details = lm15_meta.get("stop_details")

            if not self.logger.disabled:
                self.logger.info(
                    "LM15 request success | model=%s | provider=%s | request_id=%s | finish_reason=%s | stop_reason=%s | input_tokens=%s | output_tokens=%s | reasoning_tokens=%s | cache_hit=%s",
                    _truncate(resp_model, 120),
                    _truncate(provider, 80),
                    provider_req_id or call_id,
                    finish_reason,
                    stop_reason,
                    usage.get("input_tokens"),
                    usage.get("output_tokens"),
                    usage.get("reasoning_tokens"),
                    str(cache_hit).lower(),
                )
            _write_wire_jsonl_record(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "event": "success",
                    "request_id": str(call_id),
                    "provider_request_id": provider_req_id,
                    "requested_model": req_model,
                    "response_model": str(resp_model),
                    "provider": provider,
                    "endpoint": endpoint,
                    "status_code": 200,
                    "elapsed_ms": elapsed_ms,
                    "finish_reason": finish_reason,
                    "stop_reason": stop_reason,
                    "stop_details": stop_details,
                    "usage": usage,
                    "cost_usd": float(cost_usd) if cost_usd is not None else None,
                    "cache_hit": bool(cache_hit),
                    "request_params": pending.get("request_params") or {},
                    "response_headers": {},
                    "wire_messages": wire_messages,
                    "wire_message_count": len(msg_list),
                    "wire_prompt_chars": prompt_chars,
                    "raw_response_text": lm15_meta.get("raw_response_text"),
                    "reasoning_content": lm15_meta.get("reasoning_content"),
                    "error_type": None,
                    "error": None,
                },
                log_path=self.log_path,
            )
        except Exception:
            pass


def log_llm_skipped_event(model: str, reason: str) -> None:
    """
    Registra sul logger ``gs.llm`` il salto di una chiamata remota (es. quando il
    circuit-breaker di sessione per ``HF_TOKEN`` è già attivo).
    """
    try:
        logger = configure_llm_logging()
        if not logger.disabled:
            logger.warning(
                'HF/LLM request skipped | model=%s | reason="%s"',
                _truncate(model, 120),
                _truncate(reason, 300),
            )
            _write_wire_jsonl_record(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "event": "skipped",
                    "request_id": "",
                    "provider_request_id": None,
                    "requested_model": model,
                    "response_model": None,
                    "provider": _infer_provider(model),
                    "endpoint": _endpoint(model, None),
                    "status_code": None,
                    "elapsed_ms": None,
                    "finish_reason": None,
                    "usage": {},
                    "cost_usd": None,
                    "cache_hit": False,
                    "request_params": {},
                    "response_headers": {},
                    "wire_messages": None,
                    "wire_message_count": 0,
                    "wire_prompt_chars": 0,
                    "raw_response_text": None,
                    "reasoning_content": None,
                    "error_type": "Skipped",
                    "error": reason,
                }
            )
    except Exception:
        pass


def log_llm_fallback_event(primary_model: str, target_model: str, reason: str) -> None:
    """
    Registra sul logger ``gs.llm`` l'attivazione di un fallback (verso Ollama o
    verso il motore neuro-lessicale locale BERT+RAG) a seguito del fallimento del
    provider LLM remoto primario.
    """
    try:
        logger = configure_llm_logging()
        if not logger.disabled:
            logger.warning(
                'HF/LLM fallback activated | primary=%s | target=%s | reason="%s"',
                _truncate(primary_model, 120),
                _truncate(target_model, 120),
                _truncate(reason, 300),
            )
            _write_wire_jsonl_record(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "event": "fallback",
                    "request_id": "",
                    "provider_request_id": None,
                    "requested_model": primary_model,
                    "response_model": target_model,
                    "provider": _infer_provider(primary_model),
                    "endpoint": _endpoint(primary_model, None),
                    "status_code": None,
                    "elapsed_ms": None,
                    "finish_reason": None,
                    "usage": {},
                    "cost_usd": None,
                    "cache_hit": False,
                    "request_params": {},
                    "response_headers": {},
                    "wire_messages": None,
                    "wire_message_count": 0,
                    "wire_prompt_chars": 0,
                    "raw_response_text": None,
                    "reasoning_content": None,
                    "error_type": "FallbackActivated",
                    "error": reason,
                }
            )
    except Exception:
        pass


def _build_litellm_callback(logger: logging.Logger) -> "HuggingFaceCallLogger":
    """
    Crea l'istanza del callback ereditando anche da ``litellm.CustomLogger``.

    LiteLLM dispaccia gli hook solo per le istanze di ``CustomLogger``: la
    sottoclasse viene creata qui (e non a livello di modulo) per non importare
    LiteLLM quando il logging è disabilitato o si usa solo un motore locale.
    """
    from litellm.integrations.custom_logger import CustomLogger

    class _LiteLLMHuggingFaceCallLogger(HuggingFaceCallLogger, CustomLogger):
        pass

    return _LiteLLMHuggingFaceCallLogger(logger)


def install_llm_call_logging(force: bool = False) -> bool:
    """
    Configura il logger e registra il callback LiteLLM una sola volta.

    Returns:
        True se il callback è stato registrato (o era già presente), False se
        il logging è disabilitato o LiteLLM non è installato.
    """
    global _callback_installed

    # Silenzia il warning ripetitivo su `max_retries` anche se il logging strutturato è su "off".
    _install_litellm_warning_filters()

    if _resolve_destination() == "off" and not force:
        return False

    logger = configure_llm_logging(force=force)
    if logger.disabled:
        return False

    with _configure_lock:
        if _callback_installed and not force:
            return True
        try:
            import litellm
        except Exception:
            logger.debug("LiteLLM non disponibile: callback di logging non registrato")
            return False

        callbacks = list(getattr(litellm, "callbacks", None) or [])
        if not any(isinstance(callback, HuggingFaceCallLogger) for callback in callbacks):
            callbacks.append(_build_litellm_callback(logger))
        # LiteLLM propaga i callback globali anche su success/failure e, per le
        # chiamate sincrone di DSPy, invoca gli hook sincroni una sola volta.
        litellm.callbacks = callbacks
        _callback_installed = True
    return True


def load_llm_wire_records(
    log_path: Path | None = None,
    *,
    model: str | None = None,
    provider: str | None = None,
    request_id: str | None = None,
    event: str | None = None,
    last: int | None = 20,
    include_messages: bool = True,
    include_raw_response: bool = True,
    include_system: bool = True,
) -> list[dict[str, Any]]:
    """Carica e filtra le chiamate wire-level registrate nel JSONL."""
    target = log_path or resolve_wire_log_file()
    if not target.exists():
        return []

    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue

            if event and str(rec.get("event") or "").lower() != event.strip().lower():
                continue
            if provider:
                p_needle = provider.strip().lower()
                if p_needle not in str(rec.get("provider") or "").lower():
                    continue
            if request_id:
                r_id = str(rec.get("request_id") or "")
                p_id = str(rec.get("provider_request_id") or "")
                if (
                    r_id != request_id
                    and not r_id.startswith(request_id)
                    and p_id != request_id
                    and not p_id.startswith(request_id)
                ):
                    continue
            if model:
                m_needle = model.strip().lower()
                m_hay = f"{rec.get('requested_model', '')} {rec.get('response_model', '')}".lower()
                if m_needle not in m_hay:
                    continue

            filtered = dict(rec)
            if not include_messages:
                filtered.pop("wire_messages", None)
            elif not include_system and isinstance(filtered.get("wire_messages"), list):
                masked_msgs = []
                for m in filtered["wire_messages"]:
                    if isinstance(m, dict) and str(m.get("role", "")).lower() == "system":
                        content_len = len(str(m.get("content", "")))
                        masked_msgs.append(
                            {**m, "content": f"<system message omitted ({content_len} chars)>"}
                        )
                    else:
                        masked_msgs.append(m)
                filtered["wire_messages"] = masked_msgs

            if not include_raw_response:
                filtered.pop("raw_response_text", None)
                filtered.pop("reasoning_content", None)

            records.append(filtered)

    if last is not None and last > 0:
        return records[-last:]
    return records


def reset_llm_logging_for_tests() -> None:
    """Ripristina lo stato globale del logger (solo per la suite di test)."""
    global _configured, _callback_installed, _wire_handler, _wire_handler_path
    global _wire_warned_fallback, _wire_warned_error

    logger = logging.getLogger(LOGGER_NAME)
    with _configure_lock:
        _remove_our_handlers(logger)
        logger.setLevel(logging.NOTSET)
        logger.propagate = True
        logger.disabled = False
        _configured = False
        _callback_installed = False

    with _wire_lock:
        if _wire_handler is not None:
            try:
                _wire_handler.close()
            except Exception:
                pass
        _wire_handler = None
        _wire_handler_path = None
        _wire_warned_fallback = False
        _wire_warned_error = False

    with _pending_pre_calls_lock:
        _pending_pre_calls.clear()
