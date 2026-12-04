"""
Test unitari per il logging osservabile delle chiamate LLM remote
(`models/rag/llm_logging.py`).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from models.rag import llm_logging


@pytest.fixture(autouse=True)
def _clean_llm_logging(monkeypatch, tmp_path):
    for name in (
        "RAG_LLM_LOG_DEST",
        "RAG_LLM_LOG_FILE",
        "RAG_LLM_LOG_LEVEL",
        "RAG_LLM_LOG_HEADERS",
        "RAG_LLM_LOG_PROMPTS",
        "RAG_LLM_WIRE_LOG_ENABLED",
        "RAG_LLM_WIRE_LOG_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RAG_LLM_WIRE_LOG_FILE", str(tmp_path / "llm_wire_calls.jsonl"))
    llm_logging.reset_llm_logging_for_tests()
    yield
    llm_logging.reset_llm_logging_for_tests()


def _success_response() -> SimpleNamespace:
    return SimpleNamespace(
        id="req-123",
        model="Qwen/Qwen2.5-72B-Instruct",
        choices=[SimpleNamespace(finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=45, total_tokens=165),
        _hidden_params={"response_cost": 0.001234},
    )


def test_success_call_is_logged_to_file_without_secrets(tmp_path, monkeypatch):
    log_file = tmp_path / "llm_calls.log"
    monkeypatch.setenv("RAG_LLM_LOG_DEST", "file")
    monkeypatch.setenv("RAG_LLM_LOG_FILE", str(log_file))

    logger = llm_logging.configure_llm_logging(force=True)
    callback = llm_logging.HuggingFaceCallLogger(logger)

    start = datetime.now(timezone.utc)
    end = start + timedelta(seconds=1.25)

    callback.log_pre_api_call(
        "huggingface/Qwen/Qwen2.5-72B-Instruct",
        [{"role": "user", "content": "Completa la lacuna nel testo greco"}],
        {
            "litellm_call_id": "call-abc",
            "litellm_params": {"custom_llm_provider": "huggingface", "timeout": 60},
            "temperature": 0.2,
            "max_tokens": 256,
        },
    )
    callback.log_success_event(
        {
            "litellm_call_id": "call-abc",
            "response_headers": {
                "x-inference-provider": "nebius",
                "x-ratelimit-remaining-requests": "99",
                "authorization": "Bearer secret-token",
            },
        },
        _success_response(),
        start,
        end,
    )

    content = log_file.read_text(encoding="utf-8")
    assert "HF/LLM request start" in content
    assert "HF/LLM request success" in content
    assert "status=200" in content
    assert "elapsed=1.250s" in content
    assert "finish_reason=stop" in content
    assert "input_tokens=120" in content
    assert "output_tokens=45" in content
    assert "cost_usd=0.001234" in content
    assert "x-inference-provider" in content
    assert "authorization" not in content
    assert "secret-token" not in content


def test_failure_call_logs_http_status_and_rate_limit_headers(tmp_path, monkeypatch):
    log_file = tmp_path / "llm_calls.log"
    monkeypatch.setenv("RAG_LLM_LOG_DEST", "file")
    monkeypatch.setenv("RAG_LLM_LOG_FILE", str(log_file))

    logger = llm_logging.configure_llm_logging(force=True)
    callback = llm_logging.HuggingFaceCallLogger(logger)

    class FakeHuggingFaceError(Exception):
        status_code = 429
        headers = {
            "retry-after": "2",
            "x-ratelimit-remaining-requests": "0",
            "authorization": "Bearer secret-token",
        }
        message = "Rate limit exceeded for provider"

    start = datetime.now(timezone.utc)
    callback.log_failure_event(
        {"litellm_call_id": "call-err", "exception": FakeHuggingFaceError("rate limited")},
        None,
        start,
        start + timedelta(milliseconds=250),
    )

    content = log_file.read_text(encoding="utf-8")
    assert "HF/LLM request failure" in content
    assert "status=429" in content
    assert "elapsed=0.250s" in content
    assert "error_type=FakeHuggingFaceError" in content
    assert "retry-after" in content
    assert "x-ratelimit-remaining-requests" in content
    assert "authorization" not in content
    assert "secret-token" not in content


def test_header_mode_all_includes_custom_headers_but_never_secrets(tmp_path, monkeypatch):
    log_file = tmp_path / "llm_calls.log"
    monkeypatch.setenv("RAG_LLM_LOG_DEST", "file")
    monkeypatch.setenv("RAG_LLM_LOG_FILE", str(log_file))
    monkeypatch.setenv("RAG_LLM_LOG_HEADERS", "all")

    logger = llm_logging.configure_llm_logging(force=True)
    callback = llm_logging.HuggingFaceCallLogger(logger)
    start = datetime.now(timezone.utc)

    callback.log_success_event(
        {
            "response_headers": {
                "x-custom-debug": "visible",
                "set-cookie": "session=abc",
                "authorization": "Bearer secret-token",
            }
        },
        _success_response(),
        start,
        start + timedelta(seconds=0.1),
    )

    content = log_file.read_text(encoding="utf-8")
    assert "x-custom-debug" in content
    assert "set-cookie" not in content
    assert "authorization" not in content
    assert "secret-token" not in content


def test_off_destination_suppresses_output_and_skips_callback(monkeypatch, capsys):
    monkeypatch.setenv("RAG_LLM_LOG_DEST", "off")
    logger = llm_logging.configure_llm_logging(force=True)
    callback = llm_logging.HuggingFaceCallLogger(logger)
    callback.log_pre_api_call("huggingface/Qwen/test", [], {})

    assert capsys.readouterr().out == ""
    assert logger.disabled is True


def test_install_registers_callback_only_once(monkeypatch):
    import litellm

    monkeypatch.setattr(litellm, "callbacks", list(getattr(litellm, "callbacks", []) or []))

    assert llm_logging.install_llm_call_logging(force=True) is True
    assert llm_logging.install_llm_call_logging() is True

    handlers = [
        callback
        for callback in litellm.callbacks
        if isinstance(callback, llm_logging.HuggingFaceCallLogger)
    ]
    assert len(handlers) == 1
    assert isinstance(logging.getLogger(llm_logging.LOGGER_NAME).handlers[0], logging.StreamHandler)


def test_both_destination_logs_to_stdout_and_file(tmp_path, monkeypatch, capsys):
    log_file = tmp_path / "llm_calls.log"
    monkeypatch.setenv("RAG_LLM_LOG_DEST", "both")
    monkeypatch.setenv("RAG_LLM_LOG_FILE", str(log_file))

    logger = llm_logging.configure_llm_logging(force=True)
    callback = llm_logging.HuggingFaceCallLogger(logger)
    callback.log_pre_api_call("huggingface/Qwen/Qwen2.5-72B-Instruct", [], {})
    llm_logging.log_llm_skipped_event(
        "huggingface/Qwen/Qwen2.5-72B-Instruct",
        "circuit-breaker attivo",
    )
    llm_logging.log_llm_fallback_event(
        "Qwen/Qwen2.5-72B-Instruct",
        "neuro_lexical (CNR-ILC/gs-GreBerta)",
        "permessi HF_TOKEN Inference Providers assenti",
    )

    stdout_out = capsys.readouterr().out
    file_out = log_file.read_text(encoding="utf-8")
    for text in (stdout_out, file_out):
        assert "HF/LLM request start" in text
        assert "HF/LLM request skipped" in text
        assert "HF/LLM fallback activated" in text


def test_hf_max_retries_warning_is_filtered(caplog, monkeypatch):
    monkeypatch.setenv("RAG_LLM_LOG_DEST", "off")
    llm_logging.install_llm_call_logging()

    hf_logger = logging.getLogger("litellm.llms.huggingface.chat.transformation")
    with caplog.at_level(logging.WARNING, logger="litellm.llms.huggingface.chat.transformation"):
        hf_logger.warning("`max_retries` is not supported. It will be ignored.")
        hf_logger.warning("Altro warning reale da non sopprimere.")

    assert "`max_retries` is not supported" not in caplog.text
    assert "Altro warning reale da non sopprimere." in caplog.text


def test_wire_jsonl_captures_exact_messages_raw_response_and_strips_secrets(tmp_path, monkeypatch):
    wire_file = tmp_path / "wire_calls.jsonl"
    monkeypatch.setenv("RAG_LLM_LOG_DEST", "stdout")
    monkeypatch.setenv("RAG_LLM_WIRE_LOG_ENABLED", "true")
    monkeypatch.setenv("RAG_LLM_WIRE_LOG_FILE", str(wire_file))

    logger = llm_logging.configure_llm_logging(force=True)
    callback = llm_logging.HuggingFaceCallLogger(logger)
    start = datetime.now(timezone.utc)
    end = start + timedelta(milliseconds=420)

    wire_msgs = [
        {"role": "system", "content": "System prompt reale inviato all'LLM"},
        {"role": "user", "content": "Frammento greco [...] con vincoli"},
    ]
    callback.log_pre_api_call(
        "openai/gpt-6.2-astra",
        wire_msgs,
        {
            "litellm_call_id": "wire-call-1",
            "litellm_params": {"custom_llm_provider": "openai", "timeout": 120},
            "reasoning_effort": "low",
            "max_tokens": 3072,
            "api_key": "sk-secret-do-not-log",
        },
    )
    resp = SimpleNamespace(
        id="resp-openai-99",
        model="gpt-6.2-astra-2026",
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content='{"philological_reasoning": "Spazio...", "candidates": []}'),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=210, completion_tokens=85, total_tokens=295),
        _hidden_params={"response_cost": 0.0021},
    )
    callback.log_success_event(
        {
            "litellm_call_id": "wire-call-1",
            "response_headers": {"x-request-id": "req-99", "authorization": "Bearer secret-abc"},
        },
        resp,
        start,
        end,
    )

    assert wire_file.exists()
    raw_content = wire_file.read_text(encoding="utf-8")
    assert "sk-secret-do-not-log" not in raw_content
    assert "secret-abc" not in raw_content

    recs = llm_logging.load_llm_wire_records(log_path=wire_file, last=10)
    assert len(recs) == 1
    rec = recs[0]
    assert rec["event"] == "success"
    assert rec["requested_model"] == "openai/gpt-6.2-astra"
    assert rec["response_model"] == "gpt-6.2-astra-2026"
    assert rec["provider"] == "openai"
    assert rec["request_params"]["reasoning_effort"] == "low"
    assert rec["wire_messages"] == wire_msgs
    assert rec["wire_message_count"] == 2
    assert '"philological_reasoning"' in rec["raw_response_text"]

    # Verifica filtri load_llm_wire_records con include_system=False
    masked = llm_logging.load_llm_wire_records(
        log_path=wire_file,
        provider="openai",
        include_system=False,
        include_raw_response=False,
    )
    assert len(masked) == 1
    assert masked[0]["wire_messages"][0]["content"].startswith("<system message omitted")
    assert "raw_response_text" not in masked[0]


def test_wire_jsonl_fallback_on_permission_error(tmp_path, monkeypatch):
    forbidden_dir = tmp_path / "locked_logs" / "llm_wire_calls.jsonl"
    fallback_file = tmp_path / "fallback_logs" / "llm_wire_calls.jsonl"
    monkeypatch.setenv("RAG_LLM_LOG_DEST", "stdout")
    monkeypatch.setenv("RAG_LLM_WIRE_LOG_FILE", str(forbidden_dir))
    monkeypatch.setattr(llm_logging, "FALLBACK_WIRE_LOG_FILE", fallback_file)

    orig_mkdir = type(forbidden_dir).mkdir

    def _mock_mkdir(self, *args, **kwargs):
        if "locked_logs" in str(self):
            raise PermissionError("Permission denied")
        return orig_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(type(forbidden_dir), "mkdir", _mock_mkdir)

    logger = llm_logging.configure_llm_logging(force=True)
    callback = llm_logging.HuggingFaceCallLogger(logger)
    callback.log_pre_api_call(
        "anthropic/claude-opus-5-5",
        [{"role": "user", "content": "Test fallback path"}],
        {"litellm_call_id": "fb-call-1"},
    )
    callback.log_failure_event(
        {"litellm_call_id": "fb-call-1", "exception": RuntimeError("boom")},
        None,
        datetime.now(timezone.utc),
        datetime.now(timezone.utc),
    )

    assert fallback_file.exists()
    recs = json.loads(fallback_file.read_text(encoding="utf-8").splitlines()[0])
    assert recs["event"] == "failure"
    assert recs["requested_model"] == "anthropic/claude-opus-5-5"


