"""
Test FastAPI per gli endpoint di ispezione log (`/logs/*`) e per i campi di audit
nelle risposte `/predictions` e `/predictions/batch`.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from bson import ObjectId
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.api.models import ModelType
from backend.api.routes.predictions import get_service
from backend.api.services.suggestions_service import SuggestionsService
from models.rag import conversation_logging, llm_logging


def test_logs_endpoints_status_wire_calls_and_conversations(tmp_path: Path, monkeypatch):
    wire_file = tmp_path / "llm_wire_calls.jsonl"
    conv_file = tmp_path / "dspy_conversations.jsonl"

    wire_records = [
        {
            "timestamp": "2026-12-04T18:00:00+00:00",
            "event": "success",
            "request_id": "req-001",
            "provider_request_id": "chatcmpl-001",
            "requested_model": "openai/gpt-6.2-astra",
            "response_model": "gpt-6.2-astra",
            "provider": "openai",
            "status_code": 200,
            "wire_messages": [
                {"role": "system", "content": "Sei un papirologo"},
                {"role": "user", "content": "Frammento [...]"},
            ],
            "raw_response_text": '{"philological_reasoning": "Spazio..."}',
        },
        {
            "timestamp": "2026-12-04T18:01:00+00:00",
            "event": "success",
            "request_id": "req-002",
            "provider_request_id": "msg-002",
            "requested_model": "anthropic/claude-opus-5-5",
            "response_model": "claude-opus-5-5",
            "provider": "anthropic",
            "status_code": 200,
            "wire_messages": [
                {"role": "system", "content": "Sei un papirologo"},
                {"role": "user", "content": "Secondo frammento [...]"},
            ],
            "raw_response_text": '{"philological_reasoning": "Vincoli..."}',
        },
    ]
    wire_file.write_text(
        "\n".join(json.dumps(r) for r in wire_records) + "\n",
        encoding="utf-8",
    )

    conv_records = [
        {
            "timestamp": "2026-12-04T18:01:00+00:00",
            "trace_id": "trace-abc-123",
            "session_id": "sess-phi-01",
            "checkpoint": "anthropic/claude-opus-5-5",
            "effective_model": "anthropic/claude-opus-5-5",
            "effective_backend": "cloud_api",
            "status": "ok",
            "llm_calls": [
                {
                    "call_index": 1,
                    "messages": [
                        {"role": "system", "content": "System DSPy"},
                        {"role": "user", "content": "User DSPy"},
                    ],
                }
            ],
        }
    ]
    conv_file.write_text(
        "\n".join(json.dumps(r) for r in conv_records) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("RAG_LLM_WIRE_LOG_FILE", str(wire_file))
    monkeypatch.setenv("RAG_CONVERSATION_LOG_FILE", str(conv_file))
    monkeypatch.setenv("RAG_CONVERSATION_LOG_ENABLED", "true")
    llm_logging.reset_llm_logging_for_tests()
    conversation_logging.reset_conversation_logging_for_tests()

    client = TestClient(app)

    resp_status = client.get("/logs/status")
    assert resp_status.status_code == 200
    st = resp_status.json()
    assert st["llm_wire_logging"]["records_count"] == 2
    assert st["dspy_conversation_logging"]["records_count"] == 1
    assert st["dspy_conversation_logging"]["enabled"] is True

    # Elenco wire calls (ordine decrescente per timestamp, filtrato per provider e include_system=false)
    resp_wire = client.get(
        "/logs/llm-calls",
        params={"provider": "anthropic", "include_system": "false"},
    )
    assert resp_wire.status_code == 200
    body_wire = resp_wire.json()
    assert body_wire["total"] == 1
    assert body_wire["records"][0]["request_id"] == "req-002"
    assert body_wire["records"][0]["wire_messages"][0]["content"].startswith("<system message omitted")

    # Lookup singolo per request_id e 404 per inesistente
    resp_single = client.get("/logs/llm-calls/req-001")
    assert resp_single.status_code == 200
    assert resp_single.json()["response_model"] == "gpt-6.2-astra"
    assert client.get("/logs/llm-calls/nonexistent").status_code == 404

    # Elenco conversazioni DSPy e lookup per trace_id
    resp_conv = client.get(
        "/logs/conversations",
        params={"session_id": "sess-phi-01", "include_system": "false"},
    )
    assert resp_conv.status_code == 200
    conv_body = resp_conv.json()
    assert conv_body["total"] == 1
    assert conv_body["records"][0]["trace_id"] == "trace-abc-123"
    assert conv_body["records"][0]["llm_calls"][0]["messages"][0]["content"].startswith(
        "<system message omitted"
    )

    resp_conv_single = client.get("/logs/conversations/trace-abc-123")
    assert resp_conv_single.status_code == 200
    assert resp_conv_single.json()["effective_model"] == "anthropic/claude-opus-5-5"
    assert client.get("/logs/conversations/missing-trace").status_code == 404


def test_predictions_and_batch_expose_audit_metadata_fields():
    model_oid = ObjectId()
    mock_collection = MagicMock()
    mock_collection.find_one = AsyncMock(
        return_value={
            "_id": model_oid,
            "CHECKPOINT": "anthropic/claude-opus-5-5",
            "BACKEND": "cloud_api",
            "TOP_K_PASSAGES": 5,
            "TYPE": ModelType.RAG,
        }
    )
    service = SuggestionsService(db_collection=mock_collection, gridfs=MagicMock())
    app.dependency_overrides[get_service] = lambda: service

    fake_rag_out = (
        [("με", 0.92)],
        {
            "philological_reasoning": "Spazio: due lettere...",
            "retrieved_passages": ["[Corpus: tlg] πλημμελῶν"],
            "all_retrieved_passages": ["[Corpus: tlg] πλημμελῶν"],
            "candidate_attestations": {},
            "candidate_rationales": {"με": "Ricostruisce πλημμελῶν (2 lettere)."},
            "tlg_attestations": {"με": {"tlg_attested": True, "reconstructed_word": "πλημμελῶν"}},
            "effective_model": "anthropic/claude-opus-5-5",
            "effective_backend": "cloud_api",
            "fallback_triggered": False,
            "trace_id": "trace-xyz-789",
        },
    )

    try:
        client = TestClient(app)
        with patch("models.rag.inference.fill_mask_rag", return_value=fake_rag_out):
            resp = client.get(
                "/predictions",
                params={
                    "model_id": str(model_oid),
                    "context": "εἰ μόνοϲ ὁ πλημ[..]λῶν λαλεῖν",
                    "num_predictions": 5,
                },
            )
            assert resp.status_code == 200
            preds = resp.json()["predictions"]
            assert preds[0]["effective_model"] == "anthropic/claude-opus-5-5"
            assert preds[0]["effective_backend"] == "cloud_api"
            assert preds[0]["fallback_triggered"] is False
            assert preds[0]["trace_id"] == "trace-xyz-789"

            resp_batch = client.get(
                "/predictions/batch",
                params={
                    "model_ids": str(model_oid),
                    "context": "εἰ μόνοϲ ὁ πλημ[..]λῶν λαλεῖν",
                    "num_predictions": 5,
                },
            )
            assert resp_batch.status_code == 200
            item = resp_batch.json()["results"][0]
            assert item["effective_model"] == "anthropic/claude-opus-5-5"
            assert item["effective_backend"] == "cloud_api"
            assert item["fallback_triggered"] is False
    finally:
        app.dependency_overrides.clear()
