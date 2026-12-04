from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse

from models.rag.conversation_logging import (
    is_conversation_logging_enabled,
    load_conversation_records,
    resolve_conversation_log_file,
)
from models.rag.llm_logging import (
    is_wire_logging_enabled,
    load_llm_wire_records,
    resolve_wire_log_file,
)

router = APIRouter(prefix="/logs", tags=["Logs"])


@router.get(
    "/status",
    summary="Stato e percorsi dei log wire-level LLM e delle conversazioni DSPy",
)
async def get_logs_status():
    wire_path = resolve_wire_log_file()
    conv_path = resolve_conversation_log_file()
    wire_count = (
        len(load_llm_wire_records(log_path=wire_path, last=None, include_messages=False, include_raw_response=False))
        if wire_path.exists()
        else 0
    )
    conv_count = (
        len(load_conversation_records(log_path=conv_path, last=None))
        if conv_path.exists()
        else 0
    )
    return JSONResponse(
        status_code=200,
        content={
            "llm_wire_logging": {
                "enabled": is_wire_logging_enabled(),
                "file": str(wire_path),
                "exists": wire_path.exists(),
                "records_count": wire_count,
            },
            "dspy_conversation_logging": {
                "enabled": is_conversation_logging_enabled(),
                "file": str(conv_path),
                "exists": conv_path.exists(),
                "records_count": conv_count,
            },
        },
    )


@router.get(
    "/llm-calls",
    summary="Ispeziona le chiamate wire-level inviate agli LLM (prompt reali e risposte grezze)",
)
async def list_llm_wire_calls(
    limit: int = Query(20, ge=1, le=200, description="Numero massimo di record recenti da restituire"),
    model: Optional[str] = Query(None, description="Filtra per sottostringa su requested_model o response_model"),
    provider: Optional[str] = Query(None, description="Filtra per provider (openai, anthropic, huggingface, ...)"),
    event: Optional[str] = Query(None, description="Filtra per tipo evento (success, failure, skipped, fallback)"),
    request_id: Optional[str] = Query(None, description="Filtra per request_id o provider_request_id"),
    include_messages: bool = Query(True, description="Include i messaggi effettivi inviati al provider"),
    include_raw_response: bool = Query(True, description="Include il testo grezzo restituito dal modello"),
    include_system: bool = Query(True, description="Include il contenuto integrale del messaggio SYSTEM"),
):
    log_path = resolve_wire_log_file()
    records = load_llm_wire_records(
        log_path=log_path,
        model=model,
        provider=provider,
        request_id=request_id,
        event=event,
        last=limit,
        include_messages=include_messages,
        include_raw_response=include_raw_response,
        include_system=include_system,
    )
    # Restituisce dal più recente al più vecchio per comodità di debug immediato
    records_desc = list(reversed(records))
    return JSONResponse(
        status_code=200,
        content={
            "log_file": str(log_path),
            "total": len(records_desc),
            "records": records_desc,
        },
    )


@router.get(
    "/llm-calls/{request_id}",
    summary="Restituisce il dettaglio completo wire-level di una singola chiamata LLM",
)
async def get_llm_wire_call(
    request_id: str,
    include_system: bool = Query(True, description="Include il contenuto integrale del messaggio SYSTEM"),
):
    log_path = resolve_wire_log_file()
    records = load_llm_wire_records(
        log_path=log_path,
        request_id=request_id,
        last=None,
        include_messages=True,
        include_raw_response=True,
        include_system=include_system,
    )
    if not records:
        raise HTTPException(status_code=404, detail=f"LLM call '{request_id}' not found")
    return JSONResponse(status_code=200, content=records[-1])


@router.get(
    "/conversations",
    summary="Ispeziona le tracce JSONL complete delle conversazioni DSPy <-> LLM",
)
async def list_dspy_conversations(
    limit: int = Query(20, ge=1, le=200, description="Numero massimo di tracce recenti da restituire"),
    session_id: Optional[str] = Query(None, description="Filtra per session_id (match esatto o prefisso)"),
    trace_id: Optional[str] = Query(None, description="Filtra per trace_id (match esatto o prefisso)"),
    model: Optional[str] = Query(None, description="Filtra per sottostringa su checkpoint o effective_model"),
    include_messages: bool = Query(True, description="Include i messaggi completi per ogni chiamata LLM"),
    include_system: bool = Query(True, description="Include il messaggio SYSTEM integrale"),
):
    log_path = resolve_conversation_log_file()
    records = load_conversation_records(
        log_path=log_path,
        session_id=session_id,
        trace_id=trace_id,
        model=model,
        last=limit,
    )
    processed: list[dict] = []
    for rec in reversed(records):
        item = dict(rec)
        if not include_messages or not include_system:
            calls = []
            for call in item.get("llm_calls") or []:
                c_copy = dict(call)
                if not include_messages:
                    c_copy.pop("messages", None)
                    c_copy.pop("prompt", None)
                elif not include_system and isinstance(c_copy.get("messages"), list):
                    c_copy["messages"] = [
                        (
                            {**m, "content": f"<system message omitted ({len(str(m.get('content', '')))} chars)>"}
                            if isinstance(m, dict) and str(m.get("role", "")).lower() == "system"
                            else m
                        )
                        for m in c_copy["messages"]
                    ]
                calls.append(c_copy)
            item["llm_calls"] = calls
        processed.append(item)

    return JSONResponse(
        status_code=200,
        content={
            "log_file": str(log_path),
            "total": len(processed),
            "records": processed,
        },
    )


@router.get(
    "/conversations/{trace_id}",
    summary="Restituisce il dettaglio completo di una singola traccia conversazionale DSPy",
)
async def get_dspy_conversation(trace_id: str):
    log_path = resolve_conversation_log_file()
    records = load_conversation_records(
        log_path=log_path,
        trace_id=trace_id,
        last=None,
    )
    if not records:
        raise HTTPException(status_code=404, detail=f"Conversation trace '{trace_id}' not found")
    return JSONResponse(status_code=200, content=records[-1])
