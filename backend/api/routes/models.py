from typing import Annotated

from fastapi import APIRouter, Body, Depends, Path
from fastapi.responses import JSONResponse


from backend.api.models import Model, ModelsResponse, RAGModelUpdate
from backend.api.services.model_service import ModelService
from backend.config.settings import get_supported_rag_lms as build_supported_rag_lms

router = APIRouter(prefix="/models", tags=["Models"])


def get_service() -> ModelService:
    return ModelService()


@router.get(
    "/rag/supported-lms",
    summary="Lista dei modelli LLM supportati e verificati per il sistema DSPy RAG",
    responses={
        200: {
            "description": "Catalogo dei modelli LLM per Hugging Face Router, Ollama locale ed eventuali provider cloud opt-in",
        }
    },
)
async def get_supported_rag_lms():
    """
    Restituisce l'elenco dei modelli LLM verificati e compatibili per il sistema DSPy RAG,
    inclusi modelli da Hugging Face Inference Providers (Qwen 72B, Llama 3.3/3.1, Gemma 3/4, DeepSeek),
    runtime Ollama locali ed eventuali modelli cloud di frontiera configurati server-side nel `.env`.
    """
    return JSONResponse(status_code=200, content={"models": build_supported_rag_lms()})


@router.get(
    "/{id}",
    response_model=Model,
    responses={
        200: {
            "description": "ID del modello",
            "content": {
                "application/json": {
                    "examples": {
                        "NgramModel": {
                            "summary": "Example Ngram Model",
                            "value": {
                                "LM_SCORE": "string",
                                "GAMMA": "float | None",
                                "N": 3,
                                "GLOBAL_MODEL_FILE_ID": "string",
                                "DOMAIN_MODEL_FILE_ID": "string",
                            },
                        },
                        "BERTModel": {
                            "summary": "Example BERT Model",
                            "value": {
                                "CHECKPOINT": "string",
                                "MODEL_FILE_ID": "string",
                            },
                        },
                        "IthacaModel": {
                            "summary": "Example Ithaca Model",
                            "value": {
                                "CHECKPOINT": "CNR-ILC/gs-ithaca-tlg",
                                "TYPE": "Ithaca",
                            },
                        },
                        "RAGModel": {
                            "summary": "Example DSPy RAG Model",
                            "value": {
                                "CHECKPOINT": "Qwen/Qwen2.5-7B-Instruct",
                                "BACKEND": "auto",
                                "TOP_K_PASSAGES": 5,
                                "COMPILED_PROGRAM_PATH": None,
                                "TYPE": "RAG",
                            },
                        },
                    }
                }
            },
        },
        404: {"description": "Model not found"},
        500: {"description": "Internal server error"},
    },
)
async def get_model(
    id: Annotated[str, Path(title="ID", description="ID del modello")],
    service: ModelService = Depends(get_service),
):
    return JSONResponse(status_code=200, content={"model": await service.get_model(id)})


@router.get(
    "",
    response_model=ModelsResponse,
    responses={
        200: {"description": "Lista dei modelli"},
        404: {"description": "Models not found"},
        500: {"description": "Internal server error"},
    },
)
async def get_models(service: ModelService = Depends(get_service)):
    return JSONResponse(
        status_code=200, content={"models": await service.get_all_models()}
    )


@router.post(
    "",
    status_code=201,
    responses={
        201: {
            "description": "Model created successfully",
            "content": {"application/json": {"example": {"ID": "string"}}},
        },
        400: {"description": "Invalid model type"},
        409: {"description": "Model already exists"},
        500: {"description": "Internal server error"},
    },
)
async def create_model(
    model: Annotated[
        Model,
        Body(
            discriminator="TYPE",
            title="Modello",
            description="Modello linguistico da creare",
            openapi_examples={
                "MLE": {
                    "summary": "Esempio creazione modello MLE",
                    "description": "Parametri per la creazione di un modello MLE.",
                    "value": {"LM_SCORE": "MLE", "N": 3, "TYPE": "Ngrams"},
                },
                "Lidstone": {
                    "summary": "Esempio creazione modello Lidstone",
                    "description": "Parametri per la creazione di un modello Lidstone.",
                    "value": {
                        "LM_SCORE": "LIDSTONE",
                        "GAMMA": 0.1,
                        "N": 3,
                        "TYPE": "Ngrams",
                    },
                },
                "BERT": {
                    "summary": "Esempio creazione modello BERT",
                    "description": "Parametri per la creazione di un modello BERT.",
                    "value": {"CHECKPOINT": "CNR-ILC/gs-aristoBERTo", "TYPE": "BERT"},
                },
                "Ithaca": {
                    "summary": "Esempio creazione modello Ithaca",
                    "description": "Parametri per la creazione e memorizzazione su database di un modello Ithaca per l'inferenza.",
                    "value": {"CHECKPOINT": "CNR-ILC/gs-ithaca-tlg", "TYPE": "Ithaca"},
                },
                "RAG_Qwen": {
                    "summary": "Esempio creazione modello DSPy RAG (Qwen)",
                    "description": "Parametri per la creazione di un modello RAG basato su DSPy e Qwen2.5-7B-Instruct.",
                    "value": {
                        "CHECKPOINT": "Qwen/Qwen2.5-7B-Instruct",
                        "BACKEND": "auto",
                        "TOP_K_PASSAGES": 5,
                        "TYPE": "RAG",
                    },
                },
                "RAG_Llama": {
                    "summary": "Esempio creazione modello DSPy RAG (Llama)",
                    "description": "Parametri per la creazione di un modello RAG basato su DSPy e Llama-3.1-8B-Instruct.",
                    "value": {
                        "CHECKPOINT": "meta-llama/Llama-3.1-8B-Instruct",
                        "BACKEND": "auto",
                        "TOP_K_PASSAGES": 5,
                        "TYPE": "RAG",
                    },
                },
            },
        ),
    ],
    service: ModelService = Depends(get_service),
):
    model_id = await service.create_model(model)
    return JSONResponse(status_code=201, content={"ID": model_id})


@router.post("/init/", include_in_schema=False)
@router.post(
    "/init",
    status_code=201,
    responses={
        201: {
            "description": "Models created successfully",
            "content": {"application/json": {"example": {"IDs": ["string"]}}},
        },
        409: {"description": "Model already exists"},
        500: {"description": "Internal server error"},
    },
)
async def create_models(service: ModelService = Depends(get_service)):
    ids = await service.init_models()
    return JSONResponse(status_code=201, content={"IDs": ids})


@router.patch(
    "/{id}",
    response_model=Model,
    summary="Aggiorna selettivamente il programma compilato (.json) di un modello RAG",
    responses={
        200: {"description": "RAG model updated successfully"},
        400: {"description": "Invalid compiled program path or non-RAG model"},
        404: {"description": "Model not found"},
        500: {"description": "Internal server error"},
    },
)
async def update_model_compiled_program(
    id: Annotated[str, Path(title="ID", description="ID del modello RAG")],
    payload: RAGModelUpdate,
    service: ModelService = Depends(get_service),
):
    updated = await service.update_rag_compiled_program(
        model_id=id,
        compiled_program_path=payload.COMPILED_PROGRAM_PATH,
    )
    return JSONResponse(status_code=200, content={"model": updated})


@router.delete(
    "/{id}",
    response_model=Model,
    responses={
        200: {"description": "Model deleted successfully"},
        404: {"description": "Model not found"},
        500: {"description": "Internal server error"},
    },
)
async def delete_model(
    id: Annotated[str, Path(title="ID", description="ID del modello da eliminare")],
    service: ModelService = Depends(get_service),
):
    deleted = await service.delete_model(id)
    return JSONResponse(status_code=200, content={"model": deleted})
