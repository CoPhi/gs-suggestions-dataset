from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse, RedirectResponse
from typing import Annotated, List, Optional

from backend.api.models import (
    BatchPredictionRequest,
    BatchPredictionsResponse,
    FeedbackCreateRequest,
    FeedbackResponse,
    PredictionCount,
    PredictionRequest,
    PredictionsResponse,
    TextCategoriesResponse,
)
from backend.api.services.suggestions_service import SuggestionsService
from models.rag.categories import list_tlg_categories

router = APIRouter(tags=["Predictions"])


def get_service() -> SuggestionsService:
    return SuggestionsService()


@router.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


@router.get(
    "/predictions/categories",
    response_model=TextCategoriesResponse,
    summary="Restituisce il catalogo delle 75 categorie/generi TLG (<cla>) da canon.xml",
)
async def list_prediction_categories():
    cats = list_tlg_categories()
    return JSONResponse(status_code=200, content={"categories": cats, "total": len(cats)})


@router.get(
    "/predictions",
    response_model=PredictionsResponse,
    responses={
        200: {
            "description": "Predictions",
            "content": {
                "application/json": {"example": {"predictions": {"type": "array"}}}
            },
        },
        204: {"description": "No content"},
        400: {"description": "Invalid request"},
        404: {"description": "Model not found"},
        500: {"description": "Internal server error"},
    },
)
async def get_predictions(
    model_id: Annotated[str, Query(title="ID", description="ID del modello")],
    context: Annotated[
        str,
        Query(
            title="Contesto di generazione",
            description="Deve contenere una lacuna da riempire, indicata tramite `[...]`",
            max_length=512,
        ),
    ],
    num_predictions: Annotated[
        PredictionCount,
        Query(
            title="Numero di predizioni da generare",
            description="Valori consentiti: 1, 5, 10, 20",
        ),
    ],
    num_tokens: Annotated[
        Optional[int],
        Query(
            title="Numero di token",
            description="Solo per modelli di tipo `Ngrams`",
            ge=1,
            le=10,
        ),
    ] = None,
    human_feedback: Annotated[
        Optional[str],
        Query(
            title="Indicazioni filologiche (Human-in-the-loop)",
            description="Vincoli o indicazioni libere del filologo (es. dialetto, morfologia, semantica) per raffinare la generazione",
            max_length=512,
        ),
    ] = None,
    rejected_candidates: Annotated[
        Optional[List[str]],
        Query(
            title="Supplementi scartati",
            description="Lista di supplementi già scartati dal filologo da escludere nella rigenerazione",
        ),
    ] = None,
    use_rag: Annotated[
        Optional[bool],
        Query(
            title="Accosta sistema RAG",
            description="Se True per un modello BERT, attiva a priori il recupero ibrido delle informazioni dai corpora (modalità neuro-lessicale BERT + RAG)",
        ),
    ] = None,
    session_id: Annotated[
        Optional[str],
        Query(
            title="ID sessione filologo",
            description="Identificativo di sessione opzionale per correlare turni multi-modello, raffinamenti HITL e feedback nei log di debug",
            max_length=128,
        ),
    ] = None,
    text_categories: Annotated[
        Optional[List[str]],
        Query(
            title="Categorie testuali TLG (<cla>)",
            description="Uno o più codici di genere letterario TLG (es. 'phil.', 'epic.', 'rhet.') da canon.xml per condizionare il prompt DSPy",
        ),
    ] = None,
    service: SuggestionsService = Depends(get_service),
):
    # Mantiene la chiamata compatibile con eventuali mock/spy nei test che non espongono
    # i parametri opzionali HITL/RAG quando non vengono passati nella query HTTP.
    extra_kwargs = {}
    if human_feedback is not None:
        extra_kwargs["human_feedback"] = human_feedback
    if rejected_candidates is not None:
        extra_kwargs["rejected_candidates"] = rejected_candidates
    if use_rag is not None:
        extra_kwargs["use_rag"] = use_rag
    if session_id is not None and session_id.strip():
        extra_kwargs["session_id"] = session_id.strip()
    if text_categories is not None:
        extra_kwargs["text_categories"] = text_categories

    predictions = await service.get_predictions(
        model_id=model_id,
        context=context,
        num_tokens=num_tokens,
        num_predictions=num_predictions,
        **extra_kwargs,
    )
    return JSONResponse(status_code=200, content={"predictions": predictions})


@router.get(
    "/predictions/batch",
    response_model=BatchPredictionsResponse,
    summary="Esegue in parallelo l'inferenza su più modelli sincronizzando le risposte su una barriera",
)
async def get_batch_predictions(
    model_ids: Annotated[
        List[str],
        Query(
            title="ID dei modelli",
            description="Elenco degli ID dei modelli da consultare simultaneamente",
        ),
    ],
    context: Annotated[
        str,
        Query(
            title="Contesto di generazione",
            description="Deve contenere una lacuna da riempire, indicata tramite `[...]`",
            max_length=512,
        ),
    ],
    num_predictions: Annotated[
        PredictionCount,
        Query(
            title="Numero di predizioni da generare",
            description="Valori consentiti: 1, 5, 10, 20",
        ),
    ],
    num_tokens: Annotated[
        Optional[int],
        Query(
            title="Numero di token",
            description="Solo per modelli di tipo `Ngrams`",
            ge=1,
            le=10,
        ),
    ] = None,
    human_feedback: Annotated[
        Optional[str],
        Query(
            title="Indicazioni filologiche (Human-in-the-loop)",
            max_length=512,
        ),
    ] = None,
    rejected_candidates: Annotated[
        Optional[List[str]],
        Query(
            title="Supplementi scartati",
        ),
    ] = None,
    use_rag: Annotated[
        Optional[bool],
        Query(
            title="Accosta sistema RAG",
            description="Se True per i modelli BERT selezionati, attiva il recupero informazioni neuro-lessicale (BERT + RAG)",
        ),
    ] = None,
    session_id: Annotated[
        Optional[str],
        Query(
            title="ID sessione filologo",
            description="Identificativo di sessione opzionale per correlare tutti i modelli consultati nel confronto parallelo",
            max_length=128,
        ),
    ] = None,
    text_categories: Annotated[
        Optional[List[str]],
        Query(
            title="Categorie testuali TLG (<cla>)",
            description="Uno o più codici di genere letterario TLG (es. 'phil.', 'epic.', 'rhet.') da canon.xml per condizionare il prompt DSPy",
        ),
    ] = None,
    service: SuggestionsService = Depends(get_service),
):
    batch_kwargs: dict = {}
    if session_id is not None and session_id.strip():
        batch_kwargs["session_id"] = session_id.strip()
    if text_categories is not None:
        batch_kwargs["text_categories"] = text_categories

    results = await service.get_batch_predictions(
        model_ids=model_ids,
        context=context,
        num_tokens=num_tokens,
        num_predictions=num_predictions,
        human_feedback=human_feedback,
        rejected_candidates=rejected_candidates,
        use_rag=bool(use_rag),
        **batch_kwargs,
    )
    return JSONResponse(status_code=200, content={"results": results})


@router.post(
    "/predictions",
    response_model=PredictionsResponse,
    summary="Genera predizioni accettando esempi few-shot manuali (`demos`) nel body JSON",
)
async def post_predictions(
    payload: PredictionRequest,
    service: SuggestionsService = Depends(get_service),
):
    extra_kwargs: dict = {}
    if payload.human_feedback is not None:
        extra_kwargs["human_feedback"] = payload.human_feedback
    if payload.rejected_candidates is not None:
        extra_kwargs["rejected_candidates"] = payload.rejected_candidates
    if payload.use_rag is not None:
        extra_kwargs["use_rag"] = payload.use_rag
    if payload.session_id is not None and payload.session_id.strip():
        extra_kwargs["session_id"] = payload.session_id.strip()
    if payload.text_categories is not None:
        extra_kwargs["text_categories"] = payload.text_categories
    if payload.demos:
        extra_kwargs["demos"] = [d.model_dump(exclude_none=True) for d in payload.demos]

    predictions = await service.get_predictions(
        model_id=payload.model_id,
        context=payload.context,
        num_tokens=payload.num_tokens,
        num_predictions=payload.num_predictions,
        **extra_kwargs,
    )
    return JSONResponse(status_code=200, content={"predictions": predictions})


@router.post(
    "/predictions/batch",
    response_model=BatchPredictionsResponse,
    summary="Esegue in parallelo l'inferenza su più modelli accettando esempi few-shot manuali (`demos`)",
)
async def post_batch_predictions(
    payload: BatchPredictionRequest,
    service: SuggestionsService = Depends(get_service),
):
    batch_kwargs: dict = {}
    if payload.session_id is not None and payload.session_id.strip():
        batch_kwargs["session_id"] = payload.session_id.strip()
    if payload.text_categories is not None:
        batch_kwargs["text_categories"] = payload.text_categories
    if payload.demos:
        batch_kwargs["demos"] = [d.model_dump(exclude_none=True) for d in payload.demos]

    results = await service.get_batch_predictions(
        model_ids=payload.model_ids,
        context=payload.context,
        num_tokens=payload.num_tokens,
        num_predictions=payload.num_predictions,
        human_feedback=payload.human_feedback,
        rejected_candidates=payload.rejected_candidates,
        use_rag=bool(payload.use_rag),
        **batch_kwargs,
    )
    return JSONResponse(status_code=200, content={"results": results})


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    status_code=201,
    summary="Registra la validazione o lo scarto di un supplemento da parte del filologo (HITL Fase 1)",
)
async def create_feedback(
    payload: FeedbackCreateRequest,
    service: SuggestionsService = Depends(get_service),
):
    result = await service.save_feedback(payload)
    return JSONResponse(status_code=201, content=result)


@router.get(
    "/feedback",
    summary="Recupera i feedback filologici registrati",
)
async def list_feedback(
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    is_accepted: Annotated[Optional[bool], Query()] = None,
    service: SuggestionsService = Depends(get_service),
):
    items = await service.get_feedback_list(limit=limit, is_accepted=is_accepted)
    return JSONResponse(status_code=200, content={"feedback": items})
