import json
import logging
import pickle
import zlib
import asyncio
from functools import partial
from pathlib import Path
from typing import Any
from uuid import uuid4

from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from backend.api.database import collection, fs
from backend.api.exceptions import (
    ModelAlreadyExistsError,
    ModelNotFoundError,
    DatasetNotFoundError,
)
from backend.api.models import BERTModel, NgramModel, Model, IthacaModel, RAGModel
from backend.config.settings import (
    BERT_CHECKPOINTS,
    DATA_PATH,
    GAMMA,
    ITHACA_CHECKPOINTS,
    LM_TYPES,
    N,
    RAG_CHECKPOINTS,
    RAG_COMPILED_PROGRAMS,
    RAG_DEFAULT_BACKEND,
    RAG_TOP_K_PASSAGES,
    get_compact_ngram_checkpoint_path,
    get_ngram_checkpoint_path,
)
from backend.core.model_cache import shared_bert_cache
from models.ngrams.train.training import pipeline_train
from models.rag.inference import is_bert_checkpoint, is_local_neuro_lexical_checkpoint
from backend.api.services.suggestions_service import SuggestionsService

logger = logging.getLogger(__name__)


def validate_compiled_program_path(raw_path: str | None) -> str | None:
    """
    Valida il percorso opt-in di un programma DSPy compilato (`.json`).
    Restituisce `None` se vuoto/null, oppure verifica esistenza e JSON valido.
    """
    if raw_path is None:
        return None
    cleaned = str(raw_path).strip()
    if not cleaned:
        return None

    candidate = Path(cleaned)
    if not candidate.is_file():
        raise ValueError(
            f"Programma DSPy compilato non trovato al percorso '{cleaned}'."
        )
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(
            f"Programma DSPy compilato non valido ('{cleaned}'): {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError(
            f"Programma DSPy compilato '{cleaned}' deve contenere un oggetto JSON."
        )
    return cleaned


class ModelService:
    """Service layer per la gestione del ciclo di vita dei modelli linguistici."""

    def __init__(self, db_collection=collection, gridfs=fs) -> None:
        self._collection = db_collection
        self._fs = gridfs

    async def get_model(self, model_id: str) -> dict:
        """Restituisce un singolo modello serializzato oppure solleva ModelNotFoundError."""
        model = await self._serial_model(model_id)
        if not model:
            raise ModelNotFoundError(f"Model '{model_id}' not found")
        return model

    async def get_all_models(self) -> list[dict]:
        """Restituisce tutti i modelli disponibili."""
        models = [model async for model in self._collection.find()]
        return [await self._serial_model(str(m["_id"])) for m in models]

    async def create_model(self, model: Model) -> str:
        """Crea un modello Ngram, BERT, Ithaca o RAG, lo memorizza nel db e restituisce il suo ID."""
        if isinstance(model, NgramModel):
            return await self._create_ngram_model(model)
        if isinstance(model, BERTModel):
            return await self._create_bert_model(model)
        if isinstance(model, IthacaModel):
            return await self._create_ithaca_model(model)
        if isinstance(model, RAGModel):
            return await self._create_rag_model(model)
        raise ValueError("Unsupported model type")

    async def init_models(self) -> list[str]:
        """
        Crea l'insieme di modelli di default definiti nella configurazione.

        L'operazione è idempotente: i modelli già presenti vengono silenziosamente
        ignorati e non causano l'interruzione della procedura.
        """
        ids: list[str] = []
        for lm_score in LM_TYPES:
            try:
                ids.append(
                    await self._create_ngram_model_from_params(lm_score, GAMMA, N)
                )
            except ModelAlreadyExistsError:
                pass  # modello già presente, si prosegue
        for checkpoint in BERT_CHECKPOINTS:
            try:
                ids.append(await self._create_bert_model_from_checkpoint(checkpoint))
            except ModelAlreadyExistsError:
                pass  # modello già presente, si prosegue
        for checkpoint in ITHACA_CHECKPOINTS:
            try:
                ids.append(
                    await self._create_ithaca_model(
                        IthacaModel(CHECKPOINT=checkpoint, TYPE="Ithaca")
                    )
                )
            except ModelAlreadyExistsError:
                pass  # modello già presente, si prosegue
        for checkpoint in RAG_CHECKPOINTS:
            try:
                rag_backend = (
                    "neuro_lexical"
                    if is_local_neuro_lexical_checkpoint(checkpoint)
                    else RAG_DEFAULT_BACKEND
                )
                opt_in_path: str | None = None
                raw_opt_in = RAG_COMPILED_PROGRAMS.get(checkpoint)
                if raw_opt_in and not is_local_neuro_lexical_checkpoint(checkpoint):
                    try:
                        opt_in_path = validate_compiled_program_path(raw_opt_in)
                    except ValueError as exc:
                        # Non blocca il bootstrap di altri modelli se un percorso opt-in da env manca su disco
                        logger.warning(
                            "Percorso opt-in RAG_COMPILED_PROGRAMS ignorato per '%s': %s",
                            checkpoint,
                            exc,
                        )
                ids.append(
                    await self._create_rag_model_from_checkpoint(
                        checkpoint=checkpoint,
                        backend=rag_backend,
                        top_k_passages=RAG_TOP_K_PASSAGES,
                        compiled_program_path=opt_in_path,
                    )
                )
            except ModelAlreadyExistsError:
                pass  # modello già presente, si prosegue
        return ids

    async def delete_model(self, model_id: str) -> dict:
        """Elimina un modello e i file GridFS associati; restituisce il modello eliminato."""
        model = await self._serial_model(model_id)
        if not model:
            raise ModelNotFoundError(f"Model '{model_id}' not found")

        if model["TYPE"] == "Ngrams":
            await self._delete_gridfs_files(model)
        elif model["TYPE"] == "BERT":
            ckpt = model.get("CHECKPOINT")
            if ckpt:
                shared_bert_cache.pop(ckpt)

        await self._collection.delete_one({"_id": ObjectId(model_id)})
        return model

    # Private helpers

    async def _serial_model(self, id: str) -> dict:
        """
        Serializza un documento del database in un dizionario Python,
        convertendo l'ObjectId in stringa, e lo cerca nel db.
        """
        document = await self._collection.find_one({"_id": ObjectId(id)})
        if not document:
            return {}

        document["_id"] = str(document["_id"])
        return document

    async def _save_to_gridfs(self, data: Any, file_id: str | None = None) -> str:
        """Serializza, comprime e salva un oggetto su GridFS; restituisce il filename."""
        compressed = zlib.compress(pickle.dumps(data))
        filename = file_id or str(uuid4())
        await self._fs.upload_from_stream(filename, compressed)
        return filename

    async def _check_duplicate(self, identity_filter: dict) -> None:
        """
        Solleva ModelAlreadyExistsError se esiste già un documento che corrisponde
        al filtro identitario fornito.

        Args:
            identity_filter: dizionario contenente SOLO le chiavi identificative
                             del modello (es. TYPE + CHECKPOINT per BERT,
                             TYPE + LM_SCORE + N per Ngram). Non includere campi
                             che variano tra creazione e persistenza (es. file ID).
        """
        if await self._collection.find_one(identity_filter):
            raise ModelAlreadyExistsError("Model already exists in db")

    async def _insert_one_safe(self, document: dict) -> str:
        """
        Esegue insert_one gestendo DuplicateKeyError come ModelAlreadyExistsError.

        Protegge dalla race condition TOCTOU: anche se due richieste concorrenti
        superano _check_duplicate, solo una avrà successo nell'insert grazie
        all'indice unico MongoDB; l'altra riceverà ModelAlreadyExistsError.
        """
        try:
            result = await self._collection.insert_one(document)
            return str(result.inserted_id)
        except DuplicateKeyError as e:
            raise ModelAlreadyExistsError("Model already exists in db") from e

    async def _create_ngram_model(self, model: NgramModel) -> str:
        model_dict = model.model_dump()

        identity_filter = {
            "TYPE": "Ngrams",
            "LM_SCORE": model_dict["LM_SCORE"],
            "N": model_dict["N"],
        }
        await self._check_duplicate(identity_filter)
        return await self._train_and_persist_ngram(model_dict)

    async def _create_ngram_model_from_params(
        self, lm_score: str, gamma: float, n: int
    ) -> str:
        identity_filter = {"TYPE": "Ngrams", "LM_SCORE": lm_score, "N": n}
        await self._check_duplicate(identity_filter)
        model_dict = {
            "LM_SCORE": lm_score,
            "GAMMA": gamma,
            "N": n,
            "CORPUS_NAMES": None,
            "TYPE": "Ngrams",
        }
        return await self._train_and_persist_ngram(model_dict)

    async def _train_and_persist_ngram(self, model_dict: dict) -> str:
        lm_type = model_dict["LM_SCORE"]
        gamma = model_dict.get("GAMMA")
        n = model_dict["N"]

        checkpoint_path = get_ngram_checkpoint_path(lm_type, n, gamma)
        compact_path = get_compact_ngram_checkpoint_path(
            n=n, base_dir=checkpoint_path.parent
        )
        loop = asyncio.get_running_loop()

        if compact_path.exists() and model_dict.get("CORPUS_NAMES") is None:
            # Preferisce lo storage SQLite compatto (~15 MB RAM condiviso tra MLE e Lidstone)
            # evitando di espandere in RAM i pickle NLTK e di duplicarli su GridFS.
            model_dict["STORAGE_FORMAT"] = "sqlite_compact"
            model_dict["COMPACT_CHECKPOINT_PATH"] = str(compact_path)
            model_dict["GLOBAL_MODEL_FILE_ID"] = None
            model_dict["DOMAIN_MODEL_FILE_ID"] = None
            model_dict.setdefault("TYPE", "Ngrams")
            return await self._insert_one_safe(model_dict)

        if checkpoint_path.exists():
            def _load_ckpt():
                data = pickle.loads(zlib.decompress(checkpoint_path.read_bytes()))
                return data["global_model"], data["domain_model"]

            global_model, domain_model = await loop.run_in_executor(None, _load_ckpt)
        else:
            has_data = DATA_PATH.exists() and any(DATA_PATH.glob("*.json"))
            if not has_data:
                raise DatasetNotFoundError(
                    f"Pretrained checkpoint for N-gram model ({lm_type}, N={n}, gamma={gamma}) "
                    f"not found at '{checkpoint_path}', and training dataset is not available in '{DATA_PATH}'."
                )

            train_func = partial(
                pipeline_train,
                lm_type=lm_type,
                gamma=gamma,
                n=n,
            )
            global_model, domain_model, _ = await loop.run_in_executor(None, train_func)

        model_dict["GLOBAL_MODEL_FILE_ID"] = await self._save_to_gridfs(global_model)
        model_dict["DOMAIN_MODEL_FILE_ID"] = await self._save_to_gridfs(domain_model)
        model_dict.setdefault("TYPE", "Ngrams")
        return await self._insert_one_safe(model_dict)


    async def _create_bert_model(self, model: BERTModel) -> str:
        model_dict = model.model_dump()
        identity_filter = {"TYPE": "BERT", "CHECKPOINT": model_dict["CHECKPOINT"]}
        await self._check_duplicate(identity_filter)
        return await self._insert_one_safe(model_dict)

    async def _create_bert_model_from_checkpoint(self, checkpoint: str) -> str:
        identity_filter = {"TYPE": "BERT", "CHECKPOINT": checkpoint}
        await self._check_duplicate(identity_filter)
        model_dict = {"CHECKPOINT": checkpoint, "TYPE": "BERT"}
        return await self._insert_one_safe(model_dict)

    async def _create_ithaca_model(self, model: IthacaModel) -> str:
        model_dict = model.model_dump()
        identity_filter = {"TYPE": "Ithaca", "CHECKPOINT": model_dict["CHECKPOINT"]}
        await self._check_duplicate(identity_filter)
        return await self._insert_one_safe(model_dict)

    async def update_rag_compiled_program(
        self,
        model_id: str,
        compiled_program_path: str | None,
    ) -> dict:
        """
        Attiva o disattiva selettivamente (`opt-in` / `null`) `COMPILED_PROGRAM_PATH`
        su un modello `RAG` già registrato su MongoDB.
        """
        model = await self._serial_model(model_id)
        if not model:
            raise ModelNotFoundError(f"Model '{model_id}' not found")
        if model.get("TYPE") != "RAG":
            raise ValueError("Solo i modelli di tipo 'RAG' supportano COMPILED_PROGRAM_PATH.")

        validated_path = validate_compiled_program_path(compiled_program_path)
        await self._collection.update_one(
            {"_id": ObjectId(model_id)},
            {"$set": {"COMPILED_PROGRAM_PATH": validated_path}},
        )
        return await self.get_model(model_id)

    async def _create_rag_model(self, model: RAGModel) -> str:
        model_dict = model.model_dump()
        model_dict["COMPILED_PROGRAM_PATH"] = validate_compiled_program_path(
            model_dict.get("COMPILED_PROGRAM_PATH")
        )
        identity_filter = {
            "TYPE": "RAG",
            "CHECKPOINT": model_dict["CHECKPOINT"],
            "BACKEND": model_dict.get("BACKEND", "auto"),
        }
        await self._check_duplicate(identity_filter)
        return await self._insert_one_safe(model_dict)

    async def _create_rag_model_from_checkpoint(
        self,
        checkpoint: str,
        backend: str = "auto",
        top_k_passages: int = 5,
        compiled_program_path: str | None = None,
    ) -> str:
        identity_filter = {
            "TYPE": "RAG",
            "CHECKPOINT": checkpoint,
            "BACKEND": backend,
        }
        await self._check_duplicate(identity_filter)
        model_dict = {
            "CHECKPOINT": checkpoint,
            "BACKEND": backend,
            "TOP_K_PASSAGES": top_k_passages,
            "COMPILED_PROGRAM_PATH": compiled_program_path,
            "TYPE": "RAG",
        }
        return await self._insert_one_safe(model_dict)

    async def _delete_gridfs_files(self, model: dict) -> None:
        """Rimuove da GridFS tutti i file associati al modello."""
        file_keys = [
            "GLOBAL_MODEL_FILE_ID",
            "DOMAIN_MODEL_FILE_ID",
        ]
        for key in file_keys:
            file_id = model.get(key)
            if not file_id:
                continue
            try:
                await self._fs.delete_by_name(file_id)
                SuggestionsService.evict_legacy_ngram(file_id)
            except Exception:
                pass
