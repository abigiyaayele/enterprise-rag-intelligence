"""HTTP endpoints."""

import json
import logging
import secrets
from collections.abc import Iterator
from pathlib import PurePath
from typing import Annotated, Any
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, Form, HTTPException, Request, Security, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader

from app.api.schemas import (
    AnswerResponse,
    AskRequest,
    ChunkResponse,
    DocumentResponse,
    HealthResponse,
    MessageResponse,
    PassageResponse,
    SearchRequest,
)
from app.api.services import Services
from app.core.errors import RagError
from app.generation.assistant import Answer

logger = logging.getLogger(__name__)
_api_key = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]


def require_api_key(services: ServicesDep, key: Annotated[str | None, Security(_api_key)]) -> None:
    expected = services.settings.api_key
    if expected is None:
        return
    # compare_digest takes the same time for every wrong key, so the key cannot be guessed bit
    # by bit from response times.
    if not secrets.compare_digest((key or "").encode(), expected.get_secret_value().encode()):
        raise HTTPException(401, "Send a valid key in the X-API-Key header.")


health_router = APIRouter(tags=["health"])
router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])


@health_router.get("/health")
def health(services: ServicesDep) -> HealthResponse:
    """Report whether the database and the language model can be reached."""
    try:
        with services.pool.connection(timeout=5) as connection:
            connection.execute("SELECT 1")
        database = True
    except psycopg.Error:
        database = False
    model = services.model.is_available()
    return HealthResponse(
        status="ok" if database and model else "degraded", database=database, language_model=model
    )


@router.post("/documents", status_code=201, tags=["documents"])
def upload_document(
    services: ServicesDep,
    file: UploadFile,
    department: Annotated[str | None, Form(max_length=100)] = None,
) -> DocumentResponse:
    """Index a PDF, Word, Markdown or text file."""
    limit = services.settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The file is larger than {services.settings.max_upload_mb} MB.")
    # Some browsers send a full path. Only the name is kept, and it is never used to open a file.
    filename = PurePath((file.filename or "").replace("\\", "/")).name[:255]
    document_id = services.ingestion.ingest(filename, data, department or None)
    return DocumentResponse(**services.documents.get(document_id))


@router.get("/documents", tags=["documents"])
def list_documents(services: ServicesDep) -> list[DocumentResponse]:
    return [DocumentResponse(**row) for row in services.documents.list_all()]


@router.get("/documents/{document_id}", tags=["documents"])
def get_document(services: ServicesDep, document_id: UUID) -> DocumentResponse:
    return DocumentResponse(**services.documents.get(document_id))


@router.get("/documents/{document_id}/chunks", tags=["documents"])
def get_document_chunks(services: ServicesDep, document_id: UUID) -> list[ChunkResponse]:
    """Show how the document was split, which helps to explain a search result."""
    return [ChunkResponse(**row) for row in services.documents.chunks(document_id)]


@router.delete("/documents/{document_id}", status_code=204, tags=["documents"])
def delete_document(services: ServicesDep, document_id: UUID) -> None:
    """Delete a document and everything indexed from it."""
    services.documents.delete(document_id)


@router.post("/search", tags=["questions"])
def search(services: ServicesDep, body: SearchRequest) -> list[PassageResponse]:
    """Return the supporting passages without writing an answer."""
    found = services.retriever.retrieve(body.query, body.top_k, body.filters.to_domain())
    return [PassageResponse.from_chunk(chunk) for chunk in found]


@router.post("/ask", tags=["questions"])
def ask(services: ServicesDep, body: AskRequest) -> AnswerResponse:
    """Answer a question with sources."""
    conversation_id, events = services.chat.stream(
        body.question, body.conversation_id, body.filters.to_domain()
    )
    answer = next(event for event in events if isinstance(event, Answer))
    return AnswerResponse.from_answer(conversation_id, answer)


@router.post("/ask/stream", tags=["questions"], response_class=StreamingResponse)
def ask_stream(services: ServicesDep, body: AskRequest) -> StreamingResponse:
    """Answer a question as server-sent events.

    `token` events carry pieces of text. One `answer` event follows with the checked text and its
    sources, in the same form as `/v1/ask`. If something fails, an `error` event is sent instead.
    """
    conversation_id, events = services.chat.stream(
        body.question, body.conversation_id, body.filters.to_domain()
    )
    return StreamingResponse(
        _server_sent_events(conversation_id, events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _server_sent_events(conversation_id: UUID, events: Iterator[str | Answer]) -> Iterator[str]:
    try:
        for event in events:
            if isinstance(event, Answer):
                response = AnswerResponse.from_answer(conversation_id, event)
                yield _event("answer", response.model_dump(mode="json"))
            else:
                yield _event("token", {"text": event})
    # The status code was sent with the first byte, so a failure has to travel as an event.
    except RagError as exc:
        logger.warning("streaming an answer failed: %s", exc)
        yield _event("error", {"detail": str(exc)})
    except Exception:
        logger.exception("streaming an answer failed")
        yield _event("error", {"detail": "An unexpected error occurred."})


def _event(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


@router.get("/conversations/{conversation_id}", tags=["conversations"])
def get_conversation(services: ServicesDep, conversation_id: UUID) -> list[MessageResponse]:
    return [MessageResponse(**row) for row in services.conversations.messages(conversation_id)]


@router.delete("/conversations/{conversation_id}", status_code=204, tags=["conversations"])
def delete_conversation(services: ServicesDep, conversation_id: UUID) -> None:
    services.conversations.delete(conversation_id)
