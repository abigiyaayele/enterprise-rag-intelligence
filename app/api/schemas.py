"""Request and response bodies of the HTTP API."""

from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.generation.assistant import Answer, Citation
from app.retrieval.types import RetrievedChunk, SearchFilters


class _Request(BaseModel):
    # A misspelled field is an error. Otherwise a wrong filter name would silently do nothing.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Filters(_Request):
    document_ids: list[UUID] | None = None
    departments: list[str] | None = None
    file_types: list[str] | None = Field(default=None, examples=[["pdf"]])
    effective_from: date | None = None
    effective_to: date | None = None
    include_superseded: bool = False

    def to_domain(self) -> SearchFilters:
        return SearchFilters(**self.model_dump())


class SearchRequest(_Request):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    filters: Filters = Field(default_factory=Filters)


class AskRequest(_Request):
    question: str = Field(
        min_length=1, max_length=2000, examples=["What is the hotel limit in Nairobi?"]
    )
    conversation_id: UUID | None = Field(
        default=None, description="Send the id from an earlier answer to ask a follow-up question."
    )
    filters: Filters = Field(default_factory=Filters)


class DocumentResponse(BaseModel):
    id: UUID
    filename: str
    title: str
    file_type: str
    size_bytes: int
    page_count: int | None
    department: str | None
    status: str
    effective_date: date | None
    extra: dict[str, str]
    created_at: datetime
    chunk_count: int


class ChunkResponse(BaseModel):
    id: int
    ordinal: int
    content: str
    heading: str
    page_start: int | None
    page_end: int | None
    token_count: int


class PassageResponse(BaseModel):
    chunk_id: int
    document_id: UUID
    title: str
    filename: str
    heading: str
    page_start: int | None
    page_end: int | None
    location: str
    text: str
    score: float

    @classmethod
    def from_chunk(cls, chunk: RetrievedChunk) -> "PassageResponse":
        return cls(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            title=chunk.title,
            filename=chunk.filename,
            heading=chunk.heading,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            location=chunk.location,
            text=chunk.text,
            score=round(chunk.score, 4),
        )


class CitationResponse(PassageResponse):
    number: int = Field(description="The number used in the answer text, such as [1].")

    @classmethod
    def from_citation(cls, citation: Citation) -> "CitationResponse":
        passage = PassageResponse.from_chunk(citation.chunk)
        return cls(number=citation.number, **passage.model_dump())


class AnswerResponse(BaseModel):
    conversation_id: UUID
    answer: str
    status: Literal["answered", "uncited", "not_found"]
    citations: list[CitationResponse]
    search_query: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float

    @classmethod
    def from_answer(cls, conversation_id: UUID, answer: Answer) -> "AnswerResponse":
        return cls(
            conversation_id=conversation_id,
            answer=answer.text,
            status=answer.status,
            citations=[CitationResponse.from_citation(c) for c in answer.citations],
            search_query=answer.search_query,
            prompt_tokens=answer.usage.prompt_tokens,
            completion_tokens=answer.usage.completion_tokens,
            seconds=round(answer.seconds, 2),
        )


class MessageResponse(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    citations: list[dict[str, Any]]
    created_at: datetime


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    language_model: bool
