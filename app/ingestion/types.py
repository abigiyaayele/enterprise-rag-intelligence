"""Data passed between the steps of the ingestion pipeline."""

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class Block:
    """A paragraph, list item or table row, with where it was found."""

    text: str
    heading: str = ""
    page: int | None = None


@dataclass
class ParsedDocument:
    blocks: list[Block]
    # Only PDF files have fixed pages. Word and text files are laid out by the reader's software.
    page_count: int | None = None
    title: str | None = None


@dataclass(frozen=True)
class DocumentMetadata:
    title: str
    department: str | None = None
    status: str = "active"
    effective_date: date | None = None
    extra: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    text: str
    heading: str
    page_start: int | None
    page_end: int | None
    token_count: int
