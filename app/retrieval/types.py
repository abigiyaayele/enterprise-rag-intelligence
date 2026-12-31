from dataclasses import dataclass
from datetime import date
from uuid import UUID


@dataclass(frozen=True)
class SearchFilters:
    """Limits on which documents may be searched. An unset field means no limit."""

    document_ids: list[UUID] | None = None
    departments: list[str] | None = None
    file_types: list[str] | None = None
    effective_from: date | None = None
    effective_to: date | None = None
    # Old versions of a policy contradict the current one, so they are left out by default.
    include_superseded: bool = False


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    document_id: UUID
    title: str
    filename: str
    heading: str
    text: str
    page_start: int | None
    page_end: int | None
    # Comparable within one result list only. Its scale depends on the search mode.
    score: float

    @property
    def location(self) -> str:
        """Where a person can find this passage, such as 'p. 2, 8. Power failure'."""
        pages = ""
        if self.page_start is not None:
            pages = f"p. {self.page_start}"
            if self.page_end is not None and self.page_end != self.page_start:
                pages = f"pp. {self.page_start}-{self.page_end}"
        return ", ".join(part for part in (pages, self.heading) if part)
