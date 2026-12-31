"""The full path from an uploaded file to a searchable document."""

import hashlib
import logging
import time
from dataclasses import dataclass
from pathlib import PurePath
from uuid import UUID

from app.core.errors import DuplicateDocumentError
from app.embeddings.encoder import Embedder
from app.ingestion.chunking import chunk_blocks
from app.ingestion.metadata import extract_metadata
from app.ingestion.parsers import parse
from app.ingestion.types import Chunk, ParsedDocument
from app.storage.documents import DocumentStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionPipeline:
    store: DocumentStore
    embedder: Embedder
    chunk_tokens: int
    chunk_overlap: int
    # The two flags below are always on in the application. The experiments switch them off to
    # measure what they add.
    respect_headings: bool = True
    index_headings: bool = True

    def ingest(self, filename: str, data: bytes, department: str | None = None) -> UUID:
        started = time.perf_counter()
        parsed = parse(filename, data)
        digest = content_hash(parsed)
        # Checked here to skip the slow embedding step. The database constraint still decides.
        if existing := self.store.find_by_hash(digest):
            raise DuplicateDocumentError(str(existing))

        metadata, blocks = extract_metadata(filename, parsed, department)
        chunks = chunk_blocks(blocks, self.chunk_tokens, self.chunk_overlap, self.respect_headings)
        texts = [
            searchable_text(metadata.title, chunk) if self.index_headings else chunk.text
            for chunk in chunks
        ]
        embeddings = self.embedder.embed_passages(texts)
        document_id = self.store.add(
            filename=filename,
            file_type=PurePath(filename).suffix.lower().lstrip("."),
            size_bytes=len(data),
            page_count=parsed.page_count,
            content_hash=digest,
            metadata=metadata,
            chunks=chunks,
            searchable_texts=texts,
            embeddings=embeddings,
        )
        logger.info(
            "indexed document=%s chunks=%d seconds=%.2f",
            document_id,
            len(chunks),
            time.perf_counter() - started,
        )
        return document_id


def content_hash(parsed: ParsedDocument) -> str:
    """Hash the words, not the file, so a re-saved copy still counts as a duplicate."""
    text = " ".join(" ".join(block.text.lower().split()) for block in parsed.blocks)
    return hashlib.sha256(text.encode()).hexdigest()


def searchable_text(title: str, chunk: Chunk) -> str:
    """Put the document title and section in front of the passage before it is indexed.

    A passage such as "The limit is 95 USD" does not say what it is about. Its title does.
    """
    return "\n".join(part for part in (title, chunk.heading, chunk.text) if part)
