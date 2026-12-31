"""Store, list and delete documents together with everything derived from them."""

from typing import Any
from uuid import UUID

import numpy as np
from psycopg.types.json import Jsonb

from app.core.errors import DuplicateDocumentError, NotFoundError
from app.ingestion.types import Chunk, DocumentMetadata
from app.storage.database import Pool

_SELECT_DOCUMENT = """
    SELECT d.id, d.filename, d.title, d.file_type, d.size_bytes, d.page_count, d.department,
    d.status, d.effective_date, d.extra, d.created_at,
    (SELECT count(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count
    FROM documents d
"""


class DocumentStore:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    def add(
        self,
        *,
        filename: str,
        file_type: str,
        size_bytes: int,
        page_count: int | None,
        content_hash: str,
        metadata: DocumentMetadata,
        chunks: list[Chunk],
        searchable_texts: list[str],
        embeddings: np.ndarray,
    ) -> UUID:
        """Write the document and its index in one transaction, so search never sees half of it.

        ``searchable_texts`` holds the words to index for each chunk, which can be more than the
        passage itself.
        """
        with self._pool.connection() as connection:
            row = connection.execute(
                """INSERT INTO documents (filename, title, file_type, size_bytes, page_count,
                                          content_hash, department, status, effective_date, extra)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (content_hash) DO NOTHING RETURNING id""",
                (
                    filename,
                    metadata.title,
                    file_type,
                    size_bytes,
                    page_count,
                    content_hash,
                    metadata.department,
                    metadata.status,
                    metadata.effective_date,
                    Jsonb(metadata.extra),
                ),
            ).fetchone()
            if row is None:
                raise DuplicateDocumentError(str(self.find_by_hash(content_hash)))
            document_id: UUID = row["id"]
            with connection.cursor() as cursor:
                cursor.executemany(
                    """WITH words AS (
                           SELECT lexeme, cardinality(positions) AS frequency
                           FROM unnest(to_tsvector('english', %(searchable)s))
                       ), chunk AS (
                           INSERT INTO chunks (document_id, ordinal, content, heading, page_start,
                                               page_end, token_count, word_count, embedding)
                           VALUES (%(document_id)s, %(ordinal)s, %(content)s, %(heading)s,
                                   %(page_start)s, %(page_end)s, %(token_count)s,
                                   (SELECT coalesce(sum(frequency), 0) FROM words), %(embedding)s)
                           RETURNING id
                       )
                       INSERT INTO postings (word, chunk_id, frequency)
                       SELECT lexeme, chunk.id, frequency FROM words, chunk""",
                    [
                        {
                            "document_id": document_id,
                            "ordinal": chunk.ordinal,
                            "content": chunk.text,
                            "heading": chunk.heading,
                            "page_start": chunk.page_start,
                            "page_end": chunk.page_end,
                            "token_count": chunk.token_count,
                            "searchable": text,
                            "embedding": vector,
                        }
                        for chunk, text, vector in zip(
                            chunks, searchable_texts, embeddings, strict=True
                        )
                    ],
                )
        return document_id

    def find_by_hash(self, content_hash: str) -> UUID | None:
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT id FROM documents WHERE content_hash = %s", (content_hash,)
            ).fetchone()
        return row["id"] if row else None

    def list_all(self) -> list[dict[str, Any]]:
        with self._pool.connection() as connection:
            return connection.execute(
                _SELECT_DOCUMENT + "ORDER BY d.title, d.effective_date"
            ).fetchall()

    def get(self, document_id: UUID) -> dict[str, Any]:
        with self._pool.connection() as connection:
            row = connection.execute(
                _SELECT_DOCUMENT + "WHERE d.id = %s", (document_id,)
            ).fetchone()
        if row is None:
            raise NotFoundError(f"Document {document_id} does not exist.")
        return row

    def chunks(self, document_id: UUID) -> list[dict[str, Any]]:
        self.get(document_id)
        with self._pool.connection() as connection:
            return connection.execute(
                """SELECT id, ordinal, content, heading, page_start, page_end, token_count
                   FROM chunks WHERE document_id = %s ORDER BY ordinal""",
                (document_id,),
            ).fetchall()

    def delete(self, document_id: UUID) -> None:
        """Delete a document. Its chunks, vectors and postings go with it (ON DELETE CASCADE)."""
        with self._pool.connection() as connection:
            cursor = connection.execute("DELETE FROM documents WHERE id = %s", (document_id,))
            if cursor.rowcount == 0:
                raise NotFoundError(f"Document {document_id} does not exist.")
