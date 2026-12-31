"""Semantic and keyword search, both answered by PostgreSQL."""

from typing import Any

from app.embeddings.encoder import Embedder
from app.retrieval.types import RetrievedChunk, SearchFilters
from app.storage.database import Pool

# Usual BM25 defaults: K1 limits the effect of repeated words, B the penalty for long passages.
BM25_K1 = 1.2
BM25_B = 0.75

_COLUMNS = """c.id AS chunk_id, c.document_id, d.title, d.filename, c.heading,
              c.content AS text, c.page_start, c.page_end"""


def _filter_sql(filters: SearchFilters) -> tuple[str, dict[str, Any]]:
    """Build the WHERE conditions. Values always travel as parameters, never inside the SQL."""
    conditions: list[str] = []
    values: dict[str, Any] = {}
    if not filters.include_superseded:
        conditions.append("d.status = 'active'")
    if filters.document_ids:
        conditions.append("d.id = ANY(%(document_ids)s)")
        values["document_ids"] = filters.document_ids
    if filters.departments:
        conditions.append("d.department = ANY(%(departments)s)")
        values["departments"] = filters.departments
    if filters.file_types:
        conditions.append("d.file_type = ANY(%(file_types)s)")
        values["file_types"] = filters.file_types
    if filters.effective_from:
        conditions.append("d.effective_date >= %(effective_from)s")
        values["effective_from"] = filters.effective_from
    if filters.effective_to:
        conditions.append("d.effective_date <= %(effective_to)s")
        values["effective_to"] = filters.effective_to
    return " AND ".join(conditions) or "TRUE", values


class SemanticSearch:
    """Finds passages with a similar meaning, by cosine similarity of the vectors."""

    def __init__(self, pool: Pool, embedder: Embedder) -> None:
        self._pool = pool
        self._embedder = embedder

    def search(self, query: str, limit: int, filters: SearchFilters) -> list[RetrievedChunk]:
        where, values = _filter_sql(filters)
        values |= {"vector": self._embedder.embed_query(query), "limit": limit}
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"""SELECT {_COLUMNS}, 1 - (c.embedding <=> %(vector)s) AS score
                    FROM chunks c JOIN documents d ON d.id = c.document_id
                    WHERE {where}
                    ORDER BY c.embedding <=> %(vector)s LIMIT %(limit)s""",  # noqa: S608
                values,
            ).fetchall()
        return [RetrievedChunk(**row) for row in rows]


class KeywordSearch:
    """Finds passages that share words with the question, ranked by BM25."""

    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    def search(self, query: str, limit: int, filters: SearchFilters) -> list[RetrievedChunk]:
        where, values = _filter_sql(filters)
        values |= {"query": query, "limit": limit, "k1": BM25_K1, "b": BM25_B}
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"""WITH corpus AS (
                        SELECT count(*)::float AS total,
                               greatest(avg(word_count), 1)::float AS average_length
                        FROM chunks
                    ), query_words AS (
                        SELECT lexeme AS word FROM unnest(to_tsvector('english', %(query)s))
                    ), rarity AS (
                        SELECT word, ln(1 + (total - count(*) + 0.5) / (count(*) + 0.5)) AS idf
                        FROM postings JOIN query_words USING (word), corpus
                        GROUP BY word, total
                    ), scored AS (
                        SELECT p.chunk_id, sum(
                            r.idf * p.frequency * (%(k1)s + 1) / (p.frequency + %(k1)s
                                * (1 - %(b)s + %(b)s * c.word_count / corpus.average_length))
                        ) AS score
                        FROM rarity r
                        JOIN postings p USING (word)
                        JOIN chunks c ON c.id = p.chunk_id
                        JOIN documents d ON d.id = c.document_id, corpus
                        WHERE {where}
                        GROUP BY p.chunk_id
                        ORDER BY score DESC, p.chunk_id LIMIT %(limit)s
                    )
                    SELECT {_COLUMNS}, scored.score
                    FROM scored JOIN chunks c ON c.id = scored.chunk_id
                    JOIN documents d ON d.id = c.document_id
                    ORDER BY scored.score DESC, c.id""",  # noqa: S608
                values,
            ).fetchall()
        return [RetrievedChunk(**row) for row in rows]
