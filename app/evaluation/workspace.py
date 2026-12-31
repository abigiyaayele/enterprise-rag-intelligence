"""A separate database for experiments, so that they never touch the documents of a user."""

import dataclasses
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from app.core.config import Settings
from app.embeddings.encoder import SentenceTransformerEmbedder
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.reranker import CrossEncoderReranker
from app.storage.database import Pool, drop_schema, open_pool, prepare_schema, sibling_database
from app.storage.documents import DocumentStore

# Loading a model takes seconds, and several experiments share one.
load_embedder = lru_cache(SentenceTransformerEmbedder)
load_reranker = lru_cache(CrossEncoderReranker)


@contextmanager
def empty_index(settings: Settings) -> Iterator[tuple[Pool, IngestionPipeline]]:
    """Open an empty index in the evaluation database."""
    pool = open_pool(sibling_database(settings.database_url, "_evaluation"))
    try:
        drop_schema(pool)
        embedder = load_embedder(settings.embedding_model)
        prepare_schema(pool, settings, embedder.dimension)
        yield (
            pool,
            IngestionPipeline(
                DocumentStore(pool), embedder, settings.chunk_tokens, settings.chunk_overlap
            ),
        )
    finally:
        pool.close()


def with_flags(
    pipeline: IngestionPipeline, respect_headings: bool, index_headings: bool
) -> IngestionPipeline:
    return dataclasses.replace(
        pipeline, respect_headings=respect_headings, index_headings=index_headings
    )
