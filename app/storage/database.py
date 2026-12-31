"""Connection pool and schema setup."""

from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool

from app.core.config import Settings
from app.core.errors import IndexMismatchError

_SCHEMA = Path(__file__).with_name("schema.sql")
Pool = ConnectionPool[psycopg.Connection[DictRow]]


def open_pool(database_url: str) -> Pool:
    """Open a pool whose connections understand vectors and return rows as dictionaries."""
    # The extension must exist before a connection can register the vector type.
    with psycopg.connect(database_url, autocommit=True, connect_timeout=10) as connection:
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    pool: Pool = ConnectionPool(
        database_url,
        min_size=1,
        max_size=10,
        kwargs={"row_factory": dict_row},
        configure=_configure,
        check=ConnectionPool.check_connection,
        open=True,
    )
    pool.wait(timeout=10)
    return pool


def _configure(connection: psycopg.Connection[DictRow]) -> None:
    register_vector(connection)
    # Without this, a filter can leave an HNSW search with too few results.
    connection.execute("SET hnsw.iterative_scan = strict_order")
    connection.commit()


def prepare_schema(pool: Pool, settings: Settings, dimension: int) -> None:
    """Create the tables, and refuse to mix vectors that come from different settings."""
    wanted = {
        "embedding_model": settings.embedding_model,
        "dimension": dimension,
        "chunk_tokens": settings.chunk_tokens,
        "chunk_overlap": settings.chunk_overlap,
    }
    with pool.connection() as connection:
        # Two API processes can start at the same time.
        connection.execute("SELECT pg_advisory_xact_lock(727001)")
        schema = _SCHEMA.read_text().replace("{dimension}", str(int(dimension)))
        connection.execute(schema.encode())
        connection.execute(
            """INSERT INTO index_settings
                   (embedding_model, dimension, chunk_tokens, chunk_overlap)
               VALUES (%(embedding_model)s, %(dimension)s, %(chunk_tokens)s, %(chunk_overlap)s)
               ON CONFLICT DO NOTHING""",
            wanted,
        )
        stored = connection.execute(
            "SELECT embedding_model, dimension, chunk_tokens, chunk_overlap FROM index_settings"
        ).fetchone()
    if stored != wanted:
        raise IndexMismatchError(
            f"The index was built with {stored}, but the settings are {wanted}. "
            "Restore the old settings, or run `make reset-index` and upload the documents again."
        )


def drop_schema(pool: Pool) -> None:
    """Delete every document, chunk and conversation."""
    with pool.connection() as connection:
        connection.execute(
            "DROP TABLE IF EXISTS messages, conversations, postings, chunks, documents, "
            "index_settings CASCADE"
        )


def sibling_database(database_url: str, suffix: str) -> str:
    """Create '<database><suffix>' on the same server and return its address.

    Tests and experiments use one, so that they never touch the documents of a user.
    """
    name = f"{conninfo_to_dict(database_url)['dbname']}{suffix}"
    with psycopg.connect(database_url, autocommit=True) as connection:
        exists = connection.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,))
        if exists.fetchone() is None:
            connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    return make_conninfo(database_url, dbname=name)
