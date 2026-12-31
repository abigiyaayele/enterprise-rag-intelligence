"""Indexing and search against a real PostgreSQL server."""

import math
from dataclasses import dataclass
from datetime import date

import pytest

from app.core.errors import DuplicateDocumentError, IndexMismatchError, NotFoundError
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.retriever import Retriever
from app.retrieval.search import KeywordSearch, SemanticSearch
from app.retrieval.types import SearchFilters
from app.storage.database import Pool, open_pool, prepare_schema
from app.storage.documents import DocumentStore
from tests.conftest import OLD_POLICY, POLICY, SAFETY
from tests.fakes import OverlapReranker, WordEmbedder

pytestmark = pytest.mark.db
EVERYTHING = SearchFilters(include_superseded=True)


@dataclass
class Index:
    pool: Pool
    ingestion: IngestionPipeline
    retriever: Retriever


@pytest.fixture
def index(empty_database, settings):
    embedder = WordEmbedder()
    pool = open_pool(empty_database)
    prepare_schema(pool, settings, embedder.dimension)
    yield Index(
        pool,
        IngestionPipeline(DocumentStore(pool), embedder, 200, 40),
        Retriever(SemanticSearch(pool, embedder), KeywordSearch(pool), OverlapReranker()),
    )
    pool.close()


def count(index, table):
    with index.pool.connection() as connection:
        return connection.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"]  # noqa: S608


def test_a_document_is_stored_with_its_metadata(index):
    document = index.ingestion.store.get(index.ingestion.ingest("travel.md", POLICY))
    assert document["title"] == "Travel Policy"
    assert document["department"] == "Finance"
    assert document["effective_date"] == date(2025, 1, 1)
    assert document["chunk_count"] == 2


def test_the_same_words_in_another_file_are_a_duplicate(index):
    first = index.ingestion.ingest("travel.md", POLICY)
    with pytest.raises(DuplicateDocumentError) as error:
        index.ingestion.ingest("copy.md", POLICY.replace(b"\n\n", b"\n\n\n"))
    assert error.value.existing_id == str(first)
    assert count(index, "documents") == 1


def test_deleting_a_document_empties_every_index(index):
    document_id = index.ingestion.ingest("travel.md", POLICY)
    kept = index.ingestion.ingest("safety.txt", SAFETY)
    index.ingestion.store.delete(document_id)
    for search in (index.retriever.semantic, index.retriever.keyword):
        found = search.search("hotel limit Nairobi", 10, EVERYTHING)
        assert {c.document_id for c in found} <= {kept}
    index.ingestion.store.delete(kept)
    assert count(index, "chunks") == count(index, "postings") == 0
    with pytest.raises(NotFoundError):
        index.ingestion.store.delete(document_id)


def test_a_failed_write_leaves_nothing_behind(index, monkeypatch):
    vectors = WordEmbedder().embed_passages(["one"])
    monkeypatch.setattr(index.ingestion.embedder, "embed_passages", lambda texts: vectors)
    with pytest.raises(ValueError, match="zip"):
        index.ingestion.ingest("travel.md", POLICY)
    assert count(index, "documents") == count(index, "chunks") == 0


def test_bm25_matches_the_formula(index):
    """Compare the SQL with the textbook formula, worked out by hand for two passages."""
    index.ingestion.ingest("a.txt", b"forklift forklift battery is stored here now.")
    index.ingestion.ingest("b.txt", b"forklift licence is renewed.")
    # Indexed words after stemming and stop words, including the title taken from the file name.
    with index.pool.connection() as connection:
        rows = connection.execute(
            """SELECT c.id, c.word_count, p.frequency FROM chunks c
               JOIN postings p ON p.chunk_id = c.id AND p.word = 'forklift'"""
        ).fetchall()
    average = sum(r["word_count"] for r in rows) / 2
    idf = math.log(1 + (2 - 2 + 0.5) / (2 + 0.5))
    expected = {
        r["id"]: idf
        * r["frequency"]
        * 2.2
        / (r["frequency"] + 1.2 * (0.25 + 0.75 * r["word_count"] / average))
        for r in rows
    }
    found = index.retriever.keyword.search("forklifts", 10, EVERYTHING)
    assert {c.chunk_id: pytest.approx(c.score) for c in found} == expected


def test_keyword_search_matches_word_forms_and_ignores_punctuation(index):
    index.ingestion.ingest("safety.txt", SAFETY)
    keyword = index.retriever.keyword
    assert keyword.search("forklifts' speeds?", 5, EVERYTHING)
    for harmless in ("the of and", "'); DROP TABLE chunks; --", "&|!:*"):
        keyword.search(harmless, 5, EVERYTHING)
    assert count(index, "chunks") == 1


def test_old_versions_are_hidden_unless_asked_for(index):
    index.ingestion.ingest("new.md", POLICY)
    index.ingestion.ingest("old.md", OLD_POLICY)
    query = "hotel limit Nairobi"
    assert {c.filename for c in index.retriever.retrieve(query, 10)} == {"new.md"}
    found = index.retriever.retrieve(query, 10, EVERYTHING)
    assert {c.filename for c in found} == {"new.md", "old.md"}


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (SearchFilters(departments=["Operations"]), {"safety.txt"}),
        (SearchFilters(file_types=["md"]), {"new.md"}),
        (SearchFilters(effective_from=date(2024, 1, 1)), {"new.md"}),
        (SearchFilters(effective_to=date(2024, 1, 1), include_superseded=True), {"old.md"}),
        (SearchFilters(departments=["Nobody"]), set()),
    ],
)
def test_filters_apply_to_both_searches(index, filters, expected):
    for name, text in (("new.md", POLICY), ("old.md", OLD_POLICY), ("safety.txt", SAFETY)):
        index.ingestion.ingest(name, text)
    for search in (index.retriever.semantic, index.retriever.keyword):
        found = search.search("limit", 10, filters)
        assert {c.filename for c in found} == expected


def test_semantic_search_ranks_the_closest_passage_first(index):
    index.ingestion.ingest("travel.md", POLICY)
    index.ingestion.ingest("safety.txt", SAFETY)
    best = index.retriever.semantic.search("daily meal allowance", 3, EVERYTHING)[0]
    assert best.heading == "Meals"


def test_an_index_with_other_settings_is_refused(index, settings):
    changed = settings.model_copy(update={"chunk_tokens": 300})
    with pytest.raises(IndexMismatchError, match="reset-index"):
        prepare_schema(index.pool, changed, WordEmbedder.dimension)
