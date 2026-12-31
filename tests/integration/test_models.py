"""Search quality with the real embedding and reranking models."""

import pytest

from app.core.config import Settings
from app.evaluation.dataset import load_questions
from app.evaluation.retrieval import RetrievalConfig, run_retrieval_experiments
from app.evaluation.workspace import load_embedder, load_reranker
from tests.unit.test_generation import chunk

pytestmark = pytest.mark.models


def test_embeddings_capture_meaning():
    embedder = load_embedder(Settings(_env_file=None).embedding_model)
    query = embedder.embed_query("How many days off do I get?")
    leave, fire = embedder.embed_passages(
        ["Employees earn 20 working days of annual leave.", "Fire drills are held twice a year."]
    )
    assert query @ leave > query @ fire
    assert query @ query == pytest.approx(1, abs=1e-5)


def test_the_reranker_separates_related_from_unrelated():
    settings = Settings(_env_file=None)
    reranker = load_reranker(settings.reranker_model)
    passage = chunk(1, "The hotel limit in Nairobi is 145 USD per night.")
    related = reranker.rerank("What is the hotel limit in Nairobi?", [passage])[0].score
    unrelated = reranker.rerank("How do I bake sourdough bread?", [passage])[0].score
    assert related > settings.min_rerank_score > unrelated


@pytest.mark.db
def test_search_quality_does_not_drop(test_database_url):
    """The default settings find the evidence for at least 95% of the sample questions."""
    settings = Settings(_env_file=None, database_url=test_database_url)
    config = RetrievalConfig(
        "default",
        settings.embedding_model,
        settings.chunk_tokens,
        settings.chunk_overlap,
        mode=settings.search_mode,
        reranker_model=settings.reranker_model,
    )
    (result,) = run_retrieval_experiments(settings, [config], load_questions())
    assert result["all"]["recall@5"] >= 0.95
    assert result["all"]["mrr@10"] >= 0.88
