"""Compare search settings on the sample documents."""

import time
from dataclasses import dataclass, replace

from app.core.config import SearchMode, Settings
from app.core.samples import sample_files
from app.embeddings.encoder import Embedder
from app.evaluation.dataset import Question
from app.evaluation.metrics import hit_rate, mean, precision, reciprocal_rank
from app.evaluation.workspace import empty_index, load_reranker, with_flags
from app.retrieval.retriever import Retriever
from app.retrieval.search import KeywordSearch, SemanticSearch
from app.storage.database import Pool


@dataclass(frozen=True)
class RetrievalConfig:
    name: str
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_tokens: int = 200
    chunk_overlap: int = 40
    respect_headings: bool = True
    index_headings: bool = True
    mode: SearchMode = "hybrid"
    reranker_model: str | None = None

    @property
    def index_key(self) -> tuple[object, ...]:
        """Configurations with the same key can share one index."""
        return (
            self.embedding_model,
            self.chunk_tokens,
            self.chunk_overlap,
            self.respect_headings,
            self.index_headings,
        )


def build_retriever(
    pool: Pool, embedder: Embedder, mode: SearchMode, reranker_model: str | None, candidates: int
) -> Retriever:
    return Retriever(
        SemanticSearch(pool, embedder),
        KeywordSearch(pool),
        load_reranker(reranker_model) if reranker_model else None,
        mode,
        candidates,
    )


def score_retriever(
    retriever: Retriever, questions: list[Question], k: int = 5
) -> dict[str, float]:
    recalls, hits, precisions, ranks, times = [], [], [], [], []
    for question in questions:
        started = time.perf_counter()
        found = retriever.retrieve(question.question, 10, question.filters)
        times.append((time.perf_counter() - started) * 1000)
        flags = [question.is_relevant(chunk) for chunk in found]
        proven = [any(e.is_in(chunk) for chunk in found[:k]) for e in question.evidence]
        recalls.append(mean(proven))
        hits.append(hit_rate(flags[:k]))
        precisions.append(precision(flags, k))
        ranks.append(reciprocal_rank(flags))
    return {
        f"recall@{k}": mean(recalls),
        f"hit_rate@{k}": mean(hits),
        f"precision@{k}": mean(precisions),
        "mrr@10": mean(ranks),
        "first_place": mean([float(rank == 1) for rank in ranks]),
        "milliseconds": mean(times),
    }


def run_retrieval_experiments(
    settings: Settings, configs: list[RetrievalConfig], questions: list[Question]
) -> list[dict[str, object]]:
    """Follow-up questions are left out, because they make no sense without their history."""
    questions = [q for q in questions if q.answerable and not q.history]
    results: list[dict[str, object]] = []
    for key in dict.fromkeys(config.index_key for config in configs):
        group = [config for config in configs if config.index_key == key]
        first = group[0]
        index_settings = settings.model_copy(
            update={
                "embedding_model": first.embedding_model,
                "chunk_tokens": first.chunk_tokens,
                "chunk_overlap": first.chunk_overlap,
            }
        )
        with empty_index(index_settings) as (pool, pipeline):
            pipeline = with_flags(pipeline, first.respect_headings, first.index_headings)
            for path in sample_files():
                pipeline.ingest(path.name, path.read_bytes())
            chunk_count = sum(row["chunk_count"] for row in pipeline.store.list_all())
            for config in group:
                retriever = build_retriever(
                    pool, pipeline.embedder, config.mode, config.reranker_model, settings.candidates
                )
                retriever.retrieve("warm up", 5, replace(questions[0].filters))
                results.append(
                    {
                        "name": config.name,
                        "chunks": chunk_count,
                        "dev": score_retriever(
                            retriever, [q for q in questions if q.split == "dev"]
                        ),
                        "test": score_retriever(
                            retriever, [q for q in questions if q.split == "test"]
                        ),
                        "all": score_retriever(retriever, questions),
                    }
                )
    return results
