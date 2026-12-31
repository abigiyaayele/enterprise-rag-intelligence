"""Search, merge and rerank: everything between a question and the passages that answer it."""

from dataclasses import dataclass, field

from app.core.config import SearchMode
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import Reranker
from app.retrieval.search import KeywordSearch, SemanticSearch
from app.retrieval.types import RetrievedChunk, SearchFilters


@dataclass(frozen=True)
class Retriever:
    semantic: SemanticSearch
    keyword: KeywordSearch
    # Without a reranker, results keep the order of the search itself.
    reranker: Reranker | None
    mode: SearchMode = "hybrid"
    # How many passages each search passes on. More finds more, but reranking takes longer.
    candidates: int = 20
    default_filters: SearchFilters = field(default_factory=SearchFilters)

    def retrieve(
        self, query: str, top_k: int, filters: SearchFilters | None = None
    ) -> list[RetrievedChunk]:
        filters = filters or self.default_filters
        limit = max(self.candidates, top_k)
        if self.mode == "semantic":
            found = self.semantic.search(query, limit, filters)
        elif self.mode == "keyword":
            found = self.keyword.search(query, limit, filters)
        else:
            found = reciprocal_rank_fusion(
                [
                    self.semantic.search(query, limit, filters),
                    self.keyword.search(query, limit, filters),
                ]
            )[:limit]
        if self.reranker:
            found = self.reranker.rerank(query, found)
        return found[:top_k]
