"""Merge ranked lists whose scores cannot be compared with each other."""

from dataclasses import replace

from app.retrieval.types import RetrievedChunk

# The constant from the original paper (Cormack et al., 2009). It keeps the first place in one
# list from outweighing agreement between the lists.
RRF_K = 60


def reciprocal_rank_fusion(rankings: list[list[RetrievedChunk]]) -> list[RetrievedChunk]:
    """Score each chunk by its positions: the sum of 1 / (60 + rank) over all lists."""
    scores: dict[int, float] = {}
    chunks: dict[int, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1 / (RRF_K + rank)
            chunks[chunk.chunk_id] = chunk
    merged = [replace(chunks[chunk_id], score=score) for chunk_id, score in scores.items()]
    return sorted(merged, key=lambda chunk: (-chunk.score, chunk.chunk_id))
