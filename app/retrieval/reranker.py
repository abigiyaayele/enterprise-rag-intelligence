"""Score each passage against the question with a model that reads both together."""

import threading
from dataclasses import replace
from typing import Protocol

from app.retrieval.types import RetrievedChunk


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder
        from torch.nn import Identity

        # Identity keeps the raw score. A sigmoid would squeeze most scores close to 0 or 1.
        self._model = CrossEncoder(model_name, activation_fn=Identity())
        self._lock = threading.Lock()

    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not chunks:
            return []
        pairs = [(query, "\n".join(filter(None, (c.title, c.heading, c.text)))) for c in chunks]
        with self._lock:
            scores = self._model.predict(pairs, show_progress_bar=False)
        rescored = [replace(c, score=float(s)) for c, s in zip(chunks, scores, strict=True)]
        return sorted(rescored, key=lambda chunk: (-chunk.score, chunk.chunk_id))
