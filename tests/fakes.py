"""Small, predictable stand-ins for the three models."""

import re
from collections.abc import Iterator
from dataclasses import replace
from zlib import crc32

import numpy as np

from app.core.errors import LanguageModelError
from app.generation.llm import Message, Usage
from app.retrieval.types import RetrievedChunk

_STOPWORDS = set("a an and are for from how i in is it me my of on the to what who with".split())  # noqa: SIM905


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower())) - _STOPWORDS


class WordEmbedder:
    """Texts that share words get similar vectors."""

    model_name = "word-embedder"
    dimension = 256

    def embed_query(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension)
        vector[0] = 0.01  # A zero vector has no direction, so cosine similarity would fail.
        for word in words(text):
            vector[crc32(word.encode()) % self.dimension] += 1
        return vector / np.linalg.norm(vector)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed_query(text) for text in texts])


class OverlapReranker:
    """Scores a passage by the share of question words it holds, minus one half."""

    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        wanted = words(query)
        scored = [
            replace(c, score=len(wanted & words(f"{c.title} {c.heading} {c.text}")) / len(wanted))
            for c in chunks
        ]
        return sorted(scored, key=lambda chunk: -chunk.score)


class ScriptedModel:
    """Replies with prepared texts, in order, and records what it was asked."""

    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.requests: list[list[Message]] = []

    def stream(self, messages: list[Message], max_tokens: int) -> Iterator[str | Usage]:
        self.requests.append(messages)
        reply = self.replies.pop(0) if self.replies else "It is stated in the source [1]."
        if isinstance(reply, Exception):
            raise reply
        yield from re.findall(r"\S+\s*", reply)
        yield Usage(100, len(reply.split()))

    def is_available(self) -> bool:
        return True


UNREACHABLE = LanguageModelError("The language model server cannot be reached.")
