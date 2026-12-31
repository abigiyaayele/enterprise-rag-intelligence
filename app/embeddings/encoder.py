"""Turn text into vectors with a local Sentence Transformers model."""

import threading
from typing import Protocol

import numpy as np

# Some models are trained with a short instruction in front of the question.
_QUERY_PREFIXES = {
    "BAAI/bge-": "Represent this sentence for searching relevant passages: ",
    "intfloat/e5-": "query: ",
}
_PASSAGE_PREFIXES = {"intfloat/e5-": "passage: "}


class Embedder(Protocol):
    model_name: str
    dimension: int

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        # The tokenizer is not safe to use from several request threads at once.
        self._lock = threading.Lock()
        self._query_prefix = _prefix(_QUERY_PREFIXES, model_name)
        self._passage_prefix = _prefix(_PASSAGE_PREFIXES, model_name)
        self.dimension = len(self.embed_query("dimension check"))

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([self._passage_prefix + text for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self._query_prefix + text])[0]

    def _encode(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            return np.asarray(
                self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            )


def _prefix(table: dict[str, str], model_name: str) -> str:
    return next((v for start, v in table.items() if model_name.startswith(start)), "")
