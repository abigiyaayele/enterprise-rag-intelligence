"""Check the search code on SciFact, a public benchmark that this project did not write.

Questions and documents written by the same person tend to use the same words, which makes search
look better than it is. SciFact has 5,183 abstracts and 300 test claims labelled by experts.
Data: https://huggingface.co/datasets/BeIR/scifact
"""

import csv
import urllib.request
from dataclasses import replace
from pathlib import Path

from pyarrow.parquet import read_table

from app.core.config import SearchMode, Settings
from app.core.samples import ROOT
from app.evaluation.metrics import mean, ndcg, reciprocal_rank
from app.evaluation.retrieval import build_retriever
from app.evaluation.workspace import empty_index, load_reranker
from app.ingestion.types import Chunk, DocumentMetadata
from app.retrieval.reranker import Reranker
from app.retrieval.types import RetrievedChunk

_BASE = "https://huggingface.co/datasets/BeIR"
_FILES = {
    "corpus.parquet": f"{_BASE}/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet",
    "queries.parquet": f"{_BASE}/scifact/resolve/main/queries/queries-00000-of-00001.parquet",
    "test.tsv": f"{_BASE}/scifact-qrels/resolve/main/test.tsv",
}


class RememberingReranker:
    """Scores each question and passage pair once, because the setups share most of them."""

    def __init__(self, reranker: Reranker) -> None:
        self._reranker = reranker
        self._scores: dict[tuple[str, int], float] = {}

    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        new = [c for c in chunks if (query, c.chunk_id) not in self._scores]
        for chunk in self._reranker.rerank(query, new):
            self._scores[query, chunk.chunk_id] = chunk.score
        scored = [replace(c, score=self._scores[query, c.chunk_id]) for c in chunks]
        return sorted(scored, key=lambda chunk: (-chunk.score, chunk.chunk_id))


def _download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in _FILES.items():
        target = folder / name
        if not target.exists():
            partial = target.with_suffix(".part")
            urllib.request.urlretrieve(url, partial)  # noqa: S310 - fixed https addresses
            partial.rename(target)


def _load(folder: Path) -> tuple[list[dict[str, str]], dict[str, str], dict[str, set[str]]]:
    relevant: dict[str, set[str]] = {}
    with (folder / "test.tsv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if int(row["score"]) > 0:
                relevant.setdefault(row["query-id"], set()).add(row["corpus-id"])
    queries = {
        row["_id"]: row["text"] for row in read_table(folder / "queries.parquet").to_pylist()
    }
    return read_table(folder / "corpus.parquet").to_pylist(), queries, relevant


def run_benchmark(
    settings: Settings, setups: list[tuple[str, SearchMode, str | None]], batch: int = 256
) -> list[dict[str, object]]:
    """Index every abstract as one passage and score each setup on the 300 test claims."""
    folder = ROOT / "data" / "benchmarks" / "scifact"
    _download(folder)
    corpus, queries, relevant = _load(folder)
    results: list[dict[str, object]] = []
    with empty_index(settings) as (pool, pipeline):
        for start in range(0, len(corpus), batch):
            part = corpus[start : start + batch]
            texts = [f"{row['title']}\n{row['text']}" for row in part]
            vectors = pipeline.embedder.embed_passages(texts)
            for row, text, vector in zip(part, texts, vectors, strict=True):
                pipeline.store.add(
                    # The benchmark id travels in the file name.
                    filename=row["_id"],
                    file_type="txt",
                    size_bytes=len(text),
                    page_count=None,
                    content_hash=row["_id"],
                    metadata=DocumentMetadata(title=row["title"]),
                    chunks=[Chunk(0, row["text"], "", None, None, 0)],
                    searchable_texts=[text],
                    embeddings=vector[None, :],
                )
        remembered = {
            model: RememberingReranker(load_reranker(model)) for _, _, model in setups if model
        }
        for name, mode, reranker_model in setups:
            retriever = build_retriever(pool, pipeline.embedder, mode, None, settings.candidates)
            if reranker_model:
                retriever = replace(retriever, reranker=remembered[reranker_model])
            gains, recalls, ranks = [], [], []
            for query_id, wanted in relevant.items():
                found = retriever.retrieve(queries[query_id], 10)
                flags = [chunk.filename in wanted for chunk in found]
                gains.append(ndcg(flags, len(wanted), 10))
                recalls.append(sum(flags) / len(wanted))
                ranks.append(reciprocal_rank(flags))
            results.append(
                {
                    "name": name,
                    "ndcg@10": mean(gains),
                    "recall@10": mean(recalls),
                    "mrr@10": mean(ranks),
                }
            )
    return results
