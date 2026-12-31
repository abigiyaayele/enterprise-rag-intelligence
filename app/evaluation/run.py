"""Run the experiments and save the results.

    python -m app.evaluation.run search      sample documents, about 2 minutes
    python -m app.evaluation.run benchmark   public SciFact benchmark, about an hour on 4 CPU cores
    python -m app.evaluation.run answers     needs the language models, about 10 minutes for each
    python -m app.evaluation.run timing      default setup only, about 3 minutes

Each command writes ``reports/<name>.json`` and prints a table. docs/evaluation.md explains them.
"""

import argparse
import json
import platform
from collections.abc import Callable
from typing import Any

from app.core.config import Settings
from app.core.logging import configure_logging
from app.core.samples import ROOT, sample_files
from app.evaluation.answers import (
    as_rows,
    check_judge,
    evaluate_answers,
    judge_cases,
    load_judge,
    summarize,
)
from app.evaluation.benchmark import run_benchmark
from app.evaluation.dataset import Question, load_questions
from app.evaluation.metrics import confidence_interval, mean, percentile
from app.evaluation.retrieval import RetrievalConfig, build_retriever, run_retrieval_experiments
from app.evaluation.workspace import empty_index
from app.generation.assistant import Assistant
from app.generation.llm import OpenAICompatibleModel
from app.generation.prompts import ANSWER_SYSTEM
from app.retrieval.types import RetrievedChunk

REPORTS = ROOT / "reports"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
SMALL_RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
LARGE_RERANKER = "BAAI/bge-reranker-base"

SEARCH_CONFIGS = [
    # Chunking, measured with plain semantic search so that nothing else hides the effect.
    RetrievalConfig("size only, 100 tokens", chunk_tokens=100, chunk_overlap=20,
                    respect_headings=False, index_headings=False, mode="semantic"),
    RetrievalConfig("size only, 200 tokens", respect_headings=False, index_headings=False,
                    mode="semantic"),
    RetrievalConfig("size only, 200 tokens, no overlap", chunk_overlap=0, respect_headings=False,
                    index_headings=False, mode="semantic"),
    RetrievalConfig("size only, 400 tokens", chunk_tokens=400, chunk_overlap=80,
                    respect_headings=False, index_headings=False, mode="semantic"),
    RetrievalConfig("by section", index_headings=False, mode="semantic"),
    RetrievalConfig("by section + title and heading", mode="semantic"),
    # Embedding model
    RetrievalConfig("MiniLM embeddings", MINILM, mode="semantic"),
    # Search mode and reranking
    RetrievalConfig("keyword", mode="keyword"),
    RetrievalConfig("hybrid", mode="hybrid"),
    RetrievalConfig("hybrid + small reranker", reranker_model=SMALL_RERANKER),
    RetrievalConfig("hybrid + large reranker", reranker_model=LARGE_RERANKER),
]  # fmt: skip

SHORT_PROMPT = (
    "Answer the question using the numbered sources. Cite them like [1]. If the answer is not in "
    "the sources, reply with exactly: I could not find this in the available documents."
)
# name, model, system prompt
ANSWER_CONFIGS = [
    ("Qwen3.5 2B", "qwen3.5:2b", ANSWER_SYSTEM),
    ("Qwen3.5 2B, short prompt", "qwen3.5:2b", SHORT_PROMPT),
    ("Qwen2.5 1.5B", "qwen2.5:1.5b", ANSWER_SYSTEM),
    ("Llama 3.2 3B", "llama3.2:3b", ANSWER_SYSTEM),
]


def search(settings: Settings, _: argparse.Namespace) -> dict[str, Any]:
    results = run_retrieval_experiments(settings, SEARCH_CONFIGS, load_questions())
    for split in ("dev", "test"):
        print(f"\n{split} questions")
        _table([{"name": r["name"], **r[split]} for r in results])  # type: ignore[dict-item]
    return {"results": results}


def benchmark(settings: Settings, _: argparse.Namespace) -> dict[str, Any]:
    small = run_benchmark(settings.model_copy(update={"embedding_model": MINILM}), [
        ("MiniLM semantic", "semantic", None),
    ])  # fmt: skip
    default = run_benchmark(settings, [
        ("keyword (BM25)", "keyword", None),
        ("BGE semantic", "semantic", None),
        ("BGE hybrid", "hybrid", None),
        ("BGE hybrid + small reranker", "hybrid", SMALL_RERANKER),
        ("BGE hybrid + large reranker", "hybrid", LARGE_RERANKER),
    ])  # fmt: skip
    _table(small + default)
    return {"results": small + default}


def timing(settings: Settings, _: argparse.Namespace) -> dict[str, Any]:
    """Time the default setup with nothing else running, and test follow-ups without rewriting."""
    questions = [q for q in load_questions() if q.answerable]
    with empty_index(settings) as (pool, pipeline):
        for path in sample_files():
            pipeline.ingest(path.name, path.read_bytes())
        retriever = build_retriever(
            pool,
            pipeline.embedder,
            settings.search_mode,
            settings.reranker_model if settings.rerank else None,
            settings.candidates,
        )
        assistant = Assistant(
            retriever,
            OpenAICompatibleModel(settings),
            settings.top_k,
            settings.min_rerank_score,
            settings.max_context_tokens,
            settings.max_answer_tokens,
        )
        assistant.answer(questions[0].question)
        seconds = [
            assistant.answer(q.question, q.history, q.filters).seconds
            for q in questions
            if q.split == "test"
        ]
        follow_ups = [q for q in questions if q.history]
        alone = [q.states_facts(assistant.answer(q.question).text) for q in follow_ups]
    result = {
        "questions": len(seconds),
        "seconds_p50": percentile(seconds, 50),
        "seconds_p95": percentile(seconds, 95),
        "follow_ups": len(follow_ups),
        "correct_without_rewriting": sum(alone),
    }
    print(result)
    return result


def answers(settings: Settings, options: argparse.Namespace) -> dict[str, Any]:
    questions = [q for q in load_questions() if options.split in ("all", q.split)]
    judge = load_judge()
    report: dict[str, Any] = {"results": []}
    cases: list[tuple[str, str]] = []
    with empty_index(settings) as (pool, pipeline):
        for path in sample_files():
            pipeline.ingest(path.name, path.read_bytes())
        retriever = build_retriever(
            pool,
            pipeline.embedder,
            settings.search_mode,
            settings.reranker_model if settings.rerank else None,
            settings.candidates,
        )
        for name, model_name, prompt in ANSWER_CONFIGS:
            if options.only and options.only not in name:
                continue
            model = OpenAICompatibleModel(settings.model_copy(update={"llm_model": model_name}))
            assistant = Assistant(
                retriever,
                model,
                settings.top_k,
                settings.min_rerank_score,
                settings.max_context_tokens,
                settings.max_answer_tokens,
                prompt,
            )
            assistant.answer(questions[0].question)  # Loads the model, so it is not timed below.
            scored = evaluate_answers(assistant, questions, judge)
            cases += judge_cases(questions, scored)
            scores = [score for _, score in scored]
            follow_ups = [(q, a) for q, (a, _) in zip(questions, scored, strict=True) if q.history]
            by_split = {
                split: summarize(chosen)
                for split in ("dev", "test")
                if (
                    chosen := [
                        s for q, s in zip(questions, scores, strict=True) if q.split == split
                    ]
                )
            }
            correct = [float(s.correct) for s in scores]
            report["results"].append(
                {
                    "name": name,
                    **by_split,
                    "all": summarize(scores),
                    "correct_interval": confidence_interval(correct),
                    "follow_ups": {
                        "found_as_written": mean(
                            [_finds(q, retriever.retrieve(q.question, 5)) for q, _ in follow_ups]
                        ),
                        "found_after_rewriting": mean(
                            [
                                _finds(q, retriever.retrieve(a.search_query, 5))
                                for q, a in follow_ups
                            ]
                        ),
                    },
                    "answers": as_rows(scores),
                }
            )
            _table([{"name": f"{name} ({split})", **by_split[split]} for split in by_split])
            print(report["results"][-1]["follow_ups"])
    report["judge"] = check_judge(sorted(set(cases)), judge)
    print("judge check:", report["judge"])
    return report


def _finds(question: Question, chunks: list[RetrievedChunk]) -> float:
    return float(any(question.is_relevant(chunk) for chunk in chunks))


def _table(rows: list[dict[str, Any]]) -> None:
    columns = [c for c in rows[0] if c != "name"]
    print("| | " + " | ".join(columns) + " |")
    print("|---" * (len(columns) + 1) + "|")
    for row in rows:
        cells = [f"{row[c]:.0f}" if row[c] >= 10 else f"{row[c]:.3f}" for c in columns]
        print(f"| {row['name']} | " + " | ".join(cells) + " |", flush=True)


COMMANDS: dict[str, Callable[[Settings, argparse.Namespace], dict[str, Any]]] = {
    "search": search,
    "benchmark": benchmark,
    "answers": answers,
    "timing": timing,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="all")
    parser.add_argument("--only", help="answers: run only the configurations with this in the name")
    options = parser.parse_args()
    settings = Settings()
    configure_logging("WARNING")
    report = COMMANDS[options.command](settings, options)
    # A partial run is for trying things out and must not replace the full report.
    if options.split == "all" and not options.only:
        report["machine"] = f"{platform.machine()}, Python {platform.python_version()}, CPU only"
        REPORTS.mkdir(exist_ok=True)
        path = REPORTS / f"{options.command}.json"
        path.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
