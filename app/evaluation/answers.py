"""Score complete answers: are they correct, supported by the sources, and cited properly?

No language model acts as the judge here. The models that run on a laptop are not reliable judges,
and a hosted judge would make the report depend on a paid service. Instead the facts are checked
against hand-written labels, and support is checked with a model trained for that one task.
``check_judge`` measures how far it can be trusted.
"""

import re
from dataclasses import asdict, dataclass
from functools import lru_cache

from app.evaluation.dataset import Question
from app.evaluation.metrics import mean, percentile
from app.generation.assistant import Answer, Assistant
from app.generation.citations import remove_citations
from app.ingestion.text import split_sentences
from app.retrieval.types import RetrievedChunk

# MiniCheck (Tang et al., 2024) was trained to check statements against documents. Two general
# language inference models were tried first and rejected half of the correct answers.
JUDGE_MODEL = "lytang/MiniCheck-RoBERTa-Large"


class SupportJudge:
    """Decides whether a passage supports a statement."""

    def __init__(self, model_name: str = JUDGE_MODEL) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()

    def supports(self, passages: list[str], statement: str) -> bool:
        texts = [f"{passage}{self._tokenizer.eos_token}{statement}" for passage in passages]
        if not texts:
            return False
        batch = self._tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=512
        )
        with self._torch.no_grad():
            supported = self._model(**batch).logits.softmax(dim=-1)[:, 1]
        return bool(supported.max() > 0.5)


load_judge = lru_cache(SupportJudge)


@dataclass(frozen=True)
class AnswerScore:
    question_id: str
    kind: str
    status: str
    answer: str
    # All expected facts are present. For an unanswerable question: the assistant declined.
    correct: bool
    # Share of sentences that a source passage supports. None when the assistant declined.
    faithfulness: float | None
    # Share of citations that point at a passage holding the labelled evidence.
    citation_precision: float | None
    # Share of the passages given to the model that hold the labelled evidence.
    context_precision: float | None
    prompt_tokens: int
    completion_tokens: int
    seconds: float


def score_answer(question: Question, answer: Answer, judge: SupportJudge) -> AnswerScore:
    declined = answer.status == "not_found"
    faithfulness = citation_precision = context_precision = None
    if not declined:
        statements = split_sentences(remove_citations(answer.text))
        statements = [s for s in statements if re.search(r"\w", s)]
        passages = [_as_passage(c) for c in answer.context]
        faithfulness = mean([float(judge.supports(passages, s)) for s in statements])
    if question.answerable:
        if not declined:
            relevant = [float(question.is_relevant(c.chunk)) for c in answer.citations]
            citation_precision = mean(relevant)
        if answer.context:
            context_precision = mean([float(question.is_relevant(c)) for c in answer.context])
        correct = not declined and question.states_facts(remove_citations(answer.text))
    else:
        correct = declined
    return AnswerScore(
        question_id=question.id,
        kind=question.kind,
        status=answer.status,
        answer=answer.text,
        correct=correct,
        faithfulness=faithfulness,
        citation_precision=citation_precision,
        context_precision=context_precision,
        prompt_tokens=answer.usage.prompt_tokens,
        completion_tokens=answer.usage.completion_tokens,
        seconds=round(answer.seconds, 2),
    )


def evaluate_answers(
    assistant: Assistant, questions: list[Question], judge: SupportJudge
) -> list[tuple[Answer, AnswerScore]]:
    results = []
    for question in questions:
        answer = assistant.answer(question.question, question.history, question.filters)
        results.append((answer, score_answer(question, answer, judge)))
    return results


def summarize(scores: list[AnswerScore]) -> dict[str, float]:
    answerable = [s for s in scores if s.kind != "unanswerable"]
    unanswerable = [s for s in scores if s.kind == "unanswerable"]
    called = [s for s in scores if s.completion_tokens]

    def average(values: list[float | None]) -> float:
        return mean([value for value in values if value is not None])

    return {
        "correct": mean([float(s.correct) for s in answerable]),
        "declined_unanswerable": mean([float(s.correct) for s in unanswerable]),
        "declined_answerable": mean([float(s.status == "not_found") for s in answerable]),
        "faithfulness": average([s.faithfulness for s in answerable]),
        "citation_precision": average([s.citation_precision for s in answerable]),
        "context_precision": average([s.context_precision for s in answerable]),
        "uncited": mean([float(s.status == "uncited") for s in answerable]),
        "seconds_p50": percentile([s.seconds for s in called], 50),
        "seconds_p95": percentile([s.seconds for s in called], 95),
        "prompt_tokens": mean([float(s.prompt_tokens) for s in called]),
        "completion_tokens": mean([float(s.completion_tokens) for s in called]),
    }


def check_judge(cases: list[tuple[str, str]], judge: SupportJudge) -> dict[str, float]:
    """Test the judge on known cases before trusting its scores.

    ``cases`` pairs a passage with a correct statement from it. The judge should accept each one,
    and should reject the same statement after one number in it was changed.
    """
    changed = [(passage, wrong) for passage, s in cases if (wrong := _change_number(s)) != s]
    return {
        "correct_cases": len(cases),
        "accepts_correct": mean([float(judge.supports([p], s)) for p, s in cases]),
        "wrong_cases": len(changed),
        "rejects_wrong": mean([float(not judge.supports([p], s)) for p, s in changed]),
    }


def judge_cases(
    questions: list[Question], scored: list[tuple[Answer, AnswerScore]]
) -> list[tuple[str, str]]:
    """Take answers whose facts match the labels, with the passage that holds the evidence."""
    cases = []
    for question, (answer, score) in zip(questions, scored, strict=True):
        text = remove_citations(answer.text)
        proof = [c for c in answer.context if question.is_relevant(c)]
        one_statement = len(split_sentences(text)) == 1 and len(question.evidence) == 1
        if question.answerable and score.correct and proof and one_statement:
            cases.append((_as_passage(proof[0]), text))
    return cases


def _change_number(statement: str) -> str:
    return re.sub(r"\d+", lambda match: str(int(match[0]) * 2 + 1), statement, count=1)


def _as_passage(chunk: RetrievedChunk) -> str:
    return f"{chunk.title}. {chunk.heading}.\n{chunk.text}"


def as_rows(scores: list[AnswerScore]) -> list[dict[str, object]]:
    return [asdict(score) for score in scores]
