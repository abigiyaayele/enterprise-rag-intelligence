"""The evaluation questions and the rules for judging passages and answers against them."""

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from app.core.samples import ROOT
from app.generation.llm import Message
from app.retrieval.types import RetrievedChunk, SearchFilters

QUESTIONS_FILE = ROOT / "data" / "evaluation" / "questions.yaml"


@dataclass(frozen=True)
class Evidence:
    document: str
    quote: str

    def is_in(self, chunk: RetrievedChunk) -> bool:
        return chunk.filename == self.document and squash(self.quote) in squash(chunk.text)


@dataclass(frozen=True)
class Question:
    id: str
    split: str
    question: str
    answer: str
    facts: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    history: list[Message] = field(default_factory=list)
    include_superseded: bool = False

    @property
    def kind(self) -> str:
        return self.id.rsplit("-", 1)[0]

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)

    @property
    def filters(self) -> SearchFilters:
        return SearchFilters(include_superseded=self.include_superseded)

    def is_relevant(self, chunk: RetrievedChunk) -> bool:
        return any(evidence.is_in(chunk) for evidence in self.evidence)

    def states_facts(self, answer: str) -> bool:
        """Check that the answer contains every required fact as whole words."""
        text = re.sub(r"(?<=\d),(?=\d{3})", "", answer.lower())
        return all(re.search(rf"(?<![\w.])(?:{fact})(?!\w)", text) for fact in self.facts)


def squash(text: str) -> str:
    return " ".join(text.lower().split())


def load_questions(path: Path = QUESTIONS_FILE) -> list[Question]:
    questions = []
    for row in yaml.safe_load(path.read_text(encoding="utf-8")):
        row["evidence"] = [Evidence(**item) for item in row.get("evidence", [])]
        questions.append(Question(**row))
    return questions
