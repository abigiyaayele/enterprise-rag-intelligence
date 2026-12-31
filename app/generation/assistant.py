"""Answer a question from the documents, with sources."""

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

from app.core.errors import LanguageModelError
from app.generation.citations import resolve_citations
from app.generation.llm import LanguageModel, Message, Usage, complete
from app.generation.prompts import (
    ANSWER_SYSTEM,
    NOT_FOUND,
    answer_messages,
    rewrite_messages,
    select_context,
)
from app.generation.safety import strip_images
from app.retrieval.retriever import Retriever
from app.retrieval.types import RetrievedChunk, SearchFilters
from app.storage.conversations import ConversationStore

logger = logging.getLogger(__name__)

# answered: at least one valid citation. uncited: text without a source, so the reader is warned.
# not_found: the documents do not hold the answer.
Status = Literal["answered", "uncited", "not_found"]


@dataclass(frozen=True)
class Citation:
    number: int
    chunk: RetrievedChunk


@dataclass(frozen=True)
class Answer:
    text: str
    status: Status
    citations: list[Citation]
    # The question that was searched for, after follow-up references were filled in.
    search_query: str
    context: list[RetrievedChunk] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    seconds: float = 0.0


@dataclass(frozen=True)
class Assistant:
    retriever: Retriever
    model: LanguageModel
    top_k: int
    min_rerank_score: float
    max_context_tokens: int
    max_answer_tokens: int
    system_prompt: str = ANSWER_SYSTEM

    def answer(
        self,
        question: str,
        history: list[Message] | None = None,
        filters: SearchFilters | None = None,
    ) -> Answer:
        for event in self.stream(question, history, filters):
            if isinstance(event, Answer):
                return event
        raise AssertionError("stream() always ends with an Answer")

    def stream(
        self,
        question: str,
        history: list[Message] | None = None,
        filters: SearchFilters | None = None,
    ) -> Iterator[str | Answer]:
        """Yield the text as it is written, then the checked Answer."""
        started = time.perf_counter()
        query, usage = self._standalone_question(question, history or [])
        found = self.retriever.retrieve(query, self.top_k, filters)

        if not self._is_relevant(found):
            logger.info("declined, because no passage is related to the question")
            yield NOT_FOUND
            yield Answer(
                NOT_FOUND, "not_found", [], query, [], usage, time.perf_counter() - started
            )
            return

        context = select_context(found, self.max_context_tokens)
        raw = ""
        for part in self.model.stream(
            answer_messages(query, context, self.system_prompt), self.max_answer_tokens
        ):
            if isinstance(part, Usage):
                usage += part
            else:
                raw += part
                yield part

        text, numbers = resolve_citations(strip_images(raw), len(context))
        status: Status
        if not text or _says_not_found(text, numbers):
            text, status, numbers = NOT_FOUND, "not_found", []
        else:
            status = "answered" if numbers else "uncited"
        answer = Answer(
            text=text,
            status=status,
            citations=[Citation(n, context[n - 1]) for n in numbers],
            search_query=query,
            context=context,
            usage=usage,
            seconds=time.perf_counter() - started,
        )
        # The question itself is not logged, because it can contain personal information.
        logger.info(
            "answered status=%s sources=%d prompt_tokens=%d completion_tokens=%d seconds=%.2f",
            status,
            len(numbers),
            usage.prompt_tokens,
            usage.completion_tokens,
            answer.seconds,
        )
        yield answer

    def _standalone_question(self, question: str, history: list[Message]) -> tuple[str, Usage]:
        """Fill in what a follow-up refers to: 'And for vaccines?' finds nothing by itself."""
        if not history:
            return question, Usage()
        try:
            rewritten, usage = complete(self.model, rewrite_messages(question, history), 120)
        except LanguageModelError:
            logger.warning("could not rewrite the follow-up question, searching for it as written")
            return question, Usage()
        # A long result means the model started to answer instead of rewriting.
        usable = 0 < len(rewritten) <= 400 and "\n" not in rewritten
        return (rewritten if usable else question), usage

    def _is_relevant(self, found: list[RetrievedChunk]) -> bool:
        if not found:
            return False
        # Only the reranker's score has a scale that means the same for every question.
        return self.retriever.reranker is None or found[0].score >= self.min_rerank_score


def _says_not_found(text: str, cited: list[int]) -> bool:
    """Recognise a refusal, also when the model adds words around the agreed sentence.

    A longer answer that cites sources and only mentions a missing detail still counts as an answer.
    """
    refusal = "could not find this in" in text.lower()
    return refusal and (not cited or len(text) < 2 * len(NOT_FOUND))


@dataclass(frozen=True)
class ChatService:
    """Adds stored conversations around the assistant."""

    assistant: Assistant
    conversations: ConversationStore
    history_messages: int

    def stream(
        self, question: str, conversation_id: UUID | None, filters: SearchFilters
    ) -> tuple[UUID, Iterator[str | Answer]]:
        """Check the conversation first, so that a wrong id fails before any text is sent."""
        history: list[Message] = []
        if conversation_id is None:
            conversation_id = self.conversations.create()
        else:
            rows = self.conversations.messages(conversation_id, last=self.history_messages)
            history = [{"role": row["role"], "content": row["content"]} for row in rows]
        return conversation_id, self._run(question, conversation_id, history, filters)

    def _run(
        self, question: str, conversation_id: UUID, history: list[Message], filters: SearchFilters
    ) -> Iterator[str | Answer]:
        for event in self.assistant.stream(question, history, filters):
            if isinstance(event, Answer):
                # The passages are not copied, so deleting a document also removes its text here.
                citations = [
                    {
                        "number": c.number,
                        "document_id": str(c.chunk.document_id),
                        "title": c.chunk.title,
                        "location": c.chunk.location,
                    }
                    for c in event.citations
                ]
                self.conversations.add_turn(conversation_id, question, event.text, citations)
            yield event
