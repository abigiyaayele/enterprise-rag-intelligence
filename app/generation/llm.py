"""Client for any language model server that offers an OpenAI-compatible API."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import openai

from app.core.config import Settings
from app.core.errors import LanguageModelError

Message = dict[str, str]


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
        )


class LanguageModel(Protocol):
    def stream(self, messages: list[Message], max_tokens: int) -> Iterator[str | Usage]:
        """Yield pieces of text, then the token usage once at the end."""
        ...

    def is_available(self) -> bool: ...


def complete(model: LanguageModel, messages: list[Message], max_tokens: int) -> tuple[str, Usage]:
    """Collect a whole answer from the stream."""
    text, usage = "", Usage()
    for part in model.stream(messages, max_tokens):
        if isinstance(part, Usage):
            usage += part
        else:
            text += part
    return text.strip(), usage


class OpenAICompatibleModel:
    def __init__(self, settings: Settings) -> None:
        self._model = settings.llm_model
        self._extra = (
            {"reasoning_effort": settings.llm_reasoning_effort}
            if settings.llm_reasoning_effort
            else {}
        )
        self._client = openai.OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key.get_secret_value(),
            timeout=settings.llm_timeout_seconds,
            max_retries=1,
        )

    def stream(self, messages: list[Message], max_tokens: int) -> Iterator[str | Usage]:
        try:
            stream = self._client.chat.completions.create(  # type: ignore[call-overload]
                model=self._model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0,
                seed=0,
                stream=True,
                stream_options={"include_usage": True},
                extra_body=self._extra,
            )
            for event in stream:
                if event.choices and event.choices[0].delta.content:
                    yield event.choices[0].delta.content
                if event.usage:
                    yield Usage(event.usage.prompt_tokens, event.usage.completion_tokens)
        except openai.APIConnectionError as exc:
            raise LanguageModelError("The language model server cannot be reached.") from exc
        except openai.APIError as exc:
            raise LanguageModelError(f"The language model failed: {exc.message}") from exc

    def is_available(self) -> bool:
        """Check that the server answers and has the configured model."""
        try:
            models = self._client.with_options(timeout=5, max_retries=0).models.list()
            return any(model.id == self._model for model in models)
        except openai.APIError:
            return False
