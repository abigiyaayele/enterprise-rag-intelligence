"""Application settings, read from environment variables that start with ``RAG_``."""

from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

SearchMode = Literal["semantic", "keyword", "hybrid"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5433/rag"
    log_level: str = "INFO"

    # Ingestion
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_tokens: int = Field(default=200, ge=50, le=2000)
    chunk_overlap: int = Field(default=40, ge=0)
    max_upload_mb: int = Field(default=20, ge=1)

    # Retrieval
    search_mode: SearchMode = "hybrid"
    rerank: bool = True
    reranker_model: str = "BAAI/bge-reranker-base"
    candidates: int = Field(default=20, ge=1, le=200)
    top_k: int = Field(default=5, ge=1, le=50)
    # Below this reranker score the best passage is treated as unrelated to the question.
    # docs/evaluation.md explains how the value was chosen.
    min_rerank_score: float = -3.0

    # Language model: any server with an OpenAI-compatible API
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: SecretStr = SecretStr("not-needed-for-local-models")
    llm_model: str = "qwen3.5:2b"
    # "none" turns off the thinking step of reasoning models. Set it to an empty value for a server
    # that does not know this option.
    llm_reasoning_effort: str = "none"
    llm_timeout_seconds: float = 120
    max_answer_tokens: int = Field(default=400, ge=16)
    max_context_tokens: int = Field(default=1500, ge=100)
    history_messages: int = Field(default=6, ge=0)

    # API. When a key is set, every request except /health must send it as X-API-Key.
    api_key: SecretStr | None = None

    @field_validator("api_key")
    @classmethod
    def _empty_key_means_no_key(cls, value: SecretStr | None) -> SecretStr | None:
        """Docker Compose passes an unset variable on as an empty text."""
        return value if value and value.get_secret_value() else None

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Self:
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("chunk_overlap must be smaller than chunk_tokens")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
