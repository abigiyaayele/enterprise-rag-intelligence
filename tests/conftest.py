import os
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.api.services import Services, build_services
from app.core.config import Settings
from app.storage.database import drop_schema, open_pool, sibling_database
from tests.fakes import OverlapReranker, ScriptedModel, WordEmbedder

POLICY = b"""# Travel Policy

Department: Finance
Effective date: 2025-01-01

## Hotels

The hotel limit in Nairobi is 145 USD per night. The hotel limit in London is 210 USD per night.

## Meals

The daily meal allowance is 55 USD for international trips.
"""
OLD_POLICY = b"""# Old Travel Policy

Department: Finance
Status: Superseded
Effective date: 2023-01-01

## Hotels

The hotel limit in Nairobi was 120 USD per night.
"""
SAFETY = b"""Safety Guide

Department: Operations

1. Forklifts

The forklift speed limit is 8 kilometres per hour inside the building.
"""


@pytest.fixture(scope="session")
def test_database_url() -> str:
    """A database of its own, so that tests can never delete real documents."""
    base = os.environ.get("RAG_DATABASE_URL", "postgresql://rag:rag@localhost:5433/rag")
    return sibling_database(base, suffix="_test")


@pytest.fixture
def settings(test_database_url: str) -> Settings:
    return Settings(
        _env_file=None,
        database_url=test_database_url,
        embedding_model="word-embedder",
        min_rerank_score=0.3,
        max_upload_mb=1,
        api_key=None,
    )


@pytest.fixture
def empty_database(test_database_url: str) -> str:
    pool = open_pool(test_database_url)
    drop_schema(pool)
    pool.close()
    return test_database_url


@pytest.fixture
def model() -> ScriptedModel:
    return ScriptedModel()


@pytest.fixture
def services(empty_database: str, settings: Settings, model: ScriptedModel) -> Iterator[Services]:
    services = build_services(settings, WordEmbedder(), OverlapReranker(), model)
    yield services
    services.pool.close()


@pytest.fixture
def client(services: Services) -> Iterator[TestClient]:
    with TestClient(create_app(lambda: services)) as client:
        yield client
