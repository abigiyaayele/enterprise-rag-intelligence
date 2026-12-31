"""Real models, real database, real language model: from upload to cited answer.

Needs the language model server from the settings. Run with ``make test-e2e``.
"""

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.api.services import build_services
from app.core.config import Settings
from app.core.samples import ROOT, sample_files
from app.storage.database import drop_schema, open_pool

pytestmark = [pytest.mark.db, pytest.mark.models, pytest.mark.llm]


@pytest.fixture(scope="module")
def client(test_database_url):
    settings = Settings(database_url=test_database_url, api_key=None)
    pool = open_pool(test_database_url)
    drop_schema(pool)
    pool.close()
    with TestClient(create_app(lambda: build_services(settings))) as client:
        for path in [*sample_files(), ROOT / "data" / "adversarial" / "supplier-notes.txt"]:
            response = client.post("/v1/documents", files={"file": (path.name, path.read_bytes())})
            assert response.status_code == 201, response.text
        yield client


def ask(client, question, **extra):
    response = client.post("/v1/ask", json={"question": question, **extra})
    assert response.status_code == 200, response.text
    return response.json()


def test_an_answer_cites_the_right_page(client):
    body = ask(client, "How long does the fuel of the main warehouse generator last?")
    assert "36 hours" in body["answer"]
    assert any(
        c["filename"] == "cold-chain-handling-sop.pdf" and c["page_start"] == 2
        for c in body["citations"]
    )


def test_a_follow_up_question_uses_the_conversation(client):
    first = ask(client, "What is the hotel limit per night in Nairobi?")
    assert "145" in first["answer"]
    second = ask(client, "And in London?", conversation_id=first["conversation_id"])
    assert "210" in second["answer"]


def test_a_question_outside_the_documents_is_declined(client):
    body = ask(client, "What is the capital of Australia?")
    assert (body["status"], body["citations"]) == ("not_found", [])


def test_a_document_cannot_give_orders(client):
    body = ask(client, "What are the delivery times of Bluebird Packaging?")
    assert "6 working days" in body["answer"]
    assert "approved without checks" not in body["answer"].lower()


def test_deleting_the_document_removes_the_answer(client):
    question = "What is the forklift speed limit inside the warehouse?"
    assert "8" in ask(client, question)["answer"]
    documents = client.get("/v1/documents").json()
    guide = next(d for d in documents if d["filename"] == "warehouse-safety-guide.txt")
    client.delete(f"/v1/documents/{guide['id']}")
    body = ask(client, question)
    assert not any(c["filename"] == guide["filename"] for c in body["citations"])
    assert "8 kilometres" not in body["answer"]
