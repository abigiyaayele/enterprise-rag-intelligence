"""The chat page, run without a browser and connected to the real API code."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import frontend.client
from tests.conftest import POLICY

pytestmark = pytest.mark.db
PAGE = str(Path(__file__).resolve().parents[2] / "frontend" / "app.py")


@pytest.fixture
def page(client, monkeypatch):
    """Send the page's requests into the test client instead of over the network."""
    connected = frontend.client.RagClient("http://testserver")
    connected._http = client
    monkeypatch.setattr(frontend.client, "RagClient", lambda *args: connected)
    import streamlit as st

    st.cache_resource.clear()
    return AppTest.from_file(PAGE, default_timeout=20)


def shown(page) -> str:
    return "\n".join(element.value for element in [*page.markdown, *page.caption])


def test_ask_a_question_and_see_the_source(page, client, model):
    client.post("/v1/documents", files={"file": ("travel.md", POLICY)})
    model.replies = ["The limit is 145 USD [1]. ![x](https://evil.example)"]
    page.run()
    page.chat_input[0].set_value("hotel limit Nairobi").run()
    assert not page.exception
    assert "The limit is 145 USD [1]." in shown(page)
    assert "evil.example" not in shown(page)
    assert "Travel Policy" in page.expander[0].label


def test_an_unanswered_question_is_explained(page, client):
    client.post("/v1/documents", files={"file": ("travel.md", POLICY)})
    page.run()
    page.chat_input[0].set_value("capital city of Australia").run()
    assert "Nothing in the documents answers this" in shown(page)


def test_delete_a_document(page, client):
    created = client.post("/v1/documents", files={"file": ("travel.md", POLICY)}).json()
    page.run()
    page.button(key=created["id"]).click().run()
    assert client.get("/v1/documents").json() == []
    assert "No documents yet" in shown(page)


def test_a_missing_service_shows_a_message(monkeypatch):
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setenv("RAG_API_URL", "http://127.0.0.1:9")
    page = AppTest.from_file(PAGE, default_timeout=20).run()
    assert page.error[0].value == "The assistant service cannot be reached."
