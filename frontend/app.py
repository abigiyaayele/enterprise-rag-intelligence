"""Chat interface. Start it with ``streamlit run frontend/app.py``."""

import os
import re
import sys
from pathlib import Path
from typing import Any

import streamlit as st

# Streamlit puts only this folder on the import path, not the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frontend.client import ApiError, RagClient

EXAMPLES = [
    "What is the hotel limit in Nairobi?",
    "A fridge alarm went off. What do I do first?",
    "Who approves a purchase of 30,000 USD?",
]
STATUS_NOTES = {
    "uncited": "This answer names no source. Check it before you use it.",
    "not_found": "Nothing in the documents answers this. Try other words or change the filters.",
}
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)?")


@st.cache_resource
def get_client() -> RagClient:
    return RagClient(
        os.environ.get("RAG_API_URL", "http://localhost:8000"), os.environ.get("RAG_API_KEY")
    )


def safe_markdown(text: str) -> str:
    """Show text without loading images, and without turning '$' into a formula."""
    return _IMAGE.sub("", text).replace("$", "\\$")


def show_sources(citations: list[dict[str, Any]]) -> None:
    for source in citations:
        label = f"[{source['number']}] {source['title']}"
        if source["location"]:
            label += f" · {source['location']}"
        with st.expander(label):
            st.text(source["text"])
            st.caption(source["filename"])


def show_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        st.markdown(safe_markdown(message["text"]))
        if note := STATUS_NOTES.get(message.get("status", "")):
            st.caption(note)
        show_sources(message.get("citations", []))


def documents_panel(client: RagClient, documents: list[dict[str, Any]]) -> None:
    st.subheader("Documents")
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader(
            "Add files", type=["pdf", "docx", "md", "txt"], accept_multiple_files=True
        )
        department = st.text_input("Department (optional)")
        if st.form_submit_button("Add to documents") and files:
            for file in files:
                try:
                    with st.spinner(f"Indexing {file.name}"):
                        client.upload(file.name, file.getvalue(), department.strip() or None)
                except ApiError as exc:
                    st.error(f"{file.name}: {exc}")
                else:
                    st.success(f"{file.name} is ready.")
            documents[:] = client.documents()

    if not documents:
        st.caption("No documents yet. Upload one to start.")
    for document in documents:
        text, button = st.columns([5, 1], vertical_alignment="center")
        details = [document["file_type"].upper(), document["department"]]
        if document["status"] == "superseded":
            details.append("old version")
        text.markdown(f"**{safe_markdown(document['title'])}**")
        text.caption(" · ".join(filter(None, details)))
        with button.popover("", icon=":material/delete:", help="Delete this document"):
            st.write("Delete this document and everything indexed from it?")
            if st.button("Delete", key=document["id"]):
                client.delete(document["id"])
                st.rerun()


def filters_panel(documents: list[dict[str, Any]]) -> dict[str, Any]:
    st.subheader("Search in")
    departments = sorted({d["department"] for d in documents if d["department"]})
    chosen = st.multiselect("Departments", departments, placeholder="All departments")
    old = st.toggle("Include old versions", help="Search replaced policies as well.")
    return {"departments": chosen or None, "include_superseded": old}


def answer_question(client: RagClient, question: str, filters: dict[str, Any]) -> None:
    messages = st.session_state.messages
    messages.append({"role": "user", "text": question})
    show_message(messages[-1])
    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.caption("Searching the documents")
        text = ""
        try:
            for name, data in client.ask(question, st.session_state.conversation_id, filters):
                if name == "token":
                    text += data["text"]
                    placeholder.markdown(safe_markdown(text))
                elif name == "answer":
                    st.session_state.conversation_id = data["conversation_id"]
                    messages.append(
                        {
                            "role": "assistant",
                            "text": data["answer"],
                            "status": data["status"],
                            "citations": data["citations"],
                        }
                    )
        except ApiError as exc:
            messages.pop()
            placeholder.error(str(exc))
            return
    # Draw again from the stored message: the final text can differ from the streamed text,
    # because citations to sources that do not exist are removed at the end.
    st.rerun()


def main() -> None:
    st.set_page_config(page_title="Knowledge assistant", page_icon=":material/menu_book:")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("conversation_id", None)
    client = get_client()

    st.title("Knowledge assistant")
    try:
        documents = client.documents()
    except ApiError as exc:
        st.error(str(exc))
        st.stop()

    with st.sidebar:
        if st.button("New conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.conversation_id = None
        filters = filters_panel(documents)
        documents_panel(client, documents)

    question = st.chat_input("Ask about a policy or procedure")
    if not st.session_state.messages and not question:
        st.write("Ask a question and get an answer with its sources from the company documents.")
        for example in EXAMPLES:
            if st.button(example):
                question = example
    for message in st.session_state.messages:
        show_message(message)
    if question:
        answer_question(client, question, filters)


main()
