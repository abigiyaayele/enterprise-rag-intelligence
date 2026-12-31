"""Upload the sample documents to a running API."""

import os

from app.core.samples import sample_files
from frontend.client import ApiError, RagClient


def main() -> None:
    client = RagClient(
        os.environ.get("RAG_API_URL", "http://localhost:8000"), os.environ.get("RAG_API_KEY")
    )
    for path in sample_files():
        try:
            document = client.upload(path.name, path.read_bytes(), None)
        except ApiError as exc:
            print(f"{path.name}: {exc}")
        else:
            print(f"{path.name}: {document['chunk_count']} passages")


if __name__ == "__main__":
    main()
