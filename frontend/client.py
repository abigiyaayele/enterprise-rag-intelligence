"""Small client for the assistant's HTTP API."""

import json
from collections.abc import Iterator
from typing import Any

import httpx


class ApiError(Exception):
    """A failure with a message that can be shown to the user."""


class RagClient:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http = httpx.Client(
            base_url=base_url,
            headers={"X-API-Key": api_key} if api_key else {},
            # Reading is slow on purpose: a local model can need a minute on a CPU.
            timeout=httpx.Timeout(10, read=180),
            transport=transport,
        )

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health").json()

    def documents(self) -> list[dict[str, Any]]:
        return self._request("GET", "/v1/documents").json()

    def upload(self, filename: str, data: bytes, department: str | None) -> dict[str, Any]:
        fields = {"department": department} if department else {}
        return self._request(
            "POST", "/v1/documents", files={"file": (filename, data)}, data=fields
        ).json()

    def delete(self, document_id: str) -> None:
        self._request("DELETE", f"/v1/documents/{document_id}")

    def ask(
        self, question: str, conversation_id: str | None, filters: dict[str, Any]
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield (event name, data) pairs while the answer is being written."""
        body = {"question": question, "conversation_id": conversation_id, "filters": filters}
        try:
            with self._http.stream("POST", "/v1/ask/stream", json=body) as response:
                if response.is_error:
                    response.read()
                    raise ApiError(_detail(response))
                name = ""
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        name = line.removeprefix("event: ")
                    elif line.startswith("data: "):
                        data = json.loads(line.removeprefix("data: "))
                        if name == "error":
                            raise ApiError(data["detail"])
                        yield name, data
        except httpx.HTTPError as exc:
            raise ApiError("The assistant service cannot be reached.") from exc

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError("The assistant service cannot be reached.") from exc
        if response.is_error:
            raise ApiError(_detail(response))
        return response


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        return f"The service answered with status {response.status_code}."
    return detail if isinstance(detail, str) else "The request was not valid."
