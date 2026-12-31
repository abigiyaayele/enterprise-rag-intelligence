"""Chat history, which lets a follow-up question refer to earlier ones."""

from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb

from app.core.errors import NotFoundError
from app.storage.database import Pool


class ConversationStore:
    def __init__(self, pool: Pool) -> None:
        self._pool = pool

    def create(self) -> UUID:
        with self._pool.connection() as connection:
            row = connection.execute(
                "INSERT INTO conversations DEFAULT VALUES RETURNING id"
            ).fetchone()
        assert row is not None  # noqa: S101 - INSERT ... RETURNING always gives a row
        return row["id"]

    def messages(self, conversation_id: UUID, last: int | None = None) -> list[dict[str, Any]]:
        """Return messages from oldest to newest, or only the ``last`` few of them."""
        with self._pool.connection() as connection:
            exists = connection.execute(
                "SELECT 1 FROM conversations WHERE id = %s", (conversation_id,)
            ).fetchone()
            if not exists:
                raise NotFoundError(f"Conversation {conversation_id} does not exist.")
            rows = connection.execute(
                """SELECT role, content, citations, created_at FROM messages
                   WHERE conversation_id = %s ORDER BY id DESC LIMIT %s""",
                (conversation_id, last),
            ).fetchall()
        return rows[::-1]

    def add_turn(
        self, conversation_id: UUID, question: str, answer: str, citations: list[dict[str, Any]]
    ) -> None:
        with self._pool.connection() as connection, connection.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO messages (conversation_id, role, content, citations)
                   VALUES (%s, %s, %s, %s)""",
                [
                    (conversation_id, "user", question, Jsonb([])),
                    (conversation_id, "assistant", answer, Jsonb(citations)),
                ],
            )

    def delete(self, conversation_id: UUID) -> None:
        with self._pool.connection() as connection:
            cursor = connection.execute(
                "DELETE FROM conversations WHERE id = %s", (conversation_id,)
            )
            if cursor.rowcount == 0:
                raise NotFoundError(f"Conversation {conversation_id} does not exist.")
