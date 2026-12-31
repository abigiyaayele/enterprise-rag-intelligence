"""Errors that callers can act on. The API layer maps each one to an HTTP status."""


class RagError(Exception):
    """Base class for expected failures."""


class UnsupportedFileError(RagError):
    """The file type is not one we can read."""


class DocumentParseError(RagError):
    """The file is damaged, encrypted, empty or has no readable text."""


class DuplicateDocumentError(RagError):
    """A document with the same text is already indexed."""

    def __init__(self, existing_id: str) -> None:
        super().__init__(f"This content is already indexed as document {existing_id}.")
        self.existing_id = existing_id


class NotFoundError(RagError):
    """The requested document or conversation does not exist."""


class IndexMismatchError(RagError):
    """The index was built with different embedding or chunk settings."""


class LanguageModelError(RagError):
    """The language model server failed or could not be reached."""
