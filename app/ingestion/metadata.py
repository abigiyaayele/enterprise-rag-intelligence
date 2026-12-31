"""Read the control fields that company documents print on their first page."""

import re
from datetime import date
from pathlib import PurePath

from app.ingestion.types import Block, DocumentMetadata, ParsedDocument

_FIELD = re.compile(
    r"^(Document ID|Department|Version|Status|Effective date|Owner): (.+)$", re.IGNORECASE
)
# Control fields sit at the top. Looking further down would pick up ordinary sentences.
_HEADER_BLOCKS = 12
_INACTIVE = {"superseded", "withdrawn", "obsolete", "archived"}


def extract_metadata(
    filename: str, parsed: ParsedDocument, department: str | None = None
) -> tuple[DocumentMetadata, list[Block]]:
    """Return the metadata and the blocks that are real content.

    A department given by the person who uploads the file wins over the one in the text.
    """
    fields: dict[str, str] = {}
    content: list[Block] = []
    for position, block in enumerate(parsed.blocks):
        match = _FIELD.match(block.text) if position < _HEADER_BLOCKS else None
        if match:
            fields[match[1].lower()] = match[2].strip()
        else:
            content.append(block)

    title = parsed.title or PurePath(filename).stem.replace("-", " ").replace("_", " ").title()
    # Some PDF layouts repeat the title as the first line of the body.
    if content and content[0].text == title and len(content) > 1:
        content = content[1:]

    status = "superseded" if fields.get("status", "").lower() in _INACTIVE else "active"
    metadata = DocumentMetadata(
        title=title,
        department=department or fields.get("department"),
        status=status,
        effective_date=_parse_date(fields.get("effective date")),
        extra={k: v for k, v in fields.items() if k in ("document id", "version", "owner")},
    )
    return metadata, content or parsed.blocks


def _parse_date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None
