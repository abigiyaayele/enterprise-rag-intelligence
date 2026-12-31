"""Turn an uploaded file into text blocks that remember their heading and page."""

import io
import re
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import PurePath

from docx import Document as open_docx
from docx.table import Table
from pypdf import PdfReader

from app.core.errors import DocumentParseError, UnsupportedFileError
from app.ingestion.text import normalize
from app.ingestion.types import Block, ParsedDocument

MAX_PDF_PAGES = 2000
# A small .docx can unpack to gigabytes, so the unpacked size is checked first.
MAX_DOCX_UNPACKED_BYTES = 200 * 1024 * 1024

_NUMBERED_HEADING = re.compile(r"^\d{1,2}(\.\d{1,2}){0,3}\.?\s+[A-Z][^.!?:;]{1,78}$")
_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_LIST_ITEM = re.compile(r"^([-*•]|\d{1,2}[.)])\s+")
_FIELD_LINE = re.compile(r"^[A-Z][A-Za-z ]{1,24}: \S")
_TABLE_RULE = re.compile(r"^\|?[\s:|-]+\|?$")


def parse(filename: str, data: bytes) -> ParsedDocument:
    """Read a file by its extension. Raises a RagError the user can understand."""
    extension = PurePath(filename).suffix.lower()
    parser = _PARSERS.get(extension)
    if parser is None:
        supported = ", ".join(sorted(_PARSERS))
        raise UnsupportedFileError(f"Cannot read '{extension}' files. Supported: {supported}.")
    if not data:
        raise DocumentParseError("The file is empty.")

    parsed = parser(data)
    parsed.blocks = [b for b in parsed.blocks if any(ch.isalnum() for ch in b.text)]
    if not parsed.blocks:
        raise DocumentParseError(
            "No readable text was found. A scanned document needs text recognition (OCR) first."
        )
    return parsed


def table_row(headers: list[str], cells: list[str]) -> str:
    """Write a table row as 'header: value' pairs so that it makes sense on its own."""
    pairs = zip(headers, cells, strict=False)
    return "; ".join(f"{h}: {c}" if h else c for h, c in pairs if c) + "."


# --- PDF -------------------------------------------------------------------------------------


def _parse_pdf(data: bytes) -> ParsedDocument:
    if not data.lstrip()[:5] == b"%PDF-":
        raise DocumentParseError("The file is not a valid PDF.")
    try:
        reader = PdfReader(io.BytesIO(data))
        # Many PDFs are "encrypted" with an empty password only to restrict printing.
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentParseError("The PDF is protected by a password.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise DocumentParseError(f"The PDF has more than {MAX_PDF_PAGES} pages.")
        pages = [normalize(page.extract_text() or "").split("\n") for page in reader.pages]
        title = (reader.metadata.title if reader.metadata else None) or None
    except DocumentParseError:
        raise
    # pypdf raises many unrelated exception types on damaged input.
    except Exception as exc:
        raise DocumentParseError("The PDF is damaged and could not be read.") from exc

    repeated = _repeated_lines(pages)
    blocks: list[Block] = []
    heading = ""
    for number, lines in enumerate(pages, start=1):
        kept = [line for line in lines if _line_key(line) not in repeated]
        page_blocks, heading = _blocks_from_lines(_join_wrapped_lines(kept), heading, number)
        blocks.extend(page_blocks)
    return ParsedDocument(blocks, page_count=len(pages), title=title)


def _line_key(line: str) -> str:
    """Compare lines without their digits, so that 'Page 1' and 'Page 2' match."""
    return re.sub(r"\d+", "#", line)


def _repeated_lines(pages: list[list[str]]) -> set[str]:
    """Find running headers and footers: edge lines that appear on most pages."""
    if len(pages) < 2:
        return set()
    counts: Counter[str] = Counter()
    for lines in pages:
        filled = [line for line in lines if line]
        counts.update({_line_key(line) for line in filled[:2] + filled[-2:]})
    return {key for key, n in counts.items() if n >= 0.6 * len(pages)}


def _join_wrapped_lines(lines: list[str]) -> list[str]:
    """Rebuild paragraphs from the visual lines of a PDF page.

    A line continues on the next one when it is nearly as long as the longest line on the page.
    Headings, list items and 'Field: value' lines always start a new paragraph.
    """
    width = max((len(line) for line in lines), default=0)
    paragraphs: list[str] = []
    open_paragraph = False
    for line in lines:
        if not line:
            open_paragraph = False
            continue
        starts_new = (
            _NUMBERED_HEADING.match(line) or _LIST_ITEM.match(line) or _FIELD_LINE.match(line)
        )
        if open_paragraph and not starts_new:
            previous = paragraphs[-1]
            # "tempera-" + "ture" was split by the layout; "cold-" + "Chain" was not.
            if previous.endswith("-") and line[0].islower():
                paragraphs[-1] = previous[:-1] + line
            else:
                paragraphs[-1] = f"{previous} {line}"
        else:
            paragraphs.append(line)
        open_paragraph = len(line) >= 0.75 * width
    return paragraphs


def _blocks_from_lines(
    lines: Iterable[str], heading: str, page: int | None
) -> tuple[list[Block], str]:
    """Attach the latest numbered heading to every line below it."""
    blocks = []
    for line in lines:
        if _NUMBERED_HEADING.match(line):
            heading = line
        elif line:
            blocks.append(Block(line, heading, page))
    return blocks, heading


# --- Word ------------------------------------------------------------------------------------


def _parse_docx(data: bytes) -> ParsedDocument:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(item.file_size for item in archive.infolist()) > MAX_DOCX_UNPACKED_BYTES:
                raise DocumentParseError("The Word file is too large when unpacked.")
        document = open_docx(io.BytesIO(data))
    except DocumentParseError:
        raise
    # python-docx raises KeyError, ValueError, BadZipFile and XML errors on damaged input.
    except Exception as exc:
        raise DocumentParseError("The Word file is damaged and could not be read.") from exc

    blocks: list[Block] = []
    path: list[str] = []
    title = document.core_properties.title or None
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            rows = [[normalize(cell.text) for cell in row.cells] for row in item.rows]
            blocks.extend(Block(table_row(rows[0], r), _heading_text(path)) for r in rows[1:])
            continue
        text = normalize(item.text)
        style = (item.style.name if item.style else None) or ""
        if not text:
            continue
        if style == "Title":
            title = text
        elif style.startswith("Heading "):
            path = _enter_heading(path, int(style.split()[-1]), text)
        else:
            blocks.append(Block(text, _heading_text(path)))
    return ParsedDocument(blocks, title=title)


# --- Markdown and plain text -----------------------------------------------------------------


def _decode(data: bytes) -> str:
    if b"\x00" in data[:4096] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise DocumentParseError("The file contains binary data, not text.")
    encodings = ("utf-16",) if data.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8", "cp1252")
    for encoding in encodings:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentParseError("The text encoding is not supported. Save the file as UTF-8.")


def _parse_markdown(data: bytes) -> ParsedDocument:
    blocks: list[Block] = []
    path: list[str] = []
    title: str | None = None
    table_headers: list[str] | None = None
    in_code = False
    paragraph: list[str] = []

    def close_paragraph() -> None:
        if paragraph:
            blocks.append(Block(" ".join(paragraph), _heading_text(path)))
            paragraph.clear()

    for line in normalize(_decode(data)).split("\n"):
        if line.startswith("```"):
            close_paragraph()
            in_code = not in_code
            continue
        if in_code:
            blocks.append(Block(line, _heading_text(path)))
            continue
        if line.startswith("|"):
            close_paragraph()
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if table_headers is None:
                table_headers = cells
            elif not _TABLE_RULE.match(line):
                blocks.append(Block(table_row(table_headers, cells), _heading_text(path)))
            continue
        table_headers = None

        if match := _MARKDOWN_HEADING.match(line):
            close_paragraph()
            level, text = len(match[1]), match[2]
            if level == 1 and title is None:
                title = text
            else:
                path = _enter_heading(path, level - 1, text)
        elif not line:
            close_paragraph()
        elif _LIST_ITEM.match(line) or _FIELD_LINE.match(line):
            close_paragraph()
            paragraph.append(line)
        else:
            paragraph.append(line)
    close_paragraph()
    return ParsedDocument(blocks, title=title)


def _parse_text(data: bytes) -> ParsedDocument:
    lines = _join_wrapped_lines(normalize(_decode(data)).split("\n"))
    # The first short line without a full stop is almost always the title.
    has_title = bool(lines) and len(lines[0]) <= 100 and not lines[0].endswith((".", ":"))
    title = lines[0] if has_title else None
    blocks, _ = _blocks_from_lines(lines[1:] if has_title and len(lines) > 1 else lines, "", None)
    return ParsedDocument(blocks, title=title)


def _enter_heading(path: list[str], level: int, text: str) -> list[str]:
    return [*path[: max(level, 1) - 1], text]


def _heading_text(path: list[str]) -> str:
    return " > ".join(path)


_PARSERS: dict[str, Callable[[bytes], ParsedDocument]] = {
    ".pdf": _parse_pdf,
    ".docx": _parse_docx,
    ".md": _parse_markdown,
    ".markdown": _parse_markdown,
    ".txt": _parse_text,
}
SUPPORTED_EXTENSIONS = tuple(sorted(_PARSERS))
