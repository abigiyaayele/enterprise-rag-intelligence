import io
from datetime import date

import pytest
from docx import Document
from pypdf import PdfReader, PdfWriter

from app.core.errors import DocumentParseError, UnsupportedFileError
from app.core.samples import SAMPLE_DOCUMENTS, sample_files
from app.ingestion.metadata import extract_metadata
from app.ingestion.parsers import _join_wrapped_lines, parse


def sample(name: str) -> bytes:
    return (SAMPLE_DOCUMENTS / name).read_bytes()


def test_pdf_keeps_pages_headings_and_table_rows():
    parsed = parse("cold.pdf", sample("cold-chain-handling-sop.pdf"))
    assert parsed.page_count == 2
    row = next(b for b in parsed.blocks if b.text.startswith("Refrigerated 2 to 8"))
    assert (row.heading, row.page) == ("2. Storage categories", 1)
    power = next(b for b in parsed.blocks if "36 hours" in b.text)
    assert (power.heading, power.page) == ("8. Power failure", 2)


def test_pdf_running_header_and_footer_are_removed():
    parsed = parse("cold.pdf", sample("cold-chain-handling-sop.pdf"))
    text = "\n".join(b.text for b in parsed.blocks)
    assert "Halcyon Medical Supply -" not in text
    assert "Page 1" not in text


def test_pdf_lines_are_joined_into_paragraphs():
    lines = [
        "The products must stay within their tempera-",
        "ture range at all times.",
        "- An item",
    ]
    assert _join_wrapped_lines(lines) == [
        "The products must stay within their temperature range at all times.",
        "- An item",
    ]


def test_word_table_rows_repeat_their_column_names():
    parsed = parse("p.docx", sample("procurement-policy.docx"))
    rows = [b.text for b in parsed.blocks if b.text.startswith("Order value")]
    assert rows[2] == (
        "Order value (USD): 10,001 to 50,000; Quotes needed: 3; Approver: Head of Finance."
    )


def test_word_nested_headings_form_a_path():
    document = Document()
    document.add_heading("Leave", level=1)
    document.add_heading("Sick leave", level=2)
    document.add_paragraph("Tell your manager.")
    document.add_heading("Pay", level=1)
    document.add_paragraph("Monthly.")
    buffer = io.BytesIO()
    document.save(buffer)
    blocks = parse("x.docx", buffer.getvalue()).blocks
    assert [b.heading for b in blocks] == ["Leave > Sick leave", "Pay"]


def test_markdown_ignores_headings_inside_code():
    text = b"# Title\n\n## Setup\n\n```\n# not a heading\n```\n\nDone here."
    parsed = parse("x.md", text)
    assert parsed.title == "Title"
    assert [(b.heading, b.text) for b in parsed.blocks] == [
        ("Setup", "# not a heading"),
        ("Setup", "Done here."),
    ]


def test_text_file_title_and_numbered_headings():
    parsed = parse("w.txt", sample("warehouse-safety-guide.txt"))
    assert parsed.title == "Warehouse Safety Guide"
    assert any(b.heading == "3. Forklifts" for b in parsed.blocks)


def test_windows_encoded_text_is_read():
    assert (
        parse("x.txt", "The café opens at nine.".encode("cp1252"))
        .blocks[0]
        .text.startswith("The café")
    )


def test_every_sample_document_has_complete_metadata():
    for path in sample_files():
        metadata, content = extract_metadata(path.name, parse(path.name, path.read_bytes()))
        assert metadata.department, path.name
        assert metadata.effective_date, path.name
        assert not any(b.text.startswith("Document ID") for b in content), path.name


def test_metadata_marks_old_versions():
    parsed = parse("t.pdf", sample("travel-and-expense-policy-2023.pdf"))
    metadata, _ = extract_metadata("t.pdf", parsed)
    assert metadata.status == "superseded"
    assert metadata.effective_date == date(2023, 2, 1)


def test_the_uploaders_department_wins():
    parsed = parse("t.pdf", sample("travel-and-expense-policy-2023.pdf"))
    assert extract_metadata("t.pdf", parsed, "Legal")[0].department == "Legal"


def encrypted_pdf() -> bytes:
    writer = PdfWriter(clone_from=PdfReader(SAMPLE_DOCUMENTS / "cold-chain-handling-sop.pdf"))
    writer.encrypt("secret", algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def blank_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("empty.txt", b"", "empty"),
        ("spaces.md", b" \n\n ", "No readable text"),
        ("blank.pdf", blank_pdf(), "OCR"),
        ("locked.pdf", encrypted_pdf(), "password"),
        ("fake.pdf", b"this is not a pdf", "not a valid PDF"),
        ("cut.pdf", b"%PDF-1.7 broken", "damaged"),
        ("broken.docx", b"PK\x03\x04 broken", "damaged"),
        ("binary.txt", b"MZ\x00\x00\x01", "binary"),
    ],
)
def test_unreadable_files_give_a_clear_error(name, data, message):
    with pytest.raises(DocumentParseError, match=message):
        parse(name, data)


def test_unsupported_type_lists_what_is_supported():
    with pytest.raises(UnsupportedFileError, match=r"\.docx"):
        parse("photo.png", b"data")
