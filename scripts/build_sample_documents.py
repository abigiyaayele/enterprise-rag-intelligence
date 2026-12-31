"""Render the Markdown sources of the sample company into PDF, Word, Markdown and text files.

The rendered files are committed, so this only needs to run after a source has changed.
"""

import re
from html import escape
from pathlib import Path

from docx import Document
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

FOLDER = Path(__file__).resolve().parents[1] / "data" / "sample_documents"
FORMATS = {
    "travel-and-expense-policy-2025": "pdf",
    "travel-and-expense-policy-2023": "pdf",
    "cold-chain-handling-sop": "pdf",
    "product-returns-and-recalls": "pdf",
    "information-security-policy": "docx",
    "employee-handbook": "docx",
    "procurement-policy": "docx",
    "warehouse-safety-guide": "txt",
    "incident-response-runbook": "md",
    "customer-service-levels": "md",
    "remote-work-guideline": "md",
}


def blocks(source: str) -> list[tuple[str, str | list[list[str]]]]:
    """Split the simple Markdown used in the sources into (kind, content) pairs."""
    result: list[tuple[str, str | list[list[str]]]] = []
    for part in re.split(r"\n\s*\n", source.strip()):
        lines = part.split("\n")
        if part.startswith("|"):
            rows = [[c.strip() for c in line.strip("|").split("|")] for line in lines]
            result.append(("table", [rows[0], *rows[2:]]))
        elif part.startswith("## "):
            result.append(("heading", part[3:]))
        elif part.startswith("# "):
            result.append(("title", part[2:]))
        elif re.match(r"- |\d+\. |Document ID:", part):
            result.extend(("line", line) for line in lines)
        else:
            result.append(("text", " ".join(lines)))
    return result


def write_pdf(source: str, target: Path) -> None:
    styles = getSampleStyleSheet()
    story = []
    title = ""
    for kind, content in blocks(source):
        if isinstance(content, list):
            table = Table(content, hAlign="LEFT")
            table.setStyle(
                TableStyle(
                    [
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                        ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ]
                )
            )
            story += [table, Spacer(1, 0.3 * cm)]
            continue
        if kind == "title":
            title = content
        style = {"title": "Title", "heading": "Heading2", "line": "BodyText", "text": "BodyText"}
        story.append(Paragraph(escape(content), styles[style[kind]]))

    def page_frame(canvas, document) -> None:
        canvas.setFont("Helvetica", 8)
        canvas.drawString(2 * cm, 28.5 * cm, f"Halcyon Medical Supply - {title}")
        canvas.drawString(2 * cm, 1.2 * cm, f"Page {document.page}")

    # invariant=1 leaves out the build time, so an unchanged source gives an unchanged file.
    SimpleDocTemplate(
        str(target), pagesize=A4, title=title, author="Halcyon Medical Supply", invariant=1
    ).build(story, onFirstPage=page_frame, onLaterPages=page_frame)


def write_docx(source: str, target: Path) -> None:
    document = Document()
    for kind, content in blocks(source):
        if isinstance(content, list):
            table = document.add_table(rows=0, cols=len(content[0]), style="Table Grid")
            for row in content:
                for cell, text in zip(table.add_row().cells, row, strict=True):
                    cell.text = text
        elif kind == "title":
            document.core_properties.title = content
            document.core_properties.author = "Halcyon Medical Supply"
            document.add_heading(content, level=0)
        elif kind == "heading":
            document.add_heading(content, level=1)
        else:
            document.add_paragraph(content)
    document.save(str(target))


def write_txt(source: str, target: Path) -> None:
    target.write_text(re.sub(r"^#+ ", "", source, flags=re.MULTILINE), encoding="utf-8")


def write_md(source: str, target: Path) -> None:
    target.write_text(source, encoding="utf-8")


def main() -> None:
    writers = {"pdf": write_pdf, "docx": write_docx, "txt": write_txt, "md": write_md}
    for name, extension in FORMATS.items():
        source = (FOLDER / "sources" / f"{name}.md").read_text(encoding="utf-8")
        writers[extension](source, FOLDER / f"{name}.{extension}")
        print(f"wrote {name}.{extension}")


if __name__ == "__main__":
    main()
