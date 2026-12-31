"""Where the sample documents are."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DOCUMENTS = ROOT / "data" / "sample_documents"


def sample_files() -> list[Path]:
    return sorted(path for path in SAMPLE_DOCUMENTS.iterdir() if path.is_file())
