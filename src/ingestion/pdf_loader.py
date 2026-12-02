"""PDF ingestion: extract text page by page, keeping the page number for citations."""

import re
from pathlib import Path

import pymupdf

from src.utils.helpers import setup_logger

logger = setup_logger("ingestion")

_MULTI_BLANK = re.compile(r"\n{3,}")
_TRAILING_WS = re.compile(r"[ \t]+\n")


def clean_text(text: str) -> str:
    """Normalise whitespace while keeping paragraph breaks."""
    text = text.replace("\x00", " ").replace("­", "")
    text = _TRAILING_WS.sub("\n", text)
    text = _MULTI_BLANK.sub("\n\n", text)
    return text.strip()


def load_pdf_pages(pdf_path: str | Path) -> list[dict]:
    """Return [{'page': 1-based PDF page number, 'text': cleaned text}, ...] for non-empty pages."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}. Run: python scripts/download_book.py")

    pages: list[dict] = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = clean_text(page.get_text())
            if text:
                pages.append({"page": i, "text": text})
    logger.info(f"Loaded {len(pages)} non-empty pages from {path.name}")
    return pages
