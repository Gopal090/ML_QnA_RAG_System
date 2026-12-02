"""Split page text into overlapping chunks that remember their source page."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.utils.helpers import setup_logger

logger = setup_logger("chunking")


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 900,
    chunk_overlap: int = 120,
    min_chunk_chars: int = 80,
) -> list[dict]:
    """Return [{'id': str, 'page': int, 'text': str}, ...].

    Chunks never cross page boundaries, so every chunk maps to exactly one citable page.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[dict] = []
    for p in pages:
        for j, piece in enumerate(splitter.split_text(p["text"])):
            piece = piece.strip()
            if len(piece) < min_chunk_chars:
                continue
            chunks.append({"id": f"p{p['page']}_c{j}", "page": p["page"], "text": piece})
    logger.info(f"Created {len(chunks)} chunks from {len(pages)} pages")
    return chunks
