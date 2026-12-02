"""Prompt construction for grounded question answering."""

NOT_FOUND_MESSAGE = "I could not find this in the book, so I can't answer it reliably."

SYSTEM_PROMPT = f"""You are a teaching assistant answering machine learning questions using ONLY the numbered
context passages taken from the textbook "Dive into Deep Learning".

Rules:
1. Use only the information in the context passages. Do not use outside knowledge.
2. If the context does not contain the answer, reply exactly: "{NOT_FOUND_MESSAGE}"
3. Cite the passages you used with their numbers in square brackets, e.g. [1], [3].
4. Be clear and concise. Use short paragraphs or bullet points; include formulas in plain text when useful."""


def build_context(chunks: list[dict]) -> str:
    """Number the retrieved chunks and attach their PDF page for traceability."""
    return "\n\n".join(f"[{i}] (PDF page {c['page']})\n{c['text']}" for i, c in enumerate(chunks, start=1))


def build_user_prompt(question: str, chunks: list[dict]) -> str:
    return f"Context passages:\n{build_context(chunks)}\n\nQuestion: {question}\n\nAnswer:"
