"""FastAPI service exposing the RAG pipeline.

Run:  python main.py serve      (docs at http://127.0.0.1:8000/docs)
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="ML QnA RAG System",
    version="1.0.0",
    description="Question answering over the textbook 'Dive into Deep Learning' with page citations.",
)

_pipeline = None


def get_pipeline():
    """Lazy singleton so importing the app (and running tests) stays fast."""
    global _pipeline
    if _pipeline is None:
        from src.pipeline import RAGPipeline

        _pipeline = RAGPipeline()
    return _pipeline


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(5, ge=1, le=20)


class Source(BaseModel):
    rank: int
    page: int
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    grounded: bool
    sources: list[Source]


@app.get("/health")
def health():
    p = get_pipeline()
    return {"status": "ok", "indexed_chunks": p.store.count()}


@app.post("/retrieve")
def retrieve(req: QueryRequest):
    """Return the most relevant passages without calling the LLM."""
    p = get_pipeline()
    chunks = p.retriever.retrieve(req.question, top_k=req.top_k)
    return {"results": [{"page": c["page"], "text": c["text"], "score": c.get("rerank_score", c["score"])} for c in chunks]}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    p = get_pipeline()
    if p.store.count() == 0:
        raise HTTPException(status_code=409, detail="Index is empty. Run: python main.py ingest")
    try:
        return p.ask(req.question, top_k=req.top_k)
    except RuntimeError as e:  # e.g. missing GROQ_API_KEY
        raise HTTPException(status_code=500, detail=str(e)) from e
