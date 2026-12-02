"""CLI entry point.

Usage:
    python main.py ingest                  # build the vector index from data/d2l-en.pdf
    python main.py ask "What is dropout?"  # answer a question with page citations
    python main.py serve                   # start the FastAPI server on :8000
"""

import argparse
import sys


def main() -> None:
    # Windows consoles default to cp1252, which cannot print some characters found in book text.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="ML QnA RAG System")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Index the textbook into ChromaDB")
    p_ing.add_argument("--pdf", default=None, help="Path to a PDF (default: config data.book_pdf)")

    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int, default=None)

    p_srv = sub.add_parser("serve", help="Run the FastAPI server")
    p_srv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "ingest":
        from src.pipeline import RAGPipeline

        print(RAGPipeline().ingest(args.pdf))
    elif args.command == "ask":
        from src.pipeline import RAGPipeline

        result = RAGPipeline().ask(args.question, top_k=args.top_k)
        print("\n" + result["answer"] + "\n")
        for s in result["sources"]:
            print(f"  [{s['rank']}] PDF page {s['page']}  (score {s['score']:.2f})")
    else:
        import uvicorn

        uvicorn.run("src.api.app:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
