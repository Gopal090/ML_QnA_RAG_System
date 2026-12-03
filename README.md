# ML QnA RAG System

A Retrieval-Augmented Generation (RAG) system that answers machine learning questions from a textbook and **cites the PDF pages** it used. Questions that the book cannot answer are refused instead of guessed.

The knowledge base is [*Dive into Deep Learning*](https://d2l.ai) (4,000+ pages, CC BY-SA 4.0).

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-green)
![Groq](https://img.shields.io/badge/LLM-Groq-orange)
![Tests](https://img.shields.io/badge/tests-10%20passing-brightgreen)

## How it works

```
PDF (4,021 pages)
   |  PyMuPDF: text per page, page number kept
   v
Chunking (900 chars, 120 overlap, never crossing a page)  -->  13,955 chunks
   |  all-MiniLM-L6-v2 embeddings (GPU if available)
   v
ChromaDB (persistent, cosine)

Question
   |  embed -> top-20 candidates from ChromaDB
   |  cross-encoder re-ranking (ms-marco-MiniLM-L-6-v2) -> top-5
   |  relevance gate: best re-rank score too low -> "not in the book"
   v
Grounded prompt (numbered passages + PDF pages) --> Groq LLM --> answer with [1][2] citations
```

Key design choices:
- **Page-level citations:** every chunk belongs to exactly one PDF page, so each answer points to verifiable sources.
- **Two-stage retrieval:** fast vector search finds candidates; a cross-encoder re-ranks them for precision.
- **Refusal gate:** if even the best passage scores below a threshold, the system answers "not in the book" without calling the LLM.
- **Grounded prompt:** the model is told to use only the supplied passages and to refuse otherwise.

## Results

Measured with `python eval/run_eval.py` (no LLM calls, fully reproducible). 24 hand-written questions; a retrieved passage counts as a **hit** when it contains all the key terms listed for that question in [`eval/questions.json`](eval/questions.json).

| Retrieval method | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dense (MiniLM + ChromaDB) | 0.458 | 0.583 | 0.750 | 0.792 | 0.558 |
| Dense + cross-encoder re-ranking | **0.583** | **0.750** | **0.792** | 0.792 | **0.647** |

- Re-ranking raises hit@1 from 45.8% to 58.3% and MRR from 0.558 to 0.647.
- **Refusal gate:** 6/6 off-topic questions rejected, 24/24 in-domain questions kept.
- **Indexing:** 4,021 pages -> 13,955 chunks in about 81 seconds (RTX A2000 6 GB).

Limitations of this evaluation: the hit test is a strict key-term match (a relevant passage that words things differently counts as a miss), the question set is small, and the quality of the final LLM-written answers is not scored automatically. The refusal threshold was set by hand and checked on the same small set, so treat 6/6 and 24/24 as a sanity check, not a guarantee.

## Quick start

```bash
git clone https://github.com/Gopal090/ML_QnA_RAG_System.git
cd ML_QnA_RAG_System
python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env            # add your free key from https://console.groq.com
python scripts/download_book.py # downloads the book into data/ (about 90 MB)
python main.py ingest           # builds the vector index (about 1-2 min on GPU)
```

### Ask a question (CLI)

```bash
python main.py ask "What is dropout and why does it help?"
```

### Chat UI

```bash
streamlit run app.py
```

### REST API

```bash
python main.py serve            # http://127.0.0.1:8000/docs
```

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| GET | `/health` | Service status and number of indexed chunks |
| POST | `/retrieve` | Top passages for a question, without calling the LLM |
| POST | `/query` | Full RAG answer with sources |

```bash
curl -X POST http://127.0.0.1:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question": "How does the forget gate of an LSTM work?", "top_k": 5}'
```

## Project structure

```
ML_QnA_RAG_System/
├── main.py                  # CLI: ingest | ask | serve
├── app.py                   # Streamlit chat UI
├── config.yaml              # chunking, models, retrieval and LLM settings
├── scripts/download_book.py # fetches the book (PDF is not stored in the repo)
├── src/
│   ├── ingestion/           # PDF -> pages
│   ├── chunking/            # pages -> chunks
│   ├── embeddings/          # sentence-transformers
│   ├── vectordb/            # ChromaDB store
│   ├── retrieval/           # vector search + cross-encoder re-ranking
│   ├── prompts/             # grounded prompt templates
│   ├── llm/                 # Groq client
│   ├── api/                 # FastAPI app
│   └── pipeline.py          # ties everything together
├── eval/                    # questions.json, run_eval.py, results.json
└── tests/                   # offline unit and API tests
```

## Tests

```bash
pytest tests/ -v    # 10 tests, no network or API key needed
```

## Tech stack

Python, PyMuPDF, sentence-transformers (embeddings and cross-encoder), ChromaDB, Groq API (`openai/gpt-oss-120b`), FastAPI, Streamlit, pytest.

## Notes

- Page numbers in citations are **PDF page numbers**, which differ from the printed page numbers in the book.
- Text is extracted from the PDF as plain text, so figures are not searchable and equations may appear in a flattened form.
- Answers come only from the book; for topics it does not cover, the system says so.

## Dataset and licence

*Dive into Deep Learning* by Aston Zhang, Zachary C. Lipton, Mu Li and Alexander J. Smola is licensed under [CC BY-SA 4.0](https://github.com/d2l-ai/d2l-en/blob/master/LICENSE). This repository does not redistribute the book; `scripts/download_book.py` downloads it from [d2l.ai](https://d2l.ai).

## Author

**Gopal Kaushik**: [GitHub](https://github.com/Gopal090) | [LinkedIn](https://www.linkedin.com/in/gopal-kaushik-36b89a26b/) | [Portfolio](https://gopal090.github.io)
