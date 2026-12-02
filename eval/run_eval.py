"""Retrieval evaluation.

Reports, on eval/questions.json:
  * answerability check (every question has at least one chunk containing all its terms)
  * hit-rate@k and MRR for dense retrieval vs dense + cross-encoder re-ranking
  * how many off-topic questions are rejected by the rerank-score gate

No LLM calls are made, so the numbers are deterministic and free to reproduce.
Run:  python eval/run_eval.py
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import RAGPipeline  # noqa: E402


def _norm(s: str) -> str:
    """Lower-case and collapse every run of non-alphanumeric characters (hyphens, line breaks, odd
    Unicode dashes) to one space, so 'self-attention', 'self attention' and a line-wrapped
    'self-\\nattention' all compare equal."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def is_hit(chunk_text: str, terms: list[str]) -> bool:
    t = _norm(chunk_text)
    return all(_norm(term) in t for term in terms)


def first_hit_rank(chunks: list[dict], terms: list[str]) -> int | None:
    for i, c in enumerate(chunks, start=1):
        if is_hit(c["text"], terms):
            return i
    return None


def main() -> None:
    data = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    questions = data["in_domain"]
    pipe = RAGPipeline()
    if pipe.store.count() == 0:
        sys.exit("Index is empty. Run: python main.py ingest")

    # 1) answerability: does the book (as indexed) contain the terms in one chunk?
    all_docs = pipe.store.collection.get(include=["documents"])["documents"]
    unanswerable = [x["q"] for x in questions if not any(is_hit(d, x["must_contain"]) for d in all_docs)]
    print(f"Answerable questions: {len(questions) - len(unanswerable)}/{len(questions)}")
    for q in unanswerable:
        print(f"  not answerable by term match (excluded): {q}")
    questions = [x for x in questions if x["q"] not in unanswerable]

    # 2) retrieval quality
    results = {}
    for name, rerank in [("dense", False), ("dense + rerank", True)]:
        ranks = []
        for x in questions:
            chunks = pipe.retriever.retrieve(x["q"], top_k=10, rerank=rerank)
            ranks.append(first_hit_rank(chunks, x["must_contain"]))
        n = len(ranks)
        row = {f"hit@{k}": round(sum(1 for r in ranks if r and r <= k) / n, 3) for k in (1, 3, 5, 10)}
        row["MRR@10"] = round(sum(1 / r for r in ranks if r) / n, 3)
        results[name] = row

    print(f"\nRetrieval over {len(questions)} questions")
    print(f"{'method':<16}" + "".join(f"{k:>9}" for k in results['dense']))
    for name, row in results.items():
        print(f"{name:<16}" + "".join(f"{v:>9.3f}" for v in row.values()))

    # 3) off-topic gate
    min_score = pipe.cfg["retrieval"]["min_rerank_score"]
    in_scores = [pipe.retriever.retrieve(x["q"], top_k=1, rerank=True)[0]["rerank_score"] for x in questions]
    off_scores = [pipe.retriever.retrieve(q, top_k=1, rerank=True)[0]["rerank_score"] for q in data["off_topic"]]
    rejected = sum(1 for s in off_scores if s < min_score)
    kept = sum(1 for s in in_scores if s >= min_score)
    print(f"\nRerank gate (min_rerank_score={min_score}):")
    print(f"  off-topic rejected: {rejected}/{len(off_scores)}  | scores: {[round(s, 1) for s in off_scores]}")
    print(f"  in-domain kept:     {kept}/{len(in_scores)}  | min in-domain top score: {min(in_scores):.1f}")

    out = {"n_questions": len(questions), "retrieval": results, "gate": {"min_rerank_score": min_score, "off_topic_rejected": f"{rejected}/{len(off_scores)}", "in_domain_kept": f"{kept}/{len(in_scores)}"}}
    (ROOT / "eval" / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved eval/results.json")


if __name__ == "__main__":
    main()
