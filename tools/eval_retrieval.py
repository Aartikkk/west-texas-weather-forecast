"""Measure the guide search on rag/eval_questions.csv.

Run: python tools/eval_retrieval.py
Prints each question's result and writes artifacts/rag/eval.json.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import RAG_DIR, GuideSearch
from rag_eval import answer_chunk_ids, load_questions, rank_of, score

K = 3
LOOK_DEEPER = 10  # also record ranks 4-10 so misses show how far off they were
MODES = ["meaning", "keywords", "hybrid"]


def run(search, questions, mode):
    rows = []
    for q in questions:
        wanted_chunks = answer_chunk_ids(search.chunks, q)
        if not wanted_chunks:
            sys.exit(f"Answer phrase not found in {q['source_id']}: {q['answer_phrase']!r}")
        results = search.search(q["question"], k=LOOK_DEEPER, mode=mode)
        rows.append({
            "question": q["question"],
            "guide_rank": rank_of(results, lambda r, q=q: r["source_id"] == q["source_id"]),
            "chunk_rank": rank_of(results, lambda r, w=wanted_chunks: r["chunk_id"] in w),
            "top": [r["chunk_id"] for r in results[:K]],
        })
    return rows


def main():
    search = GuideSearch.load()
    questions = load_questions(ROOT / "rag" / "eval_questions.csv")
    report = {}
    for mode in MODES:
        rows = run(search, questions, mode)
        report[mode] = {"summary": score(rows, k=K), "questions": rows}

    print(f"{'':<34}" + "".join(f"{m:>10}" for m in MODES))
    for key, label in [
        ("guide_hit_at_k", f"Right guide in top {K}"),
        ("chunk_hit_at_k", f"Right section in top {K}"),
        ("chunk_hit_at_1", "Right section first"),
        ("chunk_mrr", "MRR (section)"),
    ]:
        print(f"{label:<34}" + "".join(f"{report[m]['summary'][key]:>10.2f}" for m in MODES))

    print("\nSection rank per question (- = not in top 10):")
    for i, q in enumerate(questions):
        ranks = "".join(f"{report[m]['questions'][i]['chunk_rank'] or '-'!s:>10}" for m in MODES)
        print(f"{q['question'][:32]:<34}{ranks}")

    (RAG_DIR / "eval.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
