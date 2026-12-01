"""Score how well the guide search finds the right text for known questions.

Each question in rag/eval_questions.csv names the guide that should answer it
and a short exact phrase from the chunk that holds the answer.
"""

import csv


def load_questions(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def answer_chunk_ids(chunks, question):
    """Ids of the chunks that contain the question's answer phrase."""
    return {
        c["chunk_id"]
        for c in chunks
        if c["source_id"] == question["source_id"] and question["answer_phrase"] in c["text"]
    }


def rank_of(results, wanted):
    """1-based position of the first result for which wanted(result) is true, or None."""
    for position, result in enumerate(results, start=1):
        if wanted(result):
            return position
    return None


def score(rows, k=3):
    """rows: one dict per question with 'guide_rank' and 'chunk_rank' (None = not found).

    hit@k = share of questions with a match in the top k.
    MRR  = mean of 1/rank (0 when not found): rewards being first, not just present.
    """
    n = len(rows)

    def hit(key):
        return sum(1 for r in rows if r[key] is not None and r[key] <= k) / n

    def mrr(key):
        return sum(1 / r[key] for r in rows if r[key] is not None) / n

    return {
        "questions": n,
        "k": k,
        "guide_hit_at_k": round(hit("guide_rank"), 3),
        "chunk_hit_at_k": round(hit("chunk_rank"), 3),
        "chunk_hit_at_1": round(sum(1 for r in rows if r["chunk_rank"] == 1) / n, 3),
        "chunk_mrr": round(mrr("chunk_rank"), 3),
    }
