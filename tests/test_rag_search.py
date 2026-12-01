from pathlib import Path

import pytest

import rag
import rag_eval as ev

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "rag" / "eval_questions.csv"
INDEX_BUILT = (rag.RAG_DIR / "index.faiss").exists()


def test_tokens_keep_numbers_and_drop_stopwords():
    assert rag.tokens("What is Level 2 heat stress at 91.4 F?") == ["level", "2", "heat", "stress", "91.4", "f"]
    assert rag.tokens("36/26 day/night") == ["36/26", "day", "night"]


def test_bm25_ranks_exact_term_first():
    bm25 = rag.BM25(["cotton heat stress", "sorghum heat stress at flowering", "wheat pollen"])
    scores = bm25.scores("sorghum flowering")
    assert scores.argmax() == 1
    assert scores[2] == 0  # no shared words


def test_fuse_rewards_items_high_in_both_lists():
    merged = rag.fuse([[1, 2, 3], [2, 3, 1]])
    assert merged[0] == 2  # 2nd and 1st beats 1st and 3rd
    assert set(merged) == {1, 2, 3}


def test_rank_of_and_score():
    results = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    assert ev.rank_of(results, lambda r: r["id"] == "b") == 2
    assert ev.rank_of(results, lambda r: r["id"] == "z") is None

    rows = [
        {"guide_rank": 1, "chunk_rank": 1},
        {"guide_rank": 1, "chunk_rank": 2},
        {"guide_rank": 2, "chunk_rank": 5},
        {"guide_rank": None, "chunk_rank": None},
    ]
    s = ev.score(rows, k=3)
    assert s["guide_hit_at_k"] == 0.75
    assert s["chunk_hit_at_k"] == 0.5
    assert s["chunk_hit_at_1"] == 0.25
    assert s["chunk_mrr"] == round((1 + 1 / 2 + 1 / 5) / 4, 3)


@pytest.mark.skipif(not INDEX_BUILT, reason="index not built")
def test_every_answer_phrase_is_in_its_guide():
    # Guards the test set itself: a rebuilt index must still contain every answer.
    search = rag.GuideSearch.load()
    for q in ev.load_questions(QUESTIONS):
        assert ev.answer_chunk_ids(search.chunks, q), f"{q['source_id']}: {q['answer_phrase']!r}"


@pytest.mark.skipif(not INDEX_BUILT, reason="index not built")
def test_keyword_search_runs_without_the_model():
    search = rag.GuideSearch.load()
    results = search.search("Level 2 heat stress cotton canopy", k=3, mode="keywords")
    assert len(results) == 3
    assert results[0]["source_id"] == "az1448"
    assert [r["rank"] for r in results] == [1, 2, 3]


MODEL_CACHED = (Path(rag.MODEL_CACHE)).exists() and any(Path(rag.MODEL_CACHE).iterdir())


@pytest.mark.skipif(not (INDEX_BUILT and MODEL_CACHED), reason="embedding model not downloaded")
def test_meaning_search_finds_known_answers():
    # Regression guard: 13 of 17 answers were in the top 3 when this was written.
    search = rag.GuideSearch.load()
    rows = []
    for q in ev.load_questions(QUESTIONS):
        wanted = ev.answer_chunk_ids(search.chunks, q)
        results = search.search(q["question"], k=3)
        rows.append({
            "guide_rank": ev.rank_of(results, lambda r, q=q: r["source_id"] == q["source_id"]),
            "chunk_rank": ev.rank_of(results, lambda r, w=wanted: r["chunk_id"] in w),
        })
    s = ev.score(rows, k=3)
    assert s["guide_hit_at_k"] == 1.0
    assert s["chunk_hit_at_k"] >= 0.7
