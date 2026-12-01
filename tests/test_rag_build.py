import itertools
import json
from pathlib import Path

import numpy as np
import pytest

import rag_build as rb

ROOT = Path(__file__).resolve().parent.parent
RAG = ROOT / "artifacts" / "rag"


def test_clean_text_joins_hyphenated_words_and_ligatures():
    assert rb.clean_text("high tem-\nperature  \n\n stress") == "high temperature stress"
    assert rb.clean_text("ﬂowering") == "flowering"


def test_cut_text_keeps_text_between_markers():
    text = "Menu Home Introduction Cotton is hot. References Smith 2001"
    assert rb.cut_text(text, "Introduction", "References") == "Introduction Cotton is hot."
    assert rb.cut_text(text) == text  # no markers -> everything


def test_cut_text_end_marker_searched_after_start():
    text = "References menu. Introduction Body. References list"
    assert rb.cut_text(text, "Introduction", "References") == "Introduction Body."


def test_cut_text_missing_marker_raises():
    with pytest.raises(ValueError):
        rb.cut_text("some page", "Introduction", "")
    with pytest.raises(ValueError):
        rb.cut_text("Introduction body", "Introduction", "References")


def test_split_sentences_keeps_numbers_together():
    parts = rb.split_sentences("Heat hurts at 91.4 F. Bolls drop. Yield falls!")
    assert parts == ["Heat hurts at 91.4 F.", "Bolls drop.", "Yield falls!"]


def test_chunks_are_whole_sentences_with_overlap():
    text = " ".join(f"Sentence {i} has five words." for i in range(20))  # 100 words
    chunks = rb.chunk_text(text, chunk_words=25, overlap=1)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.endswith(".")
    for first, second in itertools.pairwise(chunks):
        last_sentence = rb.split_sentences(first)[-1]
        assert second.startswith(last_sentence)


def test_chunks_lose_no_sentences():
    text = " ".join(f"Sentence {i} has five words." for i in range(23))
    joined = " ".join(rb.chunk_text(text, chunk_words=25, overlap=1))
    for i in range(23):
        assert f"Sentence {i} has" in joined


def test_short_text_is_one_chunk():
    assert rb.chunk_text("Only one sentence here.") == ["Only one sentence here."]


@pytest.mark.skipif(not (RAG / "index.faiss").exists(), reason="index not built")
def test_built_index_matches_chunks_and_sources():
    faiss = pytest.importorskip("faiss")
    lines = (RAG / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    chunks = [json.loads(line) for line in lines]
    info = json.loads((RAG / "info.json").read_text(encoding="utf-8"))
    index = faiss.deserialize_index(np.frombuffer((RAG / "index.faiss").read_bytes(), dtype="uint8"))

    assert index.ntotal == len(chunks) == info["chunks"]
    assert index.d == info["dimensions"]

    source_ids = {s["id"] for s in rb.load_sources(ROOT / "rag" / "sources.csv")}
    assert {c["source_id"] for c in chunks} == source_ids  # every guide is in the index
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)  # ids are unique
    for c in chunks:
        assert c["url"].startswith("https://")
        assert 20 <= len(c["text"].split()) <= 400
