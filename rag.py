"""Search the crop heat-stress guides (index built by tools/build_rag_index.py).

Two ways to search, plus both merged ("hybrid"); see search():
  meaning  - embeddings + FAISS: finds text that says the same thing in other words
  keywords - BM25: finds exact terms the embeddings blur ("Level 2", "June 2022")
"""

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

RAG_DIR = Path(__file__).resolve().parent / "artifacts" / "rag"
# Where the embedding model is downloaded to (about 70 MB, not committed).
MODEL_CACHE = os.environ.get("RAG_MODEL_CACHE", str(Path(__file__).resolve().parent / "data" / "models"))


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what", "when", "which",
    "why", "with",
}  # fmt: skip
RRF_K = 60  # standard constant for reciprocal rank fusion


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+(?:[./][0-9]+)?", text.lower()) if t not in STOPWORDS]


class BM25:
    """Classic keyword ranking: rare words that appear often in a chunk score high."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokens(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_length = sum(self.lengths) / len(self.docs)
        n = len(self.docs)
        doc_freq = Counter(word for d in self.docs for word in d)
        self.idf = {w: math.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in doc_freq.items()}

    def scores(self, query):
        words = tokens(query)
        out = np.zeros(len(self.docs))
        for i, (doc, length) in enumerate(zip(self.docs, self.lengths)):
            for w in words:
                tf = doc.get(w, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_length)
                    out[i] += self.idf[w] * tf * (self.k1 + 1) / norm
        return out


def fuse(rankings, k=RRF_K):
    """Reciprocal rank fusion: merge ranked id lists; ids high in any list win."""
    total = Counter()
    for ranking in rankings:
        for position, chunk_id in enumerate(ranking, start=1):
            total[chunk_id] += 1 / (k + position)
    return [chunk_id for chunk_id, _ in total.most_common()]


class GuideSearch:
    def __init__(self, chunks, index, model_name):
        self.chunks = chunks
        self.index = index
        self.model_name = model_name
        self.bm25 = BM25([f"{c['title']} {c['text']}" for c in chunks])
        self._model = None  # loaded on the first search

    @classmethod
    def load(cls, folder=RAG_DIR, keywords_only=False):
        """keywords_only: skip the FAISS index and embedding model (saves ~280 MB of memory);
        only mode="keywords" works then. The web app uses this on the 512 MB Render server."""
        folder = Path(folder)
        lines = (folder / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        chunks = [json.loads(line) for line in lines]
        info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        if keywords_only:
            return cls(chunks, None, info["model"])
        import faiss

        index = faiss.deserialize_index(np.frombuffer((folder / "index.faiss").read_bytes(), dtype="uint8"))
        if index.ntotal != len(chunks):
            raise ValueError("index and chunks.jsonl are out of step: rebuild the index")
        return cls(chunks, index, info["model"])

    def embed_question(self, question):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(self.model_name, cache_dir=MODEL_CACHE)
        vector = np.array(list(self._model.query_embed([question])), dtype="float32")
        vector /= np.linalg.norm(vector, axis=1, keepdims=True)
        return vector

    def meaning_ranking(self, question):
        if self.index is None:
            raise ValueError("loaded with keywords_only=True: use mode='keywords'")
        _, ids = self.index.search(self.embed_question(question), len(self.chunks))
        return [int(i) for i in ids[0] if i >= 0]

    def keyword_ranking(self, question):
        scores = self.bm25.scores(question)
        return [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]

    def search(self, question, k=3, mode="meaning"):
        """The k most relevant guide chunks, best first.

        mode: "meaning" (default), "keywords" or "hybrid". On rag/eval_questions.csv
        hybrid scored no better than meaning alone, so meaning is the default.
        """
        if mode == "meaning":
            ranking = self.meaning_ranking(question)
        elif mode == "keywords":
            ranking = self.keyword_ranking(question)
        elif mode == "hybrid":
            ranking = fuse([self.meaning_ranking(question), self.keyword_ranking(question)])
        else:
            raise ValueError(f"unknown mode {mode!r}")
        return [{**self.chunks[i], "rank": n} for n, i in enumerate(ranking[:k], start=1)]
