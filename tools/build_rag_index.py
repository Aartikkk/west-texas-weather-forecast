"""Build the guide search index in artifacts/rag/.

Needs the guides downloaded first: python tools/download_guides.py
Run:  python tools/build_rag_index.py

Writes:
  artifacts/rag/chunks.jsonl  one guide chunk per line (text + source for citing)
  artifacts/rag/index.faiss   one embedding per chunk, same order
  artifacts/rag/info.json     model name, sizes, chunk count per guide
"""

import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import faiss
import numpy as np
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_build import guide_chunks, load_sources

MODEL = "BAAI/bge-small-en-v1.5"  # small free model, runs on a laptop CPU
GUIDES = ROOT / "data" / "guides"
MODEL_CACHE = ROOT / "data" / "models"
OUT = ROOT / "artifacts" / "rag"


def main():
    chunks = []
    for source in load_sources(ROOT / "rag" / "sources.csv"):
        path = next(GUIDES.glob(f"{source['id']}.*"), None)
        if path is None:
            sys.exit(f"Missing guide {source['id']}: run tools/download_guides.py first")
        chunks += guide_chunks(source, path)

    model = TextEmbedding(MODEL, cache_dir=str(MODEL_CACHE))
    vectors = np.array(list(model.passage_embed([c["text"] for c in chunks])), dtype="float32")
    faiss.normalize_L2(vectors)  # inner product = cosine similarity

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "chunks.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks)
    # faiss cannot open some Windows paths directly; write bytes ourselves.
    (OUT / "index.faiss").write_bytes(faiss.serialize_index(index).tobytes())

    per_guide = Counter(c["source_id"] for c in chunks)
    info = {
        "model": MODEL,
        "dimensions": int(vectors.shape[1]),
        "chunks": len(chunks),
        "chunks_per_guide": dict(per_guide),
        "built": date.today().isoformat(),
    }
    (OUT / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    for source_id, n in per_guide.items():
        words = sum(len(c["text"].split()) for c in chunks if c["source_id"] == source_id)
        print(f"{source_id:<22} {n:3d} chunks {words:6d} words")
    print(f"total {len(chunks)} chunks, {vectors.shape[1]} dims -> {OUT}")


if __name__ == "__main__":
    main()
