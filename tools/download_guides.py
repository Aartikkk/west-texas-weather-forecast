"""Download the crop heat-stress guides listed in rag/sources.csv.

Saves each one as data/guides/<id>.pdf or data/guides/<id>.html.
data/ is not committed; only the built index (artifacts/rag/) is.

Run: python tools/download_guides.py
"""

import csv
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "rag" / "sources.csv"
OUT_DIR = ROOT / "data" / "guides"

# A plain browser-like header: some university sites refuse the default one.
HEADERS = {"User-Agent": "Mozilla/5.0 (weather-forecast student project)"}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(SOURCES, newline="", encoding="utf-8") as f:
        sources = list(csv.DictReader(f))

    for src in sources:
        resp = requests.get(src["url"], headers=HEADERS, timeout=60)
        resp.raise_for_status()
        is_pdf = resp.content[:5] == b"%PDF-"
        path = OUT_DIR / f"{src['id']}.{'pdf' if is_pdf else 'html'}"
        path.write_bytes(resp.content)
        print(f"{src['id']:<22} {path.suffix:<6} {len(resp.content) / 1024:8.0f} KB")


if __name__ == "__main__":
    main()
