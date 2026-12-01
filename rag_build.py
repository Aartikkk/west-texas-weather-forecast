"""Turn downloaded guides into small text chunks for the search index.

Pure functions (no network, no model) so they are easy to test.
tools/build_rag_index.py uses them to build artifacts/rag/.
"""

import csv
import re
import unicodedata
from pathlib import Path

CHUNK_WORDS = 160  # about one or two paragraphs
OVERLAP_SENTENCES = 1  # repeat the last sentence at the start of the next chunk


def load_sources(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def raw_text(path):
    """Plain text from a downloaded .pdf or .html guide."""
    path = Path(path)
    if path.suffix == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)

    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    # Not header/footer: some articles keep their own title inside <header>.
    for tag in soup(["script", "style", "nav", "figure", "aside"]):
        tag.decompose()
    # Some pages have an empty <article>; use the first one that holds the text.
    for node in (soup.find("article"), soup.find("main"), soup.body):
        if node is not None and len(node.get_text(" ", strip=True).split()) > 50:
            return node.get_text("\n", strip=True)
    return soup.get_text("\n", strip=True)


def clean_text(text):
    """Fix PDF quirks and squash whitespace into single spaces."""
    text = unicodedata.normalize("NFKC", text)  # "ﬂ" -> "fl", odd spaces -> " "
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # "tem-\nperature" -> "temperature"
    return re.sub(r"\s+", " ", text).strip()


def cut_text(text, starts="", ends=""):
    """Keep the guide's own text: from the first `starts` to the first `ends` after it.

    Empty markers mean "from the beginning" / "to the end". A marker that is not
    found raises, so a changed web page cannot silently add menus or footers.
    """
    begin = 0
    if starts:
        begin = text.find(starts)
        if begin < 0:
            raise ValueError(f"start marker not found: {starts!r}")
    end = len(text)
    if ends:
        end = text.find(ends, begin + len(starts))
        if end < 0:
            raise ValueError(f"end marker not found: {ends!r}")
    return text[begin:end].strip()


def split_sentences(text):
    # Split after . ! ? when the next word starts with a capital or digit.
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])", text) if s]


def chunk_text(text, chunk_words=CHUNK_WORDS, overlap=OVERLAP_SENTENCES):
    """Group whole sentences into chunks of about `chunk_words` words.

    The last `overlap` sentences of a chunk start the next one, so an idea that
    crosses a chunk border is still found in one piece.
    """
    sentences = split_sentences(text)
    chunks, current = [], []
    for sentence in sentences:
        current.append(sentence)
        if sum(len(s.split()) for s in current) >= chunk_words:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
    # Keep the tail unless it is only the overlap already stored.
    if current and (not chunks or len(current) > overlap):
        chunks.append(" ".join(current))
    return chunks


def guide_chunks(source, path):
    """All chunks for one guide, each with its source details for citing."""
    text = cut_text(clean_text(raw_text(path)), source["text_starts"], source["text_ends"])
    return [
        {
            "chunk_id": f"{source['id']}-{i:03d}",
            "source_id": source["id"],
            "crop": source["crop"],
            "title": source["title"],
            "publisher": source["publisher"],
            "year": source["year"],
            "url": source["url"],
            "text": chunk,
        }
        for i, chunk in enumerate(chunk_text(text))
    ]
