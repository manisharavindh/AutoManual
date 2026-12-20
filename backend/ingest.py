"""Phase 1 ingestion pipeline: extract -> clean -> chunk -> embed -> store in Chroma.

Usage (from repo root):
    backend/.venv/bin/python backend/ingest.py data/re-guerrilla-450-om.pdf
    backend/.venv/bin/python backend/ingest.py data/suzuki-jimny-om.pdf
"""

import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import chromadb
import pymupdf
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "data" / "chroma"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "manuals"

# Markers for -29 glyph-offset fonts (e.g., Suzuki Jimny PDF missing ToUnicode map).
_SHIFTED_MARKERS = frozenset(range(0x0F, 0x1E)) | {0x03, 0x0B, 0x0C}
_SHIFTED_SPECIAL = {0x83: "°", 0x87: "•", 0xB3: "“", 0xB4: "”", 0xB6: "'"}
_PUA_MAP = str.maketrans({"\uf0a2": "•", "\uf0ea": "•", "\uf0b7": "•", "\uf020": " ", "\u00a0": " "})


def _decode_shifted(text: str, is_line_end: bool = True) -> str:
    last = len(text) - 1
    out = []
    for i, ch in enumerate(text):
        code = ord(ch)
        if code in _SHIFTED_SPECIAL:
            out.append(_SHIFTED_SPECIAL[code])
        elif ch == "-" and is_line_end and i == last:
            out.append(ch)
        elif 0x03 <= code <= 0x61 and ch not in " \n\r\t":
            out.append(chr(code + 29))
        else:
            out.append(ch)
    return "".join(out)


def _extract_page_text(page: pymupdf.Page) -> str:
    page_dict = page.get_text("dict")
    marker_hits: Counter[str] = Counter()
    space_hits: Counter[str] = Counter()
    all_fonts: set[str] = set()

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                font = span.get("font", "")
                text = span.get("text", "")
                all_fonts.add(font)
                hits = sum(1 for c in text if ord(c) in _SHIFTED_MARKERS)
                if hits:
                    marker_hits[font] += hits
                    space_hits[font] += text.count("\x03")

    shifted = {f for f, h in marker_hits.items() if space_hits[f] >= 1 or h >= 6}
    if not shifted:
        return page.get_text()

    # Propagate to style variants of the same family (e.g., Arial,BoldItalic)
    # without touching distinct fonts like ArialMT.
    prefixes = {f.split(",", 1)[0] for f in shifted if "," in f}
    for f in all_fonts:
        if "," in f and f.split(",", 1)[0] in prefixes:
            shifted.add(f)

    blocks_out = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines_out = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            parts = []
            for idx, span in enumerate(spans):
                raw = span.get("text", "")
                if span.get("font", "") in shifted:
                    parts.append(_decode_shifted(raw, is_line_end=(idx == len(spans) - 1)))
                else:
                    parts.append(raw)
            line_text = " ".join("".join(parts).split())
            if line_text:
                lines_out.append(line_text)
        if lines_out:
            blocks_out.append("\n".join(lines_out))
    return "\n\n".join(blocks_out)


def extract_pages(pdf_path: str | Path) -> list[tuple[int, str]]:
    """Extract (1-indexed page_number, text) pairs from a PDF."""
    with pymupdf.open(pdf_path) as doc:
        return [(i + 1, _extract_page_text(page)) for i, page in enumerate(doc)]


def clean_pages(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Remove repeated headers/footers, page numbers, and broken line breaks."""
    counts: Counter[str] = Counter()
    for _, text in pages:
        for line in {line.strip() for line in text.splitlines() if line.strip()}:
            counts[line] += 1

    threshold = max(3, int(len(pages) * 0.3))
    repeated = {line for line, c in counts.items() if c >= threshold and len(line) < 80}

    cleaned = []
    for num, text in pages:
        text = unicodedata.normalize("NFKC", text.translate(_PUA_MAP))
        lines = [
            line
            for line in text.splitlines()
            if line.strip() not in repeated and not re.fullmatch(r"\s*\d+\s*", line)
        ]
        t = "\n".join(lines)
        t = re.sub(r"-\n(\w)", r"\1", t)  # join hyphenated words
        t = re.sub(r"\n{2,}", "<P>", t)  # mark paragraph breaks
        t = re.sub(r"\s*\n\s*", " ", t)  # single newlines -> space
        t = t.replace("<P>", "\n\n").strip()
        cleaned.append((num, t))
    return cleaned


def chunk_pages(
    pages: list[tuple[int, str]],
    manual: str,
    size: int = 250,
    overlap: int = 40,
) -> list[dict]:
    """Split each page into overlapping word chunks, keeping exact page numbers."""
    chunks = []
    step = size - overlap
    for num, text in pages:
        words = text.split()
        for i, start in enumerate(range(0, max(len(words), 1), step)):
            piece = words[start : start + size]
            if len(piece) < 30:  # skip tiny leftovers
                continue
            chunks.append(
                {
                    "id": f"{manual}-p{num}-c{i}",
                    "text": " ".join(piece),
                    "page": num,
                    "manual": manual,
                }
            )
    return chunks


def store(chunks: list[dict], db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Embed chunks with BGE-small and upsert into ChromaDB."""
    if not chunks:
        print("No chunks to store (PDF may be scanned or image-only).")
        return

    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=str(db_path))
    col = client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    for i in range(0, len(chunks), 64):
        batch = chunks[i : i + 64]
        embs = model.encode([c["text"] for c in batch], normalize_embeddings=True).tolist()
        col.upsert(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embs,
            metadatas=[{"page": c["page"], "manual": c["manual"]} for c in batch],
        )
    print(f"Stored {len(chunks)} chunks. Total in DB: {col.count()}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python backend/ingest.py <path-to-pdf>")
        sys.exit(1)

    pdf = Path(sys.argv[1])
    if not pdf.is_file():
        print(f"File not found: {pdf}")
        sys.exit(1)

    raw_pages = extract_pages(pdf)
    non_empty = sum(1 for _, t in raw_pages if t.strip())
    if non_empty == 0:
        print(f"No extractable text in {pdf.name} ({len(raw_pages)} pages) — PDF is scanned/outlined.")
        sys.exit(1)

    cleaned = clean_pages(raw_pages)
    chunks = chunk_pages(cleaned, manual=pdf.stem)
    print(f"Extracted {non_empty}/{len(raw_pages)} pages from {pdf.name} -> {len(chunks)} chunks.")
    store(chunks)
