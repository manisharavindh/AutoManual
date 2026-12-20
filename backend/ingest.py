"""Ingestion pipeline: extract -> clean -> chunk -> embed -> store in Chroma.

Usage (from repo root):
    backend/.venv/bin/python backend/ingest.py data/manuals/<manual>.pdf
    backend/.venv/bin/python backend/ingest.py data/manuals/<manual>.pdf --cross-page
    backend/.venv/bin/python backend/ingest.py data/manuals/<manual>.pdf --tables
    backend/.venv/bin/python backend/ingest.py data/manuals/<manual>.pdf --header
"""

import argparse
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import chromadb
import config
import pymupdf
from sentence_transformers import SentenceTransformer

# Printed page labels: e.g., "9-23" or "42" (optional "Page" prefix; excludes "0").
_LABEL_RE = re.compile(r"^\s*(?:page\s+)?(\d{1,2}-\d{1,3}|[1-9]\d{0,2})\s*$", re.IGNORECASE)

# TOC / index lines ending in a page number (does not match spec lines like "Bore ... 84 mm"
# or numeric ranges like "28-32").
_TOC_LINE_RE = re.compile(
    r"(?:\.{3,}\s*(?:\d{1,2}-\d{1,3}|\d{1,4})|[A-Za-z.)]\s{2,}\d{1,2}-\d{1,3})\s*$"
)

# Embedded diagram/illustration reference codes (e.g., "80T090180", "69RHS173").
_FIGURE_CODE_RE = re.compile(r"\b\d{2}[A-Z]{1,3}\d{3,6}\b")

# Dot leaders (e.g., "Front tyre pressure......225 kPa") converted to "Label: value".
_LEADER_RE = re.compile(r"\s*\.{3,}\s*")

# Individual "Label: value" spec lines kept separate during paragraph reflow.
_SPEC_LINE_RE = re.compile(r"^[^:]{2,40}:\s")

# List item prefixes preserved as paragraph breaks during reflow.
_LIST_START_RE = re.compile(r"^(?:[•\-–—*]|\d{1,2}[.)]|[a-zA-Z][.)])\s+")

# Markers for -29 glyph-offset fonts (PDFs missing a ToUnicode map).
_SHIFTED_MARKERS = frozenset(range(0x0F, 0x1E)) | {0x03, 0x0B, 0x0C}
_SHIFTED_SPECIAL = {0x83: "°", 0x87: "•", 0xB3: "“", 0xB4: "”", 0xB6: "'"}
_PUA_MAP = str.maketrans({"\uf0a2": "•", "\uf0ea": "•", "\uf0b7": "•", "\uf020": " ", "\u00a0": " "})

# Safety callouts kept in body text and excluded from section headings / header removal.
_SAFETY_CALLOUTS = frozenset(
    {"NOTE", "WARNING", "CAUTION", "NOTICE", "IMPORTANT", "DANGER", "TIP", "CONTINUED"}
)

# Short UI/display words to never strip as running headers.
_KEEP_SHORT_ALLCAPS = _SAFETY_CALLOUTS | {"NOTES", "GEAR", "AMPM", "CLOCK", "DISCLAIMER"}


def _decode_shifted(text: str, is_line_end: bool = True) -> str:
    """Decode text from a font whose glyph codes are shifted by -29."""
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


def _detect_shifted_fonts(page_dict: dict) -> set[str]:
    """Identify font names on a page that use a -29 glyph-code offset."""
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
        return set()

    # Propagate to style variants of the same family (e.g., Arial,BoldItalic)
    # without touching distinct font names like ArialMT.
    prefixes = {f.split(",", 1)[0] for f in shifted if "," in f}
    for f in all_fonts:
        if "," in f and f.split(",", 1)[0] in prefixes:
            shifted.add(f)
    return shifted


def _is_true_two_column(
    blocks: list[tuple[float, float, float, float, list[tuple[str, bool]]]],
    page_width: float,
) -> bool:
    """Return True only when PyMuPDF's native block order jumps back across columns."""
    mid = page_width / 2.0
    left = [b for b in blocks if b[2] <= mid - page_width * 0.02 and sum(len(t.split()) for t, _ in b[4]) >= 12]
    right = [b for b in blocks if b[0] >= mid + page_width * 0.02 and sum(len(t.split()) for t, _ in b[4]) >= 12]
    if len(left) < 2 or len(right) < 2:
        return False

    prev_side = None
    switches = 0
    for b in blocks:
        if b in left:
            side = "L"
        elif b in right:
            side = "R"
        else:
            continue
        if prev_side is not None and side != prev_side:
            switches += 1
        prev_side = side
    return switches >= 3


def _order_blocks(
    blocks: list[tuple[float, float, float, float, list[tuple[str, bool]]]],
    page_width: float,
    page_height: float,
) -> list[tuple[str, bool]]:
    """Keep PyMuPDF's native reading order; only re-sort truly interleaved two-column pages."""
    if not blocks:
        return []
    if _is_true_two_column(blocks, page_width):
        mid = page_width / 2.0
        left = [b for b in blocks if b[2] <= mid - page_width * 0.02]
        right = [b for b in blocks if b[0] >= mid + page_width * 0.02]
        other = [b for b in blocks if b not in left and b not in right]
        top_other = [b for b in other if b[1] < page_height * 0.25]
        bot_other = [b for b in other if b[1] >= page_height * 0.25]
        blocks = (
            sorted(top_other, key=lambda b: (b[1], b[0]))
            + sorted(left, key=lambda b: (b[1], b[0]))
            + sorted(right, key=lambda b: (b[1], b[0]))
            + sorted(bot_other, key=lambda b: (b[1], b[0]))
        )

    lines: list[tuple[str, bool]] = []
    for block in blocks:
        lines.extend(block[4])
    return lines


def _extract_tables(page: pymupdf.Page, is_shifted: bool) -> list[str]:
    """Extract structured tables as readable 'Header: Value | ...' rows."""
    formatted_tables: list[str] = []
    if len(page.get_drawings()) > 300:
        return formatted_tables
    try:
        found = page.find_tables()
    except (RuntimeError, ValueError, TypeError, AttributeError):
        return formatted_tables

    for table in found.tables:
        raw_rows = table.extract()
        if len(raw_rows) < 2:
            continue

        raw_norm: list[list[str]] = []
        for row in raw_rows:
            norm_row = []
            for cell in row:
                if cell is None:
                    norm_row.append("")
                    continue
                text = str(cell).replace("\n", " ")
                if is_shifted and any(ord(c) in _SHIFTED_MARKERS for c in text):
                    text = _decode_shifted(text)
                text = unicodedata.normalize("NFKC", text.translate(_PUA_MAP))
                text = " ".join(_FIGURE_CODE_RE.sub("", text).split())
                norm_row.append(text)
            if any(norm_row):
                raw_norm.append(norm_row)

        if len(raw_norm) < 2:
            continue
        if " ".join(" ".join(r) for r in raw_norm).count("...") >= len(raw_norm):
            continue

        headers = raw_norm[0]
        use_headers = sum(1 for h in headers if h) >= 2 and all(len(h) <= 40 for h in headers if h)
        lines = []
        for row in (raw_norm[1:] if use_headers else raw_norm):
            if use_headers:
                pairs = [
                    f"{headers[i]}: {val}" if headers[i] else val
                    for i, val in enumerate(row)
                    if val and i < len(headers)
                ]
                if pairs:
                    lines.append(" | ".join(pairs))
            else:
                vals = [val for val in row if val]
                if vals:
                    lines.append(" | ".join(vals))
        if lines:
            formatted_tables.append("\n".join(lines))

    return formatted_tables


def _estimate_body_font_size(doc: pymupdf.Document) -> float:
    """Estimate document body font size across sampled pages."""
    sizes: Counter[float] = Counter()
    step = max(1, len(doc) // 25)
    for idx in range(0, len(doc), step):
        for block in doc[idx].get_text("dict").get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    t = span.get("text", "").strip()
                    if t and span.get("size", 0) >= 5.0:
                        sizes[round(float(span["size"]) * 2) / 2] += len(t)
    return float(sizes.most_common(1)[0][0]) if sizes else 10.0


def _is_heading_text(text: str) -> bool:
    """Filter out labels, callouts, and punctuation-heavy fragments from headings."""
    t = text.strip(" -:|.")
    if not (3 <= len(t) <= 75):
        return False
    if t.upper() in _SAFETY_CALLOUTS:
        return False
    if _LABEL_RE.match(t) or text.rstrip().endswith((".", ",", "-")):
        return False
    if t[0].islower() or _LIST_START_RE.match(t):
        return False
    letters = sum(1 for c in t if c.isalpha())
    return letters >= 3 and (letters / len(t)) >= 0.55


def _is_short_allcaps_line(text: str) -> bool:
    """Match short ALL-CAPS running header candidates (<= 6 words, no digits/parens)."""
    s = text.strip()
    words = s.split()
    if not (1 <= len(words) <= 6) or s.upper().rstrip(":.") in _KEEP_SHORT_ALLCAPS:
        return False
    if s.endswith((",", "(")) or any(ch.isdigit() for ch in s):
        return False
    if "(" in s or ")" in s:
        return False
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 4 and (sum(1 for c in letters if c.isupper()) / len(letters)) >= 0.9


def _extract_page_data(
    page: pymupdf.Page,
    body_size: float,
    include_tables: bool,
) -> tuple[list[tuple[str, bool]], str, int]:
    """Extract ordered (line_text, is_heading) entries, y-ordered text, and table count."""
    page_dict = page.get_text("dict")
    shifted = _detect_shifted_fonts(page_dict)
    blocks: list[tuple[float, float, float, float, list[tuple[str, bool]]]] = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines_out: list[tuple[str, bool]] = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            parts: list[str] = []
            max_size = 0.0
            bold_chars = 0
            total_chars = 0
            for idx, span in enumerate(spans):
                raw = span.get("text", "")
                if not raw:
                    continue
                font = span.get("font", "")
                decoded = (
                    _decode_shifted(raw, is_line_end=(idx == len(spans) - 1))
                    if font in shifted
                    else raw
                )
                parts.append(decoded)
                n_chars = len(decoded.strip())
                if n_chars:
                    size = float(span.get("size", 0.0))
                    max_size = max(max_size, size)
                    total_chars += n_chars
                    if (span.get("flags", 0) & 16) or "bold" in font.lower():
                        bold_chars += n_chars

            line_text = " ".join("".join(parts).split())
            if not line_text:
                continue
            is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.6
            is_heading = (
                (max_size >= body_size * 1.2)
                or (max_size > body_size * 1.05 and is_bold)
                or (is_bold and _is_short_allcaps_line(line_text))
            ) and _is_heading_text(line_text)
            lines_out.append((line_text, is_heading))

        if lines_out:
            x0, y0, x1, y1 = block.get("bbox", (0.0, 0.0, 0.0, 0.0))
            blocks.append((float(x0), float(y0), float(x1), float(y1), lines_out))

    ordered_lines = _order_blocks(blocks, float(page.rect.width), float(page.rect.height))
    # Strict top-to-bottom order purely for reliable printed page label detection.
    y_ordered_text = "\n".join(
        text
        for block in sorted(blocks, key=lambda b: (round(b[1] / 6), b[0]))
        for text, _ in block[4]
    )

    table_count = 0
    if include_tables:
        tables = _extract_tables(page, is_shifted=bool(shifted))
        if tables:
            table_count = len(tables)
            for table_text in tables:
                for row in table_text.splitlines():
                    ordered_lines.append((row, False))

    return ordered_lines, y_ordered_text, table_count


def get_label(raw_text: str) -> str:
    """Extract the printed page label (e.g., '9-23' or '42') from top/bottom lines.

    Returns an empty string when no printed label is detected so citations
    never disguise a raw PDF index as a printed page number.
    """
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    for line in lines[:2] + lines[-2:]:
        match = _LABEL_RE.match(line)
        if match:
            return match.group(1)
    return ""


def is_junk(raw_text: str) -> bool:
    """Return True for cover pages, blank pages, and TOC/index pages."""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if len(raw_text.split()) < 40 or not lines:
        return True
    toc_lines = sum(bool(_TOC_LINE_RE.search(line)) for line in lines)
    return (toc_lines / len(lines)) > 0.3


def extract_pages(
    pdf_path: str | Path,
    include_tables: bool = False,
) -> tuple[list[tuple[int, str, list[tuple[str, bool]]]], dict[str, int]]:
    """Extract (pdf_page, label, ordered_lines) tuples from a PDF."""
    pages: list[tuple[int, str, list[tuple[str, bool]]]] = []
    stats = {"total": 0, "empty": 0, "junk": 0, "tables": 0}

    with pymupdf.open(pdf_path) as doc:
        stats["total"] = len(doc)
        body_size = _estimate_body_font_size(doc)

        for idx, page in enumerate(doc):
            pdf_page = idx + 1
            ordered_lines, y_ordered_text, table_count = _extract_page_data(
                page, body_size=body_size, include_tables=include_tables
            )
            stats["tables"] += table_count
            raw_text = "\n".join(text for text, _ in ordered_lines)
            if not raw_text.strip():
                stats["empty"] += 1
                continue
            if is_junk(raw_text):
                stats["junk"] += 1
                continue
            label = get_label(y_ordered_text)
            pages.append((pdf_page, label, ordered_lines))

    return pages, stats


def _reflow_items(items: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Merge soft-wrapped body lines into paragraphs, keeping headings, specs, and lists apart."""
    out: list[tuple[str, str]] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current:
            out.append((current, "body"))
            current = ""

    for text, kind in items:
        if kind in ("heading", "section_reset"):
            flush()
            out.append((text, kind))
            continue

        if not current:
            current = text
            continue

        is_table_row = " | " in text or " | " in current
        is_spec_line = bool(_SPEC_LINE_RE.match(text)) or bool(_SPEC_LINE_RE.match(current))
        starts_item = bool(_LIST_START_RE.match(text))
        prev_ended = current.endswith((".", "!", "?", ":", ";"))

        if is_table_row or is_spec_line or starts_item or (prev_ended and not text[0].islower()):
            flush()
            current = text
        elif current.endswith("-") and len(current) >= 3 and text[0].isalpha():
            current = current[:-1] + text
        else:
            current = f"{current} {text}"

    flush()
    return out


def clean_pages(
    pages: list[tuple[int, str, list[tuple[str, bool]]]],
) -> tuple[list[tuple[int, str, list[tuple[str, str]]]], set[str]]:
    """Remove repeated edge headers/footers, normalize dot leaders, and strip figure codes."""
    global_counts: Counter[str] = Counter()
    edge_counts: Counter[str] = Counter()
    for _, _, lines in pages:
        norm_lines = [
            unicodedata.normalize("NFKC", t.translate(_PUA_MAP)).strip()
            for t, _ in lines
            if t.strip()
        ]
        norm_lines = [s for s in norm_lines if s]
        for s in set(norm_lines):
            global_counts[s] += 1
        # Running headers/footers live in the top 3 or bottom 2 lines — never mid-page body text.
        edge_zone = norm_lines[:3] + norm_lines[max(3, len(norm_lines) - 2) :]
        for s in set(edge_zone):
            edge_counts[s] += 1

    global_threshold = max(3, int(len(pages) * 0.3))
    running_headers = {
        line
        for line, c in global_counts.items()
        if line.upper().rstrip(":.") not in _KEEP_SHORT_ALLCAPS
        and c >= global_threshold
        and len(line) < 80
    }
    running_headers |= {
        line
        for line, c in edge_counts.items()
        if line.upper().rstrip(":.") not in _KEEP_SHORT_ALLCAPS
        and c >= 3
        and _is_short_allcaps_line(line)
    }

    cleaned: list[tuple[int, str, list[tuple[str, str]]]] = []
    for pdf_page, label, lines in pages:
        filtered: list[tuple[str, str]] = []
        norm_total = len(lines)
        for idx, (raw_text, is_heading) in enumerate(lines):
            s = unicodedata.normalize("NFKC", raw_text.translate(_PUA_MAP)).strip()
            if not s or _LABEL_RE.fullmatch(s):
                continue
            in_edge = idx < 3 or idx >= max(3, norm_total - 2)
            if s in running_headers and (in_edge or global_counts[s] >= global_threshold):
                # Keep stripped top running section titles as silent section-reset markers
                # so new chapters don't inherit an unrelated heading from the previous chapter.
                if idx < 3 and _is_short_allcaps_line(s):
                    filtered.append((s, "section_reset"))
                continue
            s = _LEADER_RE.sub(": ", s)
            s = " ".join(_FIGURE_CODE_RE.sub("", s).split())
            if s:
                filtered.append((s, "heading" if is_heading else "body"))

        blocks = _reflow_items(filtered)
        if blocks:
            cleaned.append((pdf_page, label, blocks))
    return cleaned, running_headers


def _split_long_paragraph(paragraph: str, size: int, overlap: int) -> list[str]:
    """Fallback word splitter for paragraphs longer than `size` words."""
    words = paragraph.split()
    step = max(1, size - overlap)
    return [
        " ".join(words[start : start + size])
        for start in range(0, len(words), step)
        if start == 0 or len(words[start : start + size]) >= config.MIN_CHUNK_WORDS
    ]


def chunk_pages(
    pages: list[tuple[int, str, list[tuple[str, str]]]],
    manual: str,
    size: int = config.CHUNK_WORDS,
    overlap: int = config.CHUNK_OVERLAP,
    cross_page: bool = False,
) -> list[dict]:
    """Chunk paragraphs while tracking the last heading appearing before each chunk."""
    chunks: list[dict] = []
    # Each entry in buf: (pdf_page, label, section_at_unit, text)
    buf: list[tuple[int, str, str, str]] = []
    buf_words = 0
    current_section = "General"
    last_running_section = ""

    def flush(keep_overlap: bool) -> None:
        nonlocal buf, buf_words
        if not buf:
            return
        text = "\n\n".join(u[3] for u in buf).strip()
        if len(text.split()) >= config.MIN_CHUNK_WORDS:
            # Pick the section covering the most words in this chunk so neither a short
            # lead-in nor a trailing 2-line subsection mislabels the whole chunk.
            sec_weights: Counter[str] = Counter()
            for _, _, sec, unit_text in buf:
                sec_weights[sec] += len(unit_text.split())
            dominant_section = sec_weights.most_common(1)[0][0]
            chunks.append(
                {
                    "id": f"{manual}-p{buf[0][0]}-c{len(chunks)}",
                    "text": text,
                    "page": buf[0][0],
                    "page_end": buf[-1][0],
                    "label": buf[0][1],
                    "label_end": buf[-1][1],
                    "section": dominant_section,
                    "manual": manual,
                }
            )
        if keep_overlap and overlap > 0:
            tail: list[tuple[int, str, str, str]] = []
            tail_words = 0
            for unit in reversed(buf):
                w = len(unit[3].split())
                if tail_words + w <= overlap:
                    tail.append(unit)
                    tail_words += w
                else:
                    break
            buf = list(reversed(tail))
            buf_words = tail_words
        else:
            buf = []
            buf_words = 0

    for pdf_page, label, blocks in pages:
        if buf and not cross_page and pdf_page != buf[-1][0]:
            flush(keep_overlap=False)

        for idx, (text, kind) in enumerate(blocks):
            if kind == "section_reset":
                if text != last_running_section:
                    current_section = text.strip(" -:|.")
                    last_running_section = text
                continue

            if kind == "heading":
                # Ignore runs of back-to-back bold labels (e.g., table column headers like
                # ENGINE OIL / COOLANT / BRAKE FLUID) so they don't overwrite the real section.
                prev_is_heading = idx > 0 and blocks[idx - 1][1] == "heading"
                next_is_heading = idx + 1 < len(blocks) and blocks[idx + 1][1] == "heading"
                if prev_is_heading or next_is_heading:
                    buf.append((pdf_page, label, current_section, text))
                    buf_words += len(text.split())
                    continue
                if buf and buf_words >= 60:
                    flush(keep_overlap=False)
                current_section = text.strip(" -:|.")
                buf.append((pdf_page, label, current_section, text))
                buf_words += len(text.split())
                continue

            para_words = len(text.split())
            if para_words > size:
                if buf:
                    flush(keep_overlap=False)
                for piece in _split_long_paragraph(text, size=size, overlap=overlap):
                    buf = [(pdf_page, label, current_section, piece)]
                    buf_words = len(piece.split())
                    flush(keep_overlap=False)
                continue

            if buf and buf_words + para_words > size:
                flush(keep_overlap=True)

            buf.append((pdf_page, label, current_section, text))
            buf_words += para_words

    flush(keep_overlap=False)
    return chunks


def store(
    chunks: list[dict],
    manual: str,
    db_path: str | Path = config.DB_PATH,
    use_context_header: bool = False,
) -> None:
    """Replace a manual's chunks in ChromaDB."""
    if not chunks:
        print("No chunks to store (PDF may be scanned or image-only).")
        return

    model = SentenceTransformer(config.EMBED_MODEL)
    client = chromadb.PersistentClient(path=str(db_path))
    col = client.get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})

    # Delete previous chunks for this manual by explicit IDs so changed settings
    # never leave stale IDs behind.
    existing_ids = col.get(where={"manual": manual}, include=[])["ids"]
    if existing_ids:
        col.delete(ids=existing_ids)

    for i in range(0, len(chunks), config.BATCH_SIZE):
        batch = chunks[i : i + config.BATCH_SIZE]
        if use_context_header:
            embed_texts = [
                f"{c['manual']} | {c['section']}\n{c['text']}"
                if c["section"] and c["section"] != "General"
                else f"{c['manual']}\n{c['text']}"
                for c in batch
            ]
        else:
            embed_texts = [c["text"] for c in batch]
        embs = model.encode(embed_texts, normalize_embeddings=True).tolist()
        col.upsert(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embs,
            metadatas=[
                {
                    "manual": c["manual"],
                    "page": c["page"],
                    "page_end": c["page_end"],
                    "label": c["label"],
                    "label_end": c["label_end"],
                    "section": c["section"],
                }
                for c in batch
            ],
        )
    print(f"Stored {len(chunks)} chunks for '{manual}'. Total in DB: {col.count()}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest a vehicle owner's manual PDF into ChromaDB.")
    parser.add_argument("pdf", type=Path, help="Path to the owner's manual PDF.")
    parser.add_argument(
        "--cross-page",
        action="store_true",
        help="Allow chunks to span across page boundaries within the same manual.",
    )
    parser.add_argument(
        "--tables",
        action="store_true",
        help="Run PyMuPDF table extraction (slower on manuals with heavy diagrams).",
    )
    parser.add_argument(
        "--header",
        action="store_true",
        help="Prepend 'manual | section' context header to text before embedding.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if not args.pdf.is_file():
        print(f"File not found: {args.pdf}")
        sys.exit(1)

    t0 = time.perf_counter()
    manual_name = args.pdf.stem
    raw_pages, stats = extract_pages(args.pdf, include_tables=args.tables)
    if not raw_pages:
        print(
            f"No extractable text in {args.pdf.name} ({stats['total']} pages) — "
            "PDF is scanned/outlined."
        )
        sys.exit(1)

    cleaned, removed_headers = clean_pages(raw_pages)
    chunks = chunk_pages(cleaned, manual=manual_name, cross_page=args.cross_page)
    print(
        f"Processed {args.pdf.name}: {len(cleaned)}/{stats['total']} pages kept "
        f"(empty={stats['empty']}, junk={stats['junk']}, headers_removed={len(removed_headers)}, "
        f"tables={stats['tables']}) -> {len(chunks)} chunks "
        f"(cross_page={args.cross_page}, tables={args.tables}, header={args.header}) "
        f"in {time.perf_counter() - t0:.1f}s."
    )
    store(chunks, manual=manual_name, use_context_header=args.header)
