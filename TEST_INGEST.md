# Testing the Ingestion Pipeline

Run all commands from the repository root. Place your vehicle owner's manual PDFs in `data/manuals/`.

> **Tip:** Activate the virtual environment once with `source backend/.venv/bin/activate` to use `python` instead of `backend/.venv/bin/python`.

---

## 1. Ingest a Manual

```bash
backend/.venv/bin/python backend/ingest.py data/manuals/<manual>.pdf
```

Example:

```bash
backend/.venv/bin/python backend/ingest.py data/manuals/sample-manual.pdf
```

Re-running the command on the same PDF is safe: `upsert` overwrites existing chunks by ID instead of creating duplicates.

### Verify Scanned / Image-Only PDF Handling

If a PDF has no embedded text layer (for example, a scanned or vector-outlined manual), ingestion exits cleanly without writing empty chunks:

```bash
backend/.venv/bin/python backend/ingest.py data/manuals/scanned-manual.pdf
```

Expected output:

```text
No extractable text in scanned-manual.pdf (<total> pages) — PDF is scanned/outlined.
```

---

## 2. Test Retrieval with `search_test.py`

Search across all ingested manuals:

```bash
backend/.venv/bin/python backend/search_test.py "how to check tyre pressure"
```

Filter results to a specific manual (pass the PDF filename without the `.pdf` extension):

```bash
backend/.venv/bin/python backend/search_test.py "how to check tyre pressure" sample-manual
backend/.venv/bin/python backend/search_test.py "how to jump start a dead battery" sample-manual
backend/.venv/bin/python backend/search_test.py "recommended engine oil grade" sample-manual
backend/.venv/bin/python backend/search_test.py "engine oil capacity and specification" sample-manual
backend/.venv/bin/python backend/search_test.py "how does ABS work" sample-manual
```

Open the source PDF to the top reported page number to confirm the relevant passage appears on that page.

---

## 3. Inspect the ChromaDB Collection

Check the total chunk count and per-manual breakdown stored in `data/chroma/`:

```bash
backend/.venv/bin/python -c '
import chromadb
from collections import Counter

col = chromadb.PersistentClient(path="data/chroma").get_collection("manuals")
metas = col.get(include=["metadatas"])["metadatas"]
print("Total chunks:", col.count())
print("By manual:", dict(Counter(m["manual"] for m in metas)))
'
```

---

## 4. Inspect a Single Page Before and After Cleaning

Verify extraction, header/footer removal, line-break repair, and chunking on a single 1-indexed PDF page:

```bash
backend/.venv/bin/python -c '
import sys
sys.path.insert(0, "backend")
from ingest import extract_pages, clean_pages, chunk_pages

pdf_path = "data/manuals/sample-manual.pdf"
manual_name = "sample-manual"
page = 42  # 1-indexed PDF page number

raw = extract_pages(pdf_path)
cleaned = clean_pages(raw)

print("=== BEFORE ===")
print(raw[page - 1][1][:600])
print("\n=== AFTER ===")
print(cleaned[page - 1][1][:600])
print("\n=== CHUNKS ON THIS PAGE ===")
for c in chunk_pages([cleaned[page - 1]], manual=manual_name):
    words = len(c["text"].split())
    print(c["id"], f"({words} words):", c["text"][:150], "...")
'
```
