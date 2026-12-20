"""Quick retrieval sanity check against the ChromaDB collection.

Usage (from repo root):
    backend/.venv/bin/python backend/search_test.py "<question>" [manual_name]
    backend/.venv/bin/python backend/search_test.py "<question>" --manual <manual_name>
"""

import argparse

import chromadb
import config
from sentence_transformers import SentenceTransformer


def _format_citation(meta: dict) -> str:
    label = meta.get("label", "")
    label_end = meta.get("label_end", label)
    if not label:
        return f"pdf {meta['page']}"
    if label_end and label_end != label:
        return f"pp. {label}-{label_end}"
    return f"p. {label}"


def search(question: str, manual: str | None = None, n_results: int = 5) -> None:
    model = SentenceTransformer(config.EMBED_MODEL)
    col = chromadb.PersistentClient(path=config.DB_PATH).get_collection(config.COLLECTION)

    q = config.QUERY_PREFIX + question
    emb = model.encode([q], normalize_embeddings=True).tolist()
    where = {"manual": manual} if manual else None
    res = col.query(query_embeddings=emb, n_results=n_results, where=where)

    if not res["documents"][0]:
        print(f"No results found (manual filter={manual!r}).")
        return

    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        cite = _format_citation(meta)
        section = meta.get("section", "General")
        print(f"\n[{meta['manual']} {cite} | pdf {meta['page']} | {section}] score={1 - dist:.2f}")
        print(f"{doc[:240]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search ingested manuals in ChromaDB.")
    parser.add_argument("question", help="Question to search for.")
    parser.add_argument(
        "manual_pos",
        nargs="?",
        default=None,
        help="Optional manual name filter (same as --manual).",
    )
    parser.add_argument("--manual", dest="manual_opt", default=None, help="Filter to one manual.")
    parser.add_argument("-k", "--top-k", type=int, default=5, help="Number of results (default: 5).")
    args = parser.parse_args()

    selected_manual = args.manual_opt or args.manual_pos
    search(args.question, manual=selected_manual, n_results=args.top_k)
