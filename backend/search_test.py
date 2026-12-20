"""Quick retrieval sanity check against the ChromaDB 'manuals' collection.

Usage (from repo root):
    backend/.venv/bin/python backend/search_test.py "how to check tyre pressure"
    backend/.venv/bin/python backend/search_test.py "engine oil grade" suzuki-jimny-om
"""

import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "data" / "chroma"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "manuals"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def search(question: str, manual: str | None = None, n_results: int = 5) -> None:
    model = SentenceTransformer(MODEL_NAME)
    col = chromadb.PersistentClient(path=str(DB_PATH)).get_collection(COLLECTION_NAME)

    q = BGE_QUERY_PREFIX + question
    emb = model.encode([q], normalize_embeddings=True).tolist()
    where = {"manual": manual} if manual else None
    res = col.query(query_embeddings=emb, n_results=n_results, where=where)

    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        print(f"\n[{meta['manual']} p.{meta['page']}] score={1 - dist:.2f}\n{doc[:200]}...")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python backend/search_test.py "<question>" [manual_name]')
        sys.exit(1)

    query = sys.argv[1]
    manual_filter = sys.argv[2] if len(sys.argv) >= 3 else None
    search(query, manual=manual_filter)
