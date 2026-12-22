"""Retrieval module for querying ingested vehicle manuals in ChromaDB.

Loads the embedding model and Chroma collection once at module level so repeated
calls (CLI, eval, or Phase 3 API) avoid reload overhead.
"""

import chromadb
import config
from sentence_transformers import SentenceTransformer

_model = SentenceTransformer(config.EMBED_MODEL)
_collection = chromadb.PersistentClient(path=config.DB_PATH).get_collection(config.COLLECTION)


def format_citation(meta: dict) -> str:
    """Format a compact page citation, falling back honestly to 'pdf N'."""
    label = meta.get("label", "")
    label_end = meta.get("label_end", label)
    if not label:
        page_start = meta["page"]
        page_end = meta.get("page_end", page_start)
        return f"pdf {page_start}-{page_end}" if page_end != page_start else f"pdf {page_start}"
    if label_end and label_end != label:
        return f"pp. {label}-{label_end}"
    return f"p. {label}"


def list_manuals() -> list[str]:
    """Return sorted manual identifiers currently stored in ChromaDB."""
    metas = _collection.get(include=["metadatas"])["metadatas"]
    return sorted({str(m["manual"]) for m in metas if m and "manual" in m})


def retrieve(
    question: str,
    manual: str | None = None,
    k: int = config.TOP_K,
) -> list[dict]:
    """Embed a question and return the top-k matching chunks with metadata."""
    query_text = config.QUERY_PREFIX + question.strip()
    emb = _model.encode([query_text], normalize_embeddings=True).tolist()
    where = {"manual": manual} if manual else None

    res = _collection.query(
        query_embeddings=emb,
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    chunks: list[dict] = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        chunks.append(
            {
                "text": doc,
                "manual": meta["manual"],
                "page": int(meta["page"]),
                "page_end": int(meta.get("page_end", meta["page"])),
                "label": meta.get("label", ""),
                "label_end": meta.get("label_end", meta.get("label", "")),
                "section": meta.get("section", "General"),
                "score": round(1.0 - float(dist), 4),
                "cite": format_citation(meta),
            }
        )
    return chunks
