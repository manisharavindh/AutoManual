"""Shared configuration for AutoManual ingestion and retrieval scripts."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DB_PATH = str(REPO_ROOT / "data" / "chroma")
COLLECTION = "manuals"

CHUNK_WORDS = 250
CHUNK_OVERLAP = 40
MIN_CHUNK_WORDS = 30
BATCH_SIZE = 64
