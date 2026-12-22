"""Shared configuration for AutoManual ingestion and retrieval scripts."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DB_PATH = str(REPO_ROOT / "data" / "chroma")
COLLECTION = "manuals"

# Phase 1: ingestion
CHUNK_WORDS = 250
CHUNK_OVERLAP = 40
MIN_CHUNK_WORDS = 30
BATCH_SIZE = 64

# Phase 2: retrieval & generation
TOP_K = 4
# Calibrated on eval/questions.json (min answerable=0.640) vs clear negatives (<=0.611).
MIN_SCORE = 0.62
NOT_FOUND_MSG = "I couldn't find that in the manual."
LLM_MODEL = "llama3.2:3b"
LLM_TEMPERATURE = 0.1
LLM_NUM_CTX = 4096
LLM_KEEP_ALIVE = "30m"
