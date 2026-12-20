"""Baseline retrieval evaluation: measures hit@1, hit@5, and MRR against ChromaDB.

Usage (from repo root):
    backend/.venv/bin/python eval/run_eval.py
"""

import json
import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))
import config

QUESTIONS_PATH = REPO_ROOT / "eval" / "questions.json"


def run_eval(top_k: int = 5) -> None:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    model = SentenceTransformer(config.EMBED_MODEL)
    col = chromadb.PersistentClient(path=config.DB_PATH).get_collection(config.COLLECTION)

    hit1 = 0
    hit5 = 0
    rr_sum = 0.0

    print(f"Model: {config.EMBED_MODEL} | Collection: {config.COLLECTION} | Total chunks: {col.count()}")
    print(f"{'ID':>2}  {'Hit@5':<5}  {'Rank':>4}  {'Manual':<20}  {'Expected':<22}  {'Retrieved PDF Pages'}")
    print("-" * 110)

    for item in questions:
        q = config.QUERY_PREFIX + item["question"]
        emb = model.encode([q], normalize_embeddings=True).tolist()
        res = col.query(
            query_embeddings=emb,
            n_results=top_k,
            where={"manual": item["manual"]},
            include=["metadatas"],
        )
        got_pages = [int(m["page"]) for m in res["metadatas"][0]]
        expected = set(item["expected_pages"])

        rank = next((i + 1 for i, p in enumerate(got_pages) if p in expected), None)
        if rank == 1:
            hit1 += 1
        if rank is not None:
            hit5 += 1
            rr_sum += 1.0 / rank

        status = "YES" if rank is not None else "NO"
        rank_str = str(rank) if rank is not None else "-"
        exp_str = ",".join(str(p) for p in item["expected_pages"])
        print(f"{item['id']:>2}  {status:<5}  {rank_str:>4}  {item['manual']:<20}  {exp_str:<22}  {got_pages}")

    n = len(questions)
    print("-" * 110)
    print(f"Questions: {n}")
    print(f"Hit@1:     {hit1}/{n} ({hit1 / n:.1%})")
    print(f"Hit@5:     {hit5}/{n} ({hit5 / n:.1%})")
    print(f"MRR@5:     {rr_sum / n:.3f}")


if __name__ == "__main__":
    run_eval()
