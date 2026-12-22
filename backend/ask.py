"""Phase 2 CLI: retrieve relevant manual excerpts and stream a cited answer.

Usage (from repo root):
    backend/.venv/bin/python backend/ask.py "how to check tyre pressure" <manual_name>
    backend/.venv/bin/python backend/ask.py "how to check tyre pressure" --manual <manual_name>
"""

import argparse
import sys
import time

import config
from llm import generate
from prompt import build_messages
from retrieve import list_manuals, retrieve


def _is_refusal(answer: str) -> bool:
    """Return True if the model responded with the not-found refusal string."""
    normalized = " ".join(answer.strip().lower().split())
    target = config.NOT_FOUND_MSG.lower().rstrip(".")
    return target in normalized


def _print_sources(chunks: list[dict]) -> None:
    print("\n\nSources:")
    for idx, chunk in enumerate(chunks, start=1):
        cite = chunk["cite"]
        pdf_tag = f" (pdf {chunk['page']})" if chunk.get("label") else ""
        print(f"  [{idx}] {cite}{pdf_tag} | score={chunk['score']:.2f}")


def ask(
    question: str,
    manual: str | None = None,
    *,
    k: int = config.TOP_K,
    min_score: float = config.MIN_SCORE,
    model: str = config.LLM_MODEL,
    show_prompt: bool = False,
) -> dict:
    """Run retrieve -> score gate -> build_messages -> streamed generate."""
    if manual is not None:
        available = list_manuals()
        if manual not in available:
            print(f"Unknown manual '{manual}'. Available manuals: {', '.join(available)}")
            sys.exit(1)

    t0 = time.perf_counter()
    chunks = retrieve(question, manual=manual, k=k)
    t_ret = time.perf_counter() - t0

    if not chunks or chunks[0]["score"] < min_score:
        top_score = chunks[0]["score"] if chunks else 0.0
        print(config.NOT_FOUND_MSG)
        print(
            f"\n[retrieval={t_ret:.2f}s | skipped_llm=True "
            f"(top_score={top_score:.2f} < {min_score:.2f})]"
        )
        return {"answer": config.NOT_FOUND_MSG, "sources": []}

    messages = build_messages(question, chunks)
    if show_prompt:
        print("=== SYSTEM PROMPT ===")
        print(messages[0]["content"])
        print("\n=== USER PROMPT ===")
        print(messages[1]["content"])
        print("=" * 40 + "\n")

    t_gen = time.perf_counter()
    first_token_at: float | None = None
    answer_parts: list[str] = []

    try:
        for token in generate(messages, model=model):
            if first_token_at is None:
                first_token_at = time.perf_counter() - t_gen
            print(token, end="", flush=True)
            answer_parts.append(token)
    except RuntimeError as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        sys.exit(1)

    total_gen = time.perf_counter() - t_gen
    full_answer = "".join(answer_parts).strip()
    refused = _is_refusal(full_answer)

    if refused:
        print()
        sources: list[dict] = []
    else:
        _print_sources(chunks)
        sources = chunks

    ttft_str = f"{first_token_at:.2f}s" if first_token_at is not None else "n/a"
    print(f"\n[retrieval={t_ret:.2f}s | ttft={ttft_str} | total_gen={total_gen:.2f}s | model={model}]")
    return {"answer": full_answer, "sources": sources}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask a question about an ingested owner's manual.")
    parser.add_argument("question", help="Question to answer from the manual.")
    parser.add_argument(
        "manual_pos",
        nargs="?",
        default=None,
        help="Vehicle manual name (same as --manual).",
    )
    parser.add_argument("--manual", dest="manual_opt", default=None, help="Filter to one manual.")
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=config.TOP_K,
        help=f"Chunks to fetch (default: {config.TOP_K}).",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=config.MIN_SCORE,
        help=f"Skip LLM below this top-1 score (default: {config.MIN_SCORE}).",
    )
    parser.add_argument(
        "--model",
        default=config.LLM_MODEL,
        help=f"Ollama model (default: {config.LLM_MODEL}).",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Print the full prompt before answering.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    selected_manual = args.manual_opt or args.manual_pos
    ask(
        args.question,
        manual=selected_manual,
        k=args.top_k,
        min_score=args.min_score,
        model=args.model,
        show_prompt=args.show_prompt,
    )
