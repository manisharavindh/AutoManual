"""Prompt builder for grounded, citation-backed owner's manual answers."""

import config

SYSTEM_PROMPT = f"""You are a vehicle owner's manual assistant.
Follow these rules strictly:
1. Answer ONLY using facts explicitly stated in the numbered excerpts below.
2. Do NOT use outside knowledge, assume, or guess.
3. If the excerpts do not directly answer the question, reply with: "{config.NOT_FOUND_MSG}"
4. Cite the source number(s) like [1] or [1][2] right after each claim or value.
5. Be concise. Copy numbers, units, region qualifiers (e.g., "For India" / "Except for India"), and safety warnings (WARNING/CAUTION) exactly. Do not mix values from other fluids or columns.
6. Answer only what was asked. Don't include related checks the user didn't ask about."""


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks as numbered excerpts tagged with page citations only."""
    parts: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        parts.append(f"[{idx}] ({chunk['cite']})\n{chunk['text'].strip()}")
    return "\n\n".join(parts)


def build_messages(question: str, chunks: list[dict]) -> list[dict[str, str]]:
    """Build chat messages combining strict rules, numbered excerpts, and question."""
    context = format_context(chunks)
    user_content = f"Excerpts:\n\n{context}\n\nQuestion: {question.strip()}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
