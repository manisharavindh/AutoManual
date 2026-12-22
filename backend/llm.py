"""LLM generation wrapper (currently Ollama; single swap point for Groq/Gemini)."""

from collections.abc import Iterator

import config
import ollama


def warm_model(
    model: str = config.LLM_MODEL,
    keep_alive: str = config.LLM_KEEP_ALIVE,
) -> None:
    """Load the Ollama model into memory with a tiny dummy call so first queries are fast."""
    ollama.chat(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        keep_alive=keep_alive,
        options={"num_predict": 1, "num_ctx": config.LLM_NUM_CTX},
    )


def generate(
    messages: list[dict[str, str]],
    *,
    model: str = config.LLM_MODEL,
    temperature: float = config.LLM_TEMPERATURE,
    num_ctx: int = config.LLM_NUM_CTX,
    keep_alive: str = config.LLM_KEEP_ALIVE,
) -> Iterator[str]:
    """Stream response tokens from the configured local Ollama model."""
    try:
        stream = ollama.chat(
            model=model,
            messages=messages,
            stream=True,
            keep_alive=keep_alive,
            options={
                "temperature": temperature,
                "num_ctx": num_ctx,
            },
        )
        for chunk in stream:
            token = chunk.get("message", {}).get("content", "")
            if token:
                yield token
    except ollama.ResponseError as exc:
        raise RuntimeError(
            f"Ollama error for model '{model}': {exc.error}. "
            f"Try running: ollama pull {model}"
        ) from exc
    except (ConnectionError, OSError) as exc:
        raise RuntimeError(
            "Could not connect to Ollama at http://localhost:11434. "
            "Start the Ollama app or run: ollama serve"
        ) from exc
