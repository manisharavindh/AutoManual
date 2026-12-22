# Testing Retrieval and Answering

Run all commands from the repository root. Make sure at least one manual has already been ingested into `data/chroma/` (see [TEST_INGEST.md](TEST_INGEST.md)) and Ollama is running locally.

> **Tip:** Activate the virtual environment once with `source backend/.venv/bin/activate` to use `python` instead of `backend/.venv/bin/python`.

---

## 1. Verify Ollama Is Ready

```bash
ollama list
```

If the configured model (`llama3.2:3b` by default in `backend/config.py`) is not listed, pull it once:

```bash
ollama pull llama3.2:3b
```

If the Ollama desktop app is not running, start the server:

```bash
ollama serve
```

---

## 2. Ask Normal Questions

Pass a question and the manual identifier (the PDF filename without `.pdf`):

```bash
backend/.venv/bin/python backend/ask.py "how to check tyre pressure" sample-manual
backend/.venv/bin/python backend/ask.py "how to jump start a dead battery" sample-manual
backend/.venv/bin/python backend/ask.py "what engine oil grade and viscosity is recommended" sample-manual
backend/.venv/bin/python backend/ask.py "what is the engine oil grade and capacity" sample-manual
backend/.venv/bin/python backend/ask.py "what is the spark plug gap" sample-manual
```

What to check:
- Tokens stream live, followed by a `Sources:` list with printed page labels (or `pdf <N>` when a page has no printed label), PDF page numbers, and similarity scores.
- Every number, unit, region qualifier, and `WARNING`/`CAUTION` matches the cited page in the source PDF.
- Retrieval, time-to-first-token (`ttft`), and total generation latency print at the end.

---

## 3. Test Refusal Cases (No Hallucinations, No Sources)

### Low-score fast-reject (skips the LLM)

```bash
backend/.venv/bin/python backend/ask.py "how do I use the sunroof?" sample-manual
backend/.venv/bin/python backend/ask.py "what is the charging time for the electric battery?" sample-manual
```

Expected output:

```text
I couldn't find that in the manual.

[retrieval=<time> | skipped_llm=True (top_score=<score> < 0.62)]
```

No `Sources:` list should be printed.

### Cross-vehicle filter check

Ask about a feature that only exists in a *different* manual:

```bash
backend/.venv/bin/python backend/ask.py "how do I adjust the drive chain slack?" sample-car-manual
```

Expected output: `"I couldn't find that in the manual."` with no `Sources:` list and zero chunks from other manuals.

---

## 4. Useful Debug & Experiment Flags

Inspect the exact system prompt and numbered excerpts sent to the LLM:

```bash
backend/.venv/bin/python backend/ask.py "how to check tyre pressure" sample-manual --show-prompt
```

Override retrieval count (`-k`), score cutoff (`--min-score`), or LLM model (`--model`):

```bash
backend/.venv/bin/python backend/ask.py "how to check tyre pressure" sample-manual -k 4
backend/.venv/bin/python backend/ask.py "how to check tyre pressure" sample-manual --min-score 0.62
backend/.venv/bin/python backend/ask.py "how to check tyre pressure" sample-manual --model qwen2.5:3b
```

*(Pull any alternate model once with `ollama pull <model>` before passing `--model`.)*

---

## 5. Run the Retrieval Evaluation Baseline

Verify `hit@1`, `hit@5`, and `MRR@5` across your evaluation set (`eval/questions.json`):

```bash
backend/.venv/bin/python eval/run_eval.py
```

---

## 6. Test Warm-Up and `keep_alive`

Confirm the model warms cleanly and stays loaded in memory:

```bash
backend/.venv/bin/python -c '
import sys, time
sys.path.insert(0, "backend")
from llm import warm_model

t0 = time.perf_counter()
warm_model()
print(f"Model warmed in {time.perf_counter() - t0:.2f}s")
'
```
