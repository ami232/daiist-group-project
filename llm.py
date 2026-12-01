"""
Gemini calls: JSON answers and embeddings, with retries, a local cache, token counts and cost.

The cache (cache/, git-ignored) means re-running the evaluation or the drift demo does not
spend the free daily quota again. A cached answer costs 0 tokens and is marked `cached`.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import env

env.load_env()  # before reading the model names below
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"

# Models (override with GEMINI_MODEL / GEMINI_JUDGE_MODEL in .env). The 2.5 models are no longer
# available to new API users; Google recommends 3.5 Flash-Lite for new projects.
ANSWER_MODEL = os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite"
JUDGE_MODEL = os.environ.get("GEMINI_JUDGE_MODEL") or "gemini-3.6-flash"  # a stronger model than the one judged
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768

# Paid-tier list prices in USD per 1M tokens, checked 1 Dec 2026 (ai.google.dev/gemini-api/docs/pricing;
# 3.5 Flash-Lite and 3.6 Flash from OpenRouter's Google AI Studio listing and eesel.ai, which agree).
# Thinking tokens are billed as output. The free tier costs 0, but we report what the volume would cost.
PRICES_USD = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.6-flash": (1.50, 7.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    EMBED_MODEL: (0.15, 0.0),
}
USD_TO_EUR = 1 / 1.0894  # ECB reference rate, 30 Nov 2026


class MissingKey(RuntimeError):
    pass


_client = None


def client():
    global _client
    if _client is None:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise MissingKey("GEMINI_API_KEY is not set. Copy .env.example to .env and paste your key (see SETUP.md).")
        from google import genai

        _client = genai.Client(api_key=key)
    return _client


def cost_eur(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES_USD.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1e6 * USD_TO_EUR


def _cached(kind: str, payload: dict, call, attempts: int = 8):
    """Return call()'s result, from cache/ if the same request was made before.
    NO_LLM_CACHE=1 re-asks for answers ("generate") only: embeddings are the same every time."""
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:32]
    path = CACHE / kind / f"{key}.json"
    if path.is_file() and not (os.environ.get("NO_LLM_CACHE") and kind == "generate"):
        return json.loads(path.read_text(encoding="utf-8")), True
    result = _retry(call, attempts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf-8")
    return result, False


def _retry(call, attempts: int = 8):
    """Retry rate limits and server errors with backoff (about 5 minutes in all); anything else fails at once."""
    for attempt in range(attempts):
        try:
            return call()
        except Exception as error:  # noqa: BLE001 - google.genai raises several types
            code = getattr(error, "code", None)
            if code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise
            wait = min(60, 5 * 2 ** attempt)
            print(f"\n  Gemini busy ({code}); retrying in {wait} s ({attempt + 1}/{attempts - 1})...", flush=True)
            time.sleep(wait)


def generate_json(model: str, system: str, prompt: str, schema: dict, temperature: float = 0.0) -> dict:
    """Ask `model` for a JSON object matching `schema`.

    Returns {"data": dict, "input_tokens", "output_tokens", "cost_eur", "cached"}.
    """
    from google.genai import types

    def call():
        response = client().models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temperature,
                response_mime_type="application/json",
                response_json_schema=schema,
            ),
        )
        usage = response.usage_metadata
        return {
            "text": response.text,
            "input_tokens": usage.prompt_token_count or 0,
            "output_tokens": (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
        }

    result, cached = _cached("generate", {"model": model, "system": system, "prompt": prompt, "schema": schema,
                                          "temperature": temperature}, call)
    input_tokens = 0 if cached else result["input_tokens"]
    output_tokens = 0 if cached else result["output_tokens"]
    return {
        "data": json.loads(result["text"]),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_eur": cost_eur(model, input_tokens, output_tokens),
        "cached": cached,
    }


def embed(texts: list[str], task_type: str, batch_size: int = 20, attempts: int = 8) -> tuple[list[list[float]], int, bool]:
    """Embeddings of `texts`. Returns (vectors, estimated tokens, cached).

    Sent in small batches, each cached and retried on its own, so a rate limit (429) part-way through
    building the index only repeats the batch that failed. The embedding API does not return token
    counts; we estimate 4 characters per token.
    """
    from google.genai import types

    vectors, tokens, all_cached = [], 0, True
    batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
    for n, batch in enumerate(batches, 1):
        def call(batch=batch):
            response = client().models.embed_content(
                model=EMBED_MODEL, contents=batch,
                config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM),
            )
            return {"vectors": [e.values for e in response.embeddings]}

        if len(batches) > 1:
            print(f"  embedding batch {n}/{len(batches)}", end="\r", flush=True)
        result, cached = _cached("embed", {"model": EMBED_MODEL, "dim": EMBED_DIM, "task": task_type, "texts": batch}, call,
                                 attempts)
        vectors += result["vectors"]
        if not cached:
            tokens += sum(len(t) for t in batch) // 4
            all_cached = False
    return vectors, tokens, all_cached
