"""
Gemini calls shared by the two LLM components: one client, retries, token
counting, cost in euros, and a cache on disk.

The cache (cache/gemini.json, committed) stores the answers for the photos in
eval/, so `main.py evaluate`, `reference` and `drift-demo` can be rerun without
spending the free-tier quota. A new photo from the App tab is never in the
cache, so it always goes to Gemini. Set NO_LLM_CACHE=1 to bypass the cache.
"""

import hashlib
import json
import os
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE_FILE = ROOT / "cache" / "gemini.json"

MODEL = "gemini-3.5-flash-lite"
# Google AI Studio paid-tier list price for gemini-3.5-flash-lite (USD per 1M tokens),
# checked 28 Nov 2026. Images are billed as input tokens. The free tier costs 0, but we
# report what the chain would pay, since a supermarket app would run on the paid tier.
USD_PER_M_INPUT = 0.30
USD_PER_M_OUTPUT = 2.50
EUR_PER_USD = 0.86  # assumption, rounded; change it here if the rate moves

_lock = threading.Lock()
_cache: dict | None = None
_client = None


class MissingKey(RuntimeError):
    pass


def client():
    global _client
    if _client is None:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise MissingKey("GEMINI_API_KEY is not set. Put it in .env (see SETUP.md) or in Render's Environment page.")
        from google import genai

        _client = genai.Client(api_key=key)
    return _client


def cost_eur(tokens_in: int, tokens_out: int) -> float:
    return (tokens_in * USD_PER_M_INPUT + tokens_out * USD_PER_M_OUTPUT) / 1e6 * EUR_PER_USD


def _load() -> dict:
    global _cache
    if _cache is None:
        _cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.is_file() else {}
    return _cache


def cache_key(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:32]


def cache_get(key: str):
    if os.environ.get("NO_LLM_CACHE"):
        return None
    with _lock:
        return _load().get(key)


def cache_put(key: str, value) -> None:
    """Only written when WRITE_LLM_CACHE=1 (when we build the eval cache), never by the online app."""
    if not os.environ.get("WRITE_LLM_CACHE"):
        return
    with _lock:
        data = _load()
        data[key] = value
        CACHE_FILE.parent.mkdir(exist_ok=True)
        tmp = CACHE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8")
        tmp.replace(CACHE_FILE)


def generate(contents, config, retries: int = 5):
    """generate_content with retries on overload / rate limit. Returns (response, tokens_in, tokens_out)."""
    delay = 4.0
    for attempt in range(retries):
        try:
            response = client().models.generate_content(model=MODEL, contents=contents, config=config)
            usage = response.usage_metadata
            tokens_in = usage.prompt_token_count or 0
            tokens_out = (usage.candidates_token_count or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
            return response, tokens_in, tokens_out
        except MissingKey:
            raise
        except Exception as error:  # noqa: BLE001 - retry transient API errors only
            text = str(error)
            transient = any(code in text for code in ("429", "500", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE"))
            if not transient or attempt == retries - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 40)
