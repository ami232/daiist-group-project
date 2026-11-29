"""
Gemini client (COMP-10): the pinned model and its prices, and call() with one retry,
token and € accounting, and a disk cache in eval/cache/.

Model choice (checked 2026-11-27 with a free key, test image eval/inputs/test__T-001.jpg):
- gemini-3.5-flash-lite: correct total, 0.6-1.0 s on 5 of 5 calls.
- gemini-3.6-flash: correct, but 18 s, 48 s and 298 s, even with thinking turned down.
- gemini-3.5-flash: correct, 49-100 s; no longer on Google's price page (deprecated).
- gemini-3.7-flash, gemini-3.8-flash: 503 "high demand". gemini-2.5-flash: 404, closed to new users.

Usage:
    key = llm.make_key(image_bytes, "vision_v1")          # what the answer depends on
    response, usage, seconds, cache_hit = llm.call(
        llm.MODEL, contents, config, cache_key=key, component="vision", check=parse)

`check` validates the response (e.g. Pydantic over response.text) and raises if it is
invalid. An invalid response counts as a failed attempt: it is retried once and never
cached. After the retry, call() raises LLMError, which carries the tokens and € already
spent, so the pipeline can log them and send the receipt to review (TOOL_ERROR).
"""

import hashlib
import json
import os
import random
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODEL = "gemini-3.5-flash-lite"  # used by the vision step and the policy agent

# Paid-tier prices, Standard tier, from https://ai.google.dev/gemini-api/docs/pricing
# (checked 2026-11-27). Output includes thinking tokens. The free tier costs nothing,
# but Google may use free-tier data to improve its products; paid-tier data is not.
PRICES_CHECKED = "2026-11-27"
USD_PER_EUR = 1.0975  # ECB reference rate, 2026-11-26
PRICES_USD = {  # model: (USD per 1M input tokens, USD per 1M output tokens)
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.6-flash": (0.75, 3.75),  # rises to (1.50, 7.50) on 2027-01-01; kept in case we switch
}
PRICES = {  # model: (€ per 1M input tokens, € per 1M output tokens)
    model: (round(usd_in / USD_PER_EUR, 4), round(usd_out / USD_PER_EUR, 4))
    for model, (usd_in, usd_out) in PRICES_USD.items()
}

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "eval" / "cache"

TIMEOUT_S = 60  # per attempt; Flash-Lite answers in about 1 s
ATTEMPTS = 2  # the first call and 1 retry (design §10)
BACKOFF_S = 2.0  # wait before the retry, plus up to 1 s of jitter
MAX_BACKOFF_S = 20.0  # if a 429 asks us to wait longer than this, don't retry
RETRY_CODES = {408, 429, 500, 502, 503, 504}

# Offline runs (main.py reference / drift-demo, evaluate.py) set PATIENT = True: a 429 then
# waits out the free tier's per-minute quota and tries again, without using up the retry.
# The live app keeps failing fast (→ TOOL_ERROR → review). Quota waits are not counted in
# the recorded latency.
PATIENT = False
QUOTA_WAITS = 8  # at most this many quota waits per call
QUOTA_MAX_WAIT_S = 90.0
QUOTA_DEFAULT_WAIT_S = 30.0  # when the 429 doesn't say how long


class LLMError(Exception):
    """The call failed after the retry (or could not be made). Carries what it cost."""

    def __init__(self, message: str, usage: dict | None = None, seconds: float = 0.0):
        super().__init__(message)
        self.usage = usage or _usage(0, 0, 0.0)
        self.seconds = seconds


def cost_eur(model: str, tokens_in: int, tokens_out: int) -> float:
    """€ cost of one call at paid-tier prices (thinking tokens count as output)."""
    eur_in, eur_out = PRICES[model]
    return (tokens_in * eur_in + tokens_out * eur_out) / 1_000_000


def make_key(*parts: Any) -> str:
    """A stable hash of what an answer depends on (image bytes, prompt version, variant...)."""
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, (bytes, bytearray)):
            data = bytes(part)
        elif isinstance(part, str):
            data = part.encode("utf-8")
        else:
            data = json.dumps(part, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        h.update(len(data).to_bytes(8, "big"))  # length prefix, so ("ab","c") != ("a","bc")
        h.update(data)
    return h.hexdigest()


def cache_disabled() -> bool:
    return os.environ.get("DISABLE_CACHE", "").strip().lower() in {"1", "true", "yes"}


def call(
    model: str,
    contents: Any,
    config: Any = None,
    cache_key: str | None = None,
    component: str = "misc",
    check: Callable[[Any], Any] | None = None,
) -> tuple[Any, dict, float, bool]:
    """
    One Gemini generate_content call → (response, usage, seconds, cache_hit).

    usage = {"in", "out", "eur"}: what this call spent (all 0 on a cache hit, failed
    attempts included), plus "live" = {"in", "out", "eur", "seconds"}: what the answer
    cost when Gemini produced it. The cost evaluation (task 5.6) reads "live", so it
    works on cached runs too.

    cache_key=None means no cache. The model is always part of the key.
    """
    started = time.perf_counter()
    path = _cache_path(model, cache_key, component)

    if path is not None and path.is_file():
        response, live = _read_cache(path, check)
        if response is not None:
            return response, {**_usage(0, 0, 0.0), "live": live}, time.perf_counter() - started, True

    spent = _usage(0, 0, 0.0)
    try:
        client = _client()
    except LLMError as error:
        error.seconds = time.perf_counter() - started
        raise

    last_error = ""
    attempt = quota_waits = 0
    waited = 0.0  # seconds spent waiting for the quota (left out of the latency)
    while attempt < ATTEMPTS:
        wait = BACKOFF_S + random.random()
        try:
            response = client.models.generate_content(model=model, contents=contents, config=config)
        except Exception as error:  # noqa: BLE001 - sorted into retryable or not below
            retryable, server_wait = _retryable(error)
            last_error = _describe(error)
            if PATIENT and getattr(error, "code", None) == 429 and quota_waits < QUOTA_WAITS:
                quota_waits += 1
                pause = min(server_wait or QUOTA_DEFAULT_WAIT_S, QUOTA_MAX_WAIT_S) + 1.0
                print(f"  Gemini quota reached: waiting {pause:.0f} s ({quota_waits}/{QUOTA_WAITS})", flush=True)
                time.sleep(pause)
                waited += pause
                continue  # a quota wait is not an attempt
            attempt += 1
            if not retryable or attempt >= ATTEMPTS:
                break
            if server_wait is not None:
                if server_wait > MAX_BACKOFF_S:
                    last_error += f" (asked to wait {server_wait:.0f} s; not retrying)"
                    break
                wait = server_wait
            time.sleep(wait)
            continue

        tokens_in, tokens_out = _tokens(response)
        spent = _add(spent, tokens_in, tokens_out, cost_eur(model, tokens_in, tokens_out))
        if check is not None:
            try:
                check(response)
            except Exception as error:  # noqa: BLE001 - any validation failure
                last_error = f"invalid response: {_describe(error)}"
                attempt += 1
                if attempt < ATTEMPTS:
                    time.sleep(wait)
                continue

        seconds = time.perf_counter() - started - waited
        live = {**spent, "seconds": round(seconds, 3)}  # retries included, quota waits not
        if path is not None:
            _write_cache(path, model, component, response, live)
        return response, {**spent, "live": live}, seconds, False

    raise LLMError(f"Gemini call failed ({component}): {last_error}", spent, time.perf_counter() - started)


# --- the client ---------------------------------------------------------------------

_CLIENT = None


def _client():
    """The Gemini client, made on first use, so cached runs need no key."""
    global _CLIENT
    if _CLIENT is None:
        try:
            import env

            env.load_env()
        except ImportError:  # receipts imported from outside the repo root
            pass
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise LLMError("GEMINI_API_KEY is not set: add it to .env (see .env.example)")
        from google import genai
        from google.genai import types

        _CLIENT = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT_S * 1000))
    return _CLIENT


def _retryable(error: Exception) -> tuple[bool, float | None]:
    """(retry?, seconds the server asked us to wait) for an exception from the SDK."""
    from google.genai import errors

    if isinstance(error, errors.APIError):
        return error.code in RETRY_CODES, _server_wait(error)
    try:
        import httpx

        if isinstance(error, (httpx.TimeoutException, httpx.TransportError)):
            return True, None
    except ImportError:
        pass
    return isinstance(error, (TimeoutError, ConnectionError)), None


def _server_wait(error: Exception) -> float | None:
    """The RetryInfo delay a 429 carries ("retryDelay": "37s"), if any."""
    match = re.search(r"retryDelay'?\"?\s*:\s*'?\"?(\d+(?:\.\d+)?)s", str(getattr(error, "details", "")))
    return float(match.group(1)) if match else None


def _describe(error: Exception) -> str:
    code = getattr(error, "code", None)
    message = getattr(error, "message", None) or str(error)
    text = f"{type(error).__name__}" + (f" {code}" if code else "") + f": {message}"
    return text[:300]


# --- tokens and € --------------------------------------------------------------------

def _usage(tokens_in: int, tokens_out: int, eur: float) -> dict:
    return {"in": tokens_in, "out": tokens_out, "eur": eur}


def _add(usage: dict, tokens_in: int, tokens_out: int, eur: float) -> dict:
    return _usage(usage["in"] + tokens_in, usage["out"] + tokens_out, usage["eur"] + eur)


def _tokens(response: Any) -> tuple[int, int]:
    """(input, output) tokens. Output = answer + thinking, as Google bills it."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return 0, 0
    tokens_in = (meta.prompt_token_count or 0) + (meta.tool_use_prompt_token_count or 0)
    tokens_out = (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)
    return tokens_in, tokens_out


# --- the disk cache ------------------------------------------------------------------

def _cache_path(model: str, cache_key: str | None, component: str) -> Path | None:
    if cache_key is None or cache_disabled():
        return None
    return CACHE_DIR / component / f"{make_key(model, cache_key)[:32]}.json"


def _read_cache(path: Path, check: Callable[[Any], Any] | None) -> tuple[Any, dict]:
    """(response, live usage), or (None, {}) if the file is unreadable or fails `check`."""
    from google.genai import types

    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        response = types.GenerateContentResponse.model_validate(record["response"])
        if check is not None:
            check(response)
    except Exception:  # noqa: BLE001 - a bad cache file is a miss, and gets overwritten
        return None, {}
    return response, record.get("live", {})


def _write_cache(path: Path, model: str, component: str, response: Any, live: dict) -> None:
    record = {
        "model": model,
        "component": component,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "live": live,
        "response": response.model_dump(mode="json", exclude_none=True, exclude={"sdk_http_response"}),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)  # atomic, so two app workers never leave half a file
    except OSError:
        pass  # a read-only disk must not break the request
