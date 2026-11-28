"""Settings read from the environment (.env locally, the Environment page on Render).

Never write a key here. Read it with gemini_api_key() when you need it.
"""

import os

# Model code checked on 27 Nov 2026 in the Gemini API docs (aistudio.google.com/docs/models/gemini-3.5-flash-lite):
# stable, no suffix; function calling, structured outputs and thinking supported. Free-tier RPM/RPD are not
# published there ("can be viewed in Google AI Studio"); see REPORT.md, Cost and latency.
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_JUDGE_MODEL = "gemini-3.1-flash-lite"  # WP4: fits the free-tier quota; different from the agent model
DEFAULT_DAILY_BUDGET = 400  # of the 500 requests a day of the free tier
DEFAULT_RATE_LIMIT_RPM = 12  # Gemini requests per minute, kept below the free tier's limit
DEFAULT_REQUEST_DEADLINE_S = 40.0  # max seconds of Gemini work per request (normal critical order on Render ~13 s)
CACHE_MODES = ("readwrite", "readonly", "off")


def _get(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


def gemini_api_key() -> str:
    """The key, or "" if it is not set (the app then runs in degraded mode)."""
    return _get("GEMINI_API_KEY")


def agent_model() -> str:
    return _get("GEMINI_MODEL", DEFAULT_MODEL)


def judge_model() -> str:
    return _get("GEMINI_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)


def daily_budget() -> int:
    try:
        return int(_get("DAILY_LLM_BUDGET", str(DEFAULT_DAILY_BUDGET)))
    except ValueError:
        return DEFAULT_DAILY_BUDGET


def cache_mode() -> str:
    mode = _get("LLM_CACHE", "readonly").lower()
    return mode if mode in CACHE_MODES else "readonly"


def rate_limit_rpm() -> int:
    """Gemini requests allowed in any 60 s (LLM_RATE_LIMIT_RPM). Lower it if your project's quota is lower."""
    try:
        value = int(_get("LLM_RATE_LIMIT_RPM", str(DEFAULT_RATE_LIMIT_RPM)))
    except ValueError:
        return DEFAULT_RATE_LIMIT_RPM
    return value if value > 0 else DEFAULT_RATE_LIMIT_RPM


def request_deadline_s() -> float:
    """Max seconds the agent may spend on Gemini for one request (LLM_REQUEST_DEADLINE_S, default 40)."""
    try:
        value = float(_get("LLM_REQUEST_DEADLINE_S", str(DEFAULT_REQUEST_DEADLINE_S)))
    except ValueError:
        return DEFAULT_REQUEST_DEADLINE_S
    return value if value > 0 else DEFAULT_REQUEST_DEADLINE_S
