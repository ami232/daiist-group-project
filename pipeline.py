"""Your product's logic: the two components and how one feeds the other.

Component A (component_a.py): Gemini vision classifies a solar-panel photo into
Clean / Dusty / Bird-drop / Electrical-damage / Physical-Damage.
Component B (component_b.py): an agentic LLM (Gemini with tools). It receives A's label and
confidence, looks up the policy and the service prices (knowledge/service_policy.json) and writes
the reply to the customer.

run(raw_input) keeps the contract that app.py, evaluate.py, main.py and check.py read.
`raw_input` is a path to a photo (gr.Image(type="filepath"), or the `input` column of eval/cases.csv).
"""

import hashlib
import json
import time
from pathlib import Path

import httpx

import component_a
import component_b

VERSIONS = {
    "component_a": component_a.VERSION,
    "component_b": component_b.version(),
}

# Review rule (justified in REPORT.md, "Decision"): Gemini's confidence is not informative
# (0.94 when right, 0.90 when wrong), so the rule uses the predicted label. A photo is handled
# automatically only if A says Clean or Dusty; everything else goes to a person.
AUTO_LABELS = {"Clean", "Dusty"}

# Rough price estimate for component A's tokens (mostly the image).
# [CHECK Google's price page for the model in use.] Component B counts its own cost, per input and output token.
EUR_PER_1K_TOKENS = 0.0004


# --- Integration (part 4): cache + retry around Component A ------------------
# The free Gemini tier allows only a few requests per minute. The same photo always
# gets the same answer (temperature 0), so each photo is sent to Gemini only once:
# the result is stored in cache/component_a.json, keyed by the photo's content and
# the model+prompt version (a new prompt or model gives a fresh cache entry).
# The tokens of the first call are kept, so the logged cost stays the real one.
CACHE_FILE = Path(__file__).parent / "cache" / "component_a.json"


def _load_cache() -> dict:
    try:
        return json.loads(CACHE_FILE.read_text())
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict) -> None:
    try:
        CACHE_FILE.parent.mkdir(exist_ok=True)
        CACHE_FILE.write_text(json.dumps(cache, indent=1, sort_keys=True))
    except OSError:
        pass  # the cache is only a speed-up; never fail a request because of it


def classify_cached(path: str, attempts: int = 4, wait_s: int = 30) -> dict:
    key = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16] + "|" + component_a.VERSION
    cache = _load_cache()
    if key in cache:
        return cache[key]
    for attempt in range(attempts):
        try:
            a = component_a.classify(path)
            break
        except Exception as e:  # quota (429), Gemini overloaded (5xx) or network error: wait and retry
            retryable = isinstance(e, httpx.TransportError) or any(c in str(e) for c in ("429", "500", "503"))
            if not retryable or attempt == attempts - 1:
                raise
            time.sleep(wait_s)
    cache[key] = a
    _save_cache(cache)
    return a


def run(raw_input: str) -> dict:
    path = str(raw_input)
    a = classify_cached(path)
    automatic = a["label"] in AUTO_LABELS
    b = component_b.respond(a, automatic=automatic)  # B's input is A's output
    tokens = int(a.get("tokens", 0)) + int(b["tokens"])
    cost_a = int(a.get("tokens", 0)) / 1000 * EUR_PER_1K_TOKENS
    features = component_a.image_features(path)
    return {
        "input_summary": f"photo {path.rsplit('/', 1)[-1]}",
        "features": features,
        "outputs": {
            "component_a": {"label": a["label"], "confidence": a["confidence"]},
            "component_b": b,
        },
        "versions": VERSIONS | {"component_b": component_b.version()},
        # A person reviews every label outside AUTO_LABELS, and also any photo A is not sure about
        # (B sets `escalate` when A's confidence is below component_b.LOW_CONFIDENCE).
        "review": (not automatic) or b["escalate"],
        "tokens": tokens,
        "cost_eur": round(cost_a + b["cost_eur"], 6),
    }
