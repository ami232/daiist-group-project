"""Your product's logic: the two components and how one feeds the other.

Component A (component_a.py): Gemini vision classifies a solar-panel photo into
Clean / Dusty / Bird-drop / Electrical-damage / Physical-Damage.
Component B: PLACEHOLDER (part 3 replaces it with the agentic LLM). It receives A's label.

run(raw_input) keeps the contract that app.py, evaluate.py, main.py and check.py read.
`raw_input` is a path to a photo (gr.Image(type="filepath"), or the `input` column of eval/cases.csv).
"""

import hashlib
import json
import time
from pathlib import Path

import httpx

import component_a

VERSIONS = {
    "component_a": component_a.VERSION,
    "component_b": "placeholder-template-v0",
}

# Review rule (justified in REPORT.md, "Decision"): Gemini's confidence is not informative
# (0.94 when right, 0.90 when wrong), so the rule uses the predicted label. A photo is handled
# automatically only if A says Clean or Dusty; everything else goes to a person.
AUTO_LABELS = {"Clean", "Dusty"}

# Rough price estimate for the cost column. [CHECK Google's price page for the model in use.]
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


def component_b(a: dict) -> dict:
    """PLACEHOLDER second component: turns A's label into a recommendation."""
    replies = {
        "Clean": "The panel looks clean. No action is needed.",
        "Dusty": "The panel is dusty. We recommend a cleaning.",
        "Bird-drop": "There are bird droppings on the panel. We recommend a cleaning.",
        "Electrical-damage": "Possible electrical damage. A technician will contact you; this may be covered by the warranty.",
        "Physical-Damage": "Possible physical damage. A technician will contact you; this may be covered by the warranty.",
    }
    return {"reply": replies[a["label"]], "tokens": 0}


def run(raw_input: str) -> dict:
    path = str(raw_input)
    a = classify_cached(path)
    b = component_b(a)
    tokens = int(a.get("tokens", 0)) + int(b["tokens"])
    features = component_a.image_features(path)
    return {
        "input_summary": f"photo {path.rsplit('/', 1)[-1]}",
        "features": features,
        "outputs": {
            "component_a": {"label": a["label"], "confidence": a["confidence"]},
            "component_b": b,
        },
        "versions": VERSIONS,
        "review": a["label"] not in AUTO_LABELS,
        "tokens": tokens,
        "cost_eur": round(tokens / 1000 * EUR_PER_1K_TOKENS, 6),
    }
