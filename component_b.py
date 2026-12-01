"""Component B: an agentic LLM that turns Component A's result into the reply to the customer.

respond(a, automatic) -> {"reply": str, "tokens": int, "cost_eur": float, "escalate": bool, ...}

How it works (Gemini function calling, through the REST API like component_a.py):
  1. It receives A's label and confidence (it never sees the photo).
  2. The model decides which tools to call: get_policy(label) and get_service_price(service).
     Both read synthetic data in knowledge/service_policy.json.
  3. It writes the reply from what the tools returned. Code then checks the reply
     (safety-net sentence for automatic cases) and counts tokens and euros of every step.
  4. If the API fails, a fixed template reply is returned and `fallback` is True,
     so the app keeps working and the evaluation can count how often it happened.

Needs GEMINI_API_KEY. Optional: GEMINI_MODEL_B (default below).
Try it:  uv run python component_b.py Dusty 0.9
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import httpx

KNOWLEDGE_FILE = Path(__file__).resolve().parent / "knowledge" / "service_policy.json"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
PROMPT_VERSION = "b1"
MAX_STEPS = 4            # model calls per request (tool rounds + the final answer)
LOW_CONFIDENCE = 0.6     # below this A says it is unsure (A's prompt asks for <0.6 when the photo is unclear)

# Cache, same idea as the one around A in pipeline.py. The free Gemini tier allows only a few requests per
# minute and B makes 2-3 calls per request. At temperature 0 the reply depends only on A's label, on whether
# A is unsure and on whether a person reviews the case, so each combination is sent to Gemini once and stored
# in cache/component_b.json (keyed with the model+prompt version and a short hash of knowledge/service_policy.json:
# a new prompt, model or policy/price edit starts a fresh cache, so a stale reply is never served).
# The tokens, cost and latency of the first call are kept. Template fallbacks are never cached.
# Set COMPONENT_B_CACHE=off to call Gemini every time (for example to measure real cost and latency).
CACHE_FILE = Path(__file__).resolve().parent / "cache" / "component_b.json"

# Price of the model's tokens. [CHECK] Google's pricing page does not list gemini-3.5-flash-lite,
# so these are the prices of gemini-3.1-flash-lite (https://ai.google.dev/gemini-api/docs/pricing),
# used as a stand-in. USD are counted as EUR (1:1), which slightly overestimates the cost.
USD_PER_M_INPUT = 0.25
USD_PER_M_OUTPUT = 1.50
EUR_PER_USD = 1.0

SYSTEM_PROMPTS = {
    "b1": """You write the reply to a customer of a residential solar-panel maintenance company.
The customer sent a photo of a solar panel. A vision component already classified the photo.
You receive its label and confidence. You do not see the photo.

You have two tools. Use them; never rely on memory for policy or prices:
- get_policy(label): call it first, with the label you received. It returns the next step, the
  warranty rules and the customer_rules that your reply must follow.
- get_service_price(service): call it whenever your reply mentions a price.
Never state a price, a deadline or a warranty rule that did not come from a tool.

Rules for the reply:
- Follow the customer_rules of the policy exactly.
- Describe the diagnosis as what the photo shows ("it looks like..."), not as a certainty.
- Never promise that the warranty covers something. Only the technician decides.
- If the message says LOW CONFIDENCE, follow the low_confidence_rule of the policy instead of stating a diagnosis.
- Do not ask for personal data (name, address, phone, email, ID numbers).
- Do not tell the customer to climb on the roof, to clean the panel themselves or to touch damaged parts.
- Plain English, polite, at most 80 words, no lists, no markdown.
- Output only the text of the reply.""",
}


def version() -> str:
    """Model + prompt version, for the logs. Read at call time so a .env loaded late is honoured."""
    return f"{_model()}-{PROMPT_VERSION}"


def _model() -> str:
    return os.environ.get("GEMINI_MODEL_B", DEFAULT_MODEL)


def _knowledge() -> dict:
    return json.loads(KNOWLEDGE_FILE.read_text(encoding="utf-8"))


def _policy_hash() -> str:
    """Short fingerprint of the policy file, part of the cache key.

    Line endings are normalised: Git on Windows can check the file out with CRLF, and the same
    policy must give the same key there as on macOS and Linux, or the committed cache would never hit.
    """
    return hashlib.sha256(KNOWLEDGE_FILE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:8]


# --- Tools the model can call -------------------------------------------------

def _tools() -> list[dict]:
    k = _knowledge()
    return [{"functionDeclarations": [
        {
            "name": "get_policy",
            "description": "Company policy for a diagnosis label: the next step, the warranty rules and "
                           "the rules the customer reply must follow.",
            "parameters": {"type": "OBJECT", "properties": {
                "label": {"type": "STRING", "enum": list(k["labels"])},
            }, "required": ["label"]},
        },
        {
            "name": "get_service_price",
            "description": "Name, price in euros and conditions of one service of the catalogue.",
            "parameters": {"type": "OBJECT", "properties": {
                "service": {"type": "STRING", "enum": list(k["services"])},
            }, "required": ["service"]},
        },
    ]}]


def run_tool(name: str, args: dict) -> dict:
    """Execute one tool call. Errors are returned to the model as data, not raised."""
    k = _knowledge()
    if name == "get_policy":
        policy = k["labels"].get(args.get("label"))
        if policy is None:
            return {"error": f"unknown label {args.get('label')!r}", "valid_labels": list(k["labels"])}
        return policy | {"low_confidence_rule": k["low_confidence_rule"]}
    if name == "get_service_price":
        service = k["services"].get(args.get("service"))
        if service is None:
            return {"error": f"unknown service {args.get('service')!r}", "valid_services": list(k["services"])}
        return service
    return {"error": f"unknown tool {name!r}"}


# --- Calling Gemini -----------------------------------------------------------

def generate(body: dict, model: str | None = None, retries: int = 4) -> dict:
    """One generateContent call with retries. Returns the parsed JSON response."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set. Put it in .env (local) or in Render's Environment page.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model or _model()}:generateContent"
    last = ""
    for attempt in range(retries):
        r = httpx.post(url, json=body, headers={"x-goog-api-key": key}, timeout=60)
        if r.status_code == 200:
            return r.json()
        last = f"{r.status_code}: {r.text[:1500]}"  # a 429 says in its body if the limit is per minute or per day
        if r.status_code in (429, 500, 503):
            time.sleep(2 ** attempt * 2)
            continue
        break
    raise RuntimeError(f"Gemini request failed ({last})")


def _user_message(a: dict, automatic: bool, low_confidence: bool) -> str:
    text = f"Component A result: label = {a['label']}, confidence = {float(a['confidence']):.2f}.\n"
    if low_confidence:
        text += "LOW CONFIDENCE: component A is not sure about this photo.\n"
    if automatic:
        text += "This case is handled automatically: no technician reviews it before the customer reads your reply.\n"
    else:
        text += "This case goes to a technician for review.\n"
    return text + "Write the reply to the customer."


def _agent(a: dict, automatic: bool, low_confidence: bool) -> dict:
    """The tool-calling loop. Returns reply, token counts and the tools the model called."""
    contents = [{"role": "user", "parts": [{"text": _user_message(a, automatic, low_confidence)}]}]
    tools, tool_calls = _tools(), []
    total_tokens = input_tokens = 0
    for step in range(1, MAX_STEPS + 1):
        data = generate({
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPTS[PROMPT_VERSION]}]},
            "contents": contents,
            "tools": tools,
            "generationConfig": {"temperature": 0},
        })
        usage = data.get("usageMetadata", {})
        total_tokens += int(usage.get("totalTokenCount", 0))
        input_tokens += int(usage.get("promptTokenCount", 0))
        parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not calls:
            text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            if not text:
                raise ValueError("the model returned an empty reply")
            return {"reply": text, "steps": step, "tool_calls": tool_calls,
                    "input_tokens": input_tokens, "output_tokens": max(0, total_tokens - input_tokens),
                    "tokens": total_tokens}
        contents.append({"role": "model", "parts": parts})  # unchanged: Gemini 3 needs its thought signatures back
        answers = []
        for call in calls:
            args = call.get("args") or {}
            tool_calls.append({"name": call["name"], "args": args})
            answers.append({"functionResponse": {"name": call["name"], "response": {"result": run_tool(call["name"], args)}}})
        contents.append({"role": "user", "parts": answers})
    raise RuntimeError(f"no final reply after {MAX_STEPS} model calls")


# --- Cache --------------------------------------------------------------------

def _load_cache() -> dict:
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict) -> None:
    try:
        CACHE_FILE.parent.mkdir(exist_ok=True)
        CACHE_FILE.write_text(json.dumps(cache, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass  # the cache is only a speed-up; never fail a request because of it


# --- Public entry point -------------------------------------------------------

def respond(a: dict, automatic: bool) -> dict:
    """Reply to the customer for A's result `a` ({"label", "confidence"}).

    `automatic` says whether the pipeline's review rule lets this case go without a person.
    If A is not confident, B asks for a person (`escalate` True) and does not state a diagnosis.
    """
    low_confidence = float(a["confidence"]) < LOW_CONFIDENCE
    automatic = automatic and not low_confidence
    use_cache = os.environ.get("COMPONENT_B_CACHE", "on").strip().lower() != "off"
    key = (f"{a['label']}|{'unsure' if low_confidence else 'sure'}|{'automatic' if automatic else 'person'}"
           f"|{version()}|{_policy_hash()}")
    if use_cache and (hit := _load_cache().get(key)):
        return hit | {"cached": True}
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set. Put it in .env (local) or in Render's Environment page.")
    k = _knowledge()
    started = time.perf_counter()
    fallback, error = False, ""
    try:
        out = _agent(a, automatic, low_confidence)
    except Exception as exc:  # noqa: BLE001 - any failure of the API or of the model's answer: use the template
        fallback, error = True, f"{type(exc).__name__}: {exc}"[:200]
        template = k["fallback_replies"]["low_confidence" if low_confidence else a["label"]]
        out = {"reply": template, "steps": 0, "tool_calls": [], "input_tokens": 0, "output_tokens": 0, "tokens": 0}

    reply, fixed = out["reply"], False
    if automatic and "technician" not in reply.lower():  # the safety net of the Decision section, enforced in code
        reply, fixed = reply.rstrip() + " " + k["safety_net_sentence"], True

    cost = (out["input_tokens"] * USD_PER_M_INPUT + out["output_tokens"] * USD_PER_M_OUTPUT) / 1e6 * EUR_PER_USD
    result = {
        "reply": reply,
        "escalate": low_confidence,
        "tokens": out["tokens"],
        "input_tokens": out["input_tokens"],
        "output_tokens": out["output_tokens"],
        "cost_eur": round(cost, 6),
        "latency_s": round(time.perf_counter() - started, 3),
        "steps": out["steps"],
        "tool_calls": out["tool_calls"],
        "fallback": fallback,
        "error": error,
        "safety_net_added": fixed,
        "cached": False,
    }
    if use_cache and not fallback:
        cache = _load_cache()
        cache[key] = result
        _save_cache(cache)
    return result


if __name__ == "__main__":
    import env

    env.load_env()
    label = sys.argv[1] if len(sys.argv) > 1 else "Dusty"
    confidence = float(sys.argv[2]) if len(sys.argv) > 2 else 0.9
    result = respond({"label": label, "confidence": confidence}, automatic=label in {"Clean", "Dusty"})
    print(json.dumps(result, indent=2, ensure_ascii=False))
