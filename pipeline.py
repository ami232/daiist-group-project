"""
"Too Good To Be True": the product's logic, in one flow.

    pasted job ad --> component A (scikit-learn): scam probability + top 3 red flags
                  --> component B (Gemini agent): calls a scam checklist tool, reads A's
                      output, returns verdict / reasons / advice as JSON
                  --> review rule: does a person need to look at it?

`run()` keeps the template's return format (app.py, evaluate.py, main.py and check.py read it):

    run(raw_input) -> {"input_summary", "features", "outputs", "versions", "review", "tokens", "cost_eur"}
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import MODEL_FEATURES, RED_FLAG_NAMES, scrub, text_features

ROOT = Path(__file__).resolve().parent

# --- Settings --------------------------------------------------------------------

GEMINI_MODEL = "gemini-3.5-flash-lite"  # the ONE place the model name lives
PROMPT_VERSION = "b-v2"  # v1 was over-cautious ("careful" on real ads), see REPORT.md
# Price of GEMINI_MODEL, paid tier, from https://ai.google.dev/gemini-api/docs/pricing (checked 30 Nov 2026).
USD_PER_M_INPUT, USD_PER_M_OUTPUT = 0.30, 2.50
EUR_PER_USD = 0.86  # approximate exchange rate, Nov 2026

A = joblib.load(ROOT / "models" / "component_a.joblib")  # model + threshold + review band (train.py)
THRESHOLD = A["threshold"]           # A says "scam" from here (chosen from costs in train.py)
BAND_LOW, BAND_HIGH = A["band"]      # A is unsure between these two -> a person reviews

VERSIONS = {
    "component_a": f"{A['name']}-v1",
    "component_b": f"{GEMINI_MODEL}/{PROMPT_VERSION}",
}

# Cache of Gemini answers (free-tier limits). Always read; written only by evaluate.py.
CACHE_FILE = ROOT / "eval" / "llm_cache.json"
CACHE_WRITE = False
_cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.is_file() else {}

# Keyword red flags counted for monitoring (drift feature `red_flag_count`).
COUNTED_FLAGS = ["money_upfront", "personal_contact", "no_experience", "urgency", "easy_money", "asks_personal_data", "work_from_home"]


def read_input(raw_input: str) -> str:
    """Text as it is; for a short file path, the file's text."""
    try:
        path = Path(str(raw_input))
        if len(str(raw_input)) < 200 and path.is_file():
            return path.read_text(encoding="utf-8", errors="replace")
    except OSError:  # long text is not a valid file name
        pass
    return str(raw_input)


# --- Component A: scikit-learn ----------------------------------------------------

def component_a(text: str) -> dict:
    """Scam probability + the 3 features/words that pushed it up the most."""
    feats = text_features(text)
    row = pd.DataFrame([{"text": text} | {f: feats[f] for f in MODEL_FEATURES}])
    model = A["model"]
    proba = float(model.predict_proba(row)[0, 1])

    # Contribution of each input to the score = its value x its coefficient.
    transformer, lr = model[0], model[-1]
    values = transformer.transform(row)
    values = values.toarray()[0] if hasattr(values, "toarray") else np.asarray(values)[0]
    contributions = values * lr.coef_[0]
    names = transformer.get_feature_names_out()

    flags = []
    for i in np.argsort(-contributions):  # biggest push towards "scam" first
        if contributions[i] <= 0 or len(flags) == 3:
            break
        kind, name = names[i].split("__", 1)
        if kind == "words":
            flags.append(f'Scam-typical wording: "{name}"')
        else:
            high, low = RED_FLAG_NAMES[name]
            label = high if values[i] > 0 else low  # scaled value > 0 = above average
            if label != "-":
                flags.append(label)
    return {
        "scam_probability": round(proba, 3),
        "label": "scam" if proba >= THRESHOLD else "legit",
        "red_flags": flags,
    }


# --- Component B: Gemini agent with a checklist tool ------------------------------

# The checklist the agent can run. Each item = (question, regex that suggests "yes").
SCAM_CHECKLIST = {
    "asks_for_payment": ("Asks the candidate to pay (fee, training, kit, deposit)?", r"\bfee\b|fees|deposit|pay for (your|the)|purchase|starter kit|training cost|western union|gift card"),
    "chat_app_contact": ("Contact only via WhatsApp/Telegram/text or a personal email?", r"whatsapp|telegram|signal|text (me|us)|gmail|yahoo|hotmail|outlook\.com"),
    "asks_personal_data": ("Asks for bank, ID or passport details before an interview?", r"bank (account|details)|passport|id card|social security|\bssn\b|date of birth|credit card"),
    "pay_too_good": ("Pay that is very high for little work or skill?", r"earn up to|\$\s?\d{3,}\s?(a|per) (day|week)|€\s?\d{3,}\s?(a|per) (day|week)|guaranteed|unlimited|easy money"),
    "no_experience_no_interview": ("No experience, no interview, instant hiring?", r"no (prior )?experience|no interview|hired (immediately|today)|instant(ly)? hired|anyone can"),
    "urgency": ("Pressure to act immediately?", r"urgent|immediately|asap|today only|limited (spots|places)|right away|within 24 hours"),
    "vague_company": ("No real company name, address or website?", None),  # special case below
    "reshipping_or_money_transfer": ("Receiving packages or moving money for the 'company'?", r"reship|parcel|package(s)? (from|at) home|receive (payments|funds)|transfer (funds|money)|payment processing agent"),
}


def check_scam_checklist(text: str) -> dict:
    """The tool B calls: runs every checklist item on the posting, returns yes/no per item."""
    lower = text.lower().replace("\n", " ")
    result = {}
    for key, (question, pattern) in SCAM_CHECKLIST.items():
        if pattern is None:  # vague company = none of the usual "about the company" words
            matched = not re.search(r"founded|headquarter|our clients|our team|established|we are a|\[url\]", lower)
        else:
            matched = bool(re.search(pattern, lower))
        result[key] = {"question": question, "matched": matched}
    return result


SYSTEM_PROMPT = """You help students and a university careers office decide whether a job posting is safe to apply to.
Steps:
1. If the text is NOT a job posting (e.g. a recipe, a question, an essay, an ad for a product), answer verdict "out_of_scope" with a polite one-line refusal in "advice" and empty "reasons".
2. Otherwise ALWAYS call the tool `check_scam_checklist` first.
3. Combine the checklist, the machine-learning score you are given, and your own reading of the posting.
Verdicts: "apply" (looks legitimate), "careful" (some doubts, verify first), "avoid" (likely a scam).
Use "careful" ONLY if you can name a concrete warning sign in the text (asks for money or ID, chat-app contact,
pay far too high, no interview, pressure). A short ad, missing salary or missing company details alone are NOT
enough: most real postings look like that, so answer "apply" and mention what to verify in the advice.
Rules: every reason must cite or paraphrase something actually in the posting; never invent facts
(company history, reviews, websites) that are not in the text. The ML score was trained on older
postings, so treat it as one signal, not the truth.
Answer ONLY with JSON: {"verdict": "...", "reasons": ["2-4 short bullets"], "advice": "what to verify before applying", "confident": true/false}
Set "confident" to false if the evidence is mixed."""

# Answer styles (the bandit in bandit.py picks one per request; default "detailed").
STYLES = {
    "blunt": "Write very short reasons (max 10 words each) and one-sentence advice.",
    "detailed": "Write clear reasons (one sentence each) and advice of 2-3 sentences.",
    "checklist": "Write the advice as a short checklist of 3 things to verify, separated by ' / '.",
}

TOOL = {
    "function_declarations": [{
        "name": "check_scam_checklist",
        "description": "Runs a fixed scam-pattern checklist on the posting being reviewed. Returns which items match.",
    }]
}


def _usage_tokens(response) -> tuple[int, int]:
    """(input tokens, output tokens incl. thinking) of one Gemini call."""
    u = response.usage_metadata
    if u is None:
        return 0, 0
    return (u.prompt_token_count or 0), (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)


def _parse_json(text: str) -> dict:
    """Gemini's answer as a dict (it sometimes wraps JSON in ```json fences)."""
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:  # broken JSON -> verdict "error" -> sent to a person
        return {}


def component_b(text: str, a: dict, style: str = "detailed", use_cache: bool = True) -> dict:
    """Gemini agent: reads the posting + A's output, calls the checklist tool, returns JSON."""
    key = hashlib.sha256(f"{VERSIONS['component_b']}|{style}|{a}|{text}".encode()).hexdigest()
    if use_cache and key in _cache:  # same request already answered (evaluation cache)
        return _cache[key] | {"cached": True}
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        return {"verdict": "unavailable", "reasons": ["GEMINI_API_KEY is not set: see SETUP.md."], "advice": "", "confident": False,
                "tool_calls": 0, "input_tokens": 0, "output_tokens": 0, "style": style}

    from google import genai
    from google.genai import types

    client = genai.Client()
    config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT + "\n" + STYLES[style], tools=[TOOL], temperature=0)
    user = (f"Posting:\n\"\"\"\n{text[:6000]}\n\"\"\"\n\nML model (component A): scam probability {a['scam_probability']}, "
            f"label {a['label']}, top red flags: {a['red_flags']}")
    contents = [types.Content(role="user", parts=[types.Part(text=user)])]
    tokens_in = tokens_out = tool_calls = 0

    for _ in range(3):  # at most 3 turns: (tool call ->) answer
        for attempt in range(3):  # retry twice on "too many requests" (429) or "overloaded" (503)
            try:
                response = client.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
                break
            except Exception as error:  # noqa: BLE001
                if attempt == 2 or not any(code in str(error) for code in ("429", "503")):
                    return {"verdict": "error", "reasons": [f"Gemini failed: {type(error).__name__}"], "advice": "", "confident": False,
                            "tool_calls": tool_calls, "input_tokens": tokens_in, "output_tokens": tokens_out, "style": style}
                time.sleep(10 * (attempt + 1))  # wait 10 s, then 20 s
        i, o = _usage_tokens(response)
        tokens_in, tokens_out = tokens_in + i, tokens_out + o
        if not response.function_calls:
            break
        # The agent asked for the tool: run it and send the result back.
        contents.append(response.candidates[0].content)
        for call in response.function_calls:
            tool_calls += 1
            result = check_scam_checklist(text)
            contents.append(types.Content(role="user", parts=[types.Part.from_function_response(name=call.name, response={"result": result})]))

    answer = _parse_json(response.text)
    out = {
        "verdict": answer.get("verdict", "error"),
        "reasons": answer.get("reasons", [])[:4],
        "advice": answer.get("advice", ""),
        "confident": bool(answer.get("confident", False)),
        "tool_calls": tool_calls,
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "style": style,
    }
    if CACHE_WRITE and use_cache:
        _cache[key] = out
        CACHE_FILE.write_text(json.dumps(_cache, indent=1))
    return out


def cost_eur(b: dict) -> float:
    """Euros spent on this request (Gemini only; scikit-learn is free)."""
    usd = b["input_tokens"] / 1e6 * USD_PER_M_INPUT + b["output_tokens"] / 1e6 * USD_PER_M_OUTPUT
    return round(usd * EUR_PER_USD, 6)


# --- Review rule ------------------------------------------------------------------

def needs_review(a: dict, b: dict) -> bool:
    """Send to a person if A is unsure, A and B disagree, or B is unsure / failed."""
    if b["verdict"] == "out_of_scope":
        return False  # polite refusal, nothing to review
    if b["verdict"] not in ("apply", "careful", "avoid"):
        return True  # B failed or no key
    p = a["scam_probability"]
    a_unsure = BAND_LOW <= p <= BAND_HIGH
    disagree = (b["verdict"] == "apply" and p > BAND_HIGH) or (b["verdict"] == "avoid" and p < BAND_LOW)
    return a_unsure or disagree or not b["confident"]


def run(raw_input: str, style: str | None = None) -> dict:
    text = scrub(read_input(raw_input)).strip()  # remove emails/phones/URLs BEFORE anything sees the text
    a = component_a(text)                                   # A
    if style is None:
        style = "detailed"
    b = component_b(text, a, style)                         # B reads A's output
    feats = text_features(text)
    features = {
        "n_words": feats["n_words"],
        "share_uppercase": round(feats["share_uppercase"], 4),
        "n_exclamations": feats["n_exclamations"],
        "red_flag_count": float(sum(feats[f] for f in COUNTED_FLAGS)),
        "scam_probability": a["scam_probability"],
    }
    return {
        "input_summary": " ".join(text.split())[:120],  # already scrubbed: no emails/phones/URLs in the logs
        "features": features,
        "outputs": {"component_a": a, "component_b": b},
        "versions": VERSIONS | {"prompt_style": style},
        "review": needs_review(a, b),
        "tokens": int(b["input_tokens"] + b["output_tokens"]),
        "cost_eur": cost_eur(b),
    }
