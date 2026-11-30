"""
ExpenseFlow's pipeline: one receipt photo in, one decision and its log record out (design §4.1).

    trip ID from the filename → quality gate → vision → variant (bandit) → agent → guardrails

    run(raw_input, variant=None) -> {
        "input_summary": "receipt image 1536x2048, trip T-101",   # no personal data (REQ-4.3)
        "features": {brightness, contrast, blur, min_confidence, is_eur, log_total, n_missing},
        "outputs":  {"quality", "vision", "agent", "guardrails", "bandit" (live requests only)},
        "versions": {vision_model, vision_prompt, agent_model, agent_prompt, variant, policy, ...},
        "review": decision == "pending_review",
        "tokens": int, "cost_eur": float,                          # vision + agent
        # extra fields (design §7.5):
        "trip_id", "decision", "amount_eur", "reason_codes", "variant", "bandit_state", "cache_hit",
    }

`raw_input` is the path of an image whose name ends in `__<TRIP_ID>.<ext>` (the App tab saves an
upload as `upload__T-104.jpg`; eval/ inputs are named the same way). No valid trip ID → the
receipt goes to review (NO_TRIP). A path that is not a readable image raises InputError: the app
shows it as an error and logs nothing (design §12).

`variant=None` means a live request: the Thompson bandit (receipts/bandit.py, task 7) picks the
agent's prompt variant from the prior and every rated live request in the logs. The evaluation, the reference set and the drift demo pass EVAL_VARIANT (REQ-12.5).

Features are left out when they can't be computed, never NaN (REQ-8.5): an unreadable field has
no log_total, a failed vision call has no min_confidence.
"""

import math
import re
from pathlib import Path

from receipts import agent, bandit, llm, policy, quality, rules, vision

ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
TRIP_ID = re.compile(r"^T-\d{3}$")
EVAL_VARIANT = "balanced"  # fixed variant for evaluate, reference and drift-demo (REQ-12.5)
BANDIT_VERSION = bandit.VERSION

# Fields counted in the `n_missing` feature.
COUNTED_FIELDS = ("merchant", "city", "date", "time", "total", "currency")


class InputError(ValueError):
    """The input is not a readable image: show an error, log nothing."""


def run(raw_input: str, variant: str | None = None) -> dict:
    path = image_path(raw_input)
    trip_id = trip_id_from(path)

    q = quality.check(path)
    if "unreadable" in q.failed:
        raise InputError(f"{path.name} is not an image that can be read (JPEG or PNG)")
    v = vision.extract(q)

    snapshot = None
    if variant is None:
        variant, bandit_state, snapshot = choose_variant()
    else:
        bandit_state = "fixed"
    a = agent.decide(v.fields, trip_id, variant)
    d = rules.apply(v.fields, q.failed, trip_id, a.as_input())

    return {
        "input_summary": f"receipt image {int(q.stats['width'])}x{int(q.stats['height'])}, trip {trip_id or 'none'}",
        "features": features(q, v),
        "outputs": {
            "quality": q.summary(),
            "vision": v.summary(),
            "agent": a.summary(),
            "guardrails": d.summary(),
            **({"bandit": snapshot} if snapshot else {}),
        },
        "versions": versions(variant),
        "review": d.review,
        "tokens": int(v.usage["in"] + v.usage["out"] + a.usage["in"] + a.usage["out"]),
        "cost_eur": float(v.usage["eur"] + a.usage["eur"]),
        "trip_id": trip_id,
        "decision": d.decision,
        "amount_eur": d.amount_eur,
        "reason_codes": d.reason_codes,
        "variant": variant,
        "bandit_state": bandit_state,
        "cache_hit": v.cache_hit and a.cache_hit,
    }


def image_path(raw_input: str) -> Path:
    """The image file `raw_input` names, relative to the working directory or the repo."""
    text = str(raw_input).strip()
    if len(text) > 500 or "\n" in text:
        raise InputError("expected the path of a receipt photo, not text")
    path = Path(text)
    if not path.is_file() and not path.is_absolute() and (ROOT / path).is_file():
        path = ROOT / path
    if not path.is_file():
        raise InputError(f"no such file: {text}")
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise InputError(f"{path.name}: upload a JPEG, PNG or WebP photo")
    return path


def trip_id_from(path: Path) -> str | None:
    """The part of the filename after the last `__`, if it is a trip ID like T-104 (REQ-1.3)."""
    stem = Path(path).stem
    if "__" not in stem:
        return None
    candidate = stem.rsplit("__", 1)[1].strip().upper()
    return candidate if TRIP_ID.match(candidate) else None


def choose_variant() -> tuple[str, str, dict]:
    """(variant, bandit_state, snapshot) for a live request: Thompson sampling (REQ-12.1)."""
    return bandit.choose()


def features(q: quality.Quality, v: vision.Vision) -> dict[str, float]:
    """What the drift check watches (design §7.5). Missing ones are left out, never NaN."""
    out = {
        "brightness": q.stats.get("brightness"),
        "contrast": q.stats.get("contrast"),
        "blur": q.stats.get("blur"),
    }
    f = v.fields
    if f is not None:
        out["min_confidence"] = f.min_confidence()
        out["n_missing"] = float(sum(getattr(f, name) is None for name in COUNTED_FIELDS))
        if f.currency is not None:
            out["is_eur"] = 1.0 if f.currency == policy.BASE_CURRENCY else 0.0
        if f.total is not None:
            out["log_total"] = math.log1p(f.total)
    return {k: round(float(x), 4) for k, x in out.items() if x is not None and math.isfinite(float(x))}


def versions(variant: str) -> dict[str, str]:
    """Model and prompt versions of every component, for the log (REQ-8.3)."""
    return {
        "vision_model": vision.MODEL,
        "vision_prompt": vision.PROMPT_VERSION,
        "agent_model": agent.MODEL,
        "agent_prompt": agent.PROMPT_VERSION,
        "variant": variant,
        "policy": policy.POLICY_VERSION,
        "rules": rules.RULES_VERSION,
        "quality": quality.THRESHOLDS_VERSION,
        "bandit": BANDIT_VERSION,
        "prices_checked": llm.PRICES_CHECKED,
    }
