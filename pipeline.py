"""
Damage claim triage: the two components and how one feeds the other.

Component A (vision.py): the Roboflow hosted model damaged-box-auh4b/1 labels
the parcel photo damaged / undamaged with a confidence.
Component B (decision.py): Gemini drafts approve / deny / escalate and the
customer reply from A's output and the claim text.

`run()` keeps the template's contract, because app.py, evaluate.py, main.py and
check.py all read it:

    run(raw_input) -> {
        "input_summary": str,          # short, no personal data: it is logged
        "features": {name: number},    # what the drift check watches
        "outputs": {component: ...},   # each component's output, JSON-serialisable
        "versions": {component: str},  # model and prompt versions
        "review": bool,                # does this case go to a person?
        "tokens": int,                 # tokens spent on this request (0 if none)
        "cost_eur": float,             # cost of this request in euros
    }

`raw_input` is one string. Both photo-first and claim-first are accepted:

    eval/inputs/c01.jpg                      a photo, no claim text
    eval/inputs/c01.jpg | arrived crushed    a photo plus the claim text
    arrived crushed | eval/inputs/c01.jpg    the same, claim text first
    the box arrived crushed                  text only: no photo, so it goes to review

In eval/cases.csv keep `input` a bare photo path and put the text in the `claim`
column. check.py treats any input that starts with `eval/` as a file path and
fails if that whole string is not a file (see eval/README.md).
"""

from pathlib import Path

import decision
import vision

VERSIONS = {
    "component_a": vision.VERSION,
    "component_b": decision.VERSION,  # overwritten per request with the model that answered
}

# Review rule: a case goes to a person when ANY of these holds.
# Why these values: REPORT.md, "Decision".
REVIEW_BELOW_CONFIDENCE = 0.7   # component A is unsure (same 0.7 as in prompts/decision_v1.txt)
REVIEW_ABOVE_VALUE_EUR = 100.0  # a wrong approval above this costs more than 40 agent reviews (~€2 each)
# ...or there is no photo, the vision call failed, component B chose "escalate",
# said the request is out of scope, or the LLM call failed.


def parse_input(raw_input: str) -> tuple[str | None, str]:
    """One input string -> (photo path or None, claim text). See the module docstring."""
    raw = str(raw_input).strip()
    left, sep, right = raw.partition("|")
    if sep and vision.is_image(left.strip()):
        return left.strip(), right.strip()
    claim, sep, photo = raw.rpartition("|")  # claim text first (the order check.py accepts)
    if sep and vision.is_image(photo.strip()):
        return photo.strip(), claim.strip()
    if vision.is_image(raw):
        return raw, ""
    return None, raw


def component_a(image_path: str | None) -> dict:
    """Component A (vision.py). Never raises: no photo or a failed call become a reviewed case."""
    if image_path is None:
        return {"label": "no_photo", "confidence": 0.0}
    try:
        result = vision.classify(image_path)
    except vision.VisionError as error:
        return {"label": "vision_error", "confidence": 0.0, "error": str(error)}
    keys = ("label", "confidence", "model_label", "version", "latency_s", "cached",
            "tokens", "cost_eur", "damage_type", "severity", "fallback_reason")
    out = {k: result[k] for k in keys if k in result}
    return _apply_parcel_check(image_path, out)


def _apply_parcel_check(image_path: str, a: dict) -> dict:
    """Not a parcel photo -> label "not_a_parcel", confidence 0, so the case goes to a person.

    The decision prompt treats a photo that is not a parcel as out of scope. If the
    check itself is unavailable, A's answer is kept as it is (recorded as "unavailable").
    """
    check = vision.parcel_check(image_path)
    a["version"] = f"{a.get('version', vision.VERSION)}+{vision.PARCEL_CHECK_VERSION}"
    if check is None:
        return a | {"parcel_check": "unavailable"}
    a["tokens"] = int(a.get("tokens", 0)) + check["tokens"]
    a["cost_eur"] = round(float(a.get("cost_eur", 0.0)) + check["cost_eur"], 6)
    if check["is_parcel"]:
        return a | {"parcel_check": "parcel"}
    return a | {
        "parcel_check": "not_a_parcel",
        "label": "not_a_parcel",
        "confidence": 0.0,
        "model_label": f"{a.get('model_label', '')} (overridden: photo shows {check['seen']})",
        "seen": check["seen"],
    }


def component_b(claim_text: str, a: dict, claim_value_eur: float | None = None, style: str | None = None) -> dict:
    """Component B (decision.py): Gemini drafts approve / deny / escalate and the customer reply from A's output.

    use_cache: identical photo + text give the identical answer anyway (temperature 0),
    and `main.py reference` and the evaluation re-run the same inputs often.

    `style` is the reply style chosen by the bandit (bandit.py), or None for the
    plain decision_v1 prompt (evaluation, drift demo, check.py).
    """
    return decision.decide(a, claim_text, claim_value_eur, use_cache=True, style=style)


def input_features(image_path: str | None, claim_text: str) -> dict[str, float]:
    """Numbers that describe the input, for the drift check. Same keys for every request.

    Only photo features (and A's confidence, added in run()): the reference set is
    photos without claim text, so a text feature like word count would differ from
    real cases by construction and make the drift alert fire on normal traffic.
    """
    photo = vision.features(image_path) if image_path else dict.fromkeys(vision.FEATURE_NAMES, 0.0)
    return {"has_photo": 1.0 if image_path else 0.0, **photo}


def drift_features(raw_input: str) -> dict[str, float]:
    """The same features as run(), without the Gemini calls (decision, parcel check).

    None of the drift features depend on component B, so `main.py reference` and
    `drift-demo` use this: free (Roboflow only, cached) and fast, instead of two
    Gemini calls per input. A failed vision call counts as confidence 0, as in run().
    """
    image_path, claim = parse_input(raw_input)
    confidence = 0.0
    if image_path:
        try:
            confidence = vision.classify(image_path)["confidence"]
        except vision.VisionError:
            pass
    return input_features(image_path, claim) | {"confidence": confidence}


def needs_review(a: dict, b: dict, claim_value_eur: float | None = None) -> bool:
    return (
        float(a.get("confidence", 0.0)) < REVIEW_BELOW_CONFIDENCE
        or (claim_value_eur is not None and claim_value_eur > REVIEW_ABOVE_VALUE_EUR)
        or b["decision"] == "escalate"
        or not b["in_scope"]
        or "error" in b
    )


def run(
    raw_input: str,
    claim_text: str | None = None,
    claim_value_eur: float | None = None,
    style: str | None = None,
) -> dict:
    image_path, parsed_text = parse_input(raw_input)
    claim = parsed_text if claim_text is None else claim_text
    a = component_a(image_path)
    b = component_b(claim, a, claim_value_eur, style=style)
    usage = {k: b.pop(k) for k in ("tokens", "input_tokens", "output_tokens", "cost_eur", "latency_s")}
    # Per-component usage stays in B's output (logged), for the cost and latency table in REPORT.md.
    b["usage"] = usage
    features = input_features(image_path, claim) | {"confidence": a["confidence"]}
    photo_name = Path(image_path).name if image_path else "no photo"  # never the full (user) path
    return {
        "input_summary": f"[{photo_name}] {claim}"[:120],
        "features": features,
        "outputs": {"component_a": a, "component_b": b},
        "versions": VERSIONS | {"component_a": a.get("version", vision.VERSION), "component_b": b["version"]},
        "review": needs_review(a, b, claim_value_eur),
        "tokens": usage["tokens"] + int(a.get("tokens", 0)),
        "cost_eur": round(usage["cost_eur"] + float(a.get("cost_eur", 0.0)), 6),
    }
