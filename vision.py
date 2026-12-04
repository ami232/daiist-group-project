"""
Component A: is the parcel in the photo damaged?

Calls the Roboflow hosted classification model `damaged-box-auh4b/1`
(https://universe.roboflow.com/project-33xgh/damaged-box-auh4b, CC BY 4.0),
the day-one choice from the Step 1 comparison (compare_vision.py). If the
Roboflow call fails (key not authorised, quota, outage), it falls back to
Gemini Vision zero-shot, so one bad key or one API outage does not take the
product down; the record says which backend answered (`version`).

Mirrors gemini.py: httpx (no new dependency), retries with backoff, and a
git-ignored cache keyed by the image's content, so evaluation re-runs and
`main.py reference` do not burn the free tier. Roboflow's free hosted
inference has no per-call price, so component A reports cost 0 there; the
Gemini fallback reports its real tokens and cost.

Also computes the image features (brightness, contrast, sharpness) that the
drift check watches: a darker or blurrier stream of photos is our main drift
scenario.
"""

import base64
import hashlib
import json
import time
from pathlib import Path

import httpx
import os
from PIL import Image

ROOT = Path(__file__).resolve().parent
CACHE_FILE = ROOT / "logs" / "vision_api_cache.json"  # logs/ is git-ignored

# robot-arm-xlohb/boxcondition (CC BY 4.0, 3,972 images). Replaced damaged-box-auh4b/1,
# which caught only 48% of damaged boxes in our real-photo eval (see REPORT.md).
MODEL = "boxcondition/2"
VERSION = f"roboflow-{MODEL}"
API_URL = f"https://classify.roboflow.com/{MODEL}"

# The fallback: Gemini Vision zero-shot, same models as decision.py.
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
FALLBACK_PROMPT = (
    "You are inspecting the photo of a parcel or product for a damage claim. "
    "Judge only what is visible. Answer in JSON."
)
FALLBACK_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "label": {"type": "STRING", "enum": ["damaged", "undamaged"]},
        "damage_type": {"type": "STRING", "enum": ["crushed", "torn", "wet", "hole", "burned", "other", "none"]},
        "severity": {"type": "STRING", "enum": ["none", "low", "medium", "high"]},
        "confidence": {"type": "NUMBER"},
    },
    "required": ["label", "damage_type", "severity", "confidence"],
}

# Parcel check: Roboflow's model only knows "damaged" / "undamaged", so a photo of
# anything else (a sticker, a pet, a screenshot) still gets a confident label.
# One small Gemini call asks first whether the photo shows a parcel at all.
PARCEL_CHECK_VERSION = "parcelcheck_v1"
PARCEL_CHECK_PROMPT = (
    "A customer uploaded this photo with a claim that a delivered order arrived damaged. "
    "Does the photo show a parcel, shipping box, packaging, or a delivered product? "
    "Answer is_parcel=false only when the main subject is clearly something else "
    "(for example a document, a label or sticker alone, an animal, a person, a screenshot, a landscape). "
    "In 'seen', name the main subject in a few words. Answer in JSON."
)
PARCEL_CHECK_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "is_parcel": {"type": "BOOLEAN"},
        "seen": {"type": "STRING"},
    },
    "required": ["is_parcel", "seen"],
}

# The model's class names, normalised to what decision.py expects.
LABELS = {"damagedpackages": "damaged", "undamagedpackages": "undamaged"}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


class VisionError(RuntimeError):
    pass


def is_image(raw: str) -> bool:
    """Does this input string point to an image file on disk?"""
    path = Path(str(raw))
    return (
        len(str(raw)) < 500
        and path.suffix.lower() in IMAGE_SUFFIXES
        and path.is_file()
    )


FEATURE_SIZE = 256  # features are computed on a thumbnail of this size (longest side)
FEATURE_NAMES = ("brightness", "contrast", "sharpness")


def features(image_path: str) -> dict[str, float]:
    """Numbers that describe the photo, for the drift check.

    All three are computed on a FEATURE_SIZE thumbnail, so they do not depend on
    the camera's resolution: the reference images are dataset images resized to
    1024 px (sample_reference.py), while our own photos and app uploads come
    straight from a phone. A resolution feature (megapixels) would make the drift
    alert fire on perfectly normal phone photos.

    - brightness: mean grey level, 0 (black) to 1 (white). Darker photos lower it.
    - contrast:   standard deviation of the grey levels, 0 to ~0.5.
    - sharpness:  mean absolute difference between neighbouring pixels (a cheap
                  edge-energy measure). Blurred photos lower it.
    """
    with Image.open(image_path) as im:
        gray = im.convert("L")
        gray.thumbnail((FEATURE_SIZE, FEATURE_SIZE))
        w = gray.size[0]
        px = list(gray.getdata())
    n = len(px)
    mean = sum(px) / n
    std = (sum((p - mean) ** 2 for p in px) / n) ** 0.5
    diffs = [abs(px[i] - px[i + 1]) for i in range(n - 1) if (i + 1) % w]  # horizontal neighbours
    diffs += [abs(px[i] - px[i + w]) for i in range(n - w)]                 # vertical neighbours
    sharp = sum(diffs) / len(diffs) if diffs else 0.0
    return {
        "brightness": round(mean / 255, 3),
        "contrast": round(std / 255, 3),
        "sharpness": round(sharp / 255, 4),
    }


def _load_cache() -> dict:
    if CACHE_FILE.is_file():
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_FILE.parent.mkdir(exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=1), encoding="utf-8")


def classify(image_path: str, retries: int = 3) -> dict:
    """Label and confidence for one photo, from Roboflow or the Gemini fallback.

    Returns {"label", "confidence", "model_label", "version", "latency_s", "cached",
    "tokens", "cost_eur"} (+ "damage_type"/"severity"/"fallback_reason" from the
    fallback). Raises VisionError only when BOTH backends fail; the caller
    (pipeline.component_a) turns that into a reviewed case, never a crash.
    """
    try:
        return _classify_roboflow(image_path, retries)
    except VisionError as roboflow_error:
        try:
            return _classify_gemini(image_path) | {"fallback_reason": str(roboflow_error)[:160]}
        except VisionError as gemini_error:
            raise VisionError(f"roboflow: {roboflow_error} | gemini: {gemini_error}") from gemini_error


def _classify_roboflow(image_path: str, retries: int = 3) -> dict:
    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        raise VisionError("ROBOFLOW_API_KEY is not set (see SETUP.md).")

    data = Path(image_path).read_bytes()
    key = hashlib.sha256(data + MODEL.encode()).hexdigest()
    cache = _load_cache()
    if key in cache:
        return cache[key] | {"cached": True}

    started = time.perf_counter()
    last_error = ""
    for attempt in range(retries):
        try:
            response = httpx.post(
                API_URL,
                params={"api_key": api_key},
                content=base64.b64encode(data).decode(),
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=60,
            )
        except httpx.HTTPError as error:
            last_error = f"{type(error).__name__}: {error}"
        else:
            if response.status_code == 200:
                break
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
            if response.status_code not in (429, 500, 503):
                raise VisionError(last_error)
        if attempt < retries - 1:
            time.sleep(2**attempt)  # 1 s, 2 s
    else:
        raise VisionError(last_error)

    body = response.json()
    try:
        if "top" in body:
            model_label, confidence = body["top"], float(body["confidence"])
        elif isinstance(body["predictions"], dict):
            # Classification format: {"damagedpackages": {"confidence": ...}, ...}
            model_label, best = max(body["predictions"].items(), key=lambda kv: kv[1]["confidence"])
            confidence = float(best["confidence"])
        else:
            best = max(body["predictions"], key=lambda p: p["confidence"])
            model_label, confidence = best["class"], float(best["confidence"])
    except (KeyError, IndexError, ValueError, TypeError) as error:
        raise VisionError(f"Unexpected response from Roboflow: {error}") from error

    result = {
        "label": LABELS.get(model_label, model_label),
        "confidence": round(confidence, 3),
        "model_label": model_label,
        "version": VERSION,
        "latency_s": round(time.perf_counter() - started, 3),
        "tokens": 0,
        "cost_eur": 0.0,
    }
    cache = _load_cache()
    cache[key] = result
    _save_cache(cache)
    return result | {"cached": False}


def _image_part(image_path: str) -> dict:
    suffix = Path(image_path).suffix.lower().lstrip(".")
    mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}.get(suffix, "image/jpeg")
    return {"inline_data": {"mime_type": mime, "data": base64.b64encode(Path(image_path).read_bytes()).decode()}}


def parcel_check(image_path: str) -> dict | None:
    """Does the photo show a parcel at all? {"is_parcel", "seen", "tokens", "cost_eur", "cached"}.

    Returns None when Gemini is unavailable (no key, quota, outage): the caller
    then keeps Roboflow's answer, so a Gemini outage never blocks the product.
    """
    import gemini

    key = hashlib.sha256(Path(image_path).read_bytes() + PARCEL_CHECK_VERSION.encode()).hexdigest()
    cache = _load_cache()
    if key in cache:
        return cache[key] | {"cached": True}
    try:
        result = gemini.generate_json(
            FALLBACK_MODELS, PARCEL_CHECK_PROMPT, [_image_part(image_path), {"text": "Check this photo."}],
            PARCEL_CHECK_SCHEMA, retries=1,
        )
    except gemini.GeminiError:
        return None
    out = {
        "is_parcel": bool(result["answer"].get("is_parcel", True)),
        "seen": str(result["answer"].get("seen", ""))[:80],
        "tokens": result["tokens"],
        "cost_eur": result["cost_eur"],
    }
    cache = _load_cache()
    cache[key] = out
    _save_cache(cache)
    return out | {"cached": False}


def _classify_gemini(image_path: str) -> dict:
    """Gemini Vision zero-shot, used only when Roboflow fails."""
    import gemini  # here, so vision.py works without gemini.py in other projects

    data = Path(image_path).read_bytes()
    key = hashlib.sha256(data + b"gemini-vision").hexdigest()
    cache = _load_cache()
    if key in cache:
        return cache[key] | {"cached": True}

    suffix = Path(image_path).suffix.lower().lstrip(".")
    mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}.get(suffix, "image/jpeg")
    image_part = {"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}}
    started = time.perf_counter()
    try:
        result = gemini.generate_json(
            FALLBACK_MODELS, FALLBACK_PROMPT, [image_part, {"text": "Assess this photo."}], FALLBACK_SCHEMA
        )
    except gemini.GeminiError as error:
        raise VisionError(str(error)) from error
    answer = result["answer"]
    out = {
        "label": answer.get("label", "damaged"),
        "confidence": round(float(answer.get("confidence", 0.0)), 3),
        "damage_type": answer.get("damage_type", "other"),
        "severity": answer.get("severity", "none"),
        "model_label": f"gemini:{answer.get('label', '?')}",
        "version": f"gemini-vision-{result['model']}+fallback_v1",
        "latency_s": round(time.perf_counter() - started, 3),
        "tokens": result["tokens"],
        "cost_eur": result["cost_eur"],
    }
    cache = _load_cache()
    cache[key] = out
    _save_cache(cache)
    return out | {"cached": False}
