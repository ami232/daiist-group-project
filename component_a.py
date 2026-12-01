"""Component A: classify a solar-panel photo.

classify(path) -> {"label": one of LABELS, "confidence": 0..1}
image_features(path) -> numbers that describe the photo (for the drift check).

Uses Gemini vision through its REST API (no extra dependency: httpx and Pillow
come with Gradio). Needs GEMINI_API_KEY in the environment (.env).
Optional: GEMINI_MODEL (default below).
"""

import base64
import io
import json
import os
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

LABELS = ["Clean", "Dusty", "Bird-drop", "Electrical-damage", "Physical-Damage"]
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
PROMPT_VERSION = "p1"
VERSION = f"{MODEL}-{PROMPT_VERSION}"
MAX_SIDE = 768  # smaller images = fewer tokens, enough for this task

PROMPT = """You inspect photos of solar panels for a maintenance company.
Classify the photo into exactly one class:
- Clean: panel surface is clean, no visible problem.
- Dusty: a layer of dust, dirt or sand covers the panel.
- Bird-drop: bird droppings on the panel surface.
- Electrical-damage: burn marks, hot spots, discoloured or burnt cells, damaged wiring or junction.
- Physical-Damage: cracks, broken glass, dents, or other physical breakage.
Also give your confidence between 0 and 1 that your class is correct
(use a value below 0.6 if the photo is unclear, not a solar panel, or fits two classes).
Answer only with JSON."""

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "label": {"type": "STRING", "enum": LABELS},
        "confidence": {"type": "NUMBER"},
    },
    "required": ["label", "confidence"],
}


def _image_bytes(path: str) -> bytes:
    im = Image.open(path).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def classify(path: str, retries: int = 4) -> dict:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set. Put it in .env (local) or in Render's Environment page.")
    body = {
        "contents": [{"parts": [
            {"text": PROMPT},
            {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(_image_bytes(path)).decode()}},
        ]}],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": SCHEMA,
        },
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    last = ""
    for attempt in range(retries):
        r = httpx.post(url, json=body, headers={"x-goog-api-key": key}, timeout=60)
        if r.status_code == 200:
            data = r.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            out = json.loads(text)
            label = out.get("label")
            if label not in LABELS:
                raise ValueError(f"Unexpected label from the model: {label!r}")
            conf = min(1.0, max(0.0, float(out.get("confidence", 0.0))))
            usage = data.get("usageMetadata", {})
            return {"label": label, "confidence": round(conf, 3),
                    "tokens": int(usage.get("totalTokenCount", 0))}
        last = f"{r.status_code}: {r.text[:200]}"
        if r.status_code in (429, 500, 503):
            time.sleep(2 ** attempt * 2)
            continue
        break
    raise RuntimeError(f"Gemini request failed ({last})")


def image_features(path: str) -> dict[str, float]:
    """Brightness, contrast and sharpness: what a drift check can watch in photos."""
    im = Image.open(path).convert("L")
    im.thumbnail((256, 256))
    a = np.asarray(im, dtype=float)
    lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
    return {
        "brightness": float(a.mean()),
        "contrast": float(a.std()),
        "sharpness": float(lap.var()),
    }
