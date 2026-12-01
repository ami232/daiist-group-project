"""
Component A (vision): our teammate's YOLOv8s aircraft detector, `vauban_detect_v3.pt`,
from the Vauban-IMINT project. Not retrained.

PyTorch does not fit in Render's free plan, so the detector was run once on the fixed
example images (scripts/precompute_vision.py) and this module reads its saved outputs
from data/detections.json. An image that is not one of those examples is rejected
with a clear message instead of a wrong answer.
"""

import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DETECTIONS = ROOT / "data" / "detections.json"
VERSION = "vauban_detect_v3 (YOLOv8s, MAR20, conf 0.25, imgsz 1280, precomputed)"


class UnknownImage(ValueError):
    """The image is not one of the examples the detector was run on."""


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def _cache() -> tuple[dict, dict]:
    """(saved detections by relative path, relative path by file hash)."""
    data = json.loads(DETECTIONS.read_text(encoding="utf-8"))
    by_hash = {}
    for rel in data["images"]:
        if (ROOT / rel).is_file():
            by_hash[_sha1(ROOT / rel)] = rel
    return data["images"], by_hash


def examples() -> list[str]:
    """Relative paths of every image the detector was run on."""
    return list(_cache()[0])


def resolve(image_path: str) -> str:
    """The cache key of an image: an example's name ("mar20_2364"), its path under the repo,
    or the example with the same content (a copy uploaded through the API)."""
    images, by_hash = _cache()
    by_name = {Path(rel).stem: rel for rel in images}
    if image_path in by_name:
        return by_name[image_path]
    path = Path(image_path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise UnknownImage(f"Image not found: {image_path}")
    try:
        rel = path.resolve().relative_to(ROOT).as_posix()
        if rel in images:
            return rel
    except ValueError:
        pass
    if (rel := by_hash.get(_sha1(path))) is not None:  # e.g. an example uploaded through the API
        return rel
    raise UnknownImage(
        "The online app can only analyse the example images: the detector was run on them in advance "
        "(PyTorch does not fit on the free server). Pick one from the list."
    )


def detect(image_path: str) -> dict:
    """The detector's saved output for one image, summarised for the next component."""
    rel = resolve(image_path)
    saved = _cache()[0][rel]
    detections = saved["detections"]
    counts = Counter(d["class"] for d in detections)
    if counts:
        # The dominant type: most detections, ties broken by summed confidence.
        conf_sum = Counter()
        for d in detections:
            conf_sum[d["class"]] += d["confidence"]
        aircraft = max(counts, key=lambda c: (counts[c], conf_sum[c]))
        mean_conf = conf_sum[aircraft] / counts[aircraft]
        share = counts[aircraft] / len(detections)
    else:
        aircraft, mean_conf, share = None, 0.0, 0.0
    return {
        "image": rel,
        "aircraft": aircraft,                    # the hand-off to the RAG agent
        "confidence": round(mean_conf, 3),       # mean confidence of the dominant type's detections
        "dominant_share": round(share, 3),       # share of detections that are the dominant type
        "n_detections": len(detections),
        "counts": dict(counts.most_common()),
        "inference_ms": saved["inference_ms"],   # measured on CPU when precomputed
    }


def image_features(image_path: str) -> dict[str, float]:
    """Brightness and contrast of the image (0-1), for the drift check."""
    with Image.open(ROOT / resolve(image_path)) as image:
        gray = np.asarray(image.convert("L"), dtype=float) / 255
    return {"brightness": round(float(gray.mean()), 4), "contrast": round(float(gray.std()), 4)}


def annotated(image_path: str) -> Image.Image:
    """The image with the detector's boxes and labels drawn on it."""
    rel = resolve(image_path)
    image = Image.open(ROOT / rel).convert("RGB")
    draw = ImageDraw.Draw(image)
    for d in _cache()[0][rel]["detections"]:
        x1, y1, x2, y2 = d["box"]
        draw.rectangle([x1, y1, x2, y2], outline=(255, 200, 0), width=3)
        draw.text((x1 + 3, max(0, y1 - 12)), f"{d['class']} {d['confidence']:.2f}", fill=(255, 200, 0))
    return image
