"""
Antojo sin culpa: photo of a snack -> Nutri-Score -> a better swap from the catalogue.

    photo ──► [1 vision: Gemini reads the label] ──nutrients + type──► [2 tabular ML: Nutri-Score]
                                                                            │ grade + confidence
                                                                            ▼
                                           [3 agent: Gemini + search_catalog tool] ──► "Si te gustan estas, prueba estas"

The output of 1 is the input of 2 (the nutrients and the product type), and the
output of 2 (the grade) is the input of 3 (it searches only for better grades).

run(raw_input) returns what app.py, evaluate.py, main.py and check.py read:
input_summary, features, outputs, versions, review, tokens, cost_eur.
"""

import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

import agent
import llm
import nutriscore
import vision

VERSIONS = {
    "vision": f"{llm.MODEL} / {vision.PROMPT_VERSION}",
    "nutriscore": "",  # filled lazily (reads the model file)
    "agent": f"{llm.MODEL} / {agent.PROMPT_VERSION}",
}

# --- Review rule (justified in REPORT.md, "Decision") -------------------------------
# On the held-out test set, predictions with confidence < 0.60 are right only 53% of the
# time (6% of products); above it, 94%. Below 0.60, a person checks before we show a grade.
REVIEW_BELOW_CONFIDENCE = 0.60
REVIEW_BELOW_LEGIBILITY = 0.70   # Gemini itself is unsure of the numbers it read
CORE = ["energy_kcal", "fat", "sugars", "salt"]  # without these the model would be guessing
OUT_OF_SCOPE = {"alcohol", "supplement", "fresh_unpackaged", "not_food"}


def image_features(path: str) -> dict[str, float]:
    """Cheap numbers that describe the photo itself, for the drift check."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("L")
    im.thumbnail((640, 640))
    a = np.asarray(im, dtype=float)
    edges = np.asarray(im.filter(ImageFilter.FIND_EDGES), dtype=float)
    return {
        "brightness": round(float(a.mean()) / 255, 4),
        "contrast": round(float(a.std()) / 255, 4),
        "sharpness": round(float(edges.var()) / 1000, 4),
    }


def _summary(label: dict, pred: dict | None) -> str:
    name = " ".join(str(x) for x in (label.get("product_name"), label.get("brand")) if x) or "unnamed product"
    grade = f" -> {pred['grade']}" if pred else ""
    return f"{label.get('category')}: {name[:80]}{grade}"


def run(raw_input: str) -> dict:
    path = str(raw_input).strip()
    if not Path(path).is_file():
        raise ValueError("The input must be the path of a photo (jpg/png) of the pack.")
    VERSIONS["nutriscore"] = nutriscore.version()
    feats = image_features(path)

    t0 = time.perf_counter()
    read = vision.read_label(path)
    timings = {"vision_s": round(time.perf_counter() - t0, 3)}
    label = read["label"]
    n_read = sum(label.get(k) is not None for k in vision.NUTRIENTS)
    features = feats | {
        "label_in_spanish": float(label.get("label_language", "").lower() in ("es", "ca", "gl", "eu")),
        "nutrients_read": float(n_read),
        "legibility": float(label.get("legibility") or 0),
    }
    tokens = read["tokens_in"] + read["tokens_out"]
    cost = read["cost_eur"]
    outputs = {"vision": label, "timings": timings}

    # Out of scope: no Nutri-Score applies (alcohol, supplements, loose fruit, not food)
    if label["category"] in OUT_OF_SCOPE or not label["is_packaged_food"]:
        outputs |= {"nutriscore": None, "agent": None,
                    "status": "out_of_scope",
                    "message": "Esta app es para productos envasados de alimentación (snacks, galletas, yogures, bebidas sin alcohol). "
                               "Para este producto no hay Nutri-Score."}
        return {"input_summary": _summary(label, None), "features": features | {"confidence": None, "predicted_grade": None}, "outputs": outputs,
                "versions": dict(VERSIONS), "review": False, "tokens": int(tokens), "cost_eur": round(cost, 6)}

    missing = [k for k in CORE if label.get(k) is None]
    reasons = []
    if not label["nutrition_table_visible"] or label["values_per"] in ("serving_only", "none") or missing:
        reasons.append("no legible nutrition table per 100 g/ml" + (f" (missing {', '.join(missing)})" if missing else ""))
    if (label.get("legibility") or 0) < REVIEW_BELOW_LEGIBILITY:
        reasons.append(f"label hard to read (legibility {label.get('legibility')})")

    if reasons and "no legible nutrition table" in reasons[0]:
        outputs |= {"nutriscore": None, "agent": None, "status": "needs_table",
                    "message": "No vemos bien la tabla nutricional. Haz una foto a la parte de atrás del envase, con buena luz, "
                               "o pregunta en tienda: una persona lo revisará.",
                    "review_reasons": reasons}
        return {"input_summary": _summary(label, None), "features": features | {"confidence": None, "predicted_grade": None}, "outputs": outputs,
                "versions": dict(VERSIONS), "review": True, "tokens": int(tokens), "cost_eur": round(cost, 6)}

    t0 = time.perf_counter()
    pred = nutriscore.predict(label)
    timings["model_s"] = round(time.perf_counter() - t0, 3)
    features["confidence"] = pred["confidence"]
    features["predicted_grade"] = float("ABCDE".index(pred["grade"]) + 1)  # 1 = A ... 5 = E, for prediction drift
    if pred["confidence"] < REVIEW_BELOW_CONFIDENCE:
        reasons.append(f"model not sure (confidence {pred['confidence']})")
    printed = label.get("printed_nutriscore")
    if printed and printed != pred["grade"]:
        reasons.append(f"pack shows Nutri-Score {printed}, model says {pred['grade']}")

    
    if reasons:
        outputs.update(
            nutriscore=pred,
            agent=None,
            status="review",
            message="La estimación está pendiente de revisión.",
            review_reasons=reasons,
        )
        return {
            "input_summary": _summary(label, pred),
            "features": features,
            "outputs": outputs,
            "versions": dict(VERSIONS),
            "review": True,
            "tokens": int(tokens),
            "cost_eur": round(cost, 6),
        }
    
    t0 = time.perf_counter()
    swap = agent.suggest(label, pred)
    timings["agent_s"] = round(time.perf_counter() - t0, 3)
    tokens += swap["tokens_in"] + swap["tokens_out"]
    cost += swap["cost_eur"]
    outputs |= {"nutriscore": pred, "agent": swap, "status": "review" if reasons else "ok",
                "message": swap["message"], "review_reasons": reasons}
    return {
        "input_summary": _summary(label, pred),
        "features": features,
        "outputs": outputs,
        "versions": dict(VERSIONS),
        "review": bool(reasons),
        "tokens": int(tokens),
        "cost_eur": round(cost, 6),
    }
