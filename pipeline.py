"""
Art Discovery Engine: the two components and how one feeds the other.

    painting image ─► A. VISION (vision.py) ─► B. TABULAR ML (tabular.py) ─► result
                      embedding, motifs,        school / period / genre,
                      colour & light            related works, hidden connections

`run()` keeps the template's contract (app.py, evaluate.py, main.py and check.py
read it):

    run(raw_input) -> {"input_summary", "features", "outputs", "versions",
                       "review", "tokens", "cost_eur"}

`raw_input` is a path to an image file (the App tab uses gr.Image(type="filepath"),
and eval/cases.csv uses paths under eval/inputs/).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import curator
import tabular
import vision

# --- thresholds (justified in REPORT.md, tuned on eval/cases.csv) -----------------
# Send to a curator when the classifier is unsure about school or period...
REVIEW_BELOW_CONFIDENCE = 0.50
# ...or when the image is unlike anything in the collection (probably not a painting,
# or a photo too poor to read). Paintings in the holdout have top cosine >= ~0.55.
OUT_OF_SCOPE_BELOW_SIMILARITY = 0.40
# ...or when even the closest collection work is only weakly similar: the related
# works are then poor leads (typical of details, fragments and odd photos).
REVIEW_BELOW_SIMILARITY = 0.65

VERSIONS = {
    "component_a": f"{vision.EMBED_VERSION}+{vision.MEASURE_VERSION}+"
                   f"{vision.GEMINI_MODEL}/{vision.MOTIF_PROMPT_VERSION}",
    "component_b": "tabular-v1 (logreg school/period/genre + logreg link scorer)",
    "component_c": curator.VERSION,
}

# Query features of recent requests, so the app can rebuild the proposed collection
# (other weight on visitors / size) without re-reading the image or logging again.
_QUERIES: dict[str, tuple] = {}
_MAX_QUERIES = 64

STYLE_DEFAULT = "style"


def _summary(path: Path, measures: dict) -> str:
    """What gets logged about the input: no pixels, no file name, no personal data."""
    h = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return (f"image sha256:{h} aspect={measures['aspect_w_over_h']:.2f} "
            f"L={measures['mean_L']:.2f} chroma={measures['mean_chroma']:.3f}")


def rebuild_collection(query_id: str, lam: float, k: int) -> dict | None:
    """Re-run only the curator for a request already served (None if it has expired)."""
    q = _QUERIES.get(query_id)
    if q is None:
        return None
    emb, meas, flags, ctx, data, exclude_key = q
    return _json_safe(curator.build(emb, meas, flags, ctx, data, lam=lam, k=k, exclude_key=exclude_key))


def run(raw_input: str, style: str | None = None, exclude_key: str | None = None,
        lam: float = curator.DEFAULT_LAMBDA, k: int = curator.DEFAULT_K) -> dict:
    path = Path(str(raw_input))
    if not path.is_file():
        raise ValueError("Upload an image of a painting (JPEG or PNG).")

    # A. vision
    a = vision.see(path)
    meas, emb, mot = a["measures"], a["embedding"], a["motifs"]
    flags = vision.motif_flags(mot["tags"]) if mot["status"] in ("ok", "cached") else None
    flag_vec = None if flags is None else [flags[m] for m in vision.MOTIF_NAMES]

    # B. tabular ML, fed by A's output
    data = tabular.load()
    X = tabular.row_features(emb, meas, data["models"])
    context = tabular.classify(X, data["models"])
    ctx = {"school": context["school"]["label"], "period": context["period"]["label"]}
    rel = tabular.related(emb, meas, flag_vec, ctx, data, exclude_key=exclude_key,
                          style=style or STYLE_DEFAULT)

    # C. curator: a small exhibition around the painting (coherence + λ · visitor payoff)
    collection = None if (rel["top_cosine"] < OUT_OF_SCOPE_BELOW_SIMILARITY or mot.get("is_painting") is False) \
        else curator.build(emb, meas, flag_vec, ctx, data, lam=lam, k=k, exclude_key=exclude_key)
    query_id = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    if collection is not None:
        _QUERIES[query_id] = (emb, meas, flag_vec, ctx, data, exclude_key)
        while len(_QUERIES) > _MAX_QUERIES:
            _QUERIES.pop(next(iter(_QUERIES)))

    # confidence = the weaker of: P(school is right), P(date within +-50 years)
    confidence = min(context["school"]["prob"], context["period"]["prob_pm50y"])
    out_of_scope = rel["top_cosine"] < OUT_OF_SCOPE_BELOW_SIMILARITY or mot.get("is_painting") is False
    reasons = []
    if out_of_scope:
        reasons.append("does not look like a painting in this collection")
    elif rel["top_cosine"] < REVIEW_BELOW_SIMILARITY:
        reasons.append(f"weak match with the collection (similarity {rel['top_cosine']:.2f})")
    if confidence < REVIEW_BELOW_CONFIDENCE:
        reasons.append(f"low confidence on school/period ({confidence:.2f})")
    review = bool(reasons)

    features = {
        "mean_L": meas["mean_L"],
        "mean_chroma": meas["mean_chroma"],
        "contrast_rms": meas["contrast_rms"],
        "log_sharpness": round(math.log10(meas["blur_lapvar"] + 1e-6), 4),
        "top_similarity": rel["top_cosine"],
    }
    return _json_safe({
        "input_summary": _summary(path, meas),
        "features": features,
        "outputs": {
            "component_a": {"measures": meas,
                            "motifs": {"tags": mot["tags"], "is_painting": mot.get("is_painting"),
                                       "status": mot["status"]}},
            "component_b": {"context": context, **rel},
            "component_c": {"query_id": query_id, "collection": collection},
            "decision": {"review": review, "out_of_scope": bool(out_of_scope), "reasons": reasons,
                         "confidence": round(confidence, 4)},
        },
        "versions": VERSIONS,
        "review": review,
        "tokens": int(mot.get("tokens", 0)),
        "cost_eur": float(mot.get("cost_eur", 0.0)),
    })


def _json_safe(x):
    """NaN/inf -> None everywhere, so the record is valid JSON for the Postgres log."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x
