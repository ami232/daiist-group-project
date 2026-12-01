"""The 4-way vision comparison (task 5.2, REQ-13.3-13.4, design D1-D2).

Do we need Gemini, or would a receipt detector plus OCR do? On the same photos:

1. the Roboflow detector `receipt-rlnml/1` alone: does it find a `TotalPrice` box, how sure is it
2. detector → Tesseract (`spa`) on the crop of that box
3. detector → Gemini on the crop (prompts/crop_total_v1.txt: the total only)
4. Gemini on the full image (vision_v2, as in the app and in task 5.1)

For 2-4 the score is the total, exact to the cent. Photos: the 43 labelled receipts of
eval/vision_labels.csv (the fine is left out: it has no total) and the 5 foreign receipts of
eval/foreign_labels.csv, which come from the test split of the detector's own dataset, so the
detector gets a fair chance on the kind of receipt it was trained on.

Choices (agreed 2026-11-29):
- When the detector finds several `TotalPrice` boxes, the most confident one is cropped, with
  CROP_PAD of padding. No box → methods 2 and 3 are wrong on that photo. Accuracy is also
  reported over only the photos that have a box ("accuracy_when_box").
- Tesseract reads the crop and the largest amount in its text is taken as the total (amounts
  with decimals or thousands separators first; bare integers, e.g. a year, only as a fallback).
- Gemini on the full image reuses the vision cache of task 5.1, so it costs nothing to rerun.

Results: eval/vision_comparison.csv (one row per method and photo group) and
eval/vision_comparison_photos.csv (one row per photo, to trace every number). The detector's
answers are cached in eval/cache/roboflow/ and committed, so a rerun needs no Roboflow key.
A missing key (and no cache) or a missing Tesseract skips those rows with a warning.

    uv run python eval/compare_vision.py
"""

import base64
import csv
import hashlib
import io
import json
import os
import re
import shutil
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import env  # noqa: E402
from receipts import llm, policy, quality, vision  # noqa: E402

VISION_LABELS = ROOT / "eval" / "vision_labels.csv"
FOREIGN_LABELS = ROOT / "eval" / "foreign_labels.csv"
COMPARISON = ROOT / "eval" / "vision_comparison.csv"
PHOTOS = ROOT / "eval" / "vision_comparison_photos.csv"

DETECTOR = "receipt-rlnml/1"
DETECTOR_URL = f"https://serverless.roboflow.com/{DETECTOR}"
DETECTOR_CACHE = llm.CACHE_DIR / "roboflow"
TOTAL_CLASS = "TotalPrice"
CROP_PAD = 0.15  # padding around the box, as a share of its width and height (at least 8 px)

CROP_PROMPT_VERSION = "crop_total_v1"
CROP_PROMPT_FILE = ROOT / "prompts" / f"{CROP_PROMPT_VERSION}.txt"

TESSERACT_LANG = "spa"
# A block of text: the crop may hold the label and the amount on two lines. Tried on the 32
# crops (2026-11-29), totals right: --psm 6 (block) 23, 4 empty; --psm 11 (sparse text) 21,
# 1 empty; --psm 7 (one line) 20, 10 empty. The best mode for Tesseract, to give it a fair chance.
TESSERACT_CONFIG = "--psm 6"
TESSERACT_WINDOWS = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
TESSERACT_MIN_HEIGHT = 120  # small crops are scaled up to this height (px) before OCR

PHOTOCOPIES = {f"r{i:02d}" for i in range(1, 14)}  # r01-r13, as in evaluate.py

METHODS = {
    "detector": "1 detector alone",
    "tesseract": "2 detector + Tesseract on the crop",
    "crop": "3 detector + Gemini on the crop",
    "full": "4 Gemini on the full image",
}


# --- photos -------------------------------------------------------------------------------

def photos() -> list[dict]:
    """The labelled receipts (not the fine) and the foreign receipts: image, receipt_id, group, total."""
    rows = []
    with VISION_LABELS.open(newline="", encoding="utf-8") as f:
        for label in csv.DictReader(f):
            if label["is_receipt"].strip().lower() != "true" or not label["total"].strip():
                continue
            group = "photocopy" if label["receipt_id"] in PHOTOCOPIES else "phone photo"
            rows.append({"image": label["image"], "receipt_id": label["receipt_id"], "group": group,
                         "total_label": float(label["total"])})
    with FOREIGN_LABELS.open(newline="", encoding="utf-8") as f:
        for label in csv.DictReader(f):
            rows.append({"image": label["image"], "receipt_id": label["receipt_id"], "group": "foreign",
                         "total_label": float(label["total"])})
    return rows


def same_total(expected: float, got: float | None) -> bool:
    return got is not None and abs(float(expected) - float(got)) < policy.MONEY_TOLERANCE


# --- 1. the detector ----------------------------------------------------------------------

def detect(path: Path) -> dict | None:
    """Roboflow's answer for this photo ({"predictions": [...], "seconds": round trip}), from the
    cache if possible. None if there is no cache and no key, or the call fails."""
    data = path.read_bytes()
    cached = DETECTOR_CACHE / f"{hashlib.sha256(data + DETECTOR.encode()).hexdigest()[:32]}.json"
    if cached.is_file():
        return json.loads(cached.read_text(encoding="utf-8"))
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not key:
        return None
    request = urllib.request.Request(
        DETECTOR_URL + "?" + urllib.parse.urlencode({"api_key": key}),
        data=base64.b64encode(data),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    started = time.perf_counter()
    for attempt in (1, 2):  # one retry, as for Gemini
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                answer = json.load(response)
            break
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == 2:
                print(f"  Roboflow failed on {path.name}: {getattr(error, 'code', '')} {error}")
                return None
            time.sleep(2)
    record = {
        "model": DETECTOR,
        "image": answer.get("image"),
        "predictions": answer.get("predictions", []),
        "seconds": round(time.perf_counter() - started, 3),
    }
    DETECTOR_CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def best_total_box(predictions: list[dict]) -> dict | None:
    """The most confident TotalPrice box, or None."""
    boxes = [p for p in predictions if p.get("class") == TOTAL_CLASS]
    return max(boxes, key=lambda p: p["confidence"]) if boxes else None


def crop(img: Image.Image, box: dict) -> Image.Image:
    """Cut the box out of the photo, with padding. Roboflow gives the box centre, width and height
    in the pixels of the image it was sent (the original file)."""
    pad_x = max(8.0, CROP_PAD * box["width"])
    pad_y = max(8.0, CROP_PAD * box["height"])
    left = max(0, round(box["x"] - box["width"] / 2 - pad_x))
    top = max(0, round(box["y"] - box["height"] / 2 - pad_y))
    right = min(img.width, round(box["x"] + box["width"] / 2 + pad_x))
    bottom = min(img.height, round(box["y"] + box["height"] / 2 + pad_y))
    return img.crop((left, top, right, bottom))


def open_photo(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


# --- 2. Tesseract -------------------------------------------------------------------------

def tesseract_ready() -> tuple[bool, str]:
    """(ready, why not). Finds the program on PATH or in its usual Windows folder."""
    try:
        import pytesseract
    except ImportError:
        return False, "pytesseract is not installed (uv sync --group dev)"
    if not shutil.which("tesseract") and TESSERACT_WINDOWS.is_file():
        pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_WINDOWS)
    try:
        languages = pytesseract.get_languages()
    except Exception:  # noqa: BLE001 - TesseractNotFoundError, or the program fails to start
        return False, "the Tesseract program is not installed (winget install UB-Mannheim.TesseractOCR)"
    if TESSERACT_LANG not in languages:
        return False, f"Tesseract has no '{TESSERACT_LANG}' language data (it has: {', '.join(languages)})"
    return True, ""


def ocr(img: Image.Image) -> tuple[str, float]:
    """Tesseract on the crop → (text, seconds). Grey, contrast stretched, small crops scaled up."""
    import pytesseract

    grey = ImageOps.autocontrast(img.convert("L"))
    if grey.height < TESSERACT_MIN_HEIGHT:
        scale = min(4.0, TESSERACT_MIN_HEIGHT / grey.height)
        grey = grey.resize((round(grey.width * scale), round(grey.height * scale)), Image.LANCZOS)
    started = time.perf_counter()
    text = pytesseract.image_to_string(grey, lang=TESSERACT_LANG, config=TESSERACT_CONFIG)
    return text.strip(), time.perf_counter() - started


# A space after the decimal separator ("55, 99") is an OCR slip, so it is allowed before 2 decimals.
_AMOUNT = re.compile(
    r"(?<![\d.,])\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?(?![\d])"
    r"|(?<![\d.,])\d+(?:[.,] ?\d{2}|[.,]\d)?(?![\d])"
)


def parse_amount(token: str) -> tuple[float, bool]:
    """One number as printed → (value, formatted). `formatted` = it has decimals or thousands
    separators, so it looks like money rather than a year or a ticket number.

    "23,50" → 23.5, "1.234,50" → 1234.5, "10,000" → 10000 (3 digits after a lone separator are
    thousands), "9.60" → 9.6, "55, 99" → 55.99, "2018" → (2018, False).
    """
    token = token.replace(" ", "")
    separators = [i for i, c in enumerate(token) if c in ".,"]
    if not separators:
        return float(token), False
    last = separators[-1]
    decimals = len(token) - last - 1
    if decimals == 3 and len({token[i] for i in separators}) == 1:  # "10,000", "1.234.567"
        return float(re.sub(r"[.,]", "", token)), True
    whole = re.sub(r"[.,]", "", token[:last])
    return float(f"{whole}.{token[last + 1:]}"), True


def total_from_text(text: str) -> float | None:
    """The largest money-looking amount in Tesseract's text (a total is at least any subtotal)."""
    amounts = [parse_amount(m) for m in _AMOUNT.findall(text)]
    money = [v for v, formatted in amounts if formatted]
    pool = money or [v for v, _ in amounts]
    return max(pool) if pool else None


# --- 3. Gemini on the crop ----------------------------------------------------------------

class CropTotal(BaseModel):
    total: float | None = Field(description="The final total printed in the crop")
    currency: str | None = Field(description="ISO 4217 code if a currency is shown, e.g. EUR")
    confidence: float = Field(ge=0.0, le=1.0)


def parse_crop(response) -> CropTotal:
    text = getattr(response, "text", None)
    if not text:
        raise ValueError("empty response")
    return CropTotal.model_validate_json(text)


def read_crop(img: Image.Image, source_sha256: str, box: dict) -> tuple[CropTotal | None, dict, str]:
    """Gemini on the crop → (answer or None, usage, error). Cached on the photo, the box and the prompt."""
    from google.genai import types

    prompt = CROP_PROMPT_FILE.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    config = types.GenerateContentConfig(
        system_instruction=prompt,
        response_mime_type="application/json",
        response_schema=CropTotal,
        temperature=0.0,
    )
    contents = [types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/png"), "Read the total in this crop."]
    box_key = {k: box[k] for k in ("x", "y", "width", "height")}
    key = llm.make_key(source_sha256, box_key, CROP_PAD, CROP_PROMPT_VERSION, prompt,
                       json.dumps(CropTotal.model_json_schema(), sort_keys=True))
    try:
        response, usage, _, _ = llm.call(llm.MODEL, contents, config, cache_key=key,
                                         component="vision_crop", check=parse_crop)
    except llm.LLMError as error:
        return None, error.usage, str(error)
    return parse_crop(response), usage, ""


# --- the comparison -----------------------------------------------------------------------

def compare_photo(photo: dict, use_tesseract: bool) -> dict:
    """Run the four methods on one photo → one row of vision_comparison_photos.csv."""
    path = ROOT / photo["image"]
    expected = photo["total_label"]
    row = dict(photo)

    # 4. Gemini on the full image (the app's own vision step; cached since task 5.1)
    q = quality.check(path)
    v = vision.extract(q)
    live = v.usage.get("live") or {}
    row.update({
        "full_total": v.fields.total if v.fields else None,
        "full_conf": v.fields.confidence.total if v.fields else None,
        "full_ok": same_total(expected, v.fields.total if v.fields else None),
        "full_eur": live.get("eur"),
        "full_s": live.get("seconds"),
        "full_error": v.error or "",
    })

    # 1. the detector
    detection = detect(path)
    row["detector_ran"] = detection is not None
    box = best_total_box(detection["predictions"]) if detection else None
    row.update({
        "det_total_boxes": sum(p.get("class") == TOTAL_CLASS for p in detection["predictions"]) if detection else None,
        "det_conf": round(box["confidence"], 3) if box else None,
        "det_box": json.dumps({k: round(box[k]) for k in ("x", "y", "width", "height")}) if box else "",
        "det_classes": ", ".join(sorted({p["class"] for p in detection["predictions"]})) if detection else "",
        "det_s": detection.get("seconds") if detection else None,
    })
    piece = crop(open_photo(path), box) if box else None

    # 2. detector → Tesseract
    row["tess_text"], row["tess_total"], row["tess_ok"], row["tess_s"] = "", None, None, None
    if use_tesseract and detection is not None:
        if piece is not None:
            text, seconds = ocr(piece)
            row["tess_text"], row["tess_s"] = text.replace("\n", " | "), round(seconds, 3)
            row["tess_total"] = total_from_text(text)
        row["tess_ok"] = same_total(expected, row["tess_total"])

    # 3. detector → Gemini on the crop
    row.update({"crop_total": None, "crop_conf": None, "crop_ok": None, "crop_eur": None, "crop_s": None,
                "crop_error": ""})
    if detection is not None:
        if piece is not None:
            answer, usage, error = read_crop(piece, q.source_sha256, box)
            live = usage.get("live") or {}
            row.update({
                "crop_total": answer.total if answer else None,
                "crop_conf": answer.confidence if answer else None,
                "crop_eur": live.get("eur"),
                "crop_s": live.get("seconds"),
                "crop_error": error,
            })
        row["crop_ok"] = same_total(expected, row["crop_total"])
    return row


GROUPS = [
    ("Spanish receipts", lambda t: t.group != "foreign"),
    ("phone photos", lambda t: t.group == "phone photo"),
    ("photocopies", lambda t: t.group == "photocopy"),
    ("foreign (detector's dataset)", lambda t: t.group == "foreign"),
]


def summary(table: pd.DataFrame, use_tesseract: bool) -> pd.DataFrame:
    """One row per method and photo group: box rate and confidence (methods 1-3), total accuracy
    (2-4), median seconds and mean € per photo (the whole chain: detector + reader)."""
    rows = []
    for group, select in GROUPS:
        sub = table[select(table)]
        detected = sub[sub.detector_ran]
        with_box = detected[detected.det_conf.notna()]
        box_rate = len(with_box) / len(detected) if len(detected) else None
        box_conf = with_box.det_conf.mean() if len(with_box) else None

        def line(method: str, ok_col: str | None, seconds: pd.Series, eur: pd.Series | None, base: pd.DataFrame):
            ok = base[ok_col].dropna().astype(bool) if ok_col else pd.Series(dtype=bool)
            ok_box = base.loc[base.det_conf.notna(), ok_col].dropna().astype(bool) if ok_col and method != "full" else None
            rows.append({
                "method": METHODS[method],
                "photos": group,
                "images": len(base),
                "box_rate": _r(box_rate) if method != "full" else None,
                "mean_box_conf": _r(box_conf) if method != "full" else None,
                "total_accuracy": _r(ok.mean()) if len(ok) else None,
                "total_right": int(ok.sum()) if len(ok) else None,
                "accuracy_when_box": _r(ok_box.mean()) if ok_box is not None and len(ok_box) else None,
                "median_s": _r(statistics.median(seconds.dropna())) if seconds.notna().any() else None,
                "mean_eur": round(eur.mean(), 6) if eur is not None and eur.notna().any() else (0.0 if method in ("detector", "tesseract") else None),
            })

        if len(detected):
            line("detector", None, detected.det_s, None, detected)
            if use_tesseract:
                line("tesseract", "tess_ok", detected.det_s + detected.tess_s.fillna(0), None, detected)
            line("crop", "crop_ok", detected.det_s + detected.crop_s.fillna(0), detected.crop_eur.fillna(0), detected)
        line("full", "full_ok", sub.full_s, sub.full_eur, sub)
    return pd.DataFrame(rows)


def _r(value) -> float | None:
    return None if value is None or pd.isna(value) else round(float(value), 3)


def main() -> None:
    env.load_env()
    llm.PATIENT = True  # offline batch: wait out Gemini's free-tier quota
    use_tesseract, why = tesseract_ready()
    if not use_tesseract:
        print(f"Warning: skipping method 2 (Tesseract): {why}.")
    if not os.environ.get("ROBOFLOW_API_KEY", "").strip():
        print("Warning: no ROBOFLOW_API_KEY; methods 1-3 use the cache in eval/cache/roboflow/ only.")

    rows = []
    todo = photos()
    for i, photo in enumerate(todo, 1):
        print(f"  {i}/{len(todo)} {photo['image']}", end="\r", flush=True)
        rows.append(compare_photo(photo, use_tesseract))
    table = pd.DataFrame(rows)
    table.to_csv(PHOTOS, index=False)
    if not table.detector_ran.all():
        print(f"\nWarning: the detector didn't run on {int((~table.detector_ran).sum())} photos; "
              "methods 1-3 are left out for those.")

    result = summary(table, use_tesseract)
    result.to_csv(COMPARISON, index=False)
    print(f"\nWrote {COMPARISON.relative_to(ROOT)} and {PHOTOS.relative_to(ROOT)} ({len(table)} photos).\n")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
