"""Component A — VISION: what the painting looks like.

Three views of one image, all of which feed the tabular component (tabular.py):

A1  embed(img)     DINOv2-small (self-supervised ViT-S/14) exported to ONNX,
                   vector = [CLS, mean of patch tokens], L2-normalised, 768-d.
                   Same recipe as the MdP project (src/prado/vision/embed.py),
                   so the collection's vectors and an upload's are comparable.
A2  motifs(img)    Gemini vision tags which of a fixed vocabulary of motifs and
                   symbols (skull, crown, halo...) appear. Structured JSON, cached
                   by image hash; if the key or the API is missing, it returns no
                   tags and says so instead of failing the request.
A3  measures(img)  Colour, light and image-quality numbers, ported from MdP's
                   measure.py / quality.py (OKLab, border crop, padding mask).

Ported code: Jimena Sanchez, "Computational Analysis of MdP" (src/prado/vision/
measure.py, quality.py, embed.py), copied here because Render cannot import it.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
ONNX_FILE = ASSETS / "dinov2s_int8.onnx"
CACHE_FILE = ROOT / "eval" / "gemini_cache.json"

EMBED_VERSION = "dinov2s-onnx-int8-v1"
MEASURE_VERSION = "mdp-crop-v4-port-v1"
MOTIF_PROMPT_VERSION = "motifs-v1"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL") or "gemini-3.1-flash-lite"
# Paid-tier list prices for gemini-3.1-flash-lite, USD per 1M tokens (aistudio.google.com/docs/pricing,
# checked 2026-12-01), converted at 0.92 €/$. On the free tier (no billing on the key's project) it costs 0.
GEMINI_PRICE_EUR = {"input": 0.25 * 0.92 / 1e6, "output": 1.50 * 0.92 / 1e6}
WORK_LONG_SIDE = 1024          # MdP measured every plate at this size

# --- motif vocabulary -----------------------------------------------------------
# English tag -> Wikidata `depicts` labels (Spanish, as in the Prado catalogue) that
# count as the same motif. The labels are the ground truth for evaluating A2 and
# the motif features of collection works in tabular.py.
MOTIFS: dict[str, list[str]] = {
    "book": ["libro", "Biblia", "documento", "carta"],
    "sword": ["espada", "arma", "cuchillo"],
    "armour": ["armadura", "casco de combate"],
    "crown": ["corona"],
    "sceptre_orb": ["cetro", "Orbe", "trono"],
    "cross": ["cruz", "crucifijo"],
    "skull": ["cráneo", "calavera"],
    "angel": ["ángel", "querubín", "putto"],
    "christ_child": ["Niño Jesús"],
    "virgin_mary": ["Virgen María"],
    "christ": ["Jesús de Nazaret", "crucifixión de Jesús"],
    "ship": ["transporte acuático", "bote", "barco", "embarcación de vela", "navío"],
    "horse": ["caballo"],
    "dog": ["perro", "Mastín español"],
    "musical_instrument": ["laúd", "violín", "guitarra", "trompeta", "natural trumpet",
                           "instrumento musical", "arpa"],
    "table": ["mesa"],
    "fan": ["abanico"],
    "hat": ["sombrero"],
    "coat_of_arms_flag": ["escudo de armas", "bandera", "escudo"],
    "order_insignia": ["Orden de Carlos III", "Vellocino de oro", "Orden de Isabel la Católica",
                       "Orden del Espíritu Santo"],
    "jewellery": ["gema", "collar", "perla", "joya"],
    "mirror": ["espejo"],
    "candle": ["vela"],
    "hourglass_clock": ["reloj de arena", "reloj"],
    "bread_food": ["pan", "fruta", "uva", "pescado", "comida"],
    "wine_vessel": ["vino", "vaso", "botella", "recipiente", "cáliz", "jarra"],
    "flowers": ["flor", "rosa", "jarrón con flores"],
    "nude": ["desnudo", "mujer desnuda"],
    "lance_spear": ["lanza", "pica"],
    "firearm": ["arma de fuego", "escopeta", "cañón"],
    "painter_tools": ["paleta", "pincel", "caballete", "lienzo"],
    "landscape_trees": ["árbol", "paisaje", "jardín", "bosque"],
    "architecture": ["puente", "fuente", "edificio", "iglesia", "columna"],
}
MOTIF_NAMES = list(MOTIFS)

# --- colour conversion (Björn Ottosson, 2020), from MdP measure.py ---------------
# float32 throughout: a 1024 px plate in float64 costs ~20 MB per array, and the
# app must fit in Render's 512 MB (results differ from float64 by < 1e-5).
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float32)
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float32)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / np.float32(12.92),
                    ((c + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4)).astype(np.float32)


def rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    lms = srgb_to_linear(rgb) @ _M1.T
    return np.cbrt(lms) @ _M2.T


def border_crop(img: np.ndarray, tol_diff=0.03, tol_std=0.012, max_frac=0.15, step_min=0.02):
    """(top, bottom, left, right) trimming flat uniform borders. MdP crop-v4."""
    h, w, _ = img.shape
    edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    ref = np.median(edge, axis=0)
    if rgb_to_oklab(ref)[0] < 0.2:
        max_frac = min(max_frac, 0.02)

    def is_border(line):
        return (np.abs(line - ref).mean() < tol_diff) and (line.std(axis=0).mean() < tol_std)

    top = 0
    while top < h * max_frac and is_border(img[top]):
        top += 1
    bottom = h
    while h - bottom < h * max_frac and is_border(img[bottom - 1]):
        bottom -= 1
    left = 0
    while left < w * max_frac and is_border(img[:, left]):
        left += 1
    right = w
    while w - right < w * max_frac and is_border(img[:, right - 1]):
        right -= 1
    L = rgb_to_oklab(img)[..., 0].copy()

    def keep(outside, inside):
        step = np.median(np.abs(inside.mean(axis=0) - outside.mean(axis=0)))
        return step >= step_min or float(outside.mean()) >= 0.95

    if top > max(3, 0.01 * h) and not keep(L[top - 4:top], L[top:top + 4]):
        top = 0
    if h - bottom > max(3, 0.01 * h) and not keep(L[bottom:bottom + 4], L[bottom - 4:bottom]):
        bottom = h
    if left > max(3, 0.01 * w) and not keep(L[:, left - 4:left].T, L[:, left:left + 4].T):
        left = 0
    if w - right > max(3, 0.01 * w) and not keep(L[:, right:right + 4].T, L[:, right - 4:right].T):
        right = w
    return top, bottom, left, right


def background_mask(crop: np.ndarray, tol: float = 0.03) -> np.ndarray:
    """True where a pixel is flat light padding connected to the edge (ovals, arches)."""
    from scipy import ndimage
    h, w, _ = crop.shape
    edge = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    ref = np.median(edge, axis=0)
    if rgb_to_oklab(ref)[0] < 0.85:
        return np.zeros((h, w), dtype=bool)
    near = (np.abs(crop - ref) < tol).all(axis=-1)
    local_std = np.sqrt(np.clip(ndimage.uniform_filter((crop ** 2).mean(-1), 3)
                                - ndimage.uniform_filter(crop.mean(-1), 3) ** 2, 0, None))
    near &= local_std < 0.01
    lab_, _n = ndimage.label(near)
    border_ids = np.unique(np.concatenate([lab_[0], lab_[-1], lab_[:, 0], lab_[:, -1]]))
    border_ids = border_ids[border_ids > 0]
    mask = np.isin(lab_, border_ids)
    return mask if mask.mean() > 0.005 else np.zeros_like(mask)


# --- loading ---------------------------------------------------------------------
def load_image(path) -> Image.Image:
    """RGB image with its long side at WORK_LONG_SIDE (never upscaled)."""
    im = Image.open(path)
    im = im.convert("RGB")
    long_side = max(im.size)
    if long_side > WORK_LONG_SIDE:
        s = WORK_LONG_SIDE / long_side
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    return im


def prepare(im: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Cropped float RGB plate and its padding mask."""
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    t, b, l, r = border_crop(rgb)
    crop = rgb[t:b, l:r]
    return crop, background_mask(crop)


# --- A3: measures ----------------------------------------------------------------
def measures(crop: np.ndarray, bg: np.ndarray, orig_size: tuple[int, int]) -> dict:
    from scipy import ndimage
    lab_img = rgb_to_oklab(crop)
    lab = lab_img[~bg]
    L = lab[:, 0]
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    p01, p05, p95, p99 = np.percentile(L, [1, 5, 95, 99])
    dark, bright = float((L < 0.30).mean()), float((L > 0.80).mean())
    lap = ndimage.laplace(lab_img[..., 0])
    w, h = orig_size
    return {
        "mean_L": round(float(L.mean()), 4),
        "contrast_rms": round(float(L.std()), 4),
        "dark_share": round(dark, 4),
        "bright_share": round(bright, 4),
        "chiaroscuro_index": round((dark + bright) * float(p95 - p05), 4),
        "mean_chroma": round(float(chroma.mean()), 4),
        "mean_a": round(float(lab[:, 1].mean()), 4),
        "mean_b": round(float(lab[:, 2].mean()), 4),
        "blur_lapvar": round(float(lap[~bg].var()), 6),
        "dynamic_range": round(float(p99 - p01), 4),
        "aspect_w_over_h": round(w / h, 4),
    }


# --- A1: embedding -----------------------------------------------------------------
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _pixel_values(crop: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """MdP prepared_image + the Hugging Face DINOv2 processor (short side 256, centre 224)."""
    a = crop
    if bg.any():
        a = a.copy()
        a[bg] = a[~bg].mean(axis=0)
    im = Image.fromarray((a * 255).astype(np.uint8))
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(256, int(w * s)) if w >= h else 256,
                    256 if w >= h else max(256, int(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = int(round((w - 224) / 2)), int(round((h - 224) / 2))
    im = im.crop((left, top, left + 224, top + 224))
    x = (np.asarray(im, dtype=np.float32) / 255.0 - _MEAN) / _STD
    return x.transpose(2, 0, 1)[None]


@lru_cache(maxsize=2)
def _session(path: str):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def embed(crop: np.ndarray, bg: np.ndarray, model_path: Path = ONNX_FILE) -> np.ndarray:
    sess = _session(str(model_path))
    v = sess.run(None, {"pixel_values": _pixel_values(crop, bg)})[0][0]
    return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)


# --- A2: motifs (Gemini) ---------------------------------------------------------
_lock = threading.Lock()
_cache: dict | None = None

PROMPT = (
    "You are helping a museum curator catalogue a painting. Look at the image and say "
    "which of these motifs are clearly visible. Only use these tags: "
    + ", ".join(MOTIF_NAMES)
    + ". For each motif you see, give a confidence between 0 and 1. Also say whether the "
    "image is a photograph or scan of a painting at all (is_painting). Return JSON only."
)


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(CACHE_FILE.read_text())
        except (OSError, ValueError):
            _cache = {}
    return _cache


def save_cache() -> None:
    """Write the Gemini cache to eval/ (used by evaluate.py so re-runs cost nothing)."""
    with _lock:
        CACHE_FILE.write_text(json.dumps(_load_cache(), indent=0, sort_keys=True))


def motifs(im: Image.Image) -> dict:
    """{"tags": {motif: conf}, "is_painting": bool|None, "tokens": int, "cost_eur": float,
    "status": "ok"|"cached"|"no_key"|"error: ..."}"""
    buf = io.BytesIO()
    small = im.copy()
    small.thumbnail((768, 768))
    small.save(buf, format="JPEG", quality=88)
    data = buf.getvalue()
    key = f"{GEMINI_MODEL}|{MOTIF_PROMPT_VERSION}|{hashlib.sha256(data).hexdigest()}"
    with _lock:
        hit = _load_cache().get(key)
    if hit is not None:
        return hit | {"status": "cached", "tokens": 0, "cost_eur": 0.0}
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"tags": {}, "is_painting": None, "tokens": 0, "cost_eur": 0.0, "status": "no_key"}
    try:
        from google import genai
        from google.genai import types
        schema = {
            "type": "OBJECT",
            "properties": {
                "is_painting": {"type": "BOOLEAN"},
                "motifs": {"type": "ARRAY", "items": {
                    "type": "OBJECT",
                    "properties": {"tag": {"type": "STRING", "enum": MOTIF_NAMES},
                                   "confidence": {"type": "NUMBER"}},
                    "required": ["tag", "confidence"]}},
            },
            "required": ["is_painting", "motifs"],
        }
        client = genai.Client(api_key=api_key,
                              http_options=types.HttpOptions(timeout=TIMEOUT_S * 1000))
        config = types.GenerateContentConfig(
            temperature=0, response_mime_type="application/json", response_schema=schema,
            thinking_config=types.ThinkingConfig(thinking_budget=0))
        for attempt in range(MAX_ATTEMPTS):      # back off on rate limits (429), overload (503), timeouts
            try:
                resp = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=[types.Part.from_bytes(data=data, mime_type="image/jpeg"), PROMPT],
                    config=config)
                break
            except Exception as e:
                retryable = "429" in str(e) or "503" in str(e) or "Timeout" in type(e).__name__
                if not retryable or attempt == MAX_ATTEMPTS - 1:
                    raise
                time.sleep(RETRY_WAIT_S * (attempt + 1))
        parsed = json.loads(resp.text)
        tags = {}
        for m in parsed.get("motifs", []):
            if m.get("tag") in MOTIFS:
                tags[m["tag"]] = round(float(m.get("confidence", 0)), 3)
        u = resp.usage_metadata
        t_in = int(getattr(u, "prompt_token_count", 0) or 0)
        t_out = int(getattr(u, "candidates_token_count", 0) or 0)
        out = {"tags": tags, "is_painting": bool(parsed.get("is_painting", True))}
        with _lock:
            _load_cache()[key] = out
        return out | {"status": "ok", "tokens": t_in + t_out,
                      "cost_eur": t_in * GEMINI_PRICE_EUR["input"] + t_out * GEMINI_PRICE_EUR["output"]}
    except Exception as e:  # the request still gets an answer, without motifs
        return {"tags": {}, "is_painting": None, "tokens": 0, "cost_eur": 0.0,
                "status": f"error: {type(e).__name__}: {str(e)[:120]}"}


MOTIF_MIN_CONF = 0.5
MAX_ATTEMPTS = int(os.environ.get("GEMINI_MAX_ATTEMPTS", "2"))   # online: one retry, keep latency low
RETRY_WAIT_S = 5
TIMEOUT_S = int(os.environ.get("GEMINI_TIMEOUT_S", "20"))   # never hang a request on a stalled connection


def motif_flags(tags: dict) -> dict[str, int]:
    return {m: int(tags.get(m, 0) >= MOTIF_MIN_CONF) for m in MOTIF_NAMES}


def see(path) -> dict:
    """Run the whole vision component on one image file."""
    im = Image.open(path)
    orig_size = im.size
    im = load_image(path)
    crop, bg = prepare(im)
    return {
        "measures": measures(crop, bg, orig_size),
        "embedding": embed(crop, bg),
        "motifs": motifs(im),
        "versions": {"embed": EMBED_VERSION, "measures": MEASURE_VERSION,
                     "motifs": f"{GEMINI_MODEL}/{MOTIF_PROMPT_VERSION}"},
    }
