"""
Quality gate (COMP-3): image statistics before any model call, and the copy sent to Gemini.
Only PIL and numpy, so it fits in Render's 512 MB (REQ-2.3).

    q = quality.check("eval/inputs/r14b__T-101.jpg")
    q.passed, q.failed    # e.g. False, ["blur"] -> guardrails send it to review (LOW_IMAGE_QUALITY)
    q.stats               # {"brightness", "contrast", "blur", "width", "height"}
    q.jpeg                # RGB JPEG, longest side <= 1,600 px, for the vision step
    q.source_sha256       # hash of the file as uploaded: the vision cache key

Statistics (REQ-2.1), on a grey copy with its longest side downscaled to <= 1,000 px, so that
blur is comparable between big phone photos and small ones:
- brightness: mean grey level, 0-255
- contrast:   standard deviation of the grey levels
- blur:       variance of the 3x3 Laplacian (low = blurred)
- width, height: of the original image, after the EXIF rotation

The vision cache is keyed by the hash of the uploaded file, not of `jpeg`: the re-encoded JPEG
can change between Pillow versions, and the professor's install must still hit the cache.
"""

import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# Set in task 5.7 (2026-11-30) from the 32 photos of the reference set, whose worst values are
# brightness 69.2, contrast 21.6, blur 160.3, short side 252 px. Gemini reads every one of them
# correctly (task 5.1), so each threshold sits just below that minimum: a readable photo is never
# sent to review for quality. The plain 2nd percentile (71, 23, 211, 254) was rejected: with 32
# photos it is the second-lowest value, so it flagged 4 readable reference photos and 4 cases
# (c13 among them) and split the ~255 px photocopies at random. These values catch 8 of the 10
# synthetic shifted photos (every dark and every blurred one); sideways and tilted photos pass,
# and Gemini reads them. REPORT.md justifies them.
MIN_BRIGHTNESS = 60.0
MIN_CONTRAST = 20.0
MIN_BLUR = 150.0
MIN_SIDE = 200  # lets the photocopies (252-260 px on the short side) in
THRESHOLDS_VERSION = "ref-min-v1"

STATS_SIDE = 1000  # longest side of the grey copy the statistics are computed on
MODEL_SIDE = 1600  # longest side of the copy sent to Gemini
JPEG_QUALITY = 85


@dataclass
class Quality:
    passed: bool
    failed: list[str]  # names of the statistics below their threshold, or ["unreadable"]
    stats: dict[str, float] = field(default_factory=dict)  # empty if unreadable, never NaN
    jpeg: bytes = b""
    source_sha256: str = ""

    def summary(self) -> dict:
        """What goes into the log record's outputs["quality"] (no image bytes)."""
        return {
            "passed": self.passed,
            "failed": self.failed,
            "stats": {k: round(v, 2) for k, v in self.stats.items()},
            "thresholds": THRESHOLDS_VERSION,
        }


def check(path: str | Path) -> Quality:
    """Open the image, compute its statistics, apply the thresholds, make the model copy."""
    data = Path(path).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    try:
        img = load(data)
    except Exception:  # noqa: BLE001 - not an image, truncated, or too big for PIL
        return Quality(passed=False, failed=["unreadable"], source_sha256=sha)
    s = stats(img)
    ok, failed = passes(s)
    return Quality(passed=ok, failed=failed, stats=s, jpeg=for_model(img), source_sha256=sha)


def load(data: bytes) -> Image.Image:
    """Decode, apply the EXIF orientation, and flatten to RGB (transparency → white)."""
    img = Image.open(io.BytesIO(data))
    img.load()
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        background = Image.new("RGB", img.size, "white")
        background.paste(img, mask=img.getchannel("A"))
        return background
    if img.mode.startswith("I;16") or img.mode in ("I", "F"):  # 16-bit and float greys
        arr = np.asarray(img, dtype=np.float32)
        top = float(arr.max()) or 1.0
        img = Image.fromarray((arr * (255.0 / top)).clip(0, 255).astype(np.uint8))
    return img.convert("RGB")


def stats(img: Image.Image) -> dict[str, float]:
    """Brightness, contrast, blur (on a grey copy ≤1,000 px), and the original width and height."""
    grey = img.convert("L")
    grey.thumbnail((STATS_SIDE, STATS_SIDE), Image.Resampling.LANCZOS)
    g = np.asarray(grey, dtype=np.float32)
    return {
        "brightness": float(g.mean()),
        "contrast": float(g.std()),
        "blur": laplacian_variance(g),
        "width": float(img.width),
        "height": float(img.height),
    }


def laplacian_variance(g: np.ndarray) -> float:
    """Variance of the 3x3 Laplacian [[0,1,0],[1,-4,1],[0,1,0]], by numpy slicing."""
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(lap.var())


def passes(s: dict[str, float]) -> tuple[bool, list[str]]:
    """(passed, names of the statistics below their threshold)."""
    failed = [
        name
        for name, value, minimum in (
            ("brightness", s["brightness"], MIN_BRIGHTNESS),
            ("contrast", s["contrast"], MIN_CONTRAST),
            ("blur", s["blur"], MIN_BLUR),
            ("size", min(s["width"], s["height"]), MIN_SIDE),
        )
        if value < minimum
    ]
    return not failed, failed


def for_model(img: Image.Image) -> bytes:
    """RGB JPEG with the longest side ≤1,600 px (quality 85), for Gemini."""
    copy = img.copy()
    copy.thumbnail((MODEL_SIDE, MODEL_SIDE), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    copy.save(out, format="JPEG", quality=JPEG_QUALITY)
    return out.getvalue()
