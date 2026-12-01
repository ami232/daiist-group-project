"""Build the shifted set for the drift demo: eval/shifted.csv and its input files (REQ-19.3).

Two kinds of shifted input:
1. Strongly degraded copies of some of our own `a` photos, made here: much darker,
   heavily blurred, or turned sideways. These are far outside the mild changes of
   the reference variants (eval/make_variants.py), so the image features drift.
2. Receipts from outside Spain, from the Roboflow dataset `receipt-rlnml`
   (CC BY 4.0, credited in REPORT.md). They are placed by hand in
   `eval/inputs/foreign/` and listed in FOREIGN below; they shift currency,
   totals and missing fields.

Each input is a copy named `<photo>__<trip>.jpg`, like the cases.

    uv run python eval/make_shifted.py
"""

import csv
import shutil
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "eval" / "inputs"
FOREIGN_DIR = INPUTS / "foreign"
SHIFTED = ROOT / "eval" / "shifted.csv"

# (source photo, trip, shift). Sources are `a` photos of receipts in normal traffic.
SYNTHETIC = [
    ("r15a", "T-101", "dark"),
    ("r21a", "T-101", "dark"),
    ("r27a", "T-101", "dark"),
    ("r22a", "T-102", "dark"),
    ("r14a", "T-101", "blur"),
    ("r16a", "T-101", "blur"),
    ("r23a", "T-105", "blur"),
    ("r17a", "T-101", "sideways"),
    ("r25a", "T-103", "tilt"),
    ("r12a", "T-104", "dark+blur"),
]
# (file in eval/inputs/foreign/, trip). Five receipts from the test split of
# receipt-rlnml v1 (see eval/inputs/foreign/SOURCE.md), all on the New York trip:
# two from the US (USD), one from Malaysia (RM), one from Indonesia (IDR), one
# crumpled US diner receipt. Names and card digits were covered before committing.
FOREIGN = [
    ("f01.jpg", "T-112"),
    ("f02.jpg", "T-112"),
    ("f03.jpg", "T-112"),
    ("f04.jpg", "T-112"),
    ("f05.jpg", "T-112"),
]


def dark(im: Image.Image) -> Image.Image:
    """About a third of the light, as in a dim bar or a photo taken without flash."""
    return ImageEnhance.Brightness(im).enhance(0.35)


def blur(im: Image.Image) -> Image.Image:
    """A strong Gaussian blur, like a shaken or out-of-focus photo."""
    return im.filter(ImageFilter.GaussianBlur(radius=max(2, round(0.004 * max(im.size)))))


SHIFTS = {
    "dark": dark,
    "blur": blur,
    "sideways": lambda im: im.rotate(90, expand=True),
    "tilt": lambda im: im.rotate(25, resample=Image.BICUBIC, expand=True, fillcolor=(40, 40, 40)),
    "dark+blur": lambda im: blur(dark(im)),
}


def main() -> None:
    inputs = []
    for photo, trip, shift in SYNTHETIC:
        im = ImageOps.exif_transpose(Image.open(INPUTS / f"{photo}.jpg")).convert("RGB")
        base = INPUTS / f"{photo[:3]}s.jpg"
        SHIFTS[shift](im).save(base, quality=90)
        dst = INPUTS / f"{base.stem}__{trip}.jpg"
        shutil.copyfile(base, dst)
        inputs.append(dst)
        print(f"{base.name} from {photo}: {shift}")
    for name, trip in FOREIGN:
        src = FOREIGN_DIR / name
        dst = FOREIGN_DIR / f"{src.stem}__{trip}{src.suffix}"
        shutil.copyfile(src, dst)
        inputs.append(dst)

    with open(SHIFTED, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["input"])
        w.writerows([p.relative_to(ROOT).as_posix()] for p in inputs)
    print(f"Wrote {SHIFTED.relative_to(ROOT)}: {len(inputs)} inputs ({len(SYNTHETIC)} synthetic, {len(FOREIGN)} foreign).")


if __name__ == "__main__":
    main()
