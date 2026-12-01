"""Build the reference set: eval/reference.csv and its input files (REQ-19.2).

The reference set is "what normal inputs look like" for the drift check. We have
a real second photo (`rNNb.jpg`) for 15 receipts; for the others, and to reach
30+, this script makes one mild variant `rNNv.jpg` of an existing photo:
a small rotation and perspective change, +-10 % light and contrast, a small crop
and a JPEG re-save. It never downscales, because several photos are already of
poor quality. The strong changes (dark, blurred, rotated) belong to the shifted
set instead (eval/make_shifted.py), so the two sets stay apart.

Each reference input is a copy named `<photo>__<trip>.jpg`, like the cases, and
none of them is a file used in eval/cases.csv.

    uv run python eval/make_variants.py
"""

import csv
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "eval" / "inputs"
REFERENCE = ROOT / "eval" / "reference.csv"

# Real second photos. Óptica (r18-r20) is left out: its €400-€2,000 totals would
# distort the log_total feature. Receipts no trip covers get the nearest trip in
# the same area; the trip does not change any drift feature.
REAL_SECOND = [
    ("r14b", "T-101"), ("r15b", "T-101"), ("r16b", "T-101"), ("r17b", "T-101"),
    ("r21b", "T-101"), ("r22b", "T-102"), ("r23b", "T-105"), ("r24b", "T-106"),
    ("r25b", "T-103"), ("r26b", "T-103"), ("r27b", "T-101"), ("r28b", "T-111"),
]
# Variants: from the only photo for the photocopies (r03 and r08 are out of scope,
# so not "normal"), and from the second photo where there is one, so that a
# variant is never a near-copy of a case input.
VARIANTS = [
    ("r01a", "T-108"), ("r02a", "T-109"), ("r04a", "T-110"), ("r05a", "T-103"),
    ("r06a", "T-109"), ("r07a", "T-108"), ("r09a", "T-106"), ("r10a", "T-109"),
    ("r11a", "T-105"), ("r12a", "T-104"), ("r13a", "T-111"),
    ("r14b", "T-101"), ("r15b", "T-101"), ("r16b", "T-101"), ("r17b", "T-101"),
    ("r21b", "T-101"), ("r22b", "T-102"), ("r25b", "T-103"), ("r27b", "T-101"),
    ("r28b", "T-111"),
]

SMALL = 600  # photos with a shorter side below this are photocopies: no crop, gentler JPEG


def border_colour(im: Image.Image) -> tuple[int, ...]:
    """Median colour of the outer 2 % of the image, used to fill the corners after a rotation."""
    a = np.asarray(im)
    k = max(2, min(a.shape[:2]) // 50)
    edge = np.concatenate([a[:k].reshape(-1, 3), a[-k:].reshape(-1, 3), a[:, :k].reshape(-1, 3), a[:, -k:].reshape(-1, 3)])
    return tuple(int(v) for v in np.median(edge, axis=0))


def perspective_coeffs(src: list[tuple[float, float]], dst: list[tuple[float, float]]) -> list[float]:
    """Coefficients for Image.transform(PERSPECTIVE) mapping output points dst to input points src."""
    rows = []
    for (x, y), (u, v) in zip(dst, src):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    return np.linalg.solve(np.array(rows, float), np.array(src, float).reshape(8)).tolist()


def mild_variant(im: Image.Image, rng: random.Random) -> tuple[Image.Image, int, str]:
    """Return the variant, the JPEG quality to save it with, and a one-line description."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    small = min(w, h) < SMALL
    fill = border_colour(im)

    angle = rng.uniform(1.0, 5.0) * rng.choice([-1, 1])
    im = im.rotate(angle, resample=Image.BICUBIC, fillcolor=fill)

    d = 0.03 * min(w, h)  # corners move by up to 3 % of the shorter side
    corners = [(0, 0), (w, 0), (w, h), (0, h)]
    moved = [(x + rng.uniform(-d, d), y + rng.uniform(-d, d)) for x, y in corners]
    im = im.transform((w, h), Image.PERSPECTIVE, perspective_coeffs(moved, corners), Image.BICUBIC, fillcolor=fill)

    bright, contrast = rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1)
    im = ImageEnhance.Brightness(im).enhance(bright)
    im = ImageEnhance.Contrast(im).enhance(contrast)

    crop = 0.0 if small else rng.uniform(0.0, 0.03)
    if crop:
        dx, dy = int(w * crop), int(h * crop)
        im = im.crop((dx, dy, w - dx, h - dy))

    quality = rng.randint(88, 95) if small else rng.randint(78, 92)
    note = f"rot {angle:+.1f}deg, light x{bright:.2f}, contrast x{contrast:.2f}, crop {crop:.1%}, jpeg q{quality}"
    return im, quality, note


def main() -> None:
    inputs = []
    for photo, trip in REAL_SECOND:
        dst = INPUTS / f"{photo}__{trip}.jpg"
        shutil.copyfile(INPUTS / f"{photo}.jpg", dst)
        inputs.append(dst)
    for photo, trip in VARIANTS:
        rng = random.Random(f"variant-{photo}")  # fixed seed per photo: the same file every run
        im, quality, note = mild_variant(Image.open(INPUTS / f"{photo}.jpg"), rng)
        base = INPUTS / f"{photo[:3]}v.jpg"
        im.save(base, quality=quality)
        dst = INPUTS / f"{base.stem}__{trip}.jpg"
        shutil.copyfile(base, dst)
        inputs.append(dst)
        print(f"{base.name} from {photo}: {note}")

    with open(ROOT / "eval" / "cases.csv", encoding="utf-8") as f:
        used = {row["input"] for row in csv.DictReader(f)}
    rel = [p.relative_to(ROOT).as_posix() for p in inputs]
    clash = sorted(set(rel) & used)
    assert not clash, f"reference inputs also in cases.csv: {clash}"

    with open(REFERENCE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["input"])
        w.writerows([r] for r in rel)
    print(f"Wrote {REFERENCE.relative_to(ROOT)}: {len(rel)} inputs ({len(REAL_SECOND)} real second photos, {len(VARIANTS)} variants).")


if __name__ == "__main__":
    main()
