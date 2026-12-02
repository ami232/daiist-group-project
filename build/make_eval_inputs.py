"""Write the evaluation, reference and shifted inputs from the holdout. Local only:

    uv run python build/make_eval_inputs.py

All images are public-domain Prado paintings from the holdout (never seen by the
tabular models, not searchable in the app) plus four synthetic non-paintings
drawn here with PIL. No photographs of people, no personal data.

eval/cases.csv      36 cases: 20 normal, 6 hard, 6 review, 4 out_of_scope
eval/reference.csv  50 normal inputs (disjoint from the cases)
eval/shifted.csv    20 holdout paintings photographed "badly on purpose":
                    dim gallery light, washed-out colour, blur, heavy JPEG, low res
eval/inputs/ex_*    a few copies used as examples in the App tab
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data/source/interim/work_1024_full"   # local copy of the Prado images; see SETUP.md
INPUTS = ROOT / "eval/inputs"
SEED = 11
BASELINE = ("Today: manual catalogue and visual search by a curator (~45 min); "
            "for an unattributed work the default guess is the collection's majority "
            "(Spanish, 1600-1649, Religious) and no related works are proposed.")


def _save_file(im: Image.Image, name: str, quality: int = 82) -> str:
    INPUTS.mkdir(parents=True, exist_ok=True)
    im.convert("RGB").save(INPUTS / name, "JPEG", quality=quality, optimize=True)
    return f"eval/inputs/{name}"


def expected(r) -> str:
    parts = [f"school={r.school}" if pd.notna(r.school) else "school=unknown",
             f"period={r.period}", f"genre={r.genre}",
             f"creator={r.creator}" if pd.notna(r.creator) else "creator=unknown"]
    return "; ".join(parts)


def shifted(im: Image.Image, rng) -> Image.Image:
    """A phone photo in a dim gallery: darker, duller, softer, smaller, compressed."""
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.35, 0.5))
    im = ImageEnhance.Color(im).enhance(rng.uniform(0.3, 0.5))
    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(1.5, 2.5)))
    im.thumbnail((560, 560))
    return im


def synthetic(kind: str) -> Image.Image:
    rng = np.random.default_rng(3)
    if kind == "gradient":
        x = np.linspace(0, 1, 800)[None, :, None]
        y = np.linspace(0, 1, 600)[:, None, None]
        a = np.concatenate([x * np.ones_like(y), y * np.ones_like(x), (1 - x) * np.ones_like(y)], 2)
        return Image.fromarray((a * 255).astype(np.uint8))
    if kind == "noise":
        return Image.fromarray(rng.integers(0, 256, (600, 800, 3), dtype=np.uint8))
    im = Image.new("RGB", (900, 600), "white")
    d = ImageDraw.Draw(im)
    if kind == "text":
        for i in range(18):
            d.text((40, 30 + i * 30), "Quarterly inventory report - storage room B - item list "
                   f"{i:02d} - checked", fill="black")
    elif kind == "chart":
        d.line((60, 540, 860, 540), fill="black", width=3)
        d.line((60, 540, 60, 40), fill="black", width=3)
        for i, h in enumerate(rng.integers(80, 460, 10)):
            d.rectangle((90 + i * 75, 540 - h, 140 + i * 75, 540), fill=(40, 90, 200))
    return im


def main():
    col = pd.read_parquet(ROOT / "assets/collection.parquet")
    hold = col[col["holdout"]].sample(frac=1, random_state=SEED)
    auto = hold[hold["attribution_status"] == "autograph_or_unqualified"]
    hard_attr = hold[hold["attribution_status"] != "autograph_or_unqualified"]
    rng = np.random.default_rng(SEED)
    for p in INPUTS.glob("*.jpg"):
        p.unlink()

    it = iter(auto.itertuples())
    cases = []

    index = []          # which holdout painting each input file came from (for component metrics)

    def take(n):
        return [next(it) for _ in range(n)]


    def save(im, name, quality=82, r=None):  # records the source key
        path = _save_file(im, name, quality)
        if r is not None:
            index.append({"input": path, "key": r.key, "catalogue_number": r.catalogue_number})
        return path

    for i, r in enumerate(take(20), 1):
        cases.append({"id": f"n{i:02d}", "input": save(Image.open(WORK / f"{r.key}.jpg"), f"n{i:02d}.jpg", r=r),
                      "kind": "normal", "expected": expected(r), "baseline": BASELINE,
                      "notes": f"holdout {r.catalogue_number}"})
    # hard: anonymous / attributed / copies, and two low-resolution photos
    for i, r in enumerate(hard_attr.head(4).itertuples(), 1):
        cases.append({"id": f"h{i:02d}", "input": save(Image.open(WORK / f"{r.key}.jpg"), f"h{i:02d}.jpg", r=r),
                      "kind": "hard", "expected": expected(r), "baseline": BASELINE,
                      "notes": f"{r.attribution_status} work, holdout {r.catalogue_number}"})
    for j, r in enumerate(take(2), 5):
        im = Image.open(WORK / f"{r.key}.jpg")
        im.thumbnail((180, 180))
        cases.append({"id": f"h{j:02d}", "input": save(im, f"h{j:02d}.jpg", 70, r=r), "kind": "hard",
                      "expected": expected(r), "baseline": BASELINE,
                      "notes": f"tiny 180 px photo, holdout {r.catalogue_number}"})
    # review: details cropped out of a painting -> the product should not be sure
    for i, r in enumerate(take(6), 1):
        im = Image.open(WORK / f"{r.key}.jpg")
        w, h = im.size
        cx, cy, s = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h, 0.22
        box = (int(max(0, cx - s * w)), int(max(0, cy - s * h)), int(min(w, cx + s * w)), int(min(h, cy + s * h)))
        cases.append({"id": f"r{i:02d}", "input": save(im.crop(box), f"r{i:02d}.jpg", r=r), "kind": "review",
                      "expected": "review; " + expected(r), "baseline": BASELINE,
                      "notes": f"detail crop (~20% of the painting), holdout {r.catalogue_number}"})
    for i, kind in enumerate(["gradient", "text", "chart", "noise"], 1):
        cases.append({"id": f"o{i:02d}", "input": save(synthetic(kind), f"o{i:02d}.jpg"), "kind": "out_of_scope",
                      "expected": "out_of_scope", "baseline": "A curator would see at once it is not a painting.",
                      "notes": f"synthetic {kind}, not a painting"})

    ref = [save(Image.open(WORK / f"{r.key}.jpg"), f"ref{i:02d}.jpg", r=r) for i, r in enumerate(take(50), 1)]
    shf = [save(shifted(Image.open(WORK / f"{r.key}.jpg"), rng), f"s{i:02d}.jpg", 35, r=r)
           for i, r in enumerate(take(20), 1)]
    for i, case in enumerate([cases[0], cases[1], cases[2], cases[-3]], 1):
        Image.open(ROOT / case["input"]).save(INPUTS / f"ex_{i}.jpg", quality=82)

    with open(ROOT / "eval/cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["id", "input", "kind", "expected", "baseline", "notes"])
        w.writeheader()
        w.writerows(cases)
    pd.DataFrame(index).to_csv(ROOT / "eval/inputs_index.csv", index=False)
    pd.DataFrame({"input": ref}).to_csv(ROOT / "eval/reference.csv", index=False)
    pd.DataFrame({"input": shf}).to_csv(ROOT / "eval/shifted.csv", index=False)
    size = sum(p.stat().st_size for p in INPUTS.glob("*")) / 1e6
    print(f"{len(cases)} cases, {len(ref)} reference, {len(shf)} shifted; eval/inputs {size:.1f} MB")


if __name__ == "__main__":
    main()
