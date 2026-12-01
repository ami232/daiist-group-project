"""
Pick the fixed example images and copy them into eval/inputs/. Run once; the output is committed.

    uv run python scripts/select_examples.py /path/to/MARS20/data

Where the images come from
- Only images from MAR20's official *test* split are used: the ids in
  eval/vision/vision_predictions.csv, which our teammate's v3 model never trained on.
- Ground-truth aircraft types come from the MAR20 expert annotations, read from the
  public MARS20 release on Hugging Face (https://huggingface.co/datasets/yubaiscat/MARS20,
  licence AFL-3.0), which keeps MAR20's image ids. They are saved in
  eval/vision/mar20_labels_heldout.csv.

How they are picked
- By ground truth only, never by whether the model gets them right, with a fixed seed,
  so the examples are not cherry-picked.
- The roles (normal / hard / review / out-of-scope / reference / shifted) follow the
  rules in pick() below. The questions are written separately, in eval/cases.csv.
"""

import io
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "eval" / "vision" / "mar20_labels_heldout.csv"
INPUTS = ROOT / "eval" / "inputs"
SELECTION = ROOT / "scripts" / "selection.json"
SEED = 7
DARKEN = 0.35  # brightness factor for the shifted (drift demo) images


def pick() -> dict[str, list[str]]:
    labels = pd.read_csv(LABELS, dtype=str)
    labels["types"] = labels["types"].str.split(";")
    labels["n_classes"] = labels["types"].apply(lambda t: len(set(t)))
    labels["major"] = labels["types"].apply(lambda t: Counter(t).most_common(1)[0][0])
    labels["major_share"] = labels["types"].apply(lambda t: Counter(t).most_common(1)[0][1] / len(t))
    rng = random.Random(SEED)
    used: set[str] = set()

    def take(pool: pd.DataFrame, n: int) -> list[str]:
        ids = sorted(set(pool["image_id"]) - used, key=int)
        chosen = rng.sample(ids, n)
        used.update(chosen)
        return chosen

    single = labels[labels["n_classes"] == 1]
    per_class = single["major"].value_counts()
    common = sorted(per_class[per_class >= 25].index)   # 12 classes with many held-out images
    rare = sorted(per_class[per_class < 25].index)      # the rarer classes

    normal = [x for c in common for x in take(single[single["major"] == c], 1)]
    normal += take(single[single["major"].isin(common)], 4)
    hard = [x for c in rng.sample(rare, 8) for x in take(single[single["major"] == c], 1)]
    mixed = labels[(labels["n_classes"] >= 2) & (labels["major_share"] < 0.6)]
    review_mixed = take(mixed, 4)
    review_unanswerable = take(single[single["major"].isin(common)], 3)
    out_of_scope = take(single, 5)
    reference = take(labels, 36)       # all held-out images, mixed ones included: normal traffic
    shifted = take(labels, 12)
    return {
        "normal": normal, "hard": hard, "review_mixed": review_mixed,
        "review_unanswerable": review_unanswerable, "out_of_scope": out_of_scope,
        "reference": reference, "shifted": shifted,
    }


def images_by_id(mars20_dir: Path, wanted: set[str]) -> dict[str, bytes]:
    import pyarrow.parquet as pq

    found = {}
    for split in ("train", "validation", "test"):
        table = pq.read_table(mars20_dir / f"{split}.parquet", columns=["id", "image"]).to_pandas()
        for row in table.itertuples():
            if str(row.id) in wanted:
                found[str(row.id)] = row.image["bytes"]
    return found


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    selection = pick()
    wanted = {x for ids in selection.values() for x in ids}
    images = images_by_id(Path(sys.argv[1]), wanted)
    if missing := wanted - set(images):
        raise SystemExit(f"Images not found in MARS20: {sorted(missing)}")
    (INPUTS / "shifted").mkdir(parents=True, exist_ok=True)
    for role, ids in selection.items():
        for image_id in ids:
            image = Image.open(io.BytesIO(images[image_id])).convert("RGB")
            if role == "shifted":
                ImageEnhance.Brightness(image).enhance(DARKEN).save(INPUTS / "shifted" / f"dark_{image_id}.jpg", quality=90)
            else:
                image.save(INPUTS / f"mar20_{image_id}.jpg", quality=90)
    SELECTION.write_text(json.dumps(selection, indent=1))
    print({role: len(ids) for role, ids in selection.items()})


if __name__ == "__main__":
    main()
