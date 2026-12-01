"""
How often does the drift alert fire on normal traffic? Writes eval/false_alarms.csv.

    uv run python scripts/false_alarm_rate.py /path/to/MARS20/data

Normal traffic is simulated from held-out MAR20 test images that are NOT in the reference
set: image brightness and contrast from the pixels, detection count and confidence from our
teammate's saved predictions (same detector settings as the app), and English questions
from the same question bank as eval/reference.csv. For window sizes of 20 (the alert's
minimum) and 100 (the alert's window), it draws 1,000 random windows and counts how many
would fire monitor.drift(). No API calls.
"""

import io
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import monitor  # noqa: E402
import pipeline  # noqa: E402

QUESTIONS = pd.read_csv(ROOT / "eval" / "reference.csv")["input"].str.split("|", n=1).str[1].str.strip().unique()


def pool(mars20: Path) -> pd.DataFrame:
    selection = json.loads((ROOT / "scripts" / "selection.json").read_text())
    used = {x for ids in selection.values() for x in ids}
    held = pd.read_csv(ROOT / "eval" / "vision" / "mar20_labels_heldout.csv", dtype=str)["image_id"]
    wanted = set(held) - used
    preds = pd.read_csv(ROOT / "eval" / "vision" / "vision_predictions.csv")
    preds["image_id"] = preds["image"].str.removesuffix(".jpg")
    rows = []
    for split in ("train", "validation", "test"):
        table = pq.read_table(mars20 / f"{split}.parquet", columns=["id", "image"]).to_pandas()
        for row in table.itertuples():
            if str(row.id) not in wanted:
                continue
            gray = np.asarray(Image.open(io.BytesIO(row.image["bytes"])).convert("L"), dtype=float) / 255
            g = preds[preds["image_id"] == str(row.id)]
            counts = Counter(g["predicted_class"])
            dominant = max(counts, key=lambda c: (counts[c], g.loc[g["predicted_class"] == c, "confidence"].sum()))
            rows.append({"brightness": gray.mean(), "contrast": gray.std(), "n_detections": float(len(g)),
                         "confidence": g.loc[g["predicted_class"] == dominant, "confidence"].mean()})
    return pd.DataFrame(rows)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    images = pool(Path(sys.argv[1]))
    reference = monitor.load_reference()
    rng = random.Random(3)
    results = []
    for window in (monitor.MIN_WINDOW, monitor.WINDOW):
        fired, by_feature = 0, Counter()
        for _ in range(1000):
            sample = images.sample(window, random_state=rng.randrange(10**9)).reset_index(drop=True)
            questions = pd.DataFrame([pipeline.question_features(rng.choice(QUESTIONS)) for _ in range(window)])
            report = monitor.drift(reference, pd.concat([sample, questions], axis=1))
            fired += bool(report["alert"].any())
            by_feature.update(report.loc[report["alert"], "feature"])
        results.append({"window": window, "windows_drawn": 1000, "false_alarm_rate": fired / 1000,
                        "by_feature": json.dumps(dict(by_feature))})
        print(f"window {window}: drift alert fired on {fired / 10:.1f}% of normal windows {dict(by_feature)}")
    pd.DataFrame(results).to_csv(ROOT / "eval" / "false_alarms.csv", index=False)
    print(f"Pool: {len(images)} held-out images not used anywhere else. Wrote eval/false_alarms.csv.")


if __name__ == "__main__":
    main()
