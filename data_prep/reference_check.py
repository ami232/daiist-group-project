"""
Why the live drift alert fires on the Ops desk, and what a desk-specific reference would change.

    uv run python data_prep/reference_check.py

The Ops desk list only shows connections whose inbound flight left at least 15 minutes late
(pipeline.demo_choices), while eval/reference.csv is a random sample of all ORD/DEN connections.
This compares, without any Gemini call (the drift features are the connection's own numbers
plus the risk model's score):

  current reference     our reference set, against batches of desk traffic and of all traffic
  desk reference        40 random late ORD/DEN connections (3 different draws), against desk
                        traffic and LAX

Writes eval/reference_check.csv. The app keeps using monitoring/reference_features.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_prep"))
import monitor  # noqa: E402
import pipeline  # noqa: E402
from drift_settings import features  # noqa: E402

BATCHES = 300
LATE_MIN = 15  # the desk list's rule in pipeline.demo_choices


def alarm_rate(ref: pd.DataFrame, pool: pd.DataFrame, n: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    return float(np.mean([monitor.drift(ref, pool.sample(min(n, len(pool)), random_state=int(rng.integers(1e9))))["alert"].any()
                          for _ in range(BATCHES)]))


def main() -> None:
    c = pipeline.connections()
    used = set(pd.read_csv(ROOT / "eval" / "cases.csv")["input"].str.strip())
    used |= set(pd.read_csv(ROOT / "eval" / "reference.csv")["input"].str.strip())
    trained = c["hub"].isin(pipeline.TRAINED_HUBS)
    desk = features(c[trained & (c["in_dep_delay_min"] >= LATE_MIN) & ~c.index.isin(used)])
    everything = features(c[trained & ~c.index.isin(used)])
    lax = features(c[~trained])
    current = monitor.load_reference()
    if current is None:
        sys.exit("No reference set. Run `uv run python main.py reference` first.")

    rows = [
        {"reference": "current (40 random ORD/DEN)", "traffic": "desk list (left 15+ min late), batches of 20", "alarm rate": alarm_rate(current, desk, 20, 0)},
        {"reference": "current (40 random ORD/DEN)", "traffic": "desk list, batches of 78", "alarm rate": alarm_rate(current, desk, 78, 1)},
        {"reference": "current (40 random ORD/DEN)", "traffic": "all ORD/DEN connections, batches of 20", "alarm rate": alarm_rate(current, everything, 20, 2)},
    ]
    for draw in range(3):
        ref = desk.sample(40, random_state=draw)
        rest = desk.drop(ref.index)
        name = f"desk (40 random late ORD/DEN, draw {draw + 1})"
        rows += [
            {"reference": name, "traffic": "desk list, batches of 20 (false alarms)", "alarm rate": alarm_rate(ref, rest, 20, 10 + draw)},
            {"reference": name, "traffic": "LAX, batches of 12 (catches)", "alarm rate": alarm_rate(ref, lax, 12, 20 + draw)},
        ]
    table = pd.DataFrame(rows)
    print(table.assign(**{"alarm rate": table["alarm rate"].map("{:.0%}".format)}).to_string(index=False))
    table.to_csv(ROOT / "eval" / "reference_check.csv", index=False)
    print("\nSaved eval/reference_check.csv.")


if __name__ == "__main__":
    main()
