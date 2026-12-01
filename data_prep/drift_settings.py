"""
Choose the drift alert settings with numbers, not by trial and error on one demo run.

    uv run python data_prep/drift_settings.py

No Gemini calls: the drift features are the connection's own numbers plus the risk
model's score, so this takes seconds instead of the drift demo's minutes.

For each candidate setting it reports:
  false alarms   share of 500 random batches of 20 everyday ORD/DEN connections
                 (not in the reference set) that raise the drift alert. Lower is better.
  catches LAX    share of 500 random batches of 12 LAX connections that raise it. Higher is better.
  our demo       what the drift demo itself would say: our 20 `normal` cases and eval/shifted.csv.

Then set PSI_SMOOTHING, NOISE_MULTIPLE and MIN_FEATURES at the top of monitor.py and
rerun `uv run python main.py drift-demo` to confirm.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import monitor  # noqa: E402
import pipeline  # noqa: E402

CANDIDATES = {  # name: (smoothing, noise multiple, min features)
    "now (template settings)": (0.0, 2, 1),
    "smoothing": (0.5, 2, 1),
    "smoothing + multiple 3": (0.5, 3, 1),
    "smoothing + 2 features together": (0.5, 2, 2),
    "smoothing + multiple 3 + 2 features": (0.5, 3, 2),
}
BATCHES = 500


def features(conns: pd.DataFrame) -> pd.DataFrame:
    clf, meta = pipeline.model()
    risk = clf.predict_proba(conns[meta["features"]].astype(float))[:, 1].round(3)
    return conns[pipeline.DRIFT_FEATURES].astype(float).assign(risk=risk)


def fires(ref: pd.DataFrame, cur: pd.DataFrame, setting: tuple) -> bool:
    smoothing, multiple, min_features = setting
    return bool(monitor.drift(ref, cur, smoothing=smoothing, multiple=multiple, min_features=min_features)["alert"].any())


def main() -> None:
    ref = monitor.load_reference()
    if ref is None:
        sys.exit("No reference set. Run `uv run python main.py reference` first.")
    conns = pipeline.connections()
    reference_ids = set(pd.read_csv(ROOT / "eval" / "reference.csv")["input"].astype(str).str.strip())
    cases = pd.read_csv(ROOT / "eval" / "cases.csv")
    everyday = features(conns[conns["hub"].isin(pipeline.TRAINED_HUBS) & ~conns.index.isin(reference_ids)])
    lax = features(conns[~conns["hub"].isin(pipeline.TRAINED_HUBS)])
    demo_normal = features(conns.loc[cases.loc[cases["kind"] == "normal", "input"].str.strip()])
    demo_shifted = features(conns.loc[pd.read_csv(ROOT / "eval" / "shifted.csv")["input"].astype(str).str.strip()])
    print(f"Reference: {len(ref)} connections. Everyday pool: {len(everyday):,}. LAX pool: {len(lax):,}.\n")

    rng = np.random.default_rng(0)
    batches = [(everyday.sample(20, random_state=int(rng.integers(1e9))),
                lax.sample(min(12, len(lax)), random_state=int(rng.integers(1e9)))) for _ in range(BATCHES)]
    rows = []
    for name, setting in CANDIDATES.items():
        rows.append({
            "setting": name,
            "false alarms": np.mean([fires(ref, n, setting) for n, _ in batches]),
            "catches LAX": np.mean([fires(ref, s, setting) for _, s in batches]),
            "our demo: normal": "ALERT" if fires(ref, demo_normal, setting) else "quiet",
            "our demo: shifted": "ALERT" if fires(ref, demo_shifted, setting) else "quiet",
        })
    table = pd.DataFrame(rows)
    shown = table.assign(**{c: table[c].map("{:.0%}".format) for c in ("false alarms", "catches LAX")})
    print(shown.to_string(index=False))
    (ROOT / "eval").mkdir(exist_ok=True)
    table.to_csv(ROOT / "eval" / "drift_settings.csv", index=False)
    print("\nThe demo passes when `normal` is quiet and `shifted` is ALERT. Saved eval/drift_settings.csv.")


if __name__ == "__main__":
    main()
