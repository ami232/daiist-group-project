"""
How often does the drift alert fire on NORMAL traffic, and does it fire on the shifted set?

    uv run python scripts/drift_false_alarms.py --window 15 --trials 100

Draws `trials` random windows of normal students from the test cohorts (2016-2017),
runs monitor.drift() against monitoring/reference_features.csv, and counts how many
windows raise an alert (false alarms). Then runs eval/shifted.csv once. Use it to
choose and justify the alert rule in monitor.py (REPORT.md, "Operations").

Only component A runs (no LLM calls), so it is free and fast.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

import monitor  # noqa: E402
import pipeline  # noqa: E402
from components import tabular  # noqa: E402


def features(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([pipeline.input_features(r, tabular.predict(r)) | {"input_valid": 1.0} for r in records])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=15)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--min-features", type=int, default=1, help="alert only if this many features drift")
    args = parser.parse_args()

    reference = monitor.load_reference()
    if reference is None:
        raise SystemExit("Run `uv run python main.py reference` first.")
    df = tabular.load_uci()
    normal = pd.DataFrame(tabular.records_of(df[df["cohort"].isin(tabular.TEST_COHORTS)]))

    alarms, by_feature = 0, {}
    for seed in range(args.trials):
        report = monitor.drift(reference, features(normal.sample(args.window, random_state=seed).to_dict("records")))
        fired = report[report["alert"]]
        alarms += len(fired) >= args.min_features
        for f in fired["feature"]:
            by_feature[f] = by_feature.get(f, 0) + 1

    shifted = [tabular.parse_record(x) for x in pd.read_csv(Path(__file__).resolve().parent.parent / "eval" / "shifted.csv")["input"]]
    report = monitor.drift(reference, features(shifted))
    print(f"False alarms on normal windows of {args.window}: {alarms}/{args.trials}  {by_feature}")
    print(f"Shifted set ({len(shifted)} inputs): fires = {report['alert'].sum() >= args.min_features}")
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
