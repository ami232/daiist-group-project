"""
Sample real (anonymous) student records from the UCI data as product inputs.

    uv run python scripts/sample_students.py --cohorts 2016 2017 --n 15 --seed 1
    uv run python scripts/sample_students.py --cohorts 2016 2017 --n 5 --where "s1_units_enrolled == 0"
    uv run python scripts/sample_students.py --cohorts 2008 2009 --n 15 --where "age_at_enrollment >= 23 and evening" --input-only

Prints a CSV: `input` (the JSON record, ready for eval/*.csv), plus — unless
--input-only — the student's real outcome and component A's probability, to help
you write `expected` in eval/cases.csv. The `expected` labels are yours, not the model's.

Which cohorts to use: reference.csv = 2014-2015, cases.csv = 2016-2017 (the test
cohorts), shifted.csv = 2008-2013. They never overlap.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from components import tabular  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohorts", type=int, nargs="+", required=True)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--where", default=None, help="pandas query on the record fields")
    parser.add_argument("--outcome", choices=["Dropout", "Graduate", "Enrolled"], default=None)
    parser.add_argument("--input-only", action="store_true")
    args = parser.parse_args()

    df = tabular.load_uci()
    df = df[df["cohort"].isin(args.cohorts)]
    if args.outcome:
        df = df[df["Target"] == args.outcome]
    records = pd.DataFrame(tabular.records_of(df), index=df.index)
    records["outcome"], records["cohort"] = df["Target"], df["cohort"]
    if args.where:
        records = records.query(args.where)
    sample = records.sample(n=min(args.n, len(records)), random_state=args.seed)

    writer = csv.writer(sys.stdout)
    writer.writerow(["input"] if args.input_only else ["input", "outcome", "cohort", "dropout_probability"])
    fields = list(tabular.RECORD_FIELDS)
    probabilities = tabular.predict_proba_records(sample[fields].to_dict("records"))
    for (_, row), p in zip(sample.iterrows(), probabilities):
        record = json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in row[fields].items()})
        writer.writerow([record] if args.input_only else [record, row["outcome"], row["cohort"], round(float(p), 3)])
    print(f"{len(sample)} of {len(records)} matching students", file=sys.stderr)


if __name__ == "__main__":
    main()
