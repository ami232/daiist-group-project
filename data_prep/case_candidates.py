"""
Helps us write eval/cases.csv: lists candidate connections from app_data/ by kind,
with what really happened and the decision that was right in hindsight.

    uv run python data_prep/case_candidates.py            # 6 candidates per group
    uv run python data_prep/case_candidates.py --n 10     # more per group

It does NOT use the risk model or the agent (the cases must not come from the model we
test). The "right in hindsight" decision follows our rebooking policy, using what
really happened:
  not missed                                            -> keep
  missed, a later flight to the same city leaves at
  least 35 min after the real arrival, the same day     -> rebook
  missed, nothing left that day                         -> overnight

We pick the rows, check them, choose the kind and write the notes ourselves.
Connections already in eval/reference.csv or eval/cases.csv are left out.
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MCT = 35
TRAINED_HUBS = {"ORD", "DEN"}  # same as pipeline.py


def minutes(hhmm: str) -> int:
    h, m = str(hhmm).split(":")
    return int(h) * 60 + int(m)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=6, help="candidates per group")
    p.add_argument("--seed", type=int, default=0, help="change it to see other candidates")
    args = p.parse_args()

    c = pd.read_csv(ROOT / "app_data" / "connections.csv")
    s = pd.read_csv(ROOT / "app_data" / "schedule.csv")
    for used in ("reference.csv", "cases.csv"):  # never suggest a connection we already use
        path = ROOT / "eval" / used
        if path.exists():
            c = c[~c["conn_id"].isin(pd.read_csv(path)["input"].astype(str).str.strip())]
    if "outcome_in_diverted" in c:
        c = c[c["outcome_in_diverted"] != 1]  # no real arrival time to reason with

    c = c.assign(real_arrival_min=c["in_sched_arr"].map(minutes) + c["outcome_in_arr_delay_min"])

    def next_same_day(r) -> str:
        later = s[(s["hub"] == r["hub"]) & (s["date"] == r["date"]) & (s["dest"] == r["out_dest"])
                  & (s["flight"] != r["out_flight"]) & (s["crs_dep_min"] >= r["real_arrival_min"] + MCT)]
        return "" if later.empty else f"{later.iloc[0]['flight']} {later.iloc[0]['sched_dep']}"

    c["next_option"] = c.apply(next_same_day, axis=1)
    c["right_in_hindsight"] = c.apply(
        lambda r: "keep" if r["missed"] == 0 else ("rebook" if r["next_option"] else "overnight"), axis=1)
    c["real_arrival"] = c["real_arrival_min"].map(lambda m: f"{int(m) // 60 % 24:02d}:{int(m) % 60:02d}")

    trained = c["hub"].isin(TRAINED_HUBS)
    margin = c["naive_margin_min"]
    groups = {
        "NORMAL - clearly fine (expected keep)": trained & (c["missed"] == 0) & (margin >= 30),
        "NORMAL - clearly missed, later flight exists (expected rebook)":
            trained & (c["right_in_hindsight"] == "rebook") & (margin <= -30),
        "HARD - looks missed but was not (outbound also late, same plane...)": trained & (margin < 0) & (c["missed"] == 0),
        "HARD - looks fine but was missed (slow arrival, taxi...)": trained & (margin > 0) & (c["missed"] == 1),
        "REVIEW - missed with nothing left that day (expected overnight)": trained & (c["right_in_hindsight"] == "overnight"),
        "REVIEW - borderline, within 10 min either way": trained & (margin.abs() <= 10),
        "REVIEW - hub the model was not trained on": ~trained,
    }
    cols = ["conn_id", "date", "in_flight", "in_origin", "in_sched_arr", "in_dep_delay_min", "out_flight",
            "out_dest", "out_sched_dep", "naive_margin_min", "real_arrival", "outcome_out_dep_delay_min",
            "missed", "next_option", "right_in_hindsight"]
    pd.set_option("display.width", 250)
    for title, mask in groups.items():
        g = c[mask]
        print(f"\n=== {title}: {len(g):,} available ===")
        if not g.empty:
            print(g.sample(min(args.n, len(g)), random_state=args.seed)[cols].to_string(index=False))

    print("\nColumns: naive_margin_min = scheduled slack - departure delay - 35 min (the desk's simple rule); "
          "real_arrival and outcome_out_dep_delay_min = what really happened; "
          "next_option = first later flight to the same city, the same day, after the real arrival + 35 min.")


if __name__ == "__main__":
    main()
