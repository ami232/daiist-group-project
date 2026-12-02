"""Warm-up prior for the ranking bandit (rl.py), from a SIMULATED curator.

    uv run python build/simulate_bandit.py

For every autograph holdout painting and each ranking style, the simulated
curator gives 👍 when the top-5 related works contain a work by the same painter
or a work sharing at least one Wikidata-`depicts` motif with it (a proxy for
"useful for research"), else 👎. The query's motifs are taken from Wikidata,
i.e. the simulator assumes a perfect motif reader.

The observed 👍 rate per style becomes pseudo-counts worth PRIOR_WEIGHT ratings
in total per style, so ~10 real ratings weigh as much as the whole simulation.
Written to assets/bandit_prior.json. Everything here is simulated; the real
learning comes from the app's logs (rl.real_counts).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rl  # noqa: E402
import tabular  # noqa: E402

PRIOR_WEIGHT = 10


def main():
    data = tabular.load()
    col, E, M = data["col"], data["E"], data["M"]
    hold = col[col["holdout"] & (col["attribution_status"] == "autograph_or_unqualified") & col["has_depicts"]]
    key_to_i = {k: i for i, k in enumerate(col["key"])}
    wins = {a: [] for a in rl.ARMS}
    for i in hold.index:
        row = col.loc[i]
        ctx = {"school": row["school"], "period": row["period"]}
        for arm in rl.ARMS:
            out = tabular.related(E[i], row, list(M[i]), ctx, data, style=arm)
            idx = [key_to_i[c["key"]] for c in out["related"]]
            same_hand = any(col.at[j, "creator_qid"] == row["creator_qid"] for j in idx)
            shared = any((M[j] & M[i]).any() for j in idx if col.at[j, "has_depicts"])
            wins[arm].append(int(same_hand or shared))
    rates = {a: float(np.mean(v)) for a, v in wins.items()}
    prior = {"source": "simulated curator (build/simulate_bandit.py)", "n_queries": int(len(hold)),
             "thumbs_up_rate": {a: round(r, 3) for a, r in rates.items()},
             "prior_weight": PRIOR_WEIGHT,
             "pseudo_counts": {a: {"s": round(PRIOR_WEIGHT * r, 2), "f": round(PRIOR_WEIGHT * (1 - r), 2)}
                               for a, r in rates.items()}}
    (ROOT / "assets/bandit_prior.json").write_text(json.dumps(prior, indent=2))
    print(json.dumps(prior, indent=2))


if __name__ == "__main__":
    main()
