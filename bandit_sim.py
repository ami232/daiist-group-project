"""
The SIMULATED part of the RL bonus. Nothing here reads or writes the app's logs.

  uv run python bandit_sim.py warmup    # simulated users -> monitoring/bandit_warmup.json (the policy's prior)
  uv run python bandit_sim.py compare   # exploration strategies on simulated traffic -> eval/bandit_simulation.csv

Simulated users rate a reply 👍 with a fixed probability that depends only on its
style (ASSUMED_THUMBS_UP), and only a share P_RATED of replies get rated at all.
These numbers are our ASSUMPTIONS, not measurements; REPORT.md says so. The prior
they produce is capped at bandit.PRIOR_WEIGHT ratings per style, so the app's real
feedback overturns it quickly if it is wrong. `compare` checks exactly that case.
"""

import argparse
import json
from datetime import date

import numpy as np
import pandas as pd

import bandit

# --- Assumptions (change them here, then rerun both commands) -------------------
# Share of 👍 a reply gets, by style. Our guess: a reply that first acknowledges the
# problem lands best with a claimant whose parcel arrived damaged, and component B's
# plain standard reply worst; the gaps are small (6 points) because the style matters
# less than the decision itself.
ASSUMED_THUMBS_UP = {"standard": 0.60, "concise": 0.66, "empathetic": 0.72}
P_RATED = 0.5            # share of replies an agent rates at all
WARMUP_REQUESTS = 600    # simulated requests in the warm-up (~100 ratings per style, so the prior reflects the assumptions)
HORIZON = 1000           # simulated live requests in `compare` (~2 working weeks at the business case's 100 claims a day)
CHECKPOINTS = (100, 300, 1000)
REPS = 4000              # simulated pilots per strategy and scenario
SEED = 232


def warmup() -> dict:
    """Run simulated users through the bandit's own Policy code and save what it learned as the prior.

    In the simulator exploring costs nothing, so every style is shown equally often (ε = 1).
    """
    rng = np.random.default_rng(SEED)
    policy = bandit.Policy()  # no prior: it learns only from the simulated users
    for _ in range(WARMUP_REQUESTS):
        style = bandit.STYLES[rng.integers(len(bandit.STYLES))]
        policy.shown[style] += 1
        if rng.random() < P_RATED:
            policy.update(style, int(rng.random() < ASSUMED_THUMBS_UP[style]))
    warm = {
        "simulated": True,
        "generated_by": "uv run python bandit_sim.py warmup",
        "created": date.today().isoformat(),
        "assumptions": {"thumbs_up_by_style": ASSUMED_THUMBS_UP, "p_rated": P_RATED,
                        "requests": WARMUP_REQUESTS, "seed": SEED},
        "prior_weight_cap": bandit.PRIOR_WEIGHT,
        "styles": {
            s: {"sim_shown": policy.shown[s], "sim_ratings": policy.rated[s], "sim_ups": policy.ups[s],
                "mean": round(policy.ups[s] / policy.rated[s], 4) if policy.rated[s] else 0.5}
            for s in bandit.STYLES
        },
    }
    bandit.WARMUP_FILE.parent.mkdir(exist_ok=True)
    bandit.WARMUP_FILE.write_text(json.dumps(warm, indent=2) + "\n", encoding="utf-8")
    return warm


def _pilot(strategy: str, epsilon: float, truth: np.ndarray, prior: dict, rng) -> dict:
    """REPS simulated pilots of HORIZON requests at once (vectorised over pilots)."""
    k = len(bandit.STYLES)
    mean = np.array([prior[s]["mean"] for s in bandit.STYLES])
    weight = np.array([prior[s]["weight"] for s in bandit.STYLES])
    rated, ups = np.zeros((REPS, k)), np.zeros((REPS, k))
    best = truth.max()
    expected, off_best, correct, lost = np.zeros(REPS), np.zeros(REPS), {}, {}
    for t in range(1, HORIZON + 1):
        n = weight + rated
        estimate = (weight * mean + ups) / np.where(n > 0, n, 1)
        if strategy == "epsilon-greedy":
            chosen = estimate.argmax(1)
            explore = rng.random(REPS) < epsilon
            chosen = np.where(explore, rng.integers(k, size=REPS), chosen)
        elif strategy == "UCB1":
            total = n.sum(1, keepdims=True)
            chosen = (estimate + np.sqrt(2 * np.log(np.maximum(total, 2)) / np.maximum(n, 1))).argmax(1)
        else:  # Thompson sampling on Beta(1 + 👍, 1 + 👎), prior included
            alpha = 1 + weight * mean + ups
            beta = 1 + weight * (1 - mean) + (rated - ups)
            chosen = rng.beta(alpha, beta).argmax(1)
        p = truth[chosen]
        expected += p
        off_best += p < best
        is_rated = rng.random(REPS) < P_RATED
        thumbs_up = rng.random(REPS) < p
        rows = np.arange(REPS)[is_rated]
        rated[rows, chosen[is_rated]] += 1
        ups[rows, chosen[is_rated]] += thumbs_up[is_rated]
        if t in CHECKPOINTS:
            n = weight + rated
            final = ((weight * mean + ups) / np.where(n > 0, n, 1)).argmax(1)
            correct[t] = float((truth[final] == best).mean())
            lost[t] = float(100 * (best - expected.mean() / t))
    return {
        "thumbs_up_rate": float(expected.mean() / HORIZON),
        "share_served_worse_style": float(off_best.mean() / HORIZON),
        **{f"👍 lost per 100, first {t}": lost[t] for t in CHECKPOINTS},
        **{f"P(default is best) after {t}": correct[t] for t in CHECKPOINTS},
    }


def compare() -> pd.DataFrame:
    prior = bandit.load_prior()
    if not prior:
        raise SystemExit("Run `uv run python bandit_sim.py warmup` first.")
    right = np.array([ASSUMED_THUMBS_UP[s] for s in bandit.STYLES])
    scenarios = {
        "simulator right": right,
        "simulator wrong (real ranking reversed)": right[::-1].copy(),
    }
    strategies = [("epsilon-greedy", e) for e in (0.0, 0.05, 0.1, 0.2, 0.3)] + [("UCB1", None), ("Thompson", None)]
    rows = []
    for scenario, truth in scenarios.items():
        for strategy, epsilon in strategies:
            rng = np.random.default_rng(SEED)
            name = f"ε-greedy ε={epsilon}" if strategy == "epsilon-greedy" else strategy
            rows.append({"scenario": scenario, "strategy": name, **_pilot(strategy, epsilon or 0.0, truth, prior, rng)})
    table = pd.DataFrame(rows)
    out = bandit.ROOT / "eval" / "bandit_simulation.csv"
    out.parent.mkdir(exist_ok=True)
    table.round(4).to_csv(out, index=False)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["warmup", "compare"])
    args = parser.parse_args()
    if args.command == "warmup":
        warm = warmup()
        print(json.dumps(warm["styles"], indent=2))
        print(f"Wrote {bandit.WARMUP_FILE.relative_to(bandit.ROOT)} (SIMULATED; capped at {bandit.PRIOR_WEIGHT} ratings per style).")
    else:
        table = compare()
        pd.set_option("display.width", 200)
        for scenario, part in table.groupby("scenario", sort=False):
            print(f"\n{scenario}  ({HORIZON} requests, {P_RATED:.0%} rated, {REPS} simulated pilots)")
            print(part.drop(columns="scenario").round(3).to_string(index=False))
        print("\nWrote eval/bandit_simulation.csv.")
