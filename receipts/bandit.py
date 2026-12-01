"""
Thompson-sampling bandit over the agent's three prompt variants (design §11, COMP-8, REQ-12).

    choose()        → (variant, state, snapshot)   the arm for one live request
    posteriors()    → {arm: {alpha, beta, mean, low, high, n_real}}
    write_prior()   eval/agent_results.csv → monitoring/bandit_prior.json   (`uv run python -m receipts.bandit`)

Reward (REQ-12.2), only from the reviewer's 👍/👎 in the app:
    👍 on an automatic decision (to_pay, rejected) → 1
    👍 on pending_review                           → 0.5   (right, but it costs a reviewer ~3 min)
    👎                                             → 0
Each arm is a Beta posterior updated with fractional rewards: α += r, β += 1 − r.

The state is never stored: every request rebuilds it from the prior plus every rated live
request in the logs (REQ-12.3), so restarts, sleeps and redeploys on Render lose nothing.
The prior is simulated: each variant's rewards on the 33 evaluation cases (task 5.3), scaled
by PRIOR_WEIGHT so that a handful of real ratings can move it (REQ-12.4).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from receipts import agent

ROOT = Path(__file__).resolve().parent.parent
PRIOR_FILE = ROOT / "monitoring" / "bandit_prior.json"
AGENT_RESULTS = ROOT / "eval" / "agent_results.csv"

VERSION = "thompson-v1"
ARMS = agent.VARIANTS
PRIOR_WEIGHT = 0.2   # one evaluation case counts as 0.2 of a real rating
BASE = 1.0           # Beta(1, 1) under everything: no arm starts at 0 or 1
INTERVAL = 0.90      # the Monitoring tab shows the 90 % interval
PENDING = "pending_review"


def reward(decision: str, feedback: float) -> float | None:
    """The reward of one rated request; None when it isn't rated."""
    if feedback is None or pd.isna(feedback):
        return None
    if feedback < 0:
        return 0.0
    return 0.5 if decision == PENDING else 1.0


# --- Prior ---------------------------------------------------------------------

def build_prior(results: pd.DataFrame, weight: float = PRIOR_WEIGHT) -> dict:
    """Beta prior per arm from the agent evaluation's `reward` column (design §10)."""
    prior = {}
    for arm in ARMS:
        r = results.loc[results["variant"] == arm, "reward"].astype(float)
        prior[arm] = {
            "alpha": round(BASE + weight * r.sum(), 4),
            "beta": round(BASE + weight * (1 - r).sum(), 4),
            "source": "sim",
            "weight": weight,
            "n_cases": int(len(r)),
            "mean_reward": round(float(r.mean()), 4) if len(r) else None,
        }
    return prior


def write_prior(results_file: Path = AGENT_RESULTS, prior_file: Path = PRIOR_FILE) -> dict:
    prior = build_prior(pd.read_csv(results_file))
    prior_file.parent.mkdir(parents=True, exist_ok=True)
    prior_file.write_text(json.dumps(prior, indent=2) + "\n", encoding="utf-8")
    return prior


def load_prior(prior_file: Path = PRIOR_FILE) -> dict:
    """The committed prior; a flat Beta(1, 1) per arm if it is missing."""
    if prior_file.is_file():
        return json.loads(prior_file.read_text(encoding="utf-8"))
    return {arm: {"alpha": BASE, "beta": BASE, "source": "flat", "weight": 0.0} for arm in ARMS}


# --- Posteriors from the logs ----------------------------------------------------

def real_rewards(logs: pd.DataFrame) -> pd.DataFrame:
    """One row (timestamp, variant, reward) per rated live request.

    Requests run with a fixed variant (evaluation, reference, drift demo) don't count:
    the bandit didn't choose them and no reviewer rated them.
    """
    needed = {"variant", "decision", "feedback"}
    if logs is None or logs.empty or not needed <= set(logs.columns):
        return pd.DataFrame(columns=["timestamp", "variant", "reward"])
    live = logs[logs["variant"].isin(ARMS)]
    if "bandit_state" in live:
        live = live[live["bandit_state"] != "fixed"]
    rewards = [reward(d, f) for d, f in zip(live["decision"], live["feedback"])]
    out = pd.DataFrame({"timestamp": live.get("timestamp"), "variant": live["variant"], "reward": rewards})
    return out.dropna(subset=["reward"]).reset_index(drop=True)


def posteriors(logs: pd.DataFrame | None = None, prior: dict | None = None, seed: int = 0) -> dict:
    """{arm: {alpha, beta, mean, low, high, n_real, reward_real}}: the prior plus the real rewards."""
    prior = prior or load_prior()
    rewards = real_rewards(logs)
    rng = np.random.default_rng(seed)
    out = {}
    for arm in ARMS:
        r = rewards.loc[rewards["variant"] == arm, "reward"].astype(float)
        alpha = float(prior[arm]["alpha"]) + float(r.sum())
        beta = float(prior[arm]["beta"]) + float((1 - r).sum())
        draws = rng.beta(alpha, beta, 4000)
        tail = (1 - INTERVAL) / 2
        out[arm] = {
            "alpha": round(alpha, 3),
            "beta": round(beta, 3),
            "mean": round(alpha / (alpha + beta), 4),
            "low": round(float(np.quantile(draws, tail)), 4),
            "high": round(float(np.quantile(draws, 1 - tail)), 4),
            "n_real": int(len(r)),
            "reward_real": round(float(r.sum()), 2),
        }
    return out


def choose(rng: np.random.Generator | None = None, logs: pd.DataFrame | None = None) -> tuple[str, str, dict]:
    """Thompson sampling: draw θ from each arm's posterior and take the largest.

    Returns (variant, bandit_state, snapshot). bandit_state is "thompson", or "prior_only"
    when the logs can't be read (design §12); the snapshot (posteriors and draws) goes into
    the request's record, so each choice can be traced.
    """
    rng = rng or np.random.default_rng()
    state = "thompson"
    if logs is None:
        try:
            import logbook  # here, so the module has no import cycle with the app
            logs = logbook.load()
        except Exception:
            logs, state = None, "prior_only"
    post = posteriors(logs)
    draws = {arm: float(rng.beta(post[arm]["alpha"], post[arm]["beta"])) for arm in ARMS}
    variant = max(draws, key=draws.get)
    snapshot = {
        "version": VERSION,
        "draws": {arm: round(x, 4) for arm, x in draws.items()},
        "posteriors": {arm: {k: post[arm][k] for k in ("alpha", "beta", "mean", "n_real")} for arm in ARMS},
    }
    return variant, state, snapshot


# --- Views for the Monitoring tab --------------------------------------------------

def posterior_table(logs: pd.DataFrame | None) -> pd.DataFrame:
    """One row per arm: posterior mean and 90 % interval, simulated against real counts (REQ-10.3)."""
    prior = load_prior()
    post = posteriors(logs, prior)
    rows = []
    for arm in ARMS:
        p, pr = post[arm], prior[arm]
        sim_n = round(float(pr["alpha"]) + float(pr["beta"]) - 2 * BASE, 1)
        rows.append({
            "arm": arm,
            "posterior mean": p["mean"],
            "90 % interval": f"{p['low']:.2f} – {p['high']:.2f}",
            "prior mean (sim)": round(float(pr["alpha"]) / (float(pr["alpha"]) + float(pr["beta"])), 4),
            "simulated weight": sim_n,
            "n_real (rated live)": p["n_real"],
            "mean real reward": round(p["reward_real"] / p["n_real"], 3) if p["n_real"] else "-",
        })
    return pd.DataFrame(rows)


def selection_share(logs: pd.DataFrame | None, freq: str = "h") -> pd.DataFrame:
    """Share of live requests given to each arm per period, long format (time, arm, share) (REQ-10.3)."""
    columns = ["time", "arm", "share"]
    if logs is None or logs.empty or "variant" not in logs:
        return pd.DataFrame(columns=columns)
    live = logs[logs["variant"].isin(ARMS)]
    if "bandit_state" in live:
        live = live[live["bandit_state"].isin(["thompson", "prior_only"])]
    if live.empty:
        return pd.DataFrame(columns=columns)
    counts = live.set_index("timestamp").groupby("variant").resample(freq).size().unstack(0, fill_value=0)
    counts = counts.reindex(columns=list(ARMS), fill_value=0)
    totals = counts.sum(axis=1)
    shares = counts[totals > 0].div(totals[totals > 0], axis=0)
    return shares.reset_index(names="time").melt("time", var_name="arm", value_name="share")[columns]


if __name__ == "__main__":
    written = write_prior()
    print(f"Wrote {PRIOR_FILE.relative_to(ROOT)}:")
    for arm, p in written.items():
        mean = p["alpha"] / (p["alpha"] + p["beta"])
        print(f"  {arm:9s} Beta({p['alpha']}, {p['beta']})  mean {mean:.3f}  (eval mean reward {p['mean_reward']})")
