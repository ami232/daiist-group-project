"""
The RL layer: a contextual Thompson-sampling bandit that learns the act-now cut-off from outcomes.

What it learns: above which risk the desk should act before the passenger lands instead of
keeping the booking. The right answer depends on what acting would mean, so there is one
learner per hub and CONTEXT, where the context is known when the decision is taken:

    rebook     a same-day flight to the destination is left after estimated arrival + 35 min:
               acting is cheap (EUR 15 + EUR 10 per hour later), arms 30 / 35 / 40%
    overnight  no flight is left today: acting means a hotel night (EUR 195), arms 40 / 45 / 50%

Four learners: ORD/rebook, ORD/overnight, DEN/rebook, DEN/overnight. Every arm lies within the
review band (30-50%, pipeline.REVIEW_BAND), so the bandit only changes recommendations that a
person checks. Lower rebook cut-offs (20-25%) would be worth more but would rebook passengers
without review, 71-81% of whom would have made their flight; left to the team (see REPORT.md).

The loop:
    a case comes in -> its context is looked up in the schedule -> that learner samples a
    cut-off (Thompson sampling), logged as the arm -> the agent's compare_costs tool recommends
    "act" if risk >= cut-off -> the agent decides -> (a person approves or overrides, if in
    review) -> "Show what happened" reveals the real outcome of that historical connection and
    logs the reward in the `rewards` table -> the next case is sampled from updated beliefs.

Reward (euros, negative = cost). The business-case numbers (DECISIONS.md #28) are the
EXPECTED costs; the false-alarm cost varies with the action actually taken:
    keep & made it   =    0
    keep & missed    = -225                 (miss handled after landing)
    act  & missed    = -157.5               (225 x 0.7: the miss handled early)
    act  & made it   =  -40 x action_cost / MEAN_ACTION_COST   (false alarm)
The action's own cost is wasted only when the passenger would have made it; if they miss
anyway, the rebooking is needed either way and is already in the 225 / 157.5. The ratio
averages 1, so false alarms still cost EUR 40 on average, and no reward is ever positive.
The action's cost is only observed for the action actually taken, which is what makes this
a bandit rather than full information.

Only cases with risk between a learner's lowest and highest arm teach anything: elsewhere every
arm makes the same call.

    uv run python bandit.py fit-mean   # computes MEAN_ACTION_COST once from 2025 (already done)
    uv run python bandit.py status     # the learners' current beliefs from the logs
"""

import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import logbook
import pipeline

ROOT = Path(__file__).resolve().parent
PRIOR_FILE = ROOT / "monitoring" / "bandit_prior.json"  # written by data_prep/simulate_bandit.py

TRAINED_HUBS = pipeline.TRAINED_HUBS
CONTEXTS = ("rebook", "overnight")
# Arms per context, from the Jan-Mar 2026 value curves (data_prep/simulate_bandit.py): acting
# early pays off at a lower risk when it only means a cheap same-day rebooking.
ARMS_BY_CONTEXT = {"rebook": (0.30, 0.35, 0.40), "overnight": (0.40, 0.45, 0.50)}


def arms(context: str) -> tuple:
    return ARMS_BY_CONTEXT[context]


def learner_key(hub: str, context: str) -> str:
    return f"{hub}/{context}"


LEARNERS = [learner_key(h, c) for h in sorted(TRAINED_HUBS) for c in CONTEXTS]

# --- Costs of the action itself (our assumptions, fixed up front, never refit on the logs) ---
REBOOK_HANDLING_EUR = 15      # desk time + reissuing the ticket
DELAY_EUR_PER_HOUR = 10       # meal vouchers and goodwill per hour the passenger leaves later than planned
OVERNIGHT_EUR = 180           # hotel night + meals, when no flight is left that day
OVERRIDE_EUR = 5              # a reviewer's time when they have to correct the recommendation
# Average action cost over every "act" decision at a 35%+ risk in 2025 (the training year), from
# `uv run python bandit.py fit-mean`. It scales the false-alarm cost so that it averages EUR 40.
# Fixed once: refitting it on the logs would pull every arm's average back onto the business
# case and the bandit could learn nothing new.
MEAN_ACTION_COST = 131.26     # 51,519 cases; 55% end in an overnight (mainline schedule: median 2 flights a day per route)

# --- Thompson sampling: Gaussian posterior on each arm's mean reward ----------------------
PRIOR_MEAN = -80.0            # same for every arm, so the prior favours none
PRIOR_SD = 100.0              # roughly the spread of one reward (0 to -225)
PRIOR_N = 2                   # the prior is worth 2 cases
WARM_START_N = 20             # the simulator's beliefs are worth at most 20 real cases per arm:
                              # its action costs are assumed, so real clicks must be able to move it


# --- Context and rewards -------------------------------------------------------------------

def informative(risk: float, context: str) -> bool:
    """Do this context's arms disagree on this case? Only then does it teach the learner anything."""
    a = arms(context)
    return a[0] <= risk < a[-1]


def action_cost(action: str, original_dep: str, new_dep: str | None = None) -> float:
    """Cost in euros of the action itself. new_dep: HH:MM of the new flight (rebook)."""
    if action == "keep":
        return 0.0
    if action == "overnight" or not new_dep:
        return REBOOK_HANDLING_EUR + OVERNIGHT_EUR
    hours_later = max(0, pipeline._minutes(new_dep) - pipeline._minutes(original_dep)) / 60
    return REBOOK_HANDLING_EUR + DELAY_EUR_PER_HOUR * hours_later


def reward(acted: bool, missed: bool, cost_of_action: float = MEAN_ACTION_COST, overridden: bool = False) -> float:
    if not acted:
        r = -pipeline.MISS_COST_EUR if missed else 0.0
    elif missed:
        r = -pipeline.MISS_COST_EUR * (1 - pipeline.EARLY_SAVING)
    else:
        r = -pipeline.FALSE_ALARM_COST_EUR * cost_of_action / MEAN_ACTION_COST
    return float(r - (OVERRIDE_EUR if overridden else 0.0))


def earliest_flight(sched: pd.DataFrame, hub: str, date: str, dest: str, missing: str, earliest_min: float):
    """Same search as the agent's find_next_flights: (same_day, HH:MM or None)."""
    s = sched[(sched["hub"] == hub) & (sched["dest"] == dest) & (sched["flight"] != missing)]
    today = s[(s["date"] == date) & (s["crs_dep_min"] >= earliest_min)].sort_values("crs_dep_min")
    if len(today):
        return True, str(today["sched_dep"].iloc[0])
    return False, None


def context_of(row: pd.Series, a: dict) -> str:
    """'rebook' if a same-day flight is left after estimated arrival + MCT, else 'overnight'."""
    earliest = pipeline._minutes(a["estimated_arrival"][:5]) + (1440 if "+1" in a["estimated_arrival"] else 0) + pipeline.MCT
    same_day, _ = earliest_flight(pipeline.schedule(), str(row["hub"]), str(row["date"]), str(row["out_dest"]),
                                  str(row["out_flight"]), earliest)
    return "rebook" if same_day else "overnight"


# --- Sampling weights for the app's demo data ---------------------------------------------

@lru_cache(maxsize=1)
def outcome_weights() -> dict:
    """{hub: {missed: weight}}. app_data over-samples misses (DECISIONS.md #24): about 31% vs
    7-10% in the test months. Weighting each real reward by real share / app share of its
    outcome gives the learner what real traffic would have given it. Sampling within each
    outcome is uniform (data_prep/make_app_data.py), so this weighting is exact."""
    real_rates = json.loads(PRIOR_FILE.read_text()).get("real_miss_rate", {}) if PRIOR_FILE.is_file() else {}
    app = pipeline.connections()
    weights = {}
    for hub in TRAINED_HUBS:
        app_rate = float(app.loc[app["hub"] == hub, "missed"].mean())
        real = float(real_rates.get(hub, app_rate))
        weights[hub] = {1: real / app_rate, 0: (1 - real) / (1 - app_rate)}
    return weights


# --- Beliefs -----------------------------------------------------------------------------

def _stats(rewards: np.ndarray, weights: np.ndarray) -> dict:
    if len(rewards) == 0:
        return {"n": 0.0, "mean": 0.0, "var": PRIOR_SD ** 2}
    w = weights / weights.mean()
    mean = float(np.average(rewards, weights=w))
    var = float(np.average((rewards - mean) ** 2, weights=w)) if len(rewards) > 1 else PRIOR_SD ** 2
    n_eff = float(w.sum() ** 2 / (w ** 2).sum())  # effective number of cases (Kish)
    return {"n": n_eff, "mean": mean, "var": var}


def posterior(stats: dict, prior: dict | None = None) -> tuple[float, float]:
    """Mean and sd of an arm's average reward: a Gaussian prior (or the simulator's warm start)
    combined with the observed rewards, as pseudo-observations."""
    p = prior or {"n": PRIOR_N, "mean": PRIOR_MEAN, "var": PRIOR_SD ** 2}
    n = p["n"] + stats["n"]
    mean = (p["n"] * p["mean"] + stats["n"] * stats["mean"]) / n
    var = (p["n"] * p["var"] + stats["n"] * stats["var"]) / n
    return mean, math.sqrt(var / n)


def sample_arm(beliefs: dict, rng: np.random.Generator) -> float:
    """Thompson sampling: draw each arm's mean from its posterior, pick the best draw."""
    draws = {arm: rng.normal(*beliefs[arm]) for arm in beliefs}
    return max(draws, key=draws.get)


def p_best(beliefs: dict, draws: int = 4000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    keys = list(beliefs)
    samples = np.column_stack([rng.normal(*beliefs[arm], size=draws) for arm in keys])
    wins = np.bincount(samples.argmax(axis=1), minlength=len(keys)) / draws
    return {arm: float(w) for arm, w in zip(keys, wins)}


def warm_start(key: str) -> dict:
    """The simulator's beliefs per arm for this learner, capped at WARM_START_N cases."""
    if not PRIOR_FILE.is_file():
        return {}
    sim = json.loads(PRIOR_FILE.read_text()).get("learners", {}).get(key, {})
    return {float(arm): {"n": min(s["n"], WARM_START_N), "mean": s["mean"], "var": s["var"]} for arm, s in sim.items()}


def real_outcomes() -> pd.DataFrame:
    """Outcome events from the app's logs, one per request (the latest click wins, so clicking
    "Show what happened" twice does not count twice)."""
    rows = pd.DataFrame(logbook.load_rewards())
    if rows.empty or "kind" not in rows:
        return pd.DataFrame(columns=["id", "learner", "arm", "reward", "weight", "informative", "overridden"])
    rows = rows[rows["kind"] == "outcome"].sort_values("timestamp").drop_duplicates("id", keep="last")
    if "learner" not in rows:
        rows["learner"] = None
    return rows


def beliefs(key: str, real: pd.DataFrame | None = None) -> dict:
    """Current beliefs per arm for one learner: the simulator's warm start + the app's own rewards."""
    warm = warm_start(key)
    real = real_outcomes() if real is None else real
    if not real.empty:
        real = real[real["informative"].astype(bool) & (real["learner"] == key)]
    result = {}
    for arm in arms(key.split("/")[1]):
        r = real[np.isclose(real["arm"].astype(float), arm)] if not real.empty else real
        stats = _stats(r["reward"].to_numpy(float), r["weight"].to_numpy(float)) if len(r) else _stats(np.array([]), np.array([]))
        result[arm] = posterior(stats, warm.get(arm))
    return result


# --- Used by pipeline.py -------------------------------------------------------------------

def choose_cutoff(row: pd.Series, a: dict) -> dict:
    """The cut-off for this case and where it came from. RL_FIXED_CUTOFF fixes it (evaluation);
    RL_BANDIT=on (set by app.py) turns the learner on; otherwise the team's 40%."""
    hub = a["hub"]
    try:
        context = context_of(row, a)
    except Exception:  # noqa: BLE001
        context = "unknown"
    base = {"context": context, "learner": learner_key(hub, context)}
    fixed = os.environ.get("RL_FIXED_CUTOFF", "").strip()
    if fixed:
        return base | {"cutoff": float(fixed), "source": "fixed (RL_FIXED_CUTOFF)"}
    if os.environ.get("RL_BANDIT", "").strip().lower() != "on":
        return base | {"cutoff": pipeline.FLAG_AT, "source": "fixed (bandit off)"}
    if hub not in TRAINED_HUBS or context not in CONTEXTS:
        return base | {"cutoff": pipeline.FLAG_AT, "source": "fixed (untrained hub)"}
    try:
        b = beliefs(base["learner"])
        arm = sample_arm(b, np.random.default_rng())
        return base | {"cutoff": float(arm), "source": "bandit",
                       "p_best": {f"{k:.0%}": round(v, 3) for k, v in p_best(b).items()}}
    except Exception as error:  # noqa: BLE001 - the learner must never stop the desk
        return base | {"cutoff": pipeline.FLAG_AT, "source": f"fixed (bandit error: {str(error)[:80]})"}


# --- Used by app.py -------------------------------------------------------------------------

def record_outcome(record: dict, review: dict | None = None) -> dict:
    """Reveal what really happened to this historical connection and log the reward."""
    conn_id = record["input_summary"].split(":")[0]
    row = pipeline.connections().loc[conn_id]
    a, b = record["outputs"]["component_a"], record["outputs"]["component_b"]
    rl = record["outputs"].get("rl", {})
    action, new_flight = b.get("decision"), b.get("new_flight", "")
    overridden = bool(review and review.get("action") == "override")
    if overridden:
        action, new_flight = review["override_decision"], review.get("override_flight", "")
    new_dep = None
    if action == "rebook":
        s = pipeline.schedule()
        hit = s[(s["hub"] == a["hub"]) & (s["date"] == row["date"]) & (s["flight"] == new_flight)]
        if len(hit):
            new_dep = str(hit["sched_dep"].iloc[0])
        else:  # no flight given (e.g. a reviewer's override): the earliest feasible one
            earliest = pipeline._minutes(a["estimated_arrival"][:5]) + pipeline.MCT
            same_day, new_dep = earliest_flight(s, a["hub"], row["date"], row["out_dest"], a["missing_flight"], earliest)
            if not same_day:
                action = "overnight"
    missed = bool(row["missed"])
    acted = action in ("rebook", "overnight")
    cost = action_cost(action, a["connection_departs"], new_dep)
    r = reward(acted, missed, cost, overridden)
    hub, context = a["hub"], rl.get("context", "unknown")
    event = {
        "id": record["id"], "kind": "outcome", "hub": hub, "context": context,
        "learner": learner_key(hub, context), "risk": float(a["risk"]),
        "arm": float(rl.get("cutoff", pipeline.FLAG_AT)), "arm_source": str(rl.get("source", "")),
        "informative": bool(context in CONTEXTS and hub in TRAINED_HUBS and informative(a["risk"], context)),
        "executed_action": action, "acted": acted, "overridden": overridden, "missed": missed,
        "action_cost_eur": round(cost, 2), "reward_eur": round(r, 2), "reward": round(r, 2),
        "weight": float(outcome_weights().get(hub, {}).get(int(missed), 1.0)),
    }
    logbook.log_reward(event)
    return event


def record_review(record: dict, action: str, override_decision: str = "", override_flight: str = "") -> dict:
    event = {"id": record["id"], "kind": "review", "action": action,
             "override_decision": override_decision, "override_flight": override_flight}
    logbook.log_reward(event)
    return event


def monitoring_table() -> pd.DataFrame:
    """Per learner and arm: simulated warm start vs the app's real rewards, override rate, P(best)."""
    prior = json.loads(PRIOR_FILE.read_text()) if PRIOR_FILE.is_file() else {}
    real = real_outcomes()
    try:
        logs = logbook.load()
        rl = logs["outputs"].map(lambda o: o.get("rl") if isinstance(o, dict) else None) if not logs.empty else pd.Series(dtype=object)
        picks = pd.DataFrame([r for r in rl if isinstance(r, dict) and r.get("source") == "bandit"])
    except Exception:  # noqa: BLE001
        picks = pd.DataFrame()
    rows = []
    for key in LEARNERS:
        pb = p_best(beliefs(key, real))
        sim = prior.get("learners", {}).get(key, {})
        for arm in arms(key.split("/")[1]):
            s = sim.get(str(arm), {})
            r = real[(real["learner"] == key) & np.isclose(real["arm"].astype(float), arm) & real["informative"].astype(bool)] if not real.empty else real
            p = picks[(picks["learner"] == key) & np.isclose(picks["cutoff"].astype(float), arm)] if not picks.empty and "learner" in picks else pd.DataFrame()
            rows.append({
                "learner": key, "cut-off": f"{arm:.0%}",
                "sim cases": int(s.get("count", 0)),
                "sim mean reward €": round(s["mean"], 1) if s else None,
                "real picks": int(len(p)),
                "real outcomes": int(len(r)),
                "real mean reward € (weighted)": round(float(np.average(r["reward"], weights=r["weight"])), 1) if len(r) else None,
                "override rate": round(float(r["overridden"].astype(bool).mean()), 2) if len(r) else None,
                "P(best) now": round(pb[arm], 2),
            })
    return pd.DataFrame(rows)


def p_best_frame() -> pd.DataFrame:
    """For the Monitoring tab's bar chart: P(best) per learner and arm."""
    real = real_outcomes()
    return pd.DataFrame([{"learner": key, "cut-off": f"{arm:.0%}", "P(best)": v}
                         for key in LEARNERS for arm, v in p_best(beliefs(key, real)).items()])


# --- CLI ---------------------------------------------------------------------------------

def fit_mean() -> float:
    """MEAN_ACTION_COST: the average action cost of acting on 2025 cases with risk >= 35%."""
    import joblib

    clf = joblib.load(pipeline.MODEL_FILE)
    meta = json.loads(pipeline.MODEL_META.read_text())
    c = pd.read_csv(ROOT / "data" / "connections.csv.gz")
    c = c[c["date"] < "2026-01-01"]
    c = c[clf.predict_proba(c[meta["features"]])[:, 1] >= 0.35]
    costs, context = action_costs(c, pd.read_csv(ROOT / "data" / "schedule.csv"), with_context=True)
    print(f"{len(c):,} acted cases in 2025; overnight share {np.mean(context == 'overnight'):.1%}; "
          f"mean action cost €{costs.mean():.2f} (median €{np.median(costs):.2f}).")
    return float(costs.mean())


def action_costs(cases: pd.DataFrame, sched: pd.DataFrame, with_context: bool = False):
    """Vectorised action_cost for many cases: the earliest same-day flight after estimated
    arrival + MCT (never the flight being missed), else an overnight. With with_context=True,
    also returns the context of each case ('rebook' or 'overnight')."""
    sched = sched[sched["outcome_cancelled"] != 1] if "outcome_cancelled" in sched else sched
    groups = {k: g.sort_values("crs_dep_min") for k, g in sched.groupby(["hub", "date", "dest"])}
    out, context = np.empty(len(cases)), np.empty(len(cases), dtype=object)
    for i, r in enumerate(cases.itertuples()):
        earliest = pipeline._minutes(r.in_sched_arr) + r.in_dep_delay_min + pipeline.MCT
        g = groups.get((r.hub, r.date, r.out_dest))
        new_dep = None
        if g is not None:
            g = g[(g["crs_dep_min"] >= earliest) & (g["flight"] != r.out_flight)]
            if len(g):
                new_dep = str(g["sched_dep"].iloc[0])
        context[i] = "rebook" if new_dep else "overnight"
        out[i] = action_cost(context[i], r.out_sched_dep, new_dep)
    return (out, context) if with_context else out


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    if command == "fit-mean":
        fit_mean()
    else:
        for key in LEARNERS:
            b = beliefs(key)
            print(key, {f"{arm:.0%}": f"{m:.1f} ± {s:.1f}" for arm, (m, s) in b.items()},
                  "P(best):", {f"{k:.0%}": round(v, 2) for k, v in p_best(b).items()})
