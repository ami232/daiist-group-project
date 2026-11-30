"""
Offline simulator for the RL bandit (bandit.py): replays the Jan-Mar 2026 test connections.
Every RL number in REPORT.md comes from this script.

    uv run --with matplotlib python data_prep/simulate_bandit.py      (about a minute)

Four learners (ORD/DEN x rebook/overnight). The context of each case is whether a same-day
flight to the destination is left after estimated arrival + 35 min (the agent's own search);
otherwise acting means an overnight. Connections arrive in time order. On each case whose risk
lies between its learner's lowest and highest arm (the only cases where the arms disagree),
Thompson sampling picks a cut-off, the case is acted on if risk >= cut-off, and the learner sees
ONLY the chosen arm's reward (bandit feedback), starting from no knowledge.

It compares four policies, in euros per 1,000 connections at each hub:
  - fixed 40% for everything (today's product), also as the total value (the baseline);
  - two cut-offs set IN ADVANCE: each context's break-even risk from our assumed costs,
    computed on 2025 (the training year), rounded to the nearest allowed arm;
  - the bandit, earning while it learns (mean of 30 runs);
  - the best cut-offs in hindsight (the most any cut-off rule could earn here).

And it repeats this under cost scenarios where the TRUE costs differ from the assumed ones
(cheaper or dearer hotel nights, delay costs): the rule set in advance keeps the assumed costs,
the bandit learns from the true ones. That is where learning should pay off.

It also measures what lower rebook cut-offs (20-25%, below the review band) would mean.

Writes
  eval/bandit_value.csv       per scenario and hub: baseline and the gain of each policy
  eval/bandit_learners.csv    per learner (assumed costs): the same, on its informative cases
  eval/bandit_sim.csv         per learner and arm (assumed costs): mean reward, bandit pick shares
  eval/bandit_unreviewed.csv  rebook cut-offs below the review band
  eval/bandit_sim.png         the learners' choices over time (assumed costs)
  monitoring/bandit_prior.json  the app's warm start (each arm's average reward over the replay,
                                per learner; bandit.py caps it at WARM_START_N cases per arm)
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bandit  # noqa: E402
import pipeline  # noqa: E402

SEEDS = 30
TEST_FROM = "2026-01-01"
EARLY_GAIN = pipeline.MISS_COST_EUR * pipeline.EARLY_SAVING  # 67.5: what acting early saves on a real miss
# True costs that may differ from the assumed ones: (EUR per hour later, EUR per hotel night).
SCENARIOS = {
    "assumed costs (EUR 10/h, hotel EUR 180)": (10, 180),
    "cheaper hotel (EUR 100)": (10, 100),
    "dearer hotel (EUR 300)": (10, 300),
    "dearer delays (EUR 25/h)": (25, 180),
    "free delays (EUR 0/h)": (0, 180),
}
ASSUMED = next(iter(SCENARIOS))


def set_costs(per_hour: float, hotel: float) -> None:
    bandit.DELAY_EUR_PER_HOUR, bandit.OVERNIGHT_EUR = per_hour, hotel


def run_learner(rewards: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """rewards: cases x arms (full information, used only to look up the chosen arm's reward).
    Returns the chosen arm index per case and the reward received."""
    rng = np.random.default_rng(seed)
    n_arms = rewards.shape[1]
    sums, sq, counts = np.zeros(n_arms), np.zeros(n_arms), np.zeros(n_arms)
    chosen, got = np.empty(len(rewards), int), np.empty(len(rewards))
    for i, row in enumerate(rewards):
        draws = []
        for k in range(n_arms):
            mean = sums[k] / counts[k] if counts[k] else 0.0
            stats = {"n": counts[k], "mean": mean,
                     "var": (sq[k] / counts[k] - mean ** 2) if counts[k] > 1 else bandit.PRIOR_SD ** 2}
            draws.append(rng.normal(*bandit.posterior(stats)))
        k = int(np.argmax(draws))
        chosen[i], got[i] = k, row[k]
        sums[k] += row[k]; sq[k] += row[k] ** 2; counts[k] += 1
    return chosen, got


def gain(missed: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """What acting instead of keeping is worth on each case (reward(act) - reward(keep))."""
    return np.array([bandit.reward(True, m, c) - bandit.reward(False, m) for m, c in zip(missed, cost)])


def advance_rule() -> dict:
    """The cut-off per context a team would set in advance: break-even risk from the ASSUMED
    costs, with the false-alarm cost per context measured on 2025, rounded to the nearest arm."""
    meta = json.loads(pipeline.MODEL_META.read_text())
    clf = joblib.load(pipeline.MODEL_FILE)
    c = pd.read_csv(ROOT / "data" / "connections.csv.gz")
    c = c[c["date"] < TEST_FROM]
    c = c[clf.predict_proba(c[meta["features"]])[:, 1] >= 0.35]
    sched = pd.read_csv(ROOT / "data" / "schedule.csv")
    costs, context = bandit.action_costs(c, sched[sched["date"] < TEST_FROM], with_context=True)
    rule = {}
    for ctx in bandit.CONTEXTS:
        false_alarm = pipeline.FALSE_ALARM_COST_EUR * costs[context == ctx].mean() / bandit.MEAN_ACTION_COST
        break_even = false_alarm / (EARLY_GAIN + false_alarm)
        arms = np.array(bandit.arms(ctx))
        rule[ctx] = {"false_alarm_eur": round(false_alarm, 1), "break_even": round(break_even, 3),
                     "cutoff": float(arms[np.abs(arms - break_even).argmin()])}
    return rule


def main() -> None:
    meta = json.loads(pipeline.MODEL_META.read_text())
    clf = joblib.load(pipeline.MODEL_FILE)
    c = pd.read_csv(ROOT / "data" / "connections.csv.gz")
    test = c[c["date"] >= TEST_FROM].copy()
    n_hub = test.groupby("hub").size().to_dict()
    real_miss_rate = test.groupby("hub")["missed"].mean().round(4).to_dict()
    test["risk"] = clf.predict_proba(test[meta["features"]])[:, 1]
    sched = pd.read_csv(ROOT / "data" / "schedule.csv")
    sched = sched[sched["date"] >= TEST_FROM]
    # Every case where some policy below might act (risk >= 20%), in time order.
    acts = test[test["risk"] >= 0.20].sort_values(["date", "in_sched_arr"]).copy()
    _, acts["context"] = bandit.action_costs(acts, sched, with_context=True)

    rule = advance_rule()
    print(f"Rule set in advance (2025, assumed costs): {rule}")

    hub_rows, learner_rows, arm_rows, curves, learners = [], [], [], {}, {}
    for scenario, (per_hour, hotel) in SCENARIOS.items():
        set_costs(per_hour, hotel)
        acts["cost"] = bandit.action_costs(acts, sched)
        acts["gain"] = gain(acts["missed"].to_numpy().astype(bool), acts["cost"].to_numpy())
        for hub in sorted(n_hub):
            per_1000 = 1000 / n_hub[hub]
            h = acts[acts["hub"] == hub]
            baseline = h.loc[h["risk"] >= pipeline.FLAG_AT, "gain"].sum() * per_1000
            totals = {"advance": 0.0, "bandit": 0.0, "hindsight": 0.0}
            for ctx in bandit.CONTEXTS:
                key = bandit.learner_key(hub, ctx)
                arms = np.array(bandit.arms(ctx))
                g = h[(h["context"] == ctx) & (h["risk"] >= arms[0]) & (h["risk"] < arms[-1])]
                missed = g["missed"].to_numpy().astype(bool)
                acted = g["risk"].to_numpy()[:, None] >= arms[None, :]
                full = np.array([[bandit.reward(a, m, c_) for a in row] for row, m, c_ in zip(acted, missed, g["cost"])])
                fixed40 = np.array([bandit.reward(r >= pipeline.FLAG_AT, m, c_) for r, m, c_ in zip(g["risk"], missed, g["cost"])])
                runs = [run_learner(full, seed) for seed in range(SEEDS)]
                bandit_sum = float(np.mean([got.sum() for _, got in runs]))
                advance_sum = full[:, list(arms).index(rule[ctx]["cutoff"])].sum()
                best = int(full.sum(axis=0).argmax())
                totals["advance"] += (advance_sum - fixed40.sum()) * per_1000
                totals["bandit"] += (bandit_sum - fixed40.sum()) * per_1000
                totals["hindsight"] += (full.sum(axis=0).max() - fixed40.sum()) * per_1000
                if scenario == ASSUMED:
                    picks = np.array([chosen for chosen, _ in runs])
                    last = picks[:, -max(len(g) // 3, 1):]
                    curves[key] = np.stack([(picks == k).mean(axis=0) for k in range(len(arms))])
                    learners[key] = {str(arm): {"count": int(len(g)), "n": float(len(g)), "mean": float(full[:, k].mean()),
                                                "var": float(full[:, k].var())} for k, arm in enumerate(arms)}
                    learner_rows.append({
                        "learner": key, "informative_cases": len(g),
                        "fixed_40_eur_per_1000": round(fixed40.sum() * per_1000, 1),
                        "set_in_advance_eur_per_1000": round(advance_sum * per_1000, 1),
                        "bandit_eur_per_1000": round(bandit_sum * per_1000, 1),
                        "best_in_hindsight_eur_per_1000": round(full.sum(axis=0).max() * per_1000, 1),
                        "set_in_advance_arm": f"{rule[ctx]['cutoff']:.0%}", "best_arm": f"{arms[best]:.0%}",
                    })
                    for k, arm in enumerate(arms):
                        arm_rows.append({
                            "learner": key, "arm": f"{arm:.0%}", "informative_cases": len(g),
                            "full_info_mean_reward_eur": round(full[:, k].mean(), 2),
                            "bandit_pick_share_last_third": round(float((last == k).mean()), 3),
                            "bandit_final_favourite_share_of_runs": round(float(np.mean(
                                [np.bincount(p, minlength=len(arms)).argmax() == k for p in last])), 3),
                        })
            hub_rows.append({"scenario": scenario, "hub": hub, "fixed_40_total_eur_per_1000": round(baseline, 1)}
                            | {f"{k}_gain_eur_per_1000": round(v, 1) for k, v in totals.items()}
                            | {f"{k}_gain_pct": round(100 * v / baseline, 2) for k, v in totals.items()})
    set_costs(*SCENARIOS[ASSUMED])

    # Rebook cut-offs below the review band (20-25%): unreviewed early rebookings.
    acts["cost"] = bandit.action_costs(acts, sched)
    acts["gain"] = gain(acts["missed"].to_numpy().astype(bool), acts["cost"].to_numpy())
    unreviewed = []
    for hub in sorted(n_hub):
        h = acts[(acts["hub"] == hub) & (acts["context"] == "rebook")]
        value = {cut: h.loc[h["risk"] >= cut, "gain"].sum() * 1000 / n_hub[hub] for cut in (0.20, 0.25, 0.30)}
        best_low = max((0.20, 0.25), key=value.get)
        zone = h[(h["risk"] >= best_low) & (h["risk"] < 0.30)]
        hours = (zone["cost"] - bandit.REBOOK_HANDLING_EUR) / bandit.DELAY_EUR_PER_HOUR
        unreviewed.append({
            "hub": hub, "best_rebook_cutoff_below_band": f"{best_low:.0%}",
            "unreviewed_rebooks_per_1000": round(len(zone) * 1000 / n_hub[hub], 1),
            "share_who_would_have_made_it": round(1 - zone["missed"].mean(), 3),
            "hours_later_median": round(hours.median(), 1), "hours_later_p75": round(hours.quantile(0.75), 1),
            "extra_gain_vs_30pct_eur_per_1000": round(value[best_low] - value[0.30], 1),
        })

    out = ROOT / "eval"
    pd.DataFrame(hub_rows).to_csv(out / "bandit_value.csv", index=False)
    pd.DataFrame(learner_rows).to_csv(out / "bandit_learners.csv", index=False)
    pd.DataFrame(arm_rows).to_csv(out / "bandit_sim.csv", index=False)
    pd.DataFrame(unreviewed).to_csv(out / "bandit_unreviewed.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nPer learner (assumed costs), euros per 1,000 connections at the hub:")
    print(pd.DataFrame(learner_rows).to_string(index=False))
    print("\nGain vs fixed 40% per scenario (the rule set in advance keeps the assumed costs):")
    print(pd.DataFrame(hub_rows).to_string(index=False))
    print("\nRebook cut-offs below the review band:")
    print(pd.DataFrame(unreviewed).to_string(index=False))

    prior = {"note": "Simulated warm start from data_prep/simulate_bandit.py: each arm's reward over every "
                     "replayed case, per learner (assumed costs). bandit.py caps it at WARM_START_N cases per arm.",
             "real_miss_rate": real_miss_rate, "set_in_advance": rule, "learners": learners}
    (ROOT / "monitoring").mkdir(exist_ok=True)
    bandit.PRIOR_FILE.write_text(json.dumps(prior, indent=2))
    print(f"\nWrote eval/bandit_value.csv, bandit_learners.csv, bandit_sim.csv, bandit_unreviewed.csv and {bandit.PRIOR_FILE.relative_to(ROOT)}.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: run with `uv run --with matplotlib` for the chart.")
        return
    colors = {0.30: "#72B7B2", 0.35: "#4C78A8", 0.40: "#F58518", 0.45: "#54A24B", 0.50: "#B279A2"}
    best_arm = {r["learner"]: r["best_arm"] for r in learner_rows}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True)
    for ax, key in zip(axes.flat, bandit.LEARNERS):
        curve = curves[key]
        window = max(curve.shape[1] // 25, 1)
        for k, arm in enumerate(bandit.arms(key.split("/")[1])):
            ax.plot(pd.Series(curve[k]).rolling(window, min_periods=1).mean(), color=colors[arm], label=f"{arm:.0%}")
        ax.set_title(f"{key}: share of {SEEDS} runs picking each cut-off (best in hindsight: {best_arm[key]})", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("informative cases, in time order (Jan-Mar 2026)")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of runs")
    fig.tight_layout()
    fig.savefig(out / "bandit_sim.png", dpi=150)
    print("Wrote eval/bandit_sim.png.")


if __name__ == "__main__":
    main()
