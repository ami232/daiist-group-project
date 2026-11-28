"""
Campaign analysis: the policy before and after, and the pre-registered reading (protocol, section 11).
Reads only the aggregated exports; no Gemini call, no logs, no new rating.

    uv run python main.py export-logs
    uv run python eval/export_rl_evidence.py --logs-dir logs --out eval/rl_evidence/end
    uv run python eval/rl_campaign/analyse_campaign.py
    uv run python eval/rl_campaign/analyse_campaign.py --exclude eval/rl_evidence/provisional_2026-11-28_P06

With --exclude, a second, NOT pre-registered table repeats the posteriors without the ratings counted in that
earlier export (the coordinator's own session, partly informed by an AI assistant): a sensitivity check on
independence, never a replacement for the pre-registered result.

Writes eval/rl_evidence/analysis.md (tables for REPORT.md) and prints the same text.

Two different questions, answered separately:
1. Did real ratings update the policy? Yes if eligible ratings were counted and each counted rating moved
   the posterior of the style it rated (alpha or beta + 1) and the selection probabilities (policy_history).
2. Is one style better? Only the pre-registered reading answers it: clear preference if P(best) >= 0.90 with
   at least 30 counted ratings for that style; tentative between 0.70 and 0.90; otherwise no clear
   preference, a valid result. The thresholds are not changed for the smaller campaign (deviation D1).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EVID = ROOT / "eval" / "rl_evidence"


def load(which: str) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    folder = EVID / which
    if not folder.is_dir():
        raise SystemExit(f"{folder} is missing: run export_rl_evidence.py with --out eval/rl_evidence/{which}.")
    return (pd.read_csv(folder / "policy_snapshot.csv"), json.loads((folder / "metrics.json").read_text()),
            pd.read_csv(folder / "policy_history.csv"))


def fmt(x, digits: int = 2) -> str:
    return "n/a" if x is None else f"{float(x):.{digits}f}"


def reading(snap: pd.DataFrame) -> str:
    best = snap.sort_values("p_select", ascending=False).iloc[0]
    p, n = float(best["p_select"]), int(best["n_real"])
    if p >= 0.90 and n >= 30:
        return f"Clear preference: {best['arm']} (P(best) {p:.2f}, {n} counted ratings)."
    if p >= 0.70:
        return f"Tentative preference: {best['arm']} (P(best) {p:.2f}, {n} counted ratings); weak evidence."
    return (f"No clear preference (highest P(best) {p:.2f}, {best['arm']}, {n} counted ratings). "
            "A valid result under the protocol.")


def without(snap: pd.DataFrame, earlier: pd.DataFrame, draws: int = 20000) -> pd.DataFrame:
    """Posteriors after removing the successes and failures counted in an earlier export (neutral prior)."""
    import numpy as np
    from scipy import stats
    e = earlier.set_index("arm")[["successes", "failures"]]
    out = snap[["arm", "successes", "failures"]].copy()
    out["successes"] = [int(r.successes - e.loc[r.arm, "successes"]) for r in out.itertuples()]
    out["failures"] = [int(r.failures - e.loc[r.arm, "failures"]) for r in out.itertuples()]
    a, b = 1 + out["successes"].to_numpy(), 1 + out["failures"].to_numpy()
    rng = np.random.default_rng(0)
    samples = rng.beta(a[:, None], b[:, None], size=(len(a), draws))
    out["mean"] = a / (a + b)
    out["ci_low"], out["ci_high"] = stats.beta.ppf(0.025, a, b), stats.beta.ppf(0.975, a, b)
    out["p_best"] = np.bincount(samples.argmax(axis=0), minlength=len(a)) / draws
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", type=Path, help="earlier export whose ratings are left out in a second table")
    args = ap.parse_args()
    s0, m0, _ = load("start")
    s1, m1, hist = load("end")
    n0, n1 = int(m0.get("n_eligible_ratings", 0)), int(m1.get("n_eligible_ratings", 0))
    cols = ["arm", "alpha", "beta", "mean", "ci_low", "ci_high", "n_real", "successes", "failures", "p_select"]
    table = s0[["arm", "mean", "p_select"]].merge(s1[cols], on="arm", suffixes=("_start", ""))
    steps = hist.groupby("step")["n_feedback"].max() if len(hist) else pd.Series(dtype=int)
    moved = bool(len(steps) > 1 and n1 > n0)
    lines = [
        "# Feedback campaign: policy before and after",
        "",
        f"- Eligible real ratings: start {n0}, end {n1} (operational target 30; reference design 150).",
        f"- Response rate of eligible requests: {fmt((m1.get('response_rate') or {}).get('rate'))}; median reward "
        f"delay: {fmt((m1.get('reward_delay') or {}).get('median_s'), 0)} s.",
        f"- Policy updated by real ratings: **{'yes' if moved else 'no'}** "
        f"({max(len(steps) - 1, 0)} posterior updates in policy_history.csv).",
        f"- Pre-registered reading: **{reading(s1)}**",
        "",
        "| Style | Mean at start | P(best) at start | Positive / negative | Posterior mean (95% interval) | P(best) at end |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in table.iterrows():
        lines.append(f"| {r['arm']} | {r['mean_start']:.2f} | {r['p_select_start']:.2f} | "
                     f"{int(r['successes'])} / {int(r['failures'])} | {r['mean']:.2f} ({r['ci_low']:.2f}–{r['ci_high']:.2f}) | "
                     f"{r['p_select']:.2f} |")
    if args.exclude:
        earlier = pd.read_csv((ROOT / args.exclude if not args.exclude.is_absolute() else args.exclude) / "policy_snapshot.csv")
        w = without(s1, earlier)
        n_left = int(w["successes"].sum() + w["failures"].sum())
        lines += ["", f"**Sensitivity check, not pre-registered:** without the {n1 - n_left} ratings counted in "
                  f"`{args.exclude}` ({n_left} ratings left).", "",
                  "| Style | Positive / negative | Posterior mean (95% interval) | P(best) |", "|---|---|---|---|"]
        for _, r in w.iterrows():
            lines.append(f"| {r['arm']} | {r['successes']} / {r['failures']} | {r['mean']:.2f} "
                         f"({r['ci_low']:.2f}–{r['ci_high']:.2f}) | {r['p_best']:.2f} |")
    lines += ["", "Limits: all raters are team members (not technicians); 5 readings each; adaptive sampling bends "
              "interval coverage; the style changes only the text, never the decision or the review."]
    text = "\n".join(lines) + "\n"
    (EVID / "analysis.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
