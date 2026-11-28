"""
Campaign analysis: the policy before and after, and the pre-registered reading (protocol, section 11).
Reads only the aggregated exports; no Gemini call, no logs, no new rating.

    uv run python main.py export-logs
    uv run python eval/export_rl_evidence.py --logs-dir logs --out eval/rl_evidence/end
    uv run python eval/rl_campaign/analyse_campaign.py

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


def reading(snap: pd.DataFrame) -> str:
    best = snap.sort_values("p_select", ascending=False).iloc[0]
    p, n = float(best["p_select"]), int(best["n_real"])
    if p >= 0.90 and n >= 30:
        return f"Clear preference: {best['arm']} (P(best) {p:.2f}, {n} counted ratings)."
    if p >= 0.70:
        return f"Tentative preference: {best['arm']} (P(best) {p:.2f}, {n} counted ratings); weak evidence."
    return (f"No clear preference (highest P(best) {p:.2f}, {best['arm']}, {n} counted ratings). "
            "A valid result under the protocol.")


def main() -> None:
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
        f"- Response rate of eligible requests: {(m1.get('response_rate') or {}).get('rate')}; median reward delay: "
        f"{(m1.get('reward_delay') or {}).get('median_s')} s.",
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
    lines += ["", "Limits: all raters are team members (not technicians); 5 readings each; adaptive sampling bends "
              "interval coverage; the style changes only the text, never the decision or the review."]
    text = "\n".join(lines) + "\n"
    (EVID / "analysis.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
