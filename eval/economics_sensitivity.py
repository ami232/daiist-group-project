"""Economic evaluation and sensitivity analysis.  OWNER: WP2.

    uv run python eval/economics_sensitivity.py                         # development run, on validation
    uv run python eval/economics_sensitivity.py --report-split test     # FINAL run, once, after the freeze
    uv run python eval/economics_sensitivity.py --llm-eur 0.002         # with the measured AI cost per request

What it does (REPORT.md, "Economic model"):
1. Scores MaintAI (component_a.assess, WP1) and the baselines B0, B1, B2 (eval/baselines.py, WP4) with ONE
   cost model (maintai/economics.py).
2. Baselines: tuned by WP4's `baselines.tuned(a)` on train + validation. MaintAI: its own threshold and review
   rule (model card, WP1); for the sensitivity settings the threshold is re-tuned on validation only.
3. Reports costs per 1,000 processes on the chosen split. The default is validation (development run).
   The test split keeps the natural failure rate and must be used ONCE, for the final result: pass
   `--report-split test` only after the team freezes the system. eval/cases.csv is never used here.
4. Saving against the main baseline (B1 or B2, chosen by WP4 on validation) with a paired bootstrap 95% interval.
5. Sensitivity: C_F/C_I 5-50, e 0.5-1.0, C_R 0-50 EUR, volume 200-5,000 per day; the baselines and the
   MaintAI threshold are re-tuned for every setting without using the test split.

Outputs: eval/economics_results.json and eval/economics_sensitivity.csv.
Results are MODEL OUTPUTS UNDER ASSUMPTIONS, not observed savings. A development run on validation is
optimistic for every policy (all of them were tuned there): it is a check, not the result.
"""

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import baselines  # noqa: E402  (WP4: eval/baselines.py)
from maintai import component_a, economics  # noqa: E402
from maintai.schemas import MachineInput  # noqa: E402

INPUTS = ["type", "air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min"]
RATIOS = [5, 10, 20, 30, 40, 50]  # C_F / C_I, with C_I fixed at the working value
EFFECTIVENESS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
REVIEW_COSTS = [0, 15, 25, 50]
VOLUMES = [200, 1000, 2000, 5000]


def risk_scores(df: pd.DataFrame) -> dict:
    """What component A says about every row: p_fail, out-of-range flag, and the model's own threshold."""
    p, ood, version, threshold = [], [], "", None
    for row in df[INPUTS].to_dict("records"):
        risk = component_a.assess(MachineInput(**row))
        p.append(risk.p_fail)
        ood.append(bool(risk.ood_flags))
        version, threshold = risk.model_version, risk.threshold
    return {"p": np.array(p), "ood": np.array(ood), "version": version, "threshold": threshold}


def evaluate_setting(a, val, rep, s_val, s_rep, llm_eur, n_boot, model_threshold=None) -> dict:
    """Tune on train + validation (baselines) and validation (MaintAI threshold), report on `rep`."""
    y_val, y_rep = val["failure"].to_numpy(bool), rep["failure"].to_numpy(bool)

    tuned = economics.tune_threshold(
        s_val["p"], y_val, a, llm_eur=llm_eur,
        review_rule=lambda p, t: economics.default_review_rule(p, t, ood=s_val["ood"]))
    thr = tuned["threshold"] if model_threshold is None else model_threshold  # WP1's own threshold for the headline

    b1, b2, main_name = baselines.tuned(a)
    rules = {"B1": b1, "B2": b2}
    main = rules[main_name]

    d_maint = s_rep["p"] >= thr
    r_maint = economics.default_review_rule(s_rep["p"], thr, ood=s_rep["ood"])
    c_maint = economics.cost_vector(y_rep, d_maint, r_maint, llm_eur, a)
    c_main = economics.cost_vector(y_rep, main.decide(rep), None, 0.0, a)
    none = np.zeros(len(y_rep), bool)

    summaries = {
        "B0": economics.policy_summary(y_rep, none, None, 0.0, a),
        "B1": economics.policy_summary(y_rep, rules["B1"].decide(rep), None, 0.0, a),
        "B2": economics.policy_summary(y_rep, rules["B2"].decide(rep), None, 0.0, a),
        "MaintAI": economics.policy_summary(y_rep, d_maint, r_maint, llm_eur, a),
    }
    saving = economics.paired_saving(c_main, c_maint, n_boot=n_boot)
    load = economics.daily_load(summaries["MaintAI"]["reviews_per_1000"] / 1000,
                                summaries["MaintAI"]["interventions_per_1000"] / 1000, a=a)
    return {"threshold": thr, "threshold_retuned_on_validation": tuned["threshold"],
            "main_baseline": main_name,
            "baseline_rules": {"B1": rules["B1"].describe(), "B2": rules["B2"].describe()},
            "report": summaries, "saving_vs_main_baseline": saving, "daily_load": load,
            "monthly_value_eur": economics.monthly_value(saving["saving_per_1000"], a=a),
            "saving_vs_b0": float((economics.cost_vector(y_rep, none, None, 0.0, a).mean() - c_maint.mean()) * 1000)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report-split", choices=["validation", "test"], default="validation",
                    help="split the costs are reported on. 'test' = FINAL run, once, after the freeze")
    ap.add_argument("--llm-eur", type=float, default=0.0,
                    help="measured AI cost per request in EUR (default 0 = NOT measured yet, stated in the output)")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    args = ap.parse_args()
    final = args.report_split == "test"

    val, rep = baselines.load("validation"), baselines.load(args.report_split)
    s_val = risk_scores(val)
    s_rep = s_val if not final else risk_scores(rep)
    version = s_val["version"]
    base = economics.DEFAULT

    headline = evaluate_setting(base, val, rep, s_val, s_rep, args.llm_eur, args.boot, model_threshold=s_val["threshold"])

    rows = []

    def add(sweep, label, a, volume=None):
        res = evaluate_setting(a, val, rep, s_val, s_rep, args.llm_eur, args.boot)
        s = res["saving_vs_main_baseline"]
        v = volume or a.processes_per_day
        maint = res["report"]["MaintAI"]
        rows.append({"sweep": sweep, "setting": label, "cf_over_ci": round(a.failure_eur / a.intervention_eur, 2),
                     "effectiveness": a.prevention_effectiveness, "review_eur": a.review_eur, "volume_per_day": v,
                     "threshold": res["threshold"], "main_baseline": res["main_baseline"],
                     "maintai_cost_per_1000": maint["cost_per_1000"],
                     "baseline_cost_per_1000": res["report"][res["main_baseline"]]["cost_per_1000"],
                     "saving_per_1000": s["saving_per_1000"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                     "relative_saving": s["relative_saving"], "ci_above_zero": s["ci_low"] > 0,
                     "recall": maint["recall"],
                     "reviews_per_day": economics.daily_load(maint["reviews_per_1000"] / 1000, 0, v, a)["reviews_per_day"],
                     "monthly_value_eur": economics.monthly_value(s["saving_per_1000"], v, a=a)})

    for r in RATIOS:
        add("ratio", f"CF/CI={r}", replace(base, failure_eur=base.intervention_eur * r))
    for e in EFFECTIVENESS:
        add("effectiveness", f"e={e}", replace(base, prevention_effectiveness=e))
    for c in REVIEW_COSTS:
        add("review", f"CR={c}", replace(base, review_eur=float(c)))
    for v in VOLUMES:
        add("volume", f"V={v}", replace(base, processes_per_day=v), volume=v)
    for r in RATIOS:
        for e in EFFECTIVENESS:
            add("grid", f"CF/CI={r}, e={e}", replace(base, failure_eur=base.intervention_eur * r,
                                                    prevention_effectiveness=e))

    grid = [r for r in rows if r["sweep"] == "grid" and r["effectiveness"] >= 0.6 and r["cf_over_ci"] >= 10]
    criterion = {"cells": len(grid), "cells_with_ci_above_zero": sum(r["ci_above_zero"] for r in grid),
                 "rule": "criterion 1 asks for most cells with e >= 0.6 and CF/CI >= 10 (REPORT.md)"}
    if version.startswith("stub"):
        status = "DEMO: component A is a stub, these numbers mean nothing"
    elif final:
        status = "FINAL run on the test split: model outputs under assumptions"
    else:
        status = "DEVELOPMENT run on validation: optimistic, every policy was tuned there. Not the final result"
    summary = {
        "status": status, "label": "Simulated savings under assumptions. NOT observed savings.",
        "report_split": args.report_split, "component_a_version": version,
        "assumptions": base.__dict__, "operating_days_per_month": economics.OPERATING_DAYS_PER_MONTH,
        "review_hours_per_review": economics.REVIEW_HOURS,
        "llm_eur_per_request": args.llm_eur,
        "llm_cost_note": "measured value" if args.llm_eur else "NOT measured yet: AI cost set to 0 in this run",
        "fx": economics.FX_SOURCE, "gemini_prices": economics.PRICE_SOURCE,
        "tuning_data": {"baselines": "train + validation (WP4, baselines.tuned)",
                        "maintai_threshold": "model card (WP1) for the headline; validation for the sensitivity settings"},
        "report_n": len(rep), "report_failures": int(rep["failure"].sum()),
        "headline": headline, "criterion_1_grid": criterion,
        "limits": ["Process-level bootstrap treats rows as independent; neighbouring rows are correlated.",
                   "Baselines need no review and no AI cost (agreed with WP4).",
                   "Few failures in the split, so intervals are wide.",
                   "Validation was used by WP1 to choose the model and the threshold: a validation run is optimistic."],
    }
    (ROOT / "eval" / "economics_results.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    with open(ROOT / "eval" / "economics_sensitivity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    s = headline["saving_vs_main_baseline"]
    t = headline["report"]
    print(f"[{status}]\n  A = {version}, threshold {headline['threshold']:.3f} "
          f"(re-tuned on validation: {headline['threshold_retuned_on_validation']:.2f}), main baseline {headline['main_baseline']}")
    print(f"  B1: {headline['baseline_rules']['B1']}\n  B2: {headline['baseline_rules']['B2']}")
    for name in ("B0", "B1", "B2", "MaintAI"):
        x = t[name]
        print(f"  {name:8s} cost/1000 = {x['cost_per_1000']:9.0f} EUR   recall = {x['recall'] if x['recall'] is None else round(x['recall'], 3)}")
    print(f"  saving vs {headline['main_baseline']} = {s['saving_per_1000']:.0f} EUR per 1,000 "
          f"(95% CI {s['ci_low']:.0f} to {s['ci_high']:.0f}), {s['relative_saving']:.1%}")
    print(f"  reviews/day = {headline['daily_load']['reviews_per_day']:.0f}; monthly value = {headline['monthly_value_eur']:.0f} EUR (simulated)")
    print(f"  grid check (e>=0.6, CF/CI>=10): CI above zero in {criterion['cells_with_ci_above_zero']}/{criterion['cells']} cells")


if __name__ == "__main__":
    main()