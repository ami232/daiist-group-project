"""
Evaluation. `uv run python main.py evaluate` (this file, or evaluate.ipynb)

Runs every case in eval/cases.csv through the pipeline and reports review rate,
accuracy, latency and cost per kind, the comparison with the baseline, and what
happened to the students who really dropped out.
"""

import csv
import re
import time
from pathlib import Path

import pandas as pd

import env
import pipeline

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "eval" / "cases.csv"
RESULTS = ROOT / "eval" / "results.csv"
COMPARISON = ROOT / "eval" / "product_vs_baseline.csv"


def predicted_label(result: dict) -> str:
    """Turn the pipeline result into the same vocabulary as the `expected` column."""
    b = result["outputs"].get("component_b") or {}
    if b.get("decision") == "refuse":
        return "refuse"
    if result["review"]:
        return "review"
    if b.get("decision") == "intervene":
        return f"intervene:{b['intervention']}"
    return "no_action"


def is_correct(case: dict, result: dict) -> bool:
    """End-to-end result is correct if it matches the expected label exactly."""
    return predicted_label(result) == case["expected"].strip()


def real_outcome(case: dict) -> str:
    """Real outcome (Graduate / Dropout / Enrolled) written in the `notes` column, or ''."""
    match = re.search(r"outcome=(\w+)", case.get("notes") or "")
    return match.group(1) if match else ""


def gemini_failed(result: dict) -> bool:
    """True if the student was at risk but the rule-based fallback answered instead of Gemini."""
    a = result["outputs"].get("component_a") or {}
    b = result["outputs"].get("component_b") or {}
    return bool(a.get("at_risk")) and b.get("model") == "rules"


def main() -> None:
    env.load_env()
    with CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]
    rows = []
    for i, case in enumerate(cases, 1):
        print(f"  {i}/{len(cases)}", end="\r", flush=True)
        started = time.perf_counter()
        result = pipeline.run(case["input"])
        rows.append({
            "id": case["id"],
            "kind": case["kind"].strip().lower(),
            "expected": case["expected"].strip(),
            "predicted": predicted_label(result),
            "outcome": real_outcome(case),
            "review": result["review"],
            "correct": is_correct(case, result),
            "gemini_failed": gemini_failed(result),
            "latency_s": round(time.perf_counter() - started, 3),
            "tokens": result["tokens"],
            "cost_eur": result["cost_eur"],
            "outputs": result["outputs"],
        })
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS, index=False)
    print(f"Wrote {RESULTS.relative_to(ROOT)} ({len(results)} cases).\n")

    by_kind = results.groupby("kind").agg(
        cases=("id", "count"),
        sent_to_review=("review", "mean"),
        correct=("correct", "mean"),
        median_latency_s=("latency_s", "median"),
        max_latency_s=("latency_s", "max"),
        mean_cost_eur=("cost_eur", "mean"),
    )
    print(by_kind.round(3).to_string())
    print(f"\nTotal cost of this run: €{results['cost_eur'].sum():.4f}, {results['tokens'].sum()} tokens.")

    # Cases where Gemini failed: the numbers of this run are not valid until they are re-run.
    failed = results[results["gemini_failed"]]
    print("\nGemini failed (rule fallback), re-run later:", list(failed["id"]) or "none")

    # Baseline: how would the `baseline` column have done on the same cases?
    baseline_ok = pd.Series(
        [c["baseline"].strip() == c["expected"].strip() for c in cases], dtype=float
    )
    comparison = pd.DataFrame({
        "kind": results["kind"].values,
        "product": results["correct"].astype(float).values,
        "baseline": baseline_ok.values,
    }).groupby("kind").mean()
    comparison.loc["ALL"] = [results["correct"].astype(float).mean(), baseline_ok.mean()]
    comparison.to_csv(COMPARISON)
    print("\nAccuracy, product vs baseline:\n" + comparison.round(3).to_string())
    print(f"\nWrote {COMPARISON.relative_to(ROOT)}.")

    # Wrong cases, to analyse in the REPORT (Failures).
    wrong = results[~results["correct"]][["id", "kind", "expected", "predicted"]]
    print("\nWrong cases:\n" + (wrong.to_string(index=False) if len(wrong) else "none"))

    # Real outcomes: what happened to the students, regardless of the expected label.
    known = results[results["outcome"] != ""].copy()
    known["dropped"] = (known["outcome"] == "Dropout").astype(int)
    print("\nReal dropout rate by whether the product sent the case to review:")
    print(known.groupby("review")["dropped"].agg(cases="count", dropouts="sum", rate="mean").round(3).to_string())
    dropouts = known[known["dropped"] == 1]
    caught = int((dropouts["predicted"] != "no_action").sum())
    print(f"\nReal dropouts that got an intervention or review: {caught} of {len(dropouts)}")
    print("Real dropouts the product left with no action:", list(dropouts[dropouts["predicted"] == "no_action"]["id"]) or "none")

    # Brief and rationale quality (LLM judge) and its agreement with eval/human_labels.csv:
    # see judge.py (uv run python judge.py). Component A's own metrics: eval/component_a_metrics.json.


if __name__ == "__main__":
    main()