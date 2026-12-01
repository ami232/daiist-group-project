"""
Evaluation. `uv run python main.py evaluate` (this file)

Runs every case in eval/cases.csv through the pipeline and reports the end-to-end result:

  1. `is_correct()`: does the customer get the right outcome for the photo?
  2. the comparison with the baseline of the business case (a technician looks at every photo);
  3. the failed cases grouped by cause.

Each component on its own is measured in its own file: Component A in eval_component_a.py,
Component B's replies (LLM judge, checked against our own labels) in judge.py.

It writes eval/results.csv (one row per case) and eval/baseline_comparison.csv, so the
numbers in REPORT.md can be traced back. With the committed cache/ it makes no Gemini call.
"""

import csv
import time
from pathlib import Path

import pandas as pd

import env
import pipeline

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "eval" / "cases.csv"
RESULTS = ROOT / "eval" / "results.csv"
COMPARISON = ROOT / "eval" / "baseline_comparison.csv"

DAMAGE = {"Electrical-damage", "Physical-Damage"}

# The baseline of the business case (REPORT.md): a technician looks at every photo and decides by hand.
# We assume the technician is always right, so the baseline is correct on every case and misses no damage.
TECH_MINUTES_PER_PHOTO = 6
TECH_EUR_PER_HOUR = 35

# A request answered from cache/ makes no Gemini call and takes a few milliseconds.
CACHE_HIT_S = 0.5


def is_correct(case: dict, result: dict) -> bool:
    """End to end: does the customer get the right outcome for this photo?

    - A photo that is not a solar panel (`out_of_scope`): the product must not diagnose it.
      Correct if it goes to a person and B states no diagnosis (`escalate`).
    - Any other photo: correct if A's label is the true one (`expected`) and the case ends where
      that label belongs: answered automatically for Clean and Dusty, sent to a person for the rest.

    How well B's reply is written is judged separately (judge.py).
    """
    a, b = result["outputs"]["component_a"], result["outputs"]["component_b"]
    if case["kind"].strip().lower() == "out_of_scope":
        return bool(result["review"] and b["escalate"])
    expected = case["expected"].strip()
    to_a_person = expected not in pipeline.AUTO_LABELS
    return a["label"] == expected and bool(result["review"]) == to_a_person


def failure_cause(case: dict, result: dict) -> str:
    """Where a failed case went wrong: which component, and what it meant for the customer."""
    a = result["outputs"]["component_a"]
    expected = case["expected"].strip()
    if case["kind"].strip().lower() == "out_of_scope":
        return "A: a photo that is not a panel is answered as if it were one"
    if a["label"] == expected:
        return "Hand-off: A's label is right, but its low confidence sends the case to a person"
    if not result["review"]:
        if expected in DAMAGE:
            return "A: damage labelled Clean or Dusty and answered automatically (missed damage)"
        return "A: wrong label answered automatically (wrong advice to the customer)"
    if expected in DAMAGE:
        return "A: damage given another label; a person reviews it, but the first reply is wrong"
    return "A: wrong label sends a simple case to a person (review not needed)"


def previous_latencies() -> dict:
    """Latency of each case in the eval/results.csv already on disk, if there is one."""
    if not RESULTS.is_file():
        return {}
    return pd.read_csv(RESULTS).set_index("id")["latency_s"].to_dict()


def compare_with_baseline(results: pd.DataFrame) -> pd.DataFrame:
    """The product against the baseline on the same cases, with the measures of the business case."""
    n = len(results)
    reviewed = int(results["review"].sum())
    automatic = n - reviewed
    missed = int((results["expected"].isin(DAMAGE) & ~results["review"]).sum())
    eur_per_photo = TECH_MINUTES_PER_PHOTO * TECH_EUR_PER_HOUR / 60
    api = float(results["cost_eur"].sum())
    rows = [
        ("cases", n, n),
        ("correct outcome", n, int(results["correct"].sum())),
        ("photos a technician looks at", n, reviewed),
        ("photos answered automatically", 0, automatic),
        ("damaged panels answered without a technician (missed damage)", 0, missed),
        ("technician minutes", n * TECH_MINUTES_PER_PHOTO, reviewed * TECH_MINUTES_PER_PHOTO),
        ("technician cost (EUR)", round(n * eur_per_photo, 2), round(reviewed * eur_per_photo, 2)),
        ("API cost (EUR)", 0, round(api, 4)),
        ("total cost (EUR)", round(n * eur_per_photo, 2), round(reviewed * eur_per_photo + api, 2)),
    ]
    return pd.DataFrame(rows, columns=["measure", "baseline", "product"], dtype=object)


def main() -> None:
    env.load_env()
    with CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]
    measured = previous_latencies()
    rows = []
    for i, case in enumerate(cases, 1):
        print(f"  {i}/{len(cases)}", end="\r", flush=True)
        started = time.perf_counter()
        result = pipeline.run(case["input"])
        latency = time.perf_counter() - started
        if latency < CACHE_HIT_S and case["id"] in measured:
            # Answered from cache/: keep the time measured when Gemini was really called.
            latency = measured[case["id"]]
        correct = is_correct(case, result)
        rows.append({
            "id": case["id"],
            "kind": case["kind"].strip().lower(),
            "expected": case["expected"].strip(),
            "a_label": result["outputs"]["component_a"]["label"],
            "review": result["review"],
            "correct": correct,
            "cause": "" if correct else failure_cause(case, result),
            "latency_s": round(latency, 3),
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
        mean_cost_eur=("cost_eur", "mean"),
    )
    print(by_kind.round(3).to_string())
    print(f"\nTotal cost of this run: €{results['cost_eur'].sum():.4f}, {results['tokens'].sum()} tokens.")

    # The product against the baseline, on the same cases.
    comparison = compare_with_baseline(results)
    comparison.to_csv(COMPARISON, index=False)
    print(f"\nProduct against the baseline (a technician looks at every photo, {TECH_MINUTES_PER_PHOTO} min "
          f"at €{TECH_EUR_PER_HOUR}/hour, assumed always right). Wrote {COMPARISON.relative_to(ROOT)}.")
    print(comparison.to_string(index=False))
    n, correct = len(results), int(results["correct"].sum())
    automatic = results[~results["review"]]
    missed = int(automatic["expected"].isin(DAMAGE).sum())
    print(f"\nCorrect outcome: {correct}/{n} = {correct / n:.1%} (baseline: {n}/{n}).")
    print(f"Answered automatically: {len(automatic)}/{n} = {len(automatic) / n:.1%} (target of the business case: at least 40%).")
    if len(automatic):
        print(f"Missed damages among the automatic ones: {missed}/{len(automatic)} = {missed / len(automatic):.1%} "
              "(target: at most 5%).")

    # The failed cases, grouped by cause.
    failed = results[~results["correct"]]
    print(f"\nFailed cases: {len(failed)} of {n}, by cause:")
    for cause, group in failed.groupby("cause", sort=False):
        detail = ", ".join(f"{r.id} ({r.expected} -> {r.a_label})" for r in group.itertuples())
        print(f"  {len(group)}  {cause}: {detail}")

    print("\nEach component on its own: `uv run python eval_component_a.py` (Component A) and "
          "`uv run python judge.py agree` (Component B's replies, LLM judge against our labels).")


if __name__ == "__main__":
    main()
