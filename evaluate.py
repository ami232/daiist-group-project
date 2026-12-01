"""Run the team's evaluation cases through the pipeline and save per-case evidence."""

import csv
import json
import os
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import env
import pipeline

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "eval" / "cases.csv"
RESULTS = ROOT / "eval" / "results.csv"


@dataclass(frozen=True)
class CaseScores:
    component_a_correct: bool | None = None
    component_b_correct: bool | None = None
    product_correct: bool | None = None
    baseline_correct: bool | None = None
    failure_cause: str | None = None


LABELS = ("monitor", "review", "out_of_scope")
REVIEW_THRESHOLD = 0.08  # fault score at which routing_agent stops offering `monitor`


def product_label(result: dict) -> str:
    """Collapse the queue action into the three labels used in eval/cases.csv.

    review, priority_review and data_review all send the reading to a planner,
    so they all count as `review`.
    """
    action = result["outputs"]["component_b"]["action"]
    return action if action in ("monitor", "out_of_scope") else "review"


def score_case(case: dict, result: dict) -> CaseScores:
    """Team scoring rules.

    - Product: correct when its label (product_label) equals `expected`.
    - Baseline: correct when the `baseline` column equals `expected`.
    - Component A (fault model): correct when its own signal agrees with
      `expected`. It signals review when fault_score >= REVIEW_THRESHOLD or
      the reading is outside the training range. For out_of_scope cases it is
      correct when the input was rejected as invalid.
    - Component B (routing agent): only scored when it had a real choice
      (`monitor` was among its allowed queues) and actually answered. When the
      fault model forces the queue, B is not scored (None).
    """
    expected = (case["expected"] or "").strip().lower()
    baseline = (case["baseline"] or "").strip().lower()
    label = product_label(result)
    a = result["outputs"]["component_a"]
    b = result["outputs"]["component_b"]
    product_ok = label == expected
    baseline_ok = baseline == expected

    if a.get("status") == "invalid_input":
        a_ok = expected == "out_of_scope"
        cause = None if product_ok else "input validation rejected a valid reading"
        return CaseScores(a_ok, None, product_ok, baseline_ok, cause)
    if expected == "out_of_scope":
        return CaseScores(False, None, False, baseline_ok, "input validation accepted an invalid reading")

    a_says_review = a["outside_training_range"] or a["fault_score"] >= REVIEW_THRESHOLD
    a_ok = a_says_review == (expected == "review")
    b_had_choice = not a_says_review
    b_answered = b.get("status") == "agent"
    b_ok = product_ok if (b_had_choice and b_answered) else None

    cause = None
    if not product_ok:
        if not b_answered:
            cause = f"agent unavailable ({b.get('status')}), fallback queue used"
        elif not b_had_choice:
            cause = "fault model false alarm (agent had no monitor option)"
        elif expected == "review":
            cause = "fault model missed it and the agent kept it in monitor"
        else:
            cause = "routing agent escalated a reading the fault model scored low"
    return CaseScores(a_ok, b_ok, product_ok, baseline_ok, cause)


def load_cases() -> list[dict]:
    with CASES.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "input", "kind", "expected", "baseline"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise SystemExit(f"eval/cases.csv is missing columns: {', '.join(sorted(missing))}")
        cases = [case for case in reader if (case.get("input") or "").strip()]
    if not cases:
        raise SystemExit("No evaluation cases yet. Add your team's cases to eval/cases.csv.")
    counts = Counter((case["id"] or "").strip() for case in cases)
    duplicates = sorted(case_id for case_id, count in counts.items() if case_id and count > 1)
    if "" in counts:
        raise SystemExit("Every evaluation case needs an id.")
    if duplicates:
        raise SystemExit(f"Duplicate evaluation case ids: {', '.join(duplicates)}")
    return cases


def evaluate_case(case: dict) -> dict:
    started = time.perf_counter()
    result = pipeline.run(case["input"])
    latency = time.perf_counter() - started
    scores = score_case(case, result)
    return {
        "id": case["id"].strip(),
        "kind": (case["kind"] or "").strip().lower(),
        "review": result["review"],
        "product_label": product_label(result),
        "component_a_correct": scores.component_a_correct,
        "component_b_correct": scores.component_b_correct,
        "product_correct": scores.product_correct,
        "baseline_correct": scores.baseline_correct,
        "failure_cause": scores.failure_cause,
        "latency_s": round(latency, 6),
        "tokens": result["tokens"],
        "cost_eur": result["cost_eur"],
        "expected": case["expected"],
        "baseline": case["baseline"],
        "versions": json.dumps(result["versions"], ensure_ascii=False, sort_keys=True),
        "outputs": json.dumps(result["outputs"], ensure_ascii=False, sort_keys=True),
        "component_metrics": json.dumps(result.get("component_metrics", {}), sort_keys=True),
    }


def score_summary(rows: list[dict], field: str) -> str:
    scores = [row[field] for row in rows if row[field] is not None]
    return f"{sum(scores)}/{len(scores)} correct" if scores else "unscored"


def print_errors(rows: list[dict]) -> None:
    """Confusion matrix and the errors that matter to a maintenance planner."""
    for name, field in (("Product", "product_label"), ("Baseline", "baseline")):
        pairs = [(row["expected"].strip().lower(), row[field].strip().lower()) for row in rows]
        cells = Counter(pairs)
        print(f"\n{name} confusion (rows = expected, columns = predicted):")
        print(" " * 14 + "".join(f"{label:>14}" for label in LABELS))
        for exp in LABELS:
            print(f"{exp:<14}" + "".join(f"{cells[(exp, pred)]:>14}" for pred in LABELS))
        missed = [row["id"] for row, (e, p) in zip(rows, pairs) if e == "review" and p != "review"]
        alarms = [row["id"] for row, (e, p) in zip(rows, pairs) if e == "monitor" and p == "review"]
        accepted = [row["id"] for row, (e, p) in zip(rows, pairs) if e == "out_of_scope" and p != "out_of_scope"]
        reviews = sum(e == "review" for e, _ in pairs)
        print(f"  review recall {reviews - len(missed)}/{reviews}; missed reviews {missed or 'none'}; "
              f"false alarms {alarms or 'none'}; invalid accepted {accepted or 'none'}")
    print()


def print_summary(rows: list[dict]) -> None:
    groups = {}
    for row in rows:
        groups.setdefault(row["kind"], []).append(row)
    for name, group in [("all", rows), *groups.items()]:
        reviewed = sum(row["review"] for row in group)
        latency = statistics.median(row["latency_s"] for row in group)
        print(f"{name}: {len(group)} cases, {reviewed}/{len(group)} sent to review, "
              f"median latency {latency:.3f} s")
        for field in ("component_a_correct", "component_b_correct", "product_correct"):
            print(f"  {field}: {score_summary(group, field)}")

    paired = [
        row for row in rows
        if row["product_correct"] is not None and row["baseline_correct"] is not None
    ]
    if paired:
        print(f"Product vs baseline on the same {len(paired)} scored cases "
              f"(out of {len(rows)}): "
              f"{score_summary(paired, 'product_correct')} vs "
              f"{score_summary(paired, 'baseline_correct')}.")
    else:
        print("Product vs baseline: no cases with both outcomes scored.")

    print_errors(rows)

    failures = Counter(
        row["failure_cause"] or "unclassified"
        for row in rows if row["product_correct"] is False
    )
    for cause, count in failures.most_common():
        print(f"Failures attributed to {cause}: {count}")

    total_cost = sum(row["cost_eur"] for row in rows)
    total_tokens = sum(row["tokens"] for row in rows)
    print(f"Total: €{total_cost:.6f}, {total_tokens} tokens. "
          f"Mean per request: €{total_cost / len(rows):.6f}, {total_tokens / len(rows):.1f} tokens.")


def main() -> None:
    env.load_env()
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        print("WARNING: GEMINI_API_KEY is not set. The routing agent falls back to `review` "
              "for every valid reading, so these results do not measure the product.\n")
    cases = load_cases()
    rows = []
    for index, case in enumerate(cases, 1):
        print(f"  {index}/{len(cases)}", end="\r", flush=True)
        try:
            rows.append(evaluate_case(case))
        except Exception as error:
            raise SystemExit(f"Evaluation failed on case {case['id']}: {error}") from error

    with RESULTS.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {RESULTS.relative_to(ROOT)} ({len(rows)} cases).\n")
    print_summary(rows)


if __name__ == "__main__":
    main()
