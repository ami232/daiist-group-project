"""Run the team's evaluation cases through the pipeline and save per-case evidence."""

import csv
import json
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


def score_case(case: dict, result: dict) -> CaseScores:
    """Add the team's scoring rules once the product and baseline are agreed.

    Use None if a case cannot be scored. Compare the product and the baseline
    to the same expected outcome. For free text, use the team's validated judge.
    If the product fails, identify a cause when the evidence supports one.
    """
    return CaseScores()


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
