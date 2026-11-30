"""
Evaluation. `uv run python main.py evaluate` (runs this file).

Reports, from eval/cases.csv:

  1. Component A alone: accuracy of the damaged/undamaged label against the
     expected label (plus the model-comparison numbers of compare_vision.py).
  2. Component B / end to end: decision accuracy against the expected decision,
     the LLM judge's verdict on every reply, and the judge's agreement with the
     team's own labels (eval/human_labels.csv).
  3. The baseline comparison and the cost per request.

The `expected` column of cases.csv is read as `<label>/<decision>`, either half
optional: "damaged/approve", "undamaged/deny", "damaged/escalate", "/escalate"
(decision only), "damaged" (label only). For `review` and `out_of_scope` cases
the case is correct when the product sends it to a person / refuses.

Optional columns of cases.csv:

    claim      the customer's claim text, when `input` is a photo path. Keep `input`
               a bare path (`eval/inputs/c01.jpg`): check.py checks that every input
               starting with `eval/` is an existing file, so `photo | text` fails there.
               If the claim is inside `input` instead, either order works
               (`photo | claim` or `claim | photo`); see pipeline.parse_input.
    value_eur  the order value, to exercise the high-value review rule.

Everything is written to eval/results.csv (one row per case) and printed, so
the numbers in REPORT.md can be traced back. Commit eval/results.csv.
Then `uv run python failures.py` groups the failed cases by cause.
"""

import csv
import time
from pathlib import Path

import pandas as pd

import env
import failures
import judge
import pipeline

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "eval" / "cases.csv"
HUMAN_LABELS = ROOT / "eval" / "human_labels.csv"
RESULTS = ROOT / "eval" / "results.csv"

A_LABELS = {"damaged", "undamaged"}
DECISIONS = {"approve", "deny", "escalate"}

# The baseline (REPORT.md, "Business case"): an agent assesses every claim by hand.
# Assumptions from REPORT.md, "Business case".
BASELINE_MIN_PER_CLAIM = 5.0    # minutes of agent time per claim
BASELINE_EUR_PER_HOUR = 25.0    # fully loaded agent cost
BASELINE_EUR_PER_CLAIM = BASELINE_MIN_PER_CLAIM / 60 * BASELINE_EUR_PER_HOUR
CLAIMS_PER_DAY = 100            # volume in the business case
WORKING_DAYS_PER_MONTH = 22


def case_claim(case: dict) -> str | None:
    """The `claim` column if filled, else None (the claim is then parsed from `input`)."""
    text = (case.get("claim") or "").strip()
    return text or None


def case_value(case: dict) -> float | None:
    raw = (case.get("value_eur") or "").strip().replace("€", "").replace(",", ".")
    try:
        return float(raw) if raw else None
    except ValueError:
        return None


def parse_expected(expected: str) -> tuple[str | None, str | None]:
    """`expected` -> (component A label or None, decision or None)."""
    text = (expected or "").strip().lower()
    if "/" in text:
        label, _, decision = text.partition("/")
        return (label.strip() or None, decision.strip() or None)
    if text in A_LABELS:
        return text, None
    if text in DECISIONS:
        return None, text
    return None, None


def is_correct(case: dict, result: dict) -> bool | None:
    """Is this end-to-end result correct for this case? None if code cannot tell (the judge then decides)."""
    kind = case["kind"].strip().lower()
    b = result["outputs"]["component_b"]
    if kind == "out_of_scope":
        return (not b["in_scope"]) or result["review"]
    if kind == "review":
        return result["review"]
    _, expected_decision = parse_expected(case["expected"])
    if expected_decision:
        return b["decision"] == expected_decision
    return None  # free text only: the judge decides


def a_is_correct(case: dict, result: dict) -> bool | None:
    expected_label, _ = parse_expected(case["expected"])
    if expected_label is None:
        return None
    return result["outputs"]["component_a"]["label"] == expected_label


def read_human_labels() -> dict[str, str]:
    if not HUMAN_LABELS.is_file():
        return {}
    with HUMAN_LABELS.open(newline="", encoding="utf-8") as f:
        return {r["id"].strip(): r["label"].strip().lower()
                for r in csv.DictReader(f) if (r.get("id") or "").strip()}


def main() -> None:
    env.load_env()
    with CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]
    if not cases:
        raise SystemExit("eval/cases.csv is empty. See eval/README.md.")

    rows = []
    for i, case in enumerate(cases, 1):
        print(f"  {i}/{len(cases)}", end="\r", flush=True)
        started = time.perf_counter()
        claim_override, value = case_claim(case), case_value(case)
        result = pipeline.run(case["input"], claim_text=claim_override, claim_value_eur=value)
        a, b = result["outputs"]["component_a"], result["outputs"]["component_b"]
        usage = b.get("usage", {})

        image_path, claim = pipeline.parse_input(case["input"])
        claim = claim_override if claim_override is not None else claim
        try:
            graded = judge.grade(a, claim, b)
        except Exception as error:  # noqa: BLE001 - a failed judge call grades nothing
            graded = {"verdict": None, "comment": f"judge failed: {error}", "tokens": 0, "cost_eur": 0.0}

        rows.append({
            "id": case["id"],
            "kind": case["kind"].strip().lower(),
            "a_label": a["label"],
            "a_confidence": a["confidence"],
            "a_correct": a_is_correct(case, result),
            "decision": b["decision"],
            "review": result["review"],
            "correct": is_correct(case, result),
            "judge_verdict": graded["verdict"],
            "judge_comment": graded.get("comment", ""),
            "latency_s": round(time.perf_counter() - started, 3),
            "tokens": result["tokens"],
            "cost_eur": result["cost_eur"],
            "judge_cost_eur": graded["cost_eur"],
            "value_eur": value,
            # Per component, from the first (uncached) call: cached re-runs keep the original latency.
            "a_latency_s": a.get("latency_s"),
            "a_cached": a.get("cached"),
            "b_latency_s": usage.get("latency_s"),
            "b_input_tokens": usage.get("input_tokens"),
            "b_output_tokens": usage.get("output_tokens"),
            "b_cached": b.get("cached"),
            "b_model": b.get("model"),
            "judge_tokens": graded.get("tokens", 0),
            "error": "; ".join(x for x in (a.get("error"), b.get("error")) if x),
            "reply": b["reply"],
        })
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS, index=False)
    print(f"Wrote {RESULTS.relative_to(ROOT)} ({len(results)} cases).\n")

    # --- 1. Component A alone -------------------------------------------------
    a_known = results.dropna(subset=["a_correct"])
    print("=== Component A (vision): label vs expected ===")
    if len(a_known):
        print(f"accuracy {a_known['a_correct'].mean():.0%} on {len(a_known)} labelled cases "
              f"(mean confidence {a_known['a_confidence'].mean():.2f})")
        comparison = ROOT / "eval" / "vision_comparison.csv"
        if comparison.is_file():
            print(f"model comparison: see {comparison.relative_to(ROOT)} (compare_vision.py)")
    else:
        print("no case has an expected label (use `damaged/...` in the expected column)")

    # --- 2. End to end + the judge ---------------------------------------------
    print("\n=== End to end, by kind ===")
    by_kind = results.groupby("kind").agg(
        cases=("id", "count"),
        sent_to_review=("review", "mean"),
        correct=("correct", "mean"),
        judge_good=("judge_verdict", lambda v: (v == "good").mean()),
        median_latency_s=("latency_s", "median"),
        mean_cost_eur=("cost_eur", "mean"),
    )
    print(by_kind.round(3).to_string())

    auto = results[~results["review"]]
    if len(auto):
        known = auto.dropna(subset=["correct"])
        print(f"\nauto-resolved: {len(auto)}/{len(results)} cases "
              f"({known['correct'].mean():.0%} correct of the {len(known)} the code can check)")

    human = read_human_labels()
    verdicts = {r["id"]: r["judge_verdict"] for r in rows if r["judge_verdict"]}
    stats = judge.agreement(verdicts, human)
    print("\n=== Judge vs the team's labels (eval/human_labels.csv) ===")
    if stats["n"]:
        print(f"n={stats['n']}  agreement {stats['agreement']:.0%}  kappa {stats['kappa']}")
        print(f"confusion: {({k: v for k, v in stats.items() if k.startswith('human_')})}")
        if stats["disagreements"]:
            print(f"disagreements: {', '.join(stats['disagreements'])}")
    else:
        print(f"no overlap yet: {len(human)} human labels, {len(verdicts)} judge verdicts "
              f"({HUMAN_LABELS.relative_to(ROOT)} needs 20+ ids that are also in cases.csv)")

    # --- 3. Baseline and cost ---------------------------------------------------
    print("\n=== Baseline and cost ===")
    product_cost = results["cost_eur"].mean()
    saved_share = (~results["review"]).mean()
    print(f"baseline (all manual): €{BASELINE_EUR_PER_CLAIM:.2f}/claim "
          f"({BASELINE_MIN_PER_CLAIM:.0f} min at €{BASELINE_EUR_PER_HOUR:.0f}/h), answer in 24-48 h")
    print(f"product: €{product_cost:.4f}/claim, median {results['latency_s'].median():.1f} s; "
          f"{saved_share:.0%} of cases need no agent at all")
    print(f"saving per 100 claims: €{(saved_share * BASELINE_EUR_PER_CLAIM - product_cost) * 100:.0f} "
          f"(agent time on auto-resolved cases minus product cost)")
    # --- 4. Cost and latency per component ---------------------------------------
    print("\n=== Cost and latency per request, by component (REPORT.md, \"Cost and latency\") ===")
    print(cost_table(results).to_string(index=False))
    per_month = CLAIMS_PER_DAY * WORKING_DAYS_PER_MONTH
    print(f"at {CLAIMS_PER_DAY} claims/day x {WORKING_DAYS_PER_MONTH} days = {per_month} claims/month: "
          f"product €{product_cost * per_month:.2f}/month (API list prices; free tier costs €0), "
          f"vs all-manual €{BASELINE_EUR_PER_CLAIM * per_month:,.0f}/month")

    # --- 5. Review load ---------------------------------------------------------
    print("\n=== Review load (REPORT.md, \"Decision\") ===")
    review_share = results["review"].mean()
    print(f"{review_share:.0%} of the test cases go to a person -> about {review_share * CLAIMS_PER_DAY:.0f} "
          f"of {CLAIMS_PER_DAY} claims/day (note: the test set over-represents hard/review cases on purpose)")
    normal = results[results["kind"] == "normal"]
    if len(normal):
        print(f"on `normal` cases only: {normal['review'].mean():.0%} -> about "
              f"{normal['review'].mean() * CLAIMS_PER_DAY:.0f} claims/day")

    # --- 6. Failures by cause ---------------------------------------------------
    print("\n=== Failures by cause (failures.py) ===")
    print(failures.analyse(results).to_string(index=False))

    total = results["cost_eur"].sum() + results["judge_cost_eur"].sum()
    print(f"\nTotal cost of this evaluation run: €{total:.4f} "
          f"({results['tokens'].sum()} pipeline tokens + judge), cached calls free on re-runs.")


def cost_table(results: pd.DataFrame) -> pd.DataFrame:
    """Mean tokens, euros and seconds per request for component A, component B, the pipeline, and the judge."""
    def mean(column: str) -> float:
        values = pd.to_numeric(results.get(column), errors="coerce").dropna() if column in results else pd.Series(dtype=float)
        return round(float(values.mean()), 4) if len(values) else float("nan")

    b_tokens = (pd.to_numeric(results.get("b_input_tokens"), errors="coerce")
                + pd.to_numeric(results.get("b_output_tokens"), errors="coerce"))
    rows = [
        {"part": "A vision (Roboflow hosted)", "tokens": 0, "eur": 0.0, "seconds": mean("a_latency_s"),
         "note": "free hosted inference, no per-call price"},
        {"part": "B decision + reply (Gemini)", "tokens": round(float(b_tokens.mean()), 1) if b_tokens.notna().any() else float("nan"),
         "eur": mean("cost_eur"), "seconds": mean("b_latency_s"),
         "note": f"models used: {', '.join(sorted(results['b_model'].dropna().astype(str).unique())) or '-'}"},
        {"part": "whole product (A + B, end to end)", "tokens": mean("tokens"), "eur": mean("cost_eur"),
         "seconds": round(mean("a_latency_s") + mean("b_latency_s"), 3), "note": "what a claim costs in production"},
        {"part": "LLM judge (evaluation only)", "tokens": mean("judge_tokens"), "eur": mean("judge_cost_eur"),
         "seconds": float("nan"), "note": "not paid in production"},
    ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
