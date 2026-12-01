"""
Component B on its own: run every case of eval/cases.csv through A -> B and measure the agent.

    uv run python scripts/evaluate_agent.py

Writes:
  eval/agent_eval.csv          one row per case: the product's decision, B's intervention, review
                               reason, cited factors, rationale, brief, tokens, cost and seconds
                               (also the input for the human labels on B's briefs)
  eval/agent_metrics.json      the summary printed at the end

Gemini answers are cached in .cache/agent/ by (record, A's output, prompt version), so a
second run costs nothing; its seconds then come from the first run's rows (`cached` column).
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import os  # noqa: E402

import env  # noqa: E402

env.load_env()
# Longer limits than the live app: here we want Gemini's answer even when the free tier is slow.
os.environ.setdefault("AGENT_CALL_TIMEOUT_S", "45")
os.environ.setdefault("AGENT_TOTAL_BUDGET_S", "120")

import pipeline  # noqa: E402
from components import agent  # noqa: E402

CASES = ROOT / "eval" / "cases.csv"
OUT_CSV = ROOT / "eval" / "agent_eval.csv"
OUT_JSON = ROOT / "eval" / "agent_metrics.json"


def product_label(result: dict) -> str:
    """The product's decision in the same vocabulary as `expected` in cases.csv."""
    a, b = result["outputs"]["component_a"], result["outputs"]["component_b"]
    if not a.get("valid"):
        return "refuse"
    if result["review"]:
        return "review"
    if b["decision"] == "no_action":
        return "no_action"
    return f"intervene:{b['intervention']}"


def main() -> None:
    cases = list(csv.DictReader(CASES.open(encoding="utf-8")))
    previous = {}
    if OUT_CSV.is_file():  # keep the real seconds of the first run for cached rows
        previous = {r["id"]: r for r in csv.DictReader(OUT_CSV.open(encoding="utf-8"))}

    rows = []
    for i, case in enumerate(cases, 1):
        started = time.perf_counter()
        result = pipeline.run(case["input"])
        seconds = round(time.perf_counter() - started, 2)
        a, b = result["outputs"]["component_a"], result["outputs"]["component_b"]
        cached = bool(b.get("cached"))
        if cached and case["id"] in previous:
            seconds = float(previous[case["id"]]["seconds"])
        real_factors = {f["feature"] for f in a.get("risk_factors", [])}
        cited = b.get("cited_factors", [])
        review_by = []
        if a.get("in_review_band"):
            review_by.append("A band")
        if b.get("needs_review"):
            review_by.append("B")
        row = {
            "id": case["id"], "kind": case["kind"], "expected": case["expected"],
            "baseline": case["baseline"], "product": product_label(result),
            "correct": product_label(result) == case["expected"],
            "baseline_correct": case["baseline"] == case["expected"],
            "dropout_probability": a.get("dropout_probability", ""), "risk_band": a.get("risk_band", ""),
            "risk_factors": "; ".join(f["description"] for f in a.get("risk_factors", [])),
            "agent_decision": b["decision"], "intervention": b["intervention"], "priority": b["priority"],
            "review_by": " + ".join(review_by), "review_reason": b.get("review_reason") or "",
            "cited_factors": ", ".join(cited),
            "cites_only_A_factors": all(f in real_factors for f in cited) if cited else "",
            "rationale": b.get("rationale", ""), "brief": b.get("brief", ""),
            "model": b.get("model", ""), "llm_called": b.get("model", "rules") != "rules",
            "tokens": b.get("tokens", 0), "cost_eur": b.get("cost_eur", 0.0),
            "seconds": seconds, "cached": cached, "version": b.get("version", ""),
        }
        rows.append(row)
        print(f"[{i:>2}/{len(cases)}] {case['id']:<16} expected {case['expected']:<38} "
              f"product {row['product']:<38} {'OK ' if row['correct'] else 'X  '} {seconds:>5.1f}s")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # ---- summary
    by_kind = defaultdict(lambda: [0, 0, 0])  # correct, baseline_correct, n
    for r in rows:
        by_kind[r["kind"]][0] += r["correct"]
        by_kind[r["kind"]][1] += r["baseline_correct"]
        by_kind[r["kind"]][2] += 1
    llm = [r for r in rows if r["llm_called"]]
    intervene_expected = [r for r in rows if r["expected"].startswith("intervene:")]
    review_expected = [r for r in rows if r["expected"] == "review"]
    cited_rows = [r for r in llm if r["cited_factors"]]
    metrics = {
        "cases": len(rows),
        "agent_version": agent.VERSION,
        "product_exact_match": round(sum(r["correct"] for r in rows) / len(rows), 3),
        "baseline_exact_match": round(sum(r["baseline_correct"] for r in rows) / len(rows), 3),
        "by_kind": {k: {"product": f"{v[0]}/{v[2]}", "baseline": f"{v[1]}/{v[2]}"} for k, v in by_kind.items()},
        "expected_intervene": {
            "cases": len(intervene_expected),
            "same_intervention_as_label": sum(r["intervention"] == r["expected"].split(":", 1)[1] for r in intervene_expected),
            "product_exact_match": sum(r["correct"] for r in intervene_expected),
        },
        "expected_review": {
            "cases": len(review_expected),
            "sent_to_review": sum(r["product"] == "review" for r in review_expected),
            "by_A_band": sum("A band" in r["review_by"] for r in review_expected),
            "by_B": sum("B" in r["review_by"].split(" + ") for r in review_expected),
        },
        "gemini_called": len(llm),
        "gemini_unavailable_fallback_to_rules": sum("Gemini unavailable" in r["review_reason"] for r in rows),
        "rationale_cites_only_A_factors": f"{sum(r['cites_only_A_factors'] is True for r in cited_rows)}/{len(cited_rows)}",
        "sent_to_review_by_B": sum("B" in r["review_by"].split(" + ") for r in rows),
        "decisions": dict(Counter(r["product"] for r in rows)),
        "per_gemini_case": {
            "tokens_mean": round(statistics.mean(r["tokens"] for r in llm)) if llm else 0,
            "cost_eur_mean": round(statistics.mean(r["cost_eur"] for r in llm), 5) if llm else 0,
            "seconds_median": round(statistics.median(r["seconds"] for r in llm), 1) if llm else 0,
            "seconds_max": round(max(r["seconds"] for r in llm), 1) if llm else 0,
        },
        "errors_by_kind": {k: [r["id"] for r in rows if r["kind"] == k and not r["correct"]] for k in by_kind},
    }
    OUT_JSON.write_text(json.dumps(metrics, indent=2))
    print("\n" + json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
