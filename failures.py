"""
Failure analysis: group the failed end-to-end cases by cause.

Reads eval/results.csv (written by `main.py evaluate`) and assigns every case
one cause, so REPORT.md, "Failures", can say which component (or the hand-off
between them) fails most and what to fix first.

    uv run python failures.py          # counts by cause + the cases behind each

Causes, checked in this order (the first that applies wins):

    call_failed          a component's API call failed (vision_error / LLM error)
    out_of_scope_missed  an out-of-scope request was handled as a normal claim
    review_missed        a case that should go to a person was resolved automatically
    vision_wrong         A gave the wrong damaged/undamaged label and the decision was wrong
                         (the error came in through the hand-off from A to B)
    decision_wrong       A was right (or not checkable) but B chose the wrong decision
    over_cautious        a normal/hard case went to a person (escalated, or the review
                         rule fired) instead of being resolved: a cost, not a wrong answer
    reply_bad            the decision was right but the judge rejected the reply
    ok                   none of the above
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "eval" / "results.csv"

CAUSES = [
    "call_failed", "out_of_scope_missed", "review_missed", "vision_wrong",
    "decision_wrong", "over_cautious", "reply_bad", "ok",
]
WHAT_TO_FIX = {
    "call_failed": "retries / backup model, or quota: an outage, not a model error",
    "out_of_scope_missed": "component B's prompt (in_scope rule) or an input check before A",
    "review_missed": "the review rule thresholds in pipeline.py",
    "vision_wrong": "component A (model choice, or a lower confidence threshold so B escalates)",
    "decision_wrong": "component B's prompt (decision_v1 policy wording)",
    "over_cautious": "the review rule is stricter than needed: costs agent time",
    "reply_bad": "the reply instructions in the prompt",
    "ok": "-",
}


def _bool(value) -> bool | None:
    if pd.isna(value):
        return None
    if isinstance(value, str):
        return {"true": True, "false": False}.get(value.strip().lower())
    return bool(value)


def cause(row: dict) -> str:
    """The failure cause of one row of eval/results.csv."""
    kind = str(row.get("kind", "")).strip().lower()
    correct, a_correct, review = _bool(row.get("correct")), _bool(row.get("a_correct")), _bool(row.get("review"))
    if row.get("a_label") == "vision_error" or (isinstance(row.get("error"), str) and row["error"].strip()):
        return "call_failed"
    if kind == "out_of_scope" and correct is False:
        return "out_of_scope_missed"
    if kind == "review" and correct is False:
        return "review_missed"
    if kind in ("normal", "hard") and correct is False:
        if review and row.get("decision") == "escalate" and a_correct is not False:
            return "over_cautious"
        if a_correct is False:
            return "vision_wrong"
        return "decision_wrong"
    if kind in ("normal", "hard") and correct is True and review:
        return "over_cautious"
    if correct is not False and row.get("judge_verdict") == "bad":
        return "reply_bad"
    return "ok"


def analyse(results: pd.DataFrame) -> pd.DataFrame:
    """Count by cause, with the case ids and what to fix first."""
    causes = results.apply(lambda r: cause(r.to_dict()), axis=1)
    rows = []
    for c in CAUSES:
        ids = results.loc[causes == c, "id"].astype(str).tolist()
        if ids or c != "ok":
            rows.append({"cause": c, "cases": len(ids), "share": round(len(ids) / max(len(results), 1), 3),
                         "ids": ", ".join(ids[:12]) + (" ..." if len(ids) > 12 else ""), "fix first": WHAT_TO_FIX[c]})
    return pd.DataFrame(rows)


def main() -> int:
    if not RESULTS.is_file():
        print("eval/results.csv is missing. Run `uv run python main.py evaluate` first.")
        return 1
    results = pd.read_csv(RESULTS)
    table = analyse(results)
    print(table.to_string(index=False))
    failed = table[~table["cause"].isin(["ok"])]["cases"].sum()
    print(f"\n{failed} of {len(results)} cases have a cause other than `ok`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
