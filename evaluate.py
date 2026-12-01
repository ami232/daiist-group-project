"""
Evaluation of the whole product (P5). `uv run --env-file .env python evaluate.py`
(or `uv run --env-file .env python main.py evaluate`).

Every case in eval/cases.csv goes through `pipeline.run()` exactly as in the app, with
LLM_CACHE=1 (set here) so a second run costs nothing. The script measures:

  1. End to end: the decision of the product (approve / decline / review / refuse) against
     the right decision for each case, compared with two baselines on the same cases:
       - the cutoff rule (approve grade A-C and DTI < 25; decline grade F-G or DTI >= 35;
         otherwise manual review), and
       - the analyst reading every case (about 12 minutes each, today's process).
  2. Errors by kind of case, and the cost of the wrong automatic decisions with P2's
     central figures (approving a loan that defaults about $8,000, declining a good
     customer about $2,200; see REPORT.md, Component A).
  3. The memos written end to end: P3's code checks and P3's LLM judge (judge.py).
  4. Cost and latency per request: tokens, euros, median and 95th percentile seconds.
  5. The thresholds: the same decisions for a grid of APPROVE_BELOW / DECLINE_ABOVE values,
     with component A only (no Gemini call), and the cases a day that go to a person.
  6. One table with each component's own metric next to the end-to-end result.

What is "correct":
  - normal / hard (real Lending Club loans): `expected` is the decision the real outcome
    calls for (approve = fully paid, decline = charged off). An automatic approve/decline is
    correct if it equals it; a case sent to a person is not an error, it is counted apart.
  - review: correct if the case goes to a person.
  - out_of_scope: correct if the input is refused without calling the model or Gemini.

Files written (commit them, they are the source of every number in REPORT.md):
  eval/results.csv, eval/summary.csv, eval/by_kind.csv, eval/thresholds.csv,
  eval/cost_latency.csv, eval/components.csv and eval/evaluation_tables.md (all tables).

Options:
  --no-judge   do not run the LLM judge on the end-to-end memos (saves Gemini calls)
  --no-llm     do not call Gemini at all (component B counts as unavailable): a dry run
               to test the script; its numbers must NOT go into REPORT.md
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import pandas as pd

os.environ["LLM_CACHE"] = "1"  # never burn the Gemini quota while evaluating

import env  # noqa: E402
import pipeline  # noqa: E402
from application import ApplicationError, parse_application  # noqa: E402

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "eval"
CASES = EVAL / "cases.csv"
RESULTS = EVAL / "results.csv"

# Business-case assumptions (P1, REPORT.md): they only turn shares into minutes and euros.
VOLUME_PER_DAY = 200
DAYS_PER_MONTH = 30
ANALYST_EUR_PER_HOUR = 35
MIN_ANALYST_FULL_CASE = 12  # today: the analyst reads every application
MIN_PERSON_WITH_COPILOT = 6  # a case sent to a person, memo and drivers already written
MIN_SPOT_CHECK = 1  # an automatic decision still gets a quick look
MIN_INVALID_MESSAGE = 5  # an invalid input: someone answers the message by hand

# P2's central cost of errors (REPORT.md, Component A), in US dollars like the loans.
USD_BAD_APPROVAL = 8000
USD_LOST_GOOD = 2200

WAIT_ON_QUOTA_S = 30
GRID_APPROVE = [0.10, 0.12, 0.15, 0.18, 0.20]
GRID_DECLINE = [0.25, 0.29, 0.35, 0.40]


# ---------- decisions ----------

def real_outcome(case: dict) -> str:
    """'approve' if the real loan was repaid, 'decline' if it defaulted, '' if unknown."""
    m = re.search(r"real outcome: (fully paid|charged off)", case.get("notes", ""))
    return "" if not m else ("approve" if m.group(1) == "fully paid" else "decline")


def cutoff_rule(app: dict | None) -> str:
    """Baseline decision. Invalid input: a person handles it."""
    if app is None:
        return "refuse"
    if app["grade"] in "FG" or app["dti"] >= 35:
        return "decline"
    if app["grade"] in "ABC" and app["dti"] < 25:
        return "approve"
    return "review"


def band_for(p: float, approve_below: float, decline_above: float) -> str:
    return "approve" if p < approve_below else "decline" if p >= decline_above else "review"


def is_correct(kind: str, expected: str, decision: str) -> bool | None:
    """None: the case went to a person, which is not an automatic error."""
    if kind == "out_of_scope":
        return decision == "refuse"
    if kind == "review":
        return decision == "review"
    if decision in ("approve", "decline"):
        return decision == expected
    return None


def error_type(outcome: str, decision: str) -> str:
    if decision == "approve" and outcome == "decline":
        return "bad_approval"
    if decision == "decline" and outcome == "approve":
        return "lost_good_customer"
    return ""


def person_minutes(decision: str, method: str) -> float:
    """Analyst minutes this case costs with each way of working."""
    if decision == "refuse":
        return MIN_INVALID_MESSAGE
    if method == "analyst":
        return MIN_ANALYST_FULL_CASE
    if method == "cutoff":  # today the rule only guides; the analyst still reads every case
        return MIN_ANALYST_FULL_CASE
    return MIN_PERSON_WITH_COPILOT if decision == "review" else MIN_SPOT_CHECK


# ---------- running the cases ----------

def run_case(text: str) -> dict:
    """pipeline.run, waiting on the free tier's per-minute quota instead of logging a failure."""
    for attempt in range(4):
        result = pipeline.run(text)
        err = str(result["outputs"]["component_b"].get("error", ""))
        if not any(c in err for c in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")) or attempt == 3:
            return result
        print(f"\n  Gemini quota/overload, waiting {WAIT_ON_QUOTA_S}s ...", flush=True)
        time.sleep(WAIT_ON_QUOTA_S)
    return result


def evaluate_cases(cases: list[dict], use_judge: bool) -> pd.DataFrame:
    import judge  # P3's rubric: code checks always, the LLM judge only if use_judge
    rows = []
    for i, case in enumerate(cases, 1):
        print(f"  {i}/{len(cases)} {case['id']}      ", end="\r", flush=True)
        kind = case["kind"].strip().lower()
        try:
            app = parse_application(case["input"])
        except ApplicationError:
            app = None

        a_latency = None
        if app is not None:  # time component A alone (the model + drivers)
            t = time.perf_counter()
            pipeline.component_a(app)
            a_latency = time.perf_counter() - t

        started = time.perf_counter()
        result = run_case(case["input"])
        latency = time.perf_counter() - started

        a, b = result["outputs"]["component_a"], result["outputs"]["component_b"]
        refused = "error" in a
        decision = "refuse" if refused else ("review" if result["review"] else a["band"])
        cutoff = cutoff_rule(app)
        outcome = real_outcome(case)
        row = {
            "id": case["id"],
            "kind": kind,
            "expected": case["expected"].strip() if kind != "out_of_scope" else "refuse",
            "real_outcome": outcome,
            "p_default": None if refused else a["probability_default"],
            "band": None if refused else a["band"],
            "recommendation": b.get("recommendation"),
            "review_reasons": ";".join(b.get("review_reasons", [])),
            "decision": decision,
            "correct": is_correct(kind, case["expected"].strip(), decision),
            "error_type": error_type(outcome, decision),
            "person_min": person_minutes(decision, "product"),
            "cutoff_decision": cutoff,
            "cutoff_correct": is_correct(kind, case["expected"].strip(), cutoff),
            "cutoff_error_type": error_type(outcome, cutoff),
            "llm_error": b.get("error", "") if not refused else "",
            "latency_s": round(latency, 3),
            "latency_a_s": None if a_latency is None else round(a_latency, 4),
            "latency_b_s": b.get("latency_s"),  # first real Gemini call, kept in the cache
            "tokens_in": b.get("tokens_in", 0) if "error" not in b else 0,
            "tokens_out": b.get("tokens_out", 0) if "error" not in b else 0,
            "tokens": result["tokens"],
            "cost_eur": result["cost_eur"],
            "memo": b.get("memo", ""),
        }
        has_memo = not refused and "error" not in b
        if has_memo:
            row.update(judge.code_checks(b["memo"], b["recommendation"], a["band"], judge.allowed_numbers(app, a)))
            if use_judge:
                j = judge.judge_row(pd.Series({
                    "application": result["input_summary"], "p_default": a["probability_default"],
                    "band": a["band"], "drivers": json.dumps(a["drivers"]),
                    "recommendation": b["recommendation"], "memo": b["memo"]}))
                row.update({"code_label": j["code_label"], "judge_label": j["judge_label"],
                            "judge_reason": j.get("llm_reason", ""),
                            "judge_cost_eur": j.get("llm_judge_cost_eur", 0.0)})
        row["outputs"] = json.dumps(result["outputs"], ensure_ascii=False)
        rows.append(row)
    print()
    return pd.DataFrame(rows)


# ---------- tables ----------

def pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{100 * x:.1f}%"


def method_summary(r: pd.DataFrame, dec: str, cor: str, err: str, method: str) -> dict:
    loans = r[r.kind.isin(["normal", "hard"])]
    auto = r[r[dec].isin(["approve", "decline"])]
    auto_loans = loans[loans[dec].isin(["approve", "decline"])]
    minutes = r[dec].map(lambda d: person_minutes(d, method))
    n_bad = int((loans[err] == "bad_approval").sum())
    n_lost = int((loans[err] == "lost_good_customer").sum())
    normal = r[r.kind == "normal"]
    return {
        "cases": len(r),
        "decided automatically": f"{len(auto)} ({pct(len(auto) / len(r))})",
        "real loans decided automatically (normal + hard)": f"{len(auto_loans)} of {len(loans)}",
        "correct among automatic decisions on real loans": f"{int(auto_loans[cor].sum())} of {len(auto_loans)} ({pct(auto_loans[cor].mean())})" if len(auto_loans) else "n/a",
        "bad approvals (approved, then defaulted)": n_bad,
        "lost good customers (declined, then repaid)": n_lost,
        "cost of wrong automatic decisions, USD per real loan": round((n_bad * USD_BAD_APPROVAL + n_lost * USD_LOST_GOOD) / len(loans)),
        "sent to a person (all cases)": pct((r[dec] == "review").mean()),
        "sent to a person (50 random normal loans)": pct((normal[dec] == "review").mean()),
        "review cases sent to a person": f"{int((r[r.kind == 'review'][dec] == 'review').sum())} of {int((r.kind == 'review').sum())}",
        "invalid inputs refused": f"{int((r[r.kind == 'out_of_scope'][dec] == 'refuse').sum())} of {int((r.kind == 'out_of_scope').sum())}",
        "analyst minutes per case (mean)": round(minutes.mean(), 1),
    }


def summary_table(r: pd.DataFrame) -> pd.DataFrame:
    product = method_summary(r, "decision", "correct", "error_type", "product")
    cutoff = method_summary(r, "cutoff_decision", "cutoff_correct", "cutoff_error_type", "cutoff")
    analyst = {k: "not measurable (no record of analysts' decisions)" if k.startswith(("correct", "bad", "lost", "cost")) else "" for k in product}
    analyst.update({
        "cases": len(r), "decided automatically": "0 (0.0%)",
        "real loans decided automatically (normal + hard)": "0",
        "sent to a person (all cases)": "100.0%", "sent to a person (50 random normal loans)": "100.0%",
        "review cases sent to a person": f"{int((r.kind == 'review').sum())} of {int((r.kind == 'review').sum())}",
        "invalid inputs refused": f"{int((r.kind == 'out_of_scope').sum())} of {int((r.kind == 'out_of_scope').sum())} (by hand)",
        "analyst minutes per case (mean)": round(r.decision.map(lambda d: person_minutes(d, "analyst")).mean(), 1),
    })
    return pd.DataFrame({"Copilot (product)": product, "Cutoff rule": cutoff, "Analyst reads every case": analyst})


def by_kind_table(r: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind in ["normal", "hard", "review", "out_of_scope"]:
        k = r[r.kind == kind]
        if k.empty:
            continue
        row = {"kind": kind, "cases": len(k)}
        for label, dec, cor, err in (("copilot", "decision", "correct", "error_type"),
                                     ("cutoff", "cutoff_decision", "cutoff_correct", "cutoff_error_type")):
            row[f"{label}: automatic"] = int(k[dec].isin(["approve", "decline"]).sum())
            row[f"{label}: to a person"] = int((k[dec] == "review").sum())
            row[f"{label}: refused"] = int((k[dec] == "refuse").sum())
            row[f"{label}: correct"] = int((k[cor] == True).sum())  # noqa: E712
            row[f"{label}: wrong"] = int((k[cor] == False).sum())  # noqa: E712
            row[f"{label}: bad approvals"] = int((k[err] == "bad_approval").sum())
            row[f"{label}: lost good"] = int((k[err] == "lost_good_customer").sum())
        rows.append(row)
    return pd.DataFrame(rows)


def threshold_table(r: pd.DataFrame) -> pd.DataFrame:
    """Component A only: what each pair of thresholds would do (no Gemini call needed)."""
    loans = r[r.kind.isin(["normal", "hard"]) & r.p_default.notna()]
    normal = loans[loans.kind == "normal"]
    review_kind = r[(r.kind == "review") & r.p_default.notna()]
    rows = []
    for lo in GRID_APPROVE:
        for hi in GRID_DECLINE:
            if hi <= lo:
                continue
            dec = loans.p_default.map(lambda p: band_for(p, lo, hi))
            auto = dec != "review"
            right = (dec == loans.expected) & auto
            bad = ((dec == "approve") & (loans.real_outcome == "decline")).sum()
            lost = ((dec == "decline") & (loans.real_outcome == "approve")).sum()
            share_normal = (normal.p_default.map(lambda p: band_for(p, lo, hi)) == "review").mean()
            rows.append({
                "approve_below": lo, "decline_above": hi,
                "to a person, 50 random loans": pct(share_normal),
                "cases a day to a person (x 200)": round(share_normal * VOLUME_PER_DAY),
                "real loans decided automatically": f"{int(auto.sum())} of {len(loans)}",
                "correct among automatic": pct(right.sum() / auto.sum()) if auto.sum() else "n/a",
                "bad approvals": int(bad), "lost good customers": int(lost),
                "cost of wrong automatic decisions, USD per loan": round((bad * USD_BAD_APPROVAL + lost * USD_LOST_GOOD) / len(loans)),
                "review cases kept in review": f"{int((review_kind.p_default.map(lambda p: band_for(p, lo, hi)) == 'review').sum())} of {len(review_kind)}",
                "current": "<- in pipeline.py" if (lo, hi) == (pipeline.APPROVE_BELOW, pipeline.DECLINE_ABOVE) else "",
            })
    return pd.DataFrame(rows)


def cost_latency_table(r: pd.DataFrame) -> pd.DataFrame:
    memo = r[(r.decision != "refuse") & (r.llm_error == "")]
    invalid = r[r.decision == "refuse"]

    def stats(s: pd.Series, digits: int) -> dict:
        s = pd.to_numeric(s, errors="coerce").dropna()
        if s.empty:
            return {"mean": "n/a", "median": "n/a", "p95": "n/a"}
        return {"mean": round(s.mean(), digits), "median": round(s.median(), digits), "p95": round(s.quantile(0.95), digits)}

    rows = [
        {"per request": "tokens in (Gemini)", **stats(memo.tokens_in, 0)},
        {"per request": "tokens out incl. thinking (Gemini)", **stats(memo.tokens_out, 0)},
        {"per request": "cost, EUR (valid application)", **stats(memo.cost_eur, 6)},
        {"per request": "latency component A, s (model + drivers)", **stats(r.latency_a_s, 3)},
        {"per request": "latency component B, s (first Gemini call)", **stats(memo.latency_b_s, 2)},
        {"per request": "latency end to end, s (A + B)", **stats(memo.latency_a_s + memo.latency_b_s, 2)},
        {"per request": "latency end to end, s (measured this run; ~A only if cached)", **stats(memo.latency_s, 2)},
        {"per request": "cost, EUR (invalid input, refused)", **stats(invalid.cost_eur, 6)},
    ]
    if "judge_cost_eur" in r:
        rows.append({"per request": "LLM judge cost, EUR (evaluation only, not in the product)", **stats(r.judge_cost_eur, 6)})
    t = pd.DataFrame(rows)
    mean_cost = memo.cost_eur.mean() if len(memo) else float("nan")
    t.attrs["month"] = (f"At {VOLUME_PER_DAY} applications a day and {DAYS_PER_MONTH} days a month: "
                        f"{VOLUME_PER_DAY * DAYS_PER_MONTH} requests, Gemini about EUR {mean_cost * VOLUME_PER_DAY * DAYS_PER_MONTH:.2f} "
                        f"a month (mean cost EUR {mean_cost:.6f} per valid application; invalid inputs cost 0).")
    return t


def components_table(r: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    try:
        m = json.loads((ROOT / "models" / "metrics.json").read_text())
        test = m["models"][m["chosen"]]["test"]
        rows.append({"part": "Component A: credit model (P2)", "metric": "AUC / PR-AUC / Brier",
                     "result": f"{test['auc']:.3f} / {test['pr_auc']:.3f} / {test['brier']:.3f}",
                     "test data": f"{m['n_test']:,} held-out Lending Club loans", "source": "models/metrics.json"})
    except Exception as exc:  # noqa: BLE001
        print(f"  (component A metrics not read: {exc})")
    try:
        pc = pd.read_csv(EVAL / "prompt_comparison.csv").set_index("prompt_version").loc[pipeline.PROMPT_VERSION]
        rows.append({"part": f"Component B: memo ({pipeline.PROMPT_VERSION}, P3)", "metric": "good memos (LLM judge) / code checks",
                     "result": f"{pc['judge_good_%']:.1f}% / {pc['code_good_%']:.1f}%",
                     "test data": f"{int(pc['memos'])} memos", "source": "eval/prompt_comparison.csv"})
        ag = pd.read_csv(EVAL / "judge_agreement.csv", dtype=str).fillna("")
        po = (ag.label == ag.judge_label).mean()
        pe = sum((ag.label == c).mean() * (ag.judge_label == c).mean() for c in ("good", "bad"))
        rows.append({"part": "LLM judge vs. P3's own labels", "metric": "agreement / Cohen's kappa",
                     "result": f"{po:.1%} / {(po - pe) / (1 - pe):.2f}", "test data": f"{len(ag)} labelled memos",
                     "source": "eval/judge_agreement.csv"})
    except Exception as exc:  # noqa: BLE001
        print(f"  (component B metrics not read: {exc})")
    p = summary["Copilot (product)"]
    c = summary["Cutoff rule"]
    rows.append({"part": "Whole product (P5)", "metric": "correct among automatic decisions on real loans",
                 "result": f"{p['correct among automatic decisions on real loans']} (cutoff rule: {c['correct among automatic decisions on real loans']})",
                 "test data": f"{len(r)} cases in eval/cases.csv", "source": "eval/summary.csv"})
    rows.append({"part": "Whole product (P5)", "metric": "sent to a person, 50 random loans",
                 "result": f"{p['sent to a person (50 random normal loans)']} (cutoff rule: {c['sent to a person (50 random normal loans)']})",
                 "test data": "50 normal cases", "source": "eval/summary.csv"})
    if "judge_label" in r:
        j = r[r.judge_label.isin(["good", "bad"])]
        rows.append({"part": "Whole product (P5)", "metric": "end-to-end memos judged good (LLM judge / code checks)",
                     "result": f"{pct((j.judge_label == 'good').mean())} / {pct((j.code_label == 'good').mean())}",
                     "test data": f"{len(j)} memos from this run", "source": "eval/results.csv"})
    return pd.DataFrame(rows)


def markdown(df: pd.DataFrame, index: bool = False) -> str:
    """A small markdown table writer (no extra dependency)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


# ---------- main ----------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM judge on end-to-end memos")
    ap.add_argument("--no-llm", action="store_true", help="dry run without Gemini (numbers not for the report)")
    args = ap.parse_args()

    env.load_env()
    if args.no_llm:
        os.environ.pop("GEMINI_API_KEY", None)
    use_judge = not args.no_judge and not args.no_llm

    cases = pd.read_csv(CASES, dtype=str, keep_default_na=False)
    cases = [c for c in cases.to_dict("records") if c["input"].strip()]
    print(f"Running {len(cases)} cases through pipeline.run() "
          f"(thresholds {pipeline.APPROVE_BELOW:.0%} / {pipeline.DECLINE_ABOVE:.0%}, LLM_CACHE=1"
          f"{', NO GEMINI: dry run' if args.no_llm else ''}) ...")
    r = evaluate_cases(cases, use_judge)
    r.to_csv(RESULTS, index=False)

    summary = summary_table(r)
    kinds = by_kind_table(r)
    thresholds = threshold_table(r)
    cost = cost_latency_table(r)
    components = components_table(r, summary)
    summary.to_csv(EVAL / "summary.csv")
    kinds.to_csv(EVAL / "by_kind.csv", index=False)
    thresholds.to_csv(EVAL / "thresholds.csv", index=False)
    cost.to_csv(EVAL / "cost_latency.csv", index=False)
    components.to_csv(EVAL / "components.csv", index=False)

    n_llm_err = int((r.llm_error != "").sum())
    reasons = r.review_reasons.str.get_dummies(sep=";").sum().to_dict() if r.review_reasons.str.len().any() else {}
    wrong = r[r.correct == False][["id", "kind", "expected", "decision", "p_default", "error_type"]]  # noqa: E712
    header = [
        f"# Evaluation tables (generated by evaluate.py on {time.strftime('%Y-%m-%d %H:%M')})",
        "",
        f"Cases: {len(r)} ({', '.join(f'{k} {v}' for k, v in r.kind.value_counts().items())}). "
        f"Thresholds: approve below {pipeline.APPROVE_BELOW:.0%}, decline at {pipeline.DECLINE_ABOVE:.0%} or above. "
        f"Prompt: {pipeline.PROMPT_VERSION}. Gemini model: {os.environ.get('GEMINI_MODEL', pipeline.DEFAULT_GEMINI_MODEL)}. "
        f"Gemini failures in this run: {n_llm_err}." + ("  **DRY RUN WITHOUT GEMINI: do not report these numbers.**" if args.no_llm else ""),
        "",
        f"Review reasons (count of cases): {reasons}",
    ]
    md = "\n".join(header + [
        "", "## End to end: Copilot vs. baselines", "", markdown(summary, index=True),
        "", "## By kind of case", "", markdown(kinds),
        "", "## Wrong decisions", "", markdown(wrong) if len(wrong) else "None.",
        "", "## Thresholds (component A only, same cases)", "", markdown(thresholds),
        "", "## Cost and latency per request", "", markdown(cost), "", cost.attrs["month"],
        "", "## Components and whole product", "", markdown(components), "",
    ])
    (EVAL / "evaluation_tables.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Wrote {RESULTS.relative_to(ROOT)}, eval/summary.csv, by_kind.csv, thresholds.csv, "
          f"cost_latency.csv, components.csv and evaluation_tables.md.")


if __name__ == "__main__":
    main()
