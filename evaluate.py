"""
Evaluation. `uv run python main.py evaluate` (this file, or evaluate.ipynb)

    uv run python evaluate.py            # everything
    uv run python evaluate.py vision     # one part: vision | agent | cases | cost | judge

Parts (design §10; every file is written to eval/ and committed, so REPORT.md's numbers
can be traced back):
- vision (task 5.1, REQ-13.1-13.2): Gemini on every photo of eval/vision_labels.csv →
  eval/vision_results.csv (one row per photo) and eval/vision_calibration.csv (accuracy by
  confidence band, used to set rules.CONFIDENCE_T)
- agent (task 5.3, REQ-14): every case × the 3 prompt variants, on the *labelled* fields
  (vision_labels.csv, confidence 1.0) instead of Gemini's, so vision errors don't count →
  eval/agent_results.csv (one row per case and variant: the agent's own recommendation and the
  final decision after the guardrails, the amount, the bandit reward) and eval/agent_confusion.csv
- cases (task 5.4, REQ-15): every case of eval/cases.csv end to end with the fixed variant, and
  the baseline (approve everything at face value) → eval/results.csv and eval/summary.md
- cost (task 5.6, REQ-17): median, p95 and mean of tokens, € and seconds per request for vision,
  the agent and the total, from results.csv (no model calls), and the monthly figure at 6,000
  receipts → the cost section of eval/summary.md (the cases part writes it too)
- judge (task 5.5, REQ-16): Gemini labels each explanation of results.csv good or bad with the rubric
  prompts/judge_v2.txt (against the final decision the reviewer sees) → eval/judge_results.csv,
  with accuracy and Cohen's kappa against the team's eval/human_labels.csv; also writes the
  labelling sheet eval/explanations_to_label.md

Offline runs wait out Gemini's free-tier quota (llm.PATIENT) and reuse eval/cache/, so a
rerun costs nothing.
"""

import csv
import json
import sys
import unicodedata
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

import env
import pipeline
from receipts import agent, bandit, llm, policy, quality, rules, vision

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "eval" / "cases.csv"
RESULTS = ROOT / "eval" / "results.csv"
SUMMARY = ROOT / "eval" / "summary.md"
HUMAN_LABELS = ROOT / "eval" / "human_labels.csv"
JUDGE_RESULTS = ROOT / "eval" / "judge_results.csv"
LABEL_SHEET = ROOT / "eval" / "explanations_to_label.md"
MIN_HUMAN_LABELS = 20  # REQ-16.2
VISION_LABELS = ROOT / "eval" / "vision_labels.csv"
VISION_RESULTS = ROOT / "eval" / "vision_results.csv"
VISION_CALIBRATION = ROOT / "eval" / "vision_calibration.csv"
AGENT_RESULTS = ROOT / "eval" / "agent_results.csv"
AGENT_CONFUSION = ROOT / "eval" / "agent_confusion.csv"

EXACT_FIELDS = ("total", "date", "time", "category", "currency")  # scored by exact match
EXTRA_FIELDS = ("city", "document_type", "diners")  # also scored; labels for the last two added in 5.3
CALIBRATED_FIELDS = rules.DECISION_FIELDS  # the fields the guardrails trust above T
BANDS = [0.0, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]  # confidence bands; the last one includes 1.0
PHOTOCOPIES = {f"r{i:02d}" for i in range(1, 14)}  # r01-r13: old low-res photocopies


# --- vision (task 5.1) ------------------------------------------------------------------

def vision_evaluation() -> pd.DataFrame:
    """Gemini on every labelled photo: one row per photo, with label, prediction, confidence and score."""
    with VISION_LABELS.open(newline="", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    rows = []
    for i, label in enumerate(labels, 1):
        print(f"  vision {i}/{len(labels)}", end="\r", flush=True)
        v = vision.extract(quality.check(ROOT / label["image"]))
        rows.append(score_photo(label, v))
    table = pd.DataFrame(rows)
    table.to_csv(VISION_RESULTS, index=False)
    print(f"Wrote {VISION_RESULTS.relative_to(ROOT)} ({len(table)} photos).")

    calibration = calibration_table(table)
    calibration.to_csv(VISION_CALIBRATION, index=False)
    print(f"Wrote {VISION_CALIBRATION.relative_to(ROOT)}.\n")
    print_vision_summary(table, calibration)
    return table


def score_photo(label: dict, v: vision.Vision) -> dict:
    """One row of vision_results.csv. Fields are scored only on receipts; null = not on the receipt."""
    receipt_id = label["receipt_id"]
    f = v.fields
    pred = f.model_dump(exclude={"confidence"}) if f else {}
    conf = f.confidence.model_dump() if f else {}
    is_receipt = label["is_receipt"].strip().lower() == "true"
    row = {
        "image": label["image"],
        "receipt_id": receipt_id,
        "photo": "photocopy" if receipt_id in PHOTOCOPIES else ("not a receipt" if not is_receipt else "phone photo"),
        "error": v.error or "",
        "is_receipt_label": is_receipt,
        "is_receipt_pred": pred.get("is_receipt"),
        "is_receipt_conf": conf.get("is_receipt"),
        "is_receipt_ok": None if f is None else pred["is_receipt"] == is_receipt,
    }
    for name in EXACT_FIELDS + EXTRA_FIELDS:
        expected, got = _label_value(label, name), pred.get(name)
        row[f"{name}_label"], row[f"{name}_pred"], row[f"{name}_conf"] = expected, got, conf.get(name)
        row[f"{name}_ok"] = same_value(name, expected, got) if (is_receipt and f is not None) else None
    row["merchant_label"], row["merchant_pred"] = label["merchant"], pred.get("merchant")
    row["merchant_conf"] = conf.get("merchant")
    row["merchant_cer"] = cer(pred.get("merchant"), label["merchant"]) if (is_receipt and f is not None) else None
    row["tokens"] = v.usage["in"] + v.usage["out"]
    live = v.usage.get("live") or {}
    row["eur_live"], row["seconds_live"] = live.get("eur"), live.get("seconds")
    return row


def _label_value(label: dict, name: str):
    value = (label.get(name) or "").strip()
    if not value:
        return None
    if name == "total":
        return float(value)
    return int(value) if name == "diners" else value


def same_value(name: str, expected, got) -> bool:
    """Exact match; both missing counts as right (the value is not on the receipt)."""
    if expected is None or got is None:
        return expected is None and got is None
    if name == "total":
        return abs(float(expected) - float(got)) < policy.MONEY_TOLERANCE
    if name == "city":
        return _plain(expected) == _plain(got)
    if name == "diners":
        return int(expected) == int(got)
    return str(expected) == str(got)


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).casefold().split())


def cer(predicted: str | None, expected: str | None) -> float:
    """Character error rate of the merchant: edit distance / label length, after normalising
    case, accents, punctuation and the company suffix (policy.normalise_merchant)."""
    p = policy.normalise_merchant(predicted or "")
    e = policy.normalise_merchant(expected or "")
    if not e:
        return 0.0 if not p else 1.0
    return _edit_distance(p, e) / len(e)


def _edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def calibration_table(table: pd.DataFrame) -> pd.DataFrame:
    """Accuracy by confidence band over the fields the guardrails trust (REQ-13.2)."""
    pairs = []
    for name in CALIBRATED_FIELDS:
        sub = table[table[f"{name}_ok"].notna()]
        pairs += [(name, float(c), bool(ok)) for c, ok in zip(sub[f"{name}_conf"], sub[f"{name}_ok"])]
    long = pd.DataFrame(pairs, columns=["field", "confidence", "correct"])
    rows = []
    for low, high in zip(BANDS[:-1], BANDS[1:]):
        last = high == BANDS[-1]
        band = long[(long.confidence >= low) & ((long.confidence <= high) if last else (long.confidence < high))]
        rows.append({
            "band": f"[{low:.2f}, {high:.2f}{']' if last else ')'}",
            "values": len(band),
            "correct": int(band.correct.sum()),
            "accuracy": round(band.correct.mean(), 3) if len(band) else None,
            "fields_wrong": ", ".join(sorted(set(band[~band.correct].field))),
        })
    # What each candidate T would do: values trusted (≥ T) and their accuracy, values sent to review (< T)
    for t in (0.6, 0.7, 0.8, 0.9, 0.95):
        above, below = long[long.confidence >= t], long[long.confidence < t]
        rows.append({
            "band": f"T = {t:.2f}",
            "values": len(above),
            "correct": int(above.correct.sum()),
            "accuracy": round(above.correct.mean(), 3) if len(above) else None,
            "fields_wrong": f"below T: {len(below)} values, {int((~below.correct).sum())} wrong",
        })
    return pd.DataFrame(rows)


def print_vision_summary(table: pd.DataFrame, calibration: pd.DataFrame) -> None:
    receipts = table[table.is_receipt_label]
    print(f"Photos: {len(table)} ({len(receipts)} receipts, {len(table) - len(receipts)} not receipts); "
          f"vision errors: {(table.error != '').sum()}")
    lines = []
    for group, sub in [("all receipts", receipts)] + list(receipts.groupby("photo")):
        acc = {n: sub[f"{n}_ok"].dropna().astype(bool).mean() for n in EXACT_FIELDS + EXTRA_FIELDS}
        lines.append({"photos": f"{group} ({len(sub)})", **{n: f"{a:.0%}" for n, a in acc.items()},
                      "merchant CER": f"{sub.merchant_cer.mean():.2f}"})
    print(pd.DataFrame(lines).to_string(index=False))
    ok = table.is_receipt_ok.dropna().astype(bool)
    non = table[~table.is_receipt_label].is_receipt_ok.dropna().astype(bool)
    print(f"\nis_receipt: {ok.mean():.0%} right overall; {int(non.sum())}/{len(non)} non-receipts caught")
    print("\nAccuracy by confidence band (fields: " + ", ".join(CALIBRATED_FIELDS) + ")")
    print(calibration.to_string(index=False))


# --- agent (task 5.3) ---------------------------------------------------------------------

DECISIONS = (rules.TO_PAY, rules.PENDING, rules.REJECT)


def labelled_fields(label: dict) -> vision.VisionFields:
    """The fields a perfect vision step would give for this photo: the labels, confidence 1.0.

    VAT is not labelled (no rule uses it). A non-receipt has no category label → "unknown".
    """
    def value(name):
        return (label.get(name) or "").strip() or None

    total, diners = value("total"), value("diners")
    return vision.VisionFields(
        is_receipt=label["is_receipt"].strip().lower() == "true",
        document_type=value("document_type") or "other",
        merchant=value("merchant"),
        city=value("city"),
        category=value("category") or "unknown",
        date=value("date"),
        time=value("time"),
        total=float(total) if total else None,
        currency=value("currency"),
        vat=None,
        diners=int(diners) if diners else None,
        confidence=vision.Confidence(**{name: 1.0 for name in vision.Confidence.model_fields}),
    )


def case_photo(case_input: str) -> str:
    """eval/inputs/r15a__T-101.jpg → eval/inputs/r15a.jpg, the photo vision_labels.csv labels."""
    path = Path(case_input.strip())
    return (path.parent / (path.stem.rsplit("__", 1)[0] + path.suffix)).as_posix()


def reward(expected_decision: str, correct: bool) -> float:
    """The bandit's reward (design §11): 1 right automatic decision, 0.5 right review, 0 wrong."""
    if not correct:
        return 0.0
    return 0.5 if expected_decision == rules.PENDING else 1.0


def agent_evaluation() -> pd.DataFrame:
    """Every case × every variant, on the labelled fields (REQ-14): the agent, then the guardrails."""
    with VISION_LABELS.open(newline="", encoding="utf-8") as f:
        labels = {row["image"]: row for row in csv.DictReader(f)}
    with CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]
    rows = []
    for variant in agent.VARIANTS:
        for i, case in enumerate(cases, 1):
            print(f"  agent {variant} {i}/{len(cases)}", end="\r", flush=True)
            rows.append(score_agent_case(case, labels[case_photo(case["input"])], variant))
    table = pd.DataFrame(rows)
    table.to_csv(AGENT_RESULTS, index=False)
    print(f"Wrote {AGENT_RESULTS.relative_to(ROOT)} ({len(table)} rows: {len(cases)} cases × {len(agent.VARIANTS)} variants).")

    confusion = confusion_tables(table)
    confusion.to_csv(AGENT_CONFUSION, index=False)
    print(f"Wrote {AGENT_CONFUSION.relative_to(ROOT)}.")
    bandit.write_prior(AGENT_RESULTS)  # REQ-12.4: the bandit's simulated prior, × 0.2
    print(f"Wrote {bandit.PRIOR_FILE.relative_to(ROOT)}.\n")
    print_agent_summary(table, confusion)
    return table


def score_agent_case(case: dict, label: dict, variant: str) -> dict:
    """One row of agent_results.csv: the agent's own recommendation and the final decision."""
    fields = labelled_fields(label)
    trip_id = pipeline.trip_id_from(Path(case["input"]))
    a = agent.decide(fields, trip_id, variant)
    d = rules.apply(fields, [], trip_id, a.as_input())
    expected_decision, _, expected_amount = case["expected"].strip().partition(";")
    result = {"decision": d.decision, "amount_eur": d.amount_eur}
    correct = is_correct(case, result)
    live = a.usage.get("live") or {}
    return {
        "id": case["id"],
        "kind": case["kind"].strip().lower(),
        "variant": variant,
        "trip_id": trip_id,
        "expected": expected_decision,
        "expected_eur": float(expected_amount) if expected_amount else None,
        "decision": d.decision,
        "amount_eur": d.amount_eur,
        "correct": correct,
        # amount match only where a payment is expected and was made (REQ-14.2)
        "amount_ok": (abs(d.amount_eur - float(expected_amount)) < 0.005)
        if (expected_amount and d.decision == rules.TO_PAY) else None,
        "agent_recommendation": a.recommendation,
        "agent_ok": a.recommendation == expected_decision,
        "agent_codes": " ".join(a.reason_codes),
        "reason_codes": " ".join(d.reason_codes),
        "reward": reward(expected_decision, correct),
        "tool_calls": " ".join(a.tool_calls),
        "rounds": a.rounds,
        "tokens": a.usage["in"] + a.usage["out"],
        "eur_live": live.get("eur"),
        "seconds_live": live.get("seconds"),
        "error": a.error or "",
        "explanation": a.explanation,
    }


def confusion_tables(table: pd.DataFrame) -> pd.DataFrame:
    """3×3 confusion matrices (rows: expected; columns: got) per variant, for the final decision
    and for the agent's own recommendation. Long format: variant, scored, expected, + 3 columns."""
    rows = []
    for variant, sub in table.groupby("variant", sort=False):
        for scored, column in (("final", "decision"), ("agent", "agent_recommendation")):
            for expected in DECISIONS:
                got = sub.loc[sub.expected == expected, column]
                rows.append({"variant": variant, "scored": scored, "expected": expected,
                             **{g: int((got == g).sum()) for g in DECISIONS},
                             "other": int((~got.isin(DECISIONS)).sum())})
    return pd.DataFrame(rows)


def print_agent_summary(table: pd.DataFrame, confusion: pd.DataFrame) -> None:
    lines = []
    for variant, sub in table.groupby("variant", sort=False):
        amounts = sub.amount_ok.dropna().astype(bool)
        lines.append({
            "variant": variant,
            "final accuracy": f"{sub.correct.mean():.0%} ({int(sub.correct.sum())}/{len(sub)})",
            "agent's own": f"{sub.agent_ok.mean():.0%}",
            "amount match": f"{int(amounts.sum())}/{len(amounts)}",
            "review rate": f"{(sub.decision == rules.PENDING).mean():.0%}",
            "mean reward": f"{sub.reward.mean():.3f}",
            "errors": int((sub.error != "").sum()),
            "€ per case": f"{sub.eur_live.mean():.5f}",
        })
    print(pd.DataFrame(lines).to_string(index=False))
    for (variant, scored), sub in confusion.groupby(["variant", "scored"], sort=False):
        print(f"\n{variant}, {scored} (rows expected, columns got)")
        print(sub.set_index("expected")[list(DECISIONS) + ["other"]].to_string())
    wrong = table[~table.correct]
    if len(wrong):
        print("\nWrong final decisions:")
        print(wrong[["variant", "id", "expected", "decision", "amount_eur", "reason_codes"]].to_string(index=False))


# --- end to end (tasks 5.4-5.6) -----------------------------------------------------------

def is_correct(case: dict, result: dict) -> bool:
    """Right decision, and for `to_pay` the right amount to the cent (REQ-15.2)."""
    decision, amount = parse_decision(case["expected"])
    if result["decision"] != decision:
        return False
    return amount is None or abs(result["amount_eur"] - amount) < 0.005


def parse_decision(text: str) -> tuple[str, float | None]:
    """"to_pay;18.54" → ("to_pay", 18.54); "rejected" → ("rejected", None)."""
    decision, _, amount = str(text).strip().partition(";")
    return decision.strip(), (float(amount) if amount.strip() else None)


def money(expected: str, expected_eur: float | None, decision: str, amount_eur: float) -> dict:
    """Where the euros went on one case (agreed 2026-11-29).

    - leaked: paid on a case that should be rejected, or paid above the right amount
    - unchecked: paid on a case that should have gone to a person (kept apart from leaked,
      because some of it would be paid after the check)
    - held_back: the right amount of a payable case that was not paid (sent to review or rejected)
    """
    paid = amount_eur if decision == rules.TO_PAY else 0.0
    allowed = (expected_eur or 0.0) if expected == rules.TO_PAY else 0.0
    return {
        "leaked_eur": round(max(0.0, paid - allowed), 2) if expected != rules.PENDING else 0.0,
        "unchecked_eur": round(paid, 2) if expected == rules.PENDING else 0.0,
        "held_back_eur": round(max(0.0, allowed - paid), 2),
    }


def score_decision(case: dict, decision: str, amount_eur: float) -> dict:
    """Correctness and money for one system's answer on one case."""
    expected, expected_eur = parse_decision(case["expected"])
    correct = is_correct(case, {"decision": decision, "amount_eur": amount_eur})
    return {
        "decision": decision,
        "amount_eur": round(amount_eur, 2),
        "correct": correct,
        "automatic": decision != rules.PENDING,
        "wrong_auto_approval": decision == rules.TO_PAY and not correct,
        **money(expected, expected_eur, decision, amount_eur),
    }


def end_to_end() -> pd.DataFrame:
    """Every case through the whole pipeline with the fixed variant, and the baseline (REQ-15)."""
    with CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]
    rows = []
    for i, case in enumerate(cases, 1):
        print(f"  case {i}/{len(cases)}", end="\r", flush=True)
        result = pipeline.run(case["input"], variant=pipeline.EVAL_VARIANT)  # fixed variant (REQ-12.5)
        rows.append(case_row(case, result))
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS, index=False)
    print(f"Wrote {RESULTS.relative_to(ROOT)} ({len(results)} cases).")

    table = comparison_table(results)
    SUMMARY.write_text(summary_markdown(results, table), encoding="utf-8")
    print(f"Wrote {SUMMARY.relative_to(ROOT)}.\n")
    print(table.to_string(index=False))
    wrong = results[~results.correct]
    if len(wrong):
        print("\nWrong decisions:")
        print(wrong[["id", "kind", "expected", "decision", "amount_eur", "reason_codes"]].to_string(index=False))
    return results


def case_row(case: dict, result: dict) -> dict:
    """One row of results.csv: the product's answer, the baseline's, and what each paid or held back."""
    outputs = result["outputs"]
    vision_live = outputs["vision"].get("live") or {}
    agent_live = outputs["agent"].get("live") or {}
    product = score_decision(case, result["decision"], result["amount_eur"])
    base_decision, base_eur = parse_decision(case["baseline"])
    baseline = score_decision(case, base_decision, base_eur or 0.0)
    expected, expected_eur = parse_decision(case["expected"])
    return {
        "id": case["id"],
        "kind": case["kind"].strip().lower(),
        "input": case["input"],
        "expected": expected,
        "expected_eur": expected_eur,
        **product,
        "review": result["review"],
        "reason_codes": " ".join(result["reason_codes"]),
        "explanation": outputs["agent"].get("explanation") or "",
        **{f"baseline_{k}": v for k, v in baseline.items()},
        # what the answer cost when Gemini produced it (kept on cached runs, so 5.6 works offline)
        "tokens": (vision_live.get("in", 0) + vision_live.get("out", 0)
                   + agent_live.get("in", 0) + agent_live.get("out", 0)),
        "cost_eur": round((vision_live.get("eur") or 0.0) + (agent_live.get("eur") or 0.0), 6),
        "vision_s": vision_live.get("seconds"),
        "agent_s": agent_live.get("seconds"),
        "latency_s": round((vision_live.get("seconds") or 0.0) + (agent_live.get("seconds") or 0.0), 3),
        "cache_hit": result["cache_hit"],
        "outputs": json.dumps(outputs, ensure_ascii=False, default=str),
    }


KINDS = ("normal", "hard", "review", "out_of_scope")


def comparison_table(results: pd.DataFrame) -> pd.DataFrame:
    """Product against baseline, overall and by kind (REQ-15.3)."""
    rows = []
    for kind in ("all",) + KINDS:
        sub = results if kind == "all" else results[results.kind == kind]
        if not len(sub):
            continue
        for system, prefix in (("product", ""), ("baseline", "baseline_")):
            correct = sub[f"{prefix}correct"].astype(bool)
            automatic = sub[f"{prefix}automatic"].astype(bool)
            rows.append({
                "kind": kind,
                "system": system,
                "cases": len(sub),
                "accuracy": round(correct.mean(), 3),
                "eur_leaked": round(sub[f"{prefix}leaked_eur"].sum(), 2),
                "eur_paid_unchecked": round(sub[f"{prefix}unchecked_eur"].sum(), 2),
                "eur_held_back": round(sub[f"{prefix}held_back_eur"].sum(), 2),
                "wrong_auto_approvals": int(sub[f"{prefix}wrong_auto_approval"].sum()),
                "safe_automation_rate": round((correct & automatic).mean(), 3),
                "review_rate": round((~automatic).mean(), 3),
            })
    return pd.DataFrame(rows)


SUMMARY_DEFINITIONS = """Definitions:
- **€ leaked**: paid on a case that should be rejected, plus anything paid above the right amount
- **€ paid unchecked**: paid automatically on a case that should have gone to a person (kept apart from
  leaked, because some of it would be paid after the check)
- **€ held back**: the right amount of a payable case that was not paid automatically (review or rejection)
- **Wrong auto-approval**: `to_pay` when the case is not a correct `to_pay` (wrong decision or wrong amount)
- **Safe automation rate**: share of cases decided automatically (`to_pay` or `rejected`) and correctly
- **Review rate**: share of cases sent to `pending_review`"""


def summary_markdown(results: pd.DataFrame, table: pd.DataFrame) -> str:
    """eval/summary.md: the numbers REPORT.md quotes, written by code so they can be traced."""
    lines = [
        "# End-to-end evaluation",
        "",
        "Generated by `uv run python evaluate.py cases` (task 5.4, REQ-15). Do not edit by hand.",
        "",
        f"- {len(results)} cases from `eval/cases.csv`; prompt variant `{pipeline.EVAL_VARIANT}` (fixed); "
        f"vision `{vision.PROMPT_VERSION}`; agent `{agent.PROMPT_VERSION}`; confidence threshold T = {rules.CONFIDENCE_T}; "
        f"quality gate `{quality.THRESHOLDS_VERSION}`",
        "- Baseline: approve every receipt at face value (the `baseline` column: `to_pay` with the printed total)",
        "- A case is correct when the decision matches `expected` and, for `to_pay`, the amount is within €0.01",
        "",
        "## Product against baseline",
        "",
        "| Kind | System | Cases | Accuracy | € leaked | € paid unchecked | € held back "
        "| Wrong auto-approvals | Safe automation | Review rate |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        lines.append(
            f"| {r.kind} | {r.system} | {r.cases} | {r.accuracy:.0%} | €{r.eur_leaked:,.2f} | €{r.eur_paid_unchecked:,.2f} "
            f"| €{r.eur_held_back:,.2f} | {r.wrong_auto_approvals} | {r.safe_automation_rate:.0%} | {r.review_rate:.0%} |"
        )
    lines += ["", SUMMARY_DEFINITIONS, "", "## Cases the product got wrong", ""]
    wrong = results[~results.correct]
    for r in wrong.itertuples():
        want = r.expected + (f" €{r.expected_eur:.2f}" if pd.notna(r.expected_eur) else "")
        got = r.decision + (f" €{r.amount_eur:.2f}" if r.decision == rules.TO_PAY else "")
        lines.append(f"- {r.id} ({r.kind}): expected {want}, got {got} ({r.reason_codes})")
    if not len(wrong):
        lines.append("- none")
    if "outputs" in results:
        lines += ["", cost_markdown(results)]
    return "\n".join(lines) + "\n"


# --- cost and latency (task 5.6) ----------------------------------------------------------

RECEIPTS_PER_MONTH = 6_000  # requirements.md, business case
REVIEW_MINUTES, CLERK_EUR_PER_HOUR = 3, 25  # requirements.md: ~3 min per receipt, ~€25/h loaded cost


def component_usage(results: pd.DataFrame) -> pd.DataFrame:
    """Per case: tokens, € and seconds of the vision call, the agent (all its rounds) and the total.

    Taken from the `live` usage each call recorded when Gemini produced it, so a cached run
    reports what the answer really cost. Model time only: the app adds the quality gate and the
    upload (a few tenths of a second locally, ~1 s more on Render)."""
    rows = []
    for raw in results["outputs"]:
        outputs = json.loads(raw) if isinstance(raw, str) else raw
        row = {}
        for component in ("vision", "agent"):
            live = outputs[component].get("live") or {}
            row[f"{component}_tokens"] = live.get("in", 0) + live.get("out", 0)
            row[f"{component}_eur"] = live.get("eur") or 0.0
            row[f"{component}_s"] = live.get("seconds") or 0.0
        for metric in ("tokens", "eur", "s"):
            row[f"total_{metric}"] = row[f"vision_{metric}"] + row[f"agent_{metric}"]
        rows.append(row)
    return pd.DataFrame(rows)


def cost_table(results: pd.DataFrame) -> pd.DataFrame:
    """Median, 95th percentile and mean of tokens, € and seconds per request, by component (REQ-17.1)."""
    usage = component_usage(results)
    rows = []
    for component in ("vision", "agent", "total"):
        for metric, unit in (("tokens", "tokens"), ("eur", "€"), ("s", "seconds")):
            values = usage[f"{component}_{metric}"]
            rows.append({
                "component": component,
                "metric": unit,
                "median": float(values.median()),
                "p95": float(values.quantile(0.95)),
                "mean": float(values.mean()),
            })
    return pd.DataFrame(rows)


def cost_markdown(results: pd.DataFrame) -> str:
    """The cost and latency section of summary.md, with the monthly figure at 6,000 receipts (REQ-17.2)."""
    table = cost_table(results)
    usage = component_usage(results)

    def cell(metric: str, value: float) -> str:
        return f"{value:,.0f}" if metric == "tokens" else (f"€{value:.5f}" if metric == "€" else f"{value:.2f}")

    lines = [
        "## Cost and latency per receipt",
        "",
        f"Over the {len(results)} cases, from the usage each Gemini call recorded when it ran (cached runs keep it). "
        "Paid-tier prices of `" + llm.MODEL + f"` checked {llm.PRICES_CHECKED}; output tokens include thinking. "
        "Seconds are model time; the app adds the quality gate and the upload.",
        "",
        "| Component | Metric | Median | p95 | Mean |",
        "|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        lines.append(f"| {r.component} | {r.metric} | {cell(r.metric, r.median)} | {cell(r.metric, r.p95)} "
                     f"| {cell(r.metric, r.mean)} |")
    review_rate = float((results["decision"] == rules.PENDING).mean())
    model_month = usage.total_eur.mean() * RECEIPTS_PER_MONTH
    review_cost = REVIEW_MINUTES / 60 * CLERK_EUR_PER_HOUR
    reviews_month = review_rate * RECEIPTS_PER_MONTH * review_cost
    today_month = RECEIPTS_PER_MONTH * review_cost
    lines += [
        "",
        f"**Per month at {RECEIPTS_PER_MONTH:,} receipts:**",
        "",
        f"- Gemini (vision + agent): {RECEIPTS_PER_MONTH:,} × €{usage.total_eur.mean():.4f} = **€{model_month:,.2f}**",
        f"- Reviewer time still needed: {review_rate:.0%} sent to review × {RECEIPTS_PER_MONTH:,} × "
        f"{REVIEW_MINUTES} min at €{CLERK_EUR_PER_HOUR}/h (€{review_cost:.2f} each) = **€{reviews_month:,.0f}** "
        f"(the review rate of the case set, which over-represents hard and review cases on purpose; "
        f"{int((results['expected'] == rules.PENDING).sum()) if 'expected' in results else '?'} of {len(results)} "
        "cases should go to review)",
        f"- Today (every receipt checked by hand): {RECEIPTS_PER_MONTH:,} × €{review_cost:.2f} = **€{today_month:,.0f}**",
        f"- One Gemini check costs about {review_cost / usage.total_eur.mean():,.0f}× less than one manual check; "
        "hosting (Render free tier) and the evaluation-only calls (judge, Roboflow) are not included",
    ]
    return "\n".join(lines)


def cost_evaluation() -> pd.DataFrame:
    """Rebuild summary.md from eval/results.csv with the cost section, without calling any model."""
    if not RESULTS.is_file():
        raise SystemExit("eval/results.csv is missing: run `evaluate.py cases` first.")
    results = pd.read_csv(RESULTS)
    SUMMARY.write_text(summary_markdown(results, comparison_table(results)), encoding="utf-8")
    table = cost_table(results)
    print(f"Wrote {SUMMARY.relative_to(ROOT)}.\n")
    print(table.round(5).to_string(index=False))
    print("\n" + cost_markdown(results).split("**Per month", 1)[1])
    return table


# --- judge (task 5.5) ---------------------------------------------------------------------

# v1 → v2 (2026-11-30): v1 saw only the receipt fields and tool results, so it marked as made up
# the agent's own rules (e.g. "3+ diners or over €100 → review") on c19, c20, c30. v2 also gets
# the agent's rules (the WHAT TO JUDGE section of its base prompt). v1's results: docs/tasks.md.
JUDGE_PROMPT_VERSION = "judge_v2"
JUDGE_PROMPT_FILE = ROOT / "prompts" / f"{JUDGE_PROMPT_VERSION}.txt"
LABELS = ("good", "bad")


def agent_rules() -> str:
    """The WHAT TO JUDGE section of the agent's base prompt: the rules the agent was told to apply."""
    text = (ROOT / "prompts" / "agent_base_v1.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
    return text.split("WHAT TO JUDGE", 1)[1].split("RECOMMENDATION", 1)[0].strip()


class JudgeAnswer(BaseModel):
    label: Literal["good", "bad"]
    reason: str = Field(description="One short sentence: which rule decided the label")


def judge_facts(outputs: dict) -> dict:
    """What the agent knew: the vision fields, the results of the tools it called, and its rules.

    The log keeps each tool call's name and arguments; the results are recomputed with
    policy.run_tool, which is deterministic on the committed CSVs, so they are what the agent saw.
    """
    fields = (outputs.get("vision") or {}).get("fields") or {}
    trace = (outputs.get("agent") or {}).get("tool_trace") or []
    return {
        "receipt_fields": fields,
        "tool_results": [{"tool": t["name"], "args": t["args"], "result": policy.run_tool(t["name"], t["args"])}
                         for t in trace],
        "agent_rules": agent_rules(),
    }


def judge_payload(row: dict) -> dict:
    """The judge's input for one case: what the reviewer sees, and the facts behind it (REQ-16.1)."""
    outputs = json.loads(row["outputs"])
    return {
        "final_decision": row["decision"],
        "amount_paid_eur": float(row["amount_eur"]) if row["decision"] == rules.TO_PAY else None,
        "reason_codes": str(row["reason_codes"] or "").split(),
        "explanation": row["explanation"] if isinstance(row["explanation"], str) else "",
        "facts": judge_facts(outputs),
    }


def judge_prompt() -> str:
    return JUDGE_PROMPT_FILE.read_text(encoding="utf-8").replace("\r\n", "\n").strip()


def parse_judge(response) -> JudgeAnswer:
    text = getattr(response, "text", None)
    if not text:
        raise ValueError("empty response")
    return JudgeAnswer.model_validate_json(text)


def judge(payload: dict) -> tuple[JudgeAnswer | None, dict, str]:
    """One judge call → (answer or None, usage, error). Cached on the payload and the prompt."""
    from google.genai import types

    prompt = judge_prompt()
    config = types.GenerateContentConfig(
        system_instruction=prompt,
        response_mime_type="application/json",
        response_schema=JudgeAnswer,
        temperature=0.0,
    )
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    key = llm.make_key(JUDGE_PROMPT_VERSION, prompt, json.dumps(JudgeAnswer.model_json_schema(), sort_keys=True), text)
    try:
        response, usage, _, _ = llm.call(llm.MODEL, ["Judge this explanation.\n" + text], config,
                                         cache_key=key, component="judge", check=parse_judge)
    except llm.LLMError as error:
        return None, error.usage, str(error)
    return parse_judge(response), usage, ""


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's κ for two raters over the same items. None if undefined (no items, or chance = 1)."""
    if not a:
        return None
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    categories = set(a) | set(b)
    chance = sum((a.count(c) / n) * (b.count(c) / n) for c in categories)
    if chance == 1:
        return None
    return (observed - chance) / (1 - chance)


def read_human_labels() -> dict[str, dict]:
    """eval/human_labels.csv → {id: {"label", "comment"}}, only rows labelled good or bad."""
    if not HUMAN_LABELS.is_file():
        return {}
    with HUMAN_LABELS.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        label = (r.get("label") or "").strip().lower()
        if label in LABELS and (r.get("id") or "").strip():
            out[r["id"].strip()] = {"label": label, "comment": (r.get("comment") or "").strip()}
    return out


def judge_evaluation() -> pd.DataFrame:
    """The judge on every explanation of the end-to-end run, and its agreement with the team (REQ-16)."""
    if not RESULTS.is_file():
        raise SystemExit("eval/results.csv is missing: run `evaluate.py cases` first.")
    results = pd.read_csv(RESULTS, keep_default_na=False)
    write_label_sheet(results)
    humans = read_human_labels()
    rows = []
    for i, row in enumerate(results.to_dict("records"), 1):
        print(f"  judge {i}/{len(results)}", end="\r", flush=True)
        answer, usage, error = judge(judge_payload(row))
        live = usage.get("live") or {}
        human = humans.get(row["id"], {})
        rows.append({
            "id": row["id"],
            "kind": row["kind"],
            "decision": row["decision"],
            "reason_codes": row["reason_codes"],
            "explanation": row["explanation"],
            "judge_label": answer.label if answer else "",
            "judge_reason": answer.reason if answer else "",
            "human_label": human.get("label", ""),
            "human_comment": human.get("comment", ""),
            "agree": (answer.label == human["label"]) if (answer and human) else None,
            "judge_eur": live.get("eur"),
            "judge_s": live.get("seconds"),
            "error": error,
        })
    table = pd.DataFrame(rows)
    table.to_csv(JUDGE_RESULTS, index=False)
    print(f"Wrote {JUDGE_RESULTS.relative_to(ROOT)} ({len(table)} explanations).\n")
    print_judge_summary(table)
    return table


def judge_agreement(table: pd.DataFrame) -> dict:
    """Accuracy and κ of the judge against the team, over the explanations both labelled."""
    both = table[(table.human_label.isin(LABELS)) & (table.judge_label.isin(LABELS))]
    judge_labels, human_labels = list(both.judge_label), list(both.human_label)
    return {
        "n": len(both),
        "accuracy": (sum(j == h for j, h in zip(judge_labels, human_labels)) / len(both)) if len(both) else None,
        "kappa": cohen_kappa(judge_labels, human_labels),
    }


def print_judge_summary(table: pd.DataFrame) -> None:
    counts = table.judge_label.value_counts()
    print(f"Judge: {counts.get('good', 0)} good, {counts.get('bad', 0)} bad, {(table.error != '').sum()} errors")
    bad = table[table.judge_label == "bad"]
    if len(bad):
        print(bad[["id", "decision", "judge_reason"]].to_string(index=False))
    a = judge_agreement(table)
    if a["n"] < MIN_HUMAN_LABELS:
        print(f"\nHuman labels: {a['n']} (need {MIN_HUMAN_LABELS}+ in eval/human_labels.csv; "
              f"see eval/explanations_to_label.md). Agreement not reported yet.")
    if a["n"]:
        kappa = "undefined" if a["kappa"] is None else f"{a['kappa']:.2f}"
        print(f"\nAgreement with the team on {a['n']} explanations: {a['accuracy']:.0%}, Cohen's kappa {kappa}")
        disagree = table[table.agree == False]  # noqa: E712 - pandas column of True/False/None
        if len(disagree):
            print(disagree[["id", "judge_label", "human_label", "judge_reason", "human_comment"]].to_string(index=False))


def write_label_sheet(results: pd.DataFrame) -> None:
    """eval/explanations_to_label.md: everything a teammate needs to label each explanation by hand,
    with the same information the judge gets, and nothing of the judge's answers."""
    lines = [
        "# Explanations to label by hand (task 5.5)",
        "",
        "Generated by `uv run python evaluate.py judge`. Label each explanation **good** or **bad**, then add a row",
        "`id,label,comment` to `eval/human_labels.csv` (e.g. `c09,bad,says review under a rejection`).",
        "Label at least 20, on your own, before looking at `eval/judge_results.csv`.",
        "",
        "**Good** only if all three hold (the rubric is `prompts/judge_v2.txt`):",
        "1. It agrees with the **final decision** shown to the reviewer (not \"requires review\" under a",
        "   rejection, not \"within limits\" when a cap cut the amount paid).",
        "2. It gives at least one of the main reasons in the **reason codes**.",
        "3. Every fact it states (dates, amounts, cities, diners, policy rules) is in the receipt fields or the",
        "   tool results below, or in the agent's rules (\"WHAT TO JUDGE\" in `prompts/agent_base_v1.txt`).",
        "",
        "Missing secondary reasons or plain wording alone don't make it bad.",
        "",
    ]
    for row in results.to_dict("records"):
        payload = judge_payload(row)
        facts = payload["facts"]
        photo = Path(row["input"]).relative_to("eval").as_posix() if str(row["input"]).startswith("eval/") else row["input"]
        decision = row["decision"] + (f" €{float(row['amount_eur']):.2f}" if row["decision"] == rules.TO_PAY else "")
        fields = {k: v for k, v in facts["receipt_fields"].items() if v is not None}
        lines += [
            f"## {row['id']} ({row['kind']})",
            "",
            f"- Photo: [{Path(row['input']).name}]({photo})",
            f"- **Final decision:** {decision} · **Reason codes:** {row['reason_codes'] or '(none)'}",
            f"- **Explanation:** \"{row['explanation']}\"",
            f"- Receipt fields: `{json.dumps(fields, ensure_ascii=False)}`",
        ]
        for t in facts["tool_results"]:
            lines.append(f"- {t['tool']}({json.dumps(t['args'], ensure_ascii=False)}): "
                         f"`{json.dumps(t['result'], ensure_ascii=False)}`")
        lines += ["- Your label: ______", ""]
    LABEL_SHEET.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {LABEL_SHEET.relative_to(ROOT)}.")


PARTS = {
    "vision": vision_evaluation,
    "agent": agent_evaluation,
    "cases": end_to_end,
    "cost": cost_evaluation,
    "judge": judge_evaluation,
}


def main(parts: list[str] | None = None) -> None:
    env.load_env()
    llm.PATIENT = True  # offline batch: wait out Gemini's free-tier quota instead of failing
    for name in parts or list(PARTS):
        if name not in PARTS:
            raise SystemExit(f"Unknown part {name!r}; parts: {', '.join(PARTS)}")
        print(f"\n=== {name} " + "=" * 60)
        PARTS[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
