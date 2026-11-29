"""
Evaluation. `uv run python main.py evaluate` (this file, or evaluate.ipynb)

    uv run python evaluate.py            # everything
    uv run python evaluate.py vision     # one part: vision | cases

Parts (design §10; every file is written to eval/ and committed, so REPORT.md's numbers
can be traced back):
- vision (task 5.1, REQ-13.1-13.2): Gemini on every photo of eval/vision_labels.csv →
  eval/vision_results.csv (one row per photo) and eval/vision_calibration.csv (accuracy by
  confidence band, used to set rules.CONFIDENCE_T)
- cases (tasks 5.4-5.6): every case of eval/cases.csv end to end → eval/results.csv

Offline runs wait out Gemini's free-tier quota (llm.PATIENT) and reuse eval/cache/, so a
rerun costs nothing.
"""

import csv
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd

import env
import pipeline
from receipts import llm, policy, quality, rules, vision

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "eval" / "cases.csv"
RESULTS = ROOT / "eval" / "results.csv"
VISION_LABELS = ROOT / "eval" / "vision_labels.csv"
VISION_RESULTS = ROOT / "eval" / "vision_results.csv"
VISION_CALIBRATION = ROOT / "eval" / "vision_calibration.csv"

EXACT_FIELDS = ("total", "date", "time", "category", "currency")  # scored by exact match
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
    for name in EXACT_FIELDS + ("city",):
        expected, got = _label_value(label, name), pred.get(name)
        row[f"{name}_label"], row[f"{name}_pred"], row[f"{name}_conf"] = expected, got, conf.get(name)
        row[f"{name}_ok"] = same_value(name, expected, got) if (is_receipt and f is not None) else None
    row["merchant_label"], row["merchant_pred"] = label["merchant"], pred.get("merchant")
    row["merchant_conf"] = conf.get("merchant")
    row["merchant_cer"] = cer(pred.get("merchant"), label["merchant"]) if (is_receipt and f is not None) else None
    row["document_type_pred"], row["diners_pred"] = pred.get("document_type"), pred.get("diners")
    row["tokens"] = v.usage["in"] + v.usage["out"]
    live = v.usage.get("live") or {}
    row["eur_live"], row["seconds_live"] = live.get("eur"), live.get("seconds")
    return row


def _label_value(label: dict, name: str):
    value = (label.get(name) or "").strip()
    if not value:
        return None
    return float(value) if name == "total" else value


def same_value(name: str, expected, got) -> bool:
    """Exact match; both missing counts as right (the value is not on the receipt)."""
    if expected is None or got is None:
        return expected is None and got is None
    if name == "total":
        return abs(float(expected) - float(got)) < policy.MONEY_TOLERANCE
    if name == "city":
        return _plain(expected) == _plain(got)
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
        acc = {n: sub[f"{n}_ok"].dropna().astype(bool).mean() for n in EXACT_FIELDS + ("city",)}
        lines.append({"photos": f"{group} ({len(sub)})", **{n: f"{a:.0%}" for n, a in acc.items()},
                      "merchant CER": f"{sub.merchant_cer.mean():.2f}"})
    print(pd.DataFrame(lines).to_string(index=False))
    ok = table.is_receipt_ok.dropna().astype(bool)
    non = table[~table.is_receipt_label].is_receipt_ok.dropna().astype(bool)
    print(f"\nis_receipt: {ok.mean():.0%} right overall; {int(non.sum())}/{len(non)} non-receipts caught")
    print("\nAccuracy by confidence band (fields: " + ", ".join(CALIBRATED_FIELDS) + ")")
    print(calibration.to_string(index=False))


# --- end to end (tasks 5.4-5.6) -----------------------------------------------------------

def is_correct(case: dict, result: dict) -> bool | None:
    """Right decision, and for `to_pay` the right amount to the cent. (Task 5.4 adds € leaked etc.)"""
    expected = case["expected"].strip()
    decision, _, amount = expected.partition(";")
    if result["decision"] != decision:
        return False
    return not amount or abs(result["amount_eur"] - float(amount)) < 0.005


def end_to_end() -> pd.DataFrame:
    with CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]
    rows = []
    for i, case in enumerate(cases, 1):
        print(f"  {i}/{len(cases)}", end="\r", flush=True)
        started = time.perf_counter()
        result = pipeline.run(case["input"], variant=pipeline.EVAL_VARIANT)  # fixed variant (REQ-12.5)
        rows.append({
            "id": case["id"],
            "kind": case["kind"].strip().lower(),
            "review": result["review"],
            "correct": is_correct(case, result),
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
        mean_cost_eur=("cost_eur", "mean"),
    )
    print(by_kind.round(3).to_string())
    print(f"\nTotal cost of this run: €{results['cost_eur'].sum():.4f}, {results['tokens'].sum()} tokens.")
    # TODO 5.4: the baseline, € leaked and held back; 5.5: the judge; 5.6: cost and latency
    return results


PARTS = {"vision": vision_evaluation, "cases": end_to_end}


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
