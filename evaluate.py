"""
Evaluation. `uv run python main.py evaluate`

1. Each component on its own:
   - vision: nutrients read from the photo vs the values in Open Food Facts (eval/ground_truth.csv);
   - tabular model: held-out test set (data/model_metrics.csv, from training/03_train.py), and on our
     eval products with the true nutrients vs with what Gemini read (the hand-off);
   - agent: guardrail pass rate, own-brand share, grade gained, and the LLM judge.
2. The whole product on eval/cases.csv, against two baselines: the customer's guess (the typical
   grade of that type of product) and the official formula applied to what the label shows.
3. The LLM judge against our labels in eval/human_labels.csv.
4. Cost and latency per request (latency from eval/latency.csv, measured without the cache).

Gemini answers for the eval photos come from cache/gemini.json, so this runs offline and free.
Everything it reports is written to eval/ (results.csv, components.csv, summary.json).
"""

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import env
import nutriscore
import pipeline

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "eval"
CASES = EVAL / "cases.csv"
RESULTS = EVAL / "results.csv"
NUTRIENTS = ["energy_kcal", "fat", "saturated_fat", "carbohydrates", "sugars", "fiber", "proteins", "salt"]
GRADES = "ABCDE"


def is_correct(case: dict, result: dict) -> bool:
    kind, expected = case["kind"].strip().lower(), case["expected"].strip()
    o = result["outputs"]
    if kind == "out_of_scope":
        return o.get("status") == "out_of_scope"
    if kind == "review":
        return bool(result["review"])
    pred = o.get("nutriscore")
    return bool(pred) and pred["grade"] == expected.upper()


# --- official 2023 formula on label data only (fruit/veg % unknown -> 0) -------------
def _pts(v, th):
    return int(sum(v > t for t in th))


def formula_grade(r: dict) -> str | None:
    if any(r.get(k) is None for k in ("energy_kcal", "sugars", "salt")):
        return None
    n = (_pts(r["energy_kcal"] * 4.184, [335 * i for i in range(1, 11)])
         + _pts(r["sugars"], [3.4, 6.8, 10, 14, 17, 20, 24, 27, 31, 34, 37, 41, 44, 48, 51])
         + _pts(r.get("saturated_fat") or 0, list(range(1, 11)))
         + _pts(r["salt"], [round(0.2 * i, 1) for i in range(1, 21)]))
    p = _pts(r.get("fiber") or 0, [3.0, 4.1, 5.2, 6.3, 7.4]) + (_pts(r.get("proteins") or 0, [2.4, 4.8, 7.2, 9.6, 12, 14, 17]) if n < 11 else 0)
    s = n - p
    return "A" if s <= 0 else "B" if s <= 2 else "C" if s <= 10 else "D" if s <= 18 else "E"


def close(read, true) -> bool | None:
    if true is None or (isinstance(true, float) and np.isnan(true)):
        return None
    if read is None:
        return float(true) == 0.0  # not printed on the label, stored as 0 in Open Food Facts: not a misread
    return abs(float(read) - float(true)) <= max(0.15, 0.05 * abs(float(true)))


def within_one(a, b) -> bool:
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    return abs(GRADES.index(a) - GRADES.index(b)) <= 1


def main() -> None:
    env.load_env()
    with CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]
    gt = pd.read_csv(EVAL / "ground_truth.csv", dtype={"code": str}).set_index("file")

    rows, runs = [], {}
    for i, case in enumerate(cases, 1):
        print(f"  {i}/{len(cases)}", end="\r", flush=True)
        started = time.perf_counter()
        result = pipeline.run(case["input"])
        runs[case["input"]] = result
        o = result["outputs"]
        pred = (o.get("nutriscore") or {}).get("grade")
        rows.append({
            "id": case["id"], "kind": case["kind"].strip().lower(), "expected": case["expected"],
            "predicted": pred, "status": o.get("status"), "review": result["review"],
            "correct": is_correct(case, result),
            "baseline_guess": case["baseline"].split()[1] if case["baseline"].startswith("guesses") else None,
            "formula_on_label": formula_grade(o["vision"]) if o.get("nutriscore") else None,
            "latency_s": round(time.perf_counter() - started, 3),
            "tokens": result["tokens"], "cost_eur": result["cost_eur"], "outputs": json.dumps(o, ensure_ascii=False),
        })
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS, index=False)
    print(f"Wrote {RESULTS.relative_to(ROOT)} ({len(results)} cases).\n")

    summary = {}
    by_kind = results.groupby("kind").agg(cases=("id", "count"), sent_to_review=("review", "mean"), correct=("correct", "mean"))
    print("End to end, by kind\n" + by_kind.round(3).to_string())
    summary["by_kind"] = by_kind.round(3).reset_index().to_dict("records")

    # --- end to end vs baselines, on the cases that have a true grade -----------------
    graded = results[results["kind"].isin(["normal", "hard"])].copy()
    e2e = {
        "cases": len(graded),
        "product_accuracy": float((graded["predicted"] == graded["expected"]).mean()),
        "product_within_one": float(np.mean([within_one(p, e) for p, e in zip(graded["predicted"], graded["expected"])])),
        "baseline_guess_accuracy": float((graded["baseline_guess"] == graded["expected"]).mean()),
        "baseline_guess_within_one": float(np.mean([within_one(p, e) for p, e in zip(graded["baseline_guess"], graded["expected"])])),
        "formula_on_label_accuracy": float((graded["formula_on_label"] == graded["expected"]).mean()),
        "formula_on_label_within_one": float(np.mean([within_one(p, e) for p, e in zip(graded["formula_on_label"], graded["expected"])])),
    }
    all_cases = {"all_cases_correct": float(results["correct"].mean()), "n": len(results)}
    summary["end_to_end"] = e2e | all_cases
    print("\nNutri-Score on normal + hard cases (n=%d)" % e2e["cases"])
    print(f"  product (photo -> Gemini -> model): {e2e['product_accuracy']:.0%} exact, {e2e['product_within_one']:.0%} within one letter")
    print(f"  baseline, customer guesses typical grade of the type: {e2e['baseline_guess_accuracy']:.0%} exact, {e2e['baseline_guess_within_one']:.0%} within one")
    print(f"  baseline, official formula on label data only: {e2e['formula_on_label_accuracy']:.0%} exact, {e2e['formula_on_label_within_one']:.0%} within one")
    print(f"  all {len(results)} cases correct (incl. review and out of scope): {all_cases['all_cases_correct']:.0%}")

    # --- component 1: vision, on every eval photo with a readable table ---------------
    files = [r["input"] for r in cases if r["kind"] in ("normal", "hard")]
    with (EVAL / "reference.csv").open(encoding="utf-8") as f:
        files += [r["input"] for r in csv.DictReader(f)]
    comp_rows, per_nutrient = [], {n: [] for n in NUTRIENTS}
    group_ok = []
    model_true, model_read, truth = [], [], []
    for file in files:
        res = runs.get(file) or pipeline.run(file)
        label, t = res["outputs"]["vision"], gt.loc[file]
        oks = {n: close(label.get(n), None if pd.isna(t[n]) else t[n]) for n in NUTRIENTS}
        for n, ok in oks.items():
            if ok is not None:
                per_nutrient[n].append(ok)
        group_ok.append(nutriscore.GROUP_OF.get(label["category"], "other") == t["group"])
        true_label = {n: (None if pd.isna(t[n]) else float(t[n])) for n in NUTRIENTS} | {"category": {v: k for k, v in nutriscore.GROUP_OF.items()}.get(t["group"], "other_food")}
        model_true.append(nutriscore.predict(true_label)["grade"])
        model_read.append(res["outputs"]["nutriscore"]["grade"] if res["outputs"].get("nutriscore") else None)
        truth.append(t["grade"])
        comp_rows.append({"file": file, **{f"ok_{n}": v for n, v in oks.items()}, "type_ok": group_ok[-1],
                          "grade_true": t["grade"], "model_on_true_nutrients": model_true[-1], "model_on_gemini_reading": model_read[-1]})
    pd.DataFrame(comp_rows).to_csv(EVAL / "components.csv", index=False)
    vision = {n: round(float(np.mean(v)), 3) for n, v in per_nutrient.items() if v}
    vision["all_nutrients_of_a_photo_right"] = round(float(np.mean([all(v for k, v in r.items() if k.startswith("ok_") and v is not None) for r in comp_rows])), 3)
    vision["product_type"] = round(float(np.mean(group_ok)), 3)
    vision["photos"] = len(files)
    summary["vision"] = vision
    print(f"\nComponent 1, vision (n={len(files)} photos): share of values read within ±5% of Open Food Facts")
    print("  " + ", ".join(f"{k} {v:.0%}" for k, v in vision.items() if k not in ("photos",)))

    m = pd.read_csv(ROOT / "data" / "model_metrics.csv")
    summary["model_test_split"] = m.to_dict("records")
    hand = {
        "model_on_true_nutrients": float(np.mean([a == b for a, b in zip(model_true, truth)])),
        "model_on_gemini_reading": float(np.mean([a == b for a, b in zip(model_read, truth)])),
        "photos": len(truth),
    }
    summary["handoff"] = hand
    print("\nComponent 2, tabular model, held-out test split (training/03_train.py):")
    print(m.to_string(index=False))
    print(f"  on our {len(truth)} eval products: {hand['model_on_true_nutrients']:.0%} with the true nutrients, "
          f"{hand['model_on_gemini_reading']:.0%} with what Gemini read (cost of the hand-off)")

    # --- component 3: agent + judge ------------------------------------------------
    import judge

    agent_rows = []
    for file in files:
        res = runs.get(file) or pipeline.run(file)
        o = res["outputs"]
        swap, pred = o.get("agent"), o.get("nutriscore")
        if not swap or swap.get("skipped"):
            continue
        v = judge.judge(o["vision"], pred["grade"], swap, pred["group"])
        gain = [GRADES.index(pred["grade"]) - GRADES.index(s["nutriscore"]) for s in swap["suggestions"]]
        agent_rows.append({"file": file, "grade": pred["grade"], "n_suggestions": len(swap["suggestions"]),
                           "valid": swap["valid"], "own_brand": any(s["own_brand"] for s in swap["suggestions"]),
                           "grade_gain": np.mean(gain) if gain else 0, "searches": len(swap["tool_calls"]),
                           "judge": v["verdict"], "judge_reason": v["reason"], "judge_layer": v.get("layer", "llm"),
                           "guardrail_issues": "; ".join(swap.get("guardrail_issues", [])),
                           "original": f"{o['vision'].get('product_name')} ({o['vision'].get('brand')})",
                           "suggested": "; ".join(f"{s['name']} ({s['brand']}) {s['nutriscore']}" for s in swap["suggestions"]),
                           "message": swap["message"]})
    ag = pd.DataFrame(agent_rows)
    ag.to_csv(EVAL / "agent_outputs.csv", index=False)
    agent = {
        "runs": len(ag),
        "with_a_suggestion": float((ag["n_suggestions"] > 0).mean()),
        "guardrail_pass": float(ag["valid"].mean()),
        "own_brand_when_suggesting": float(ag.loc[ag["n_suggestions"] > 0, "own_brand"].mean()),
        "mean_grade_letters_gained": float(ag.loc[ag["n_suggestions"] > 0, "grade_gain"].mean()),
        "mean_searches": float(ag["searches"].mean()),
        "judge_pass": float((ag["judge"] == "pass").mean()),
        "intercepted_by_rules": int((ag["judge_layer"] == "rules").sum()),
    }
    labels_file = EVAL / "human_labels.csv"
    human = pd.read_csv(labels_file) if labels_file.is_file() else pd.DataFrame()
    if not human.empty:
        merged = human.merge(ag.assign(id=ag["file"].map(lambda f: Path(f).stem)), on="id")
        agree = (merged["label"].str.lower() == merged["judge"]).mean()
        tp = ((merged["label"] == "pass") & (merged["judge"] == "pass")).sum()
        agent |= {"judge_vs_our_labels_n": len(merged), "judge_agreement": float(agree),
                  "our_labels_pass": float((merged["label"] == "pass").mean()),
                  "judge_precision_on_pass": float(tp / max((merged["judge"] == "pass").sum(), 1))}
    summary["agent"] = agent
    print(f"\nComponent 3, agent (n={len(ag)} runs that searched): " + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in agent.items()))

    # --- cost and latency ------------------------------------------------------------
    lat_file = EVAL / "latency.csv"
    lat = pd.read_csv(lat_file) if lat_file.is_file() else pd.DataFrame()
    cost = {
        "mean_tokens": float(results["tokens"].mean()),
        "mean_cost_eur": float(results["cost_eur"].mean()),
        "cost_per_1000_requests_eur": float(results["cost_eur"].mean() * 1000),
    }
    if not lat.empty:
        cost |= {"latency_median_s": float(lat["latency_s"].median()), "latency_p90_s": float(lat["latency_s"].quantile(0.9)),
                 "latency_vision_median_s": float(lat["vision_s"].median()), "latency_agent_median_s": float(lat["agent_s"].median()),
                 "latency_runs": len(lat)}
    summary["cost"] = cost
    print("\nCost and latency: " + ", ".join(f"{k} {v:.4g}" for k, v in cost.items()))
    (EVAL / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print("\nWrote eval/summary.json, eval/components.csv, eval/agent_outputs.csv")


if __name__ == "__main__":
    main()
