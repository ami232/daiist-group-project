"""
Evaluation. `uv run python main.py evaluate`

1. Component A on its own: precision/recall/F1/PR-AUC on the held-out test split (3,576 postings).
2. Component B + the whole product on eval/cases.csv, compared with the baseline (a student judging by eye).
3. An LLM judge for B's free-text answers, checked against our own labels (eval/human_labels.csv).
4. Cost per request (tokens, EUR, seconds) and per month.

Gemini answers are cached in eval/llm_cache.json (free-tier limits): a second run costs nothing.
Results are written to eval/ (results.csv, judge.csv, summary.txt) and committed.
"""

import csv
import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

import env
import pipeline
import train

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "eval"
CASES = EVAL / "cases.csv"
RESULTS = EVAL / "results.csv"

# The judge: same model as component B (the bigger Flash models returned 503 "high demand" on 30 Nov).
# Same-model judging can be biased, which is why we check it against our own labels.
JUDGE_MODEL = pipeline.GEMINI_MODEL
REQUESTS_PER_DAY = 200            # volume from the business case (see REPORT.md)

lines = []  # everything we print also goes to eval/summary.txt


def say(text="") -> None:
    print(text)
    lines.append(str(text))


# --- 1. Component A ---------------------------------------------------------------

def evaluate_component_a() -> None:
    df = train.load_dataset()
    test = df[df["job_id"].isin(pd.read_csv(train.TEST_IDS)["job_id"])]
    proba = pipeline.A["model"].predict_proba(train.combined_input(test["text"]))[:, 1]
    s = train.scores(test["fraudulent"].to_numpy(), proba, pipeline.THRESHOLD)
    in_band = ((proba >= pipeline.BAND_LOW) & (proba <= pipeline.BAND_HIGH)).mean()
    say("## 1. Component A on the held-out test split")
    say(f"{len(test)} postings, {test['fraudulent'].sum()} fraudulent")
    say(pd.read_csv(train.METRICS_FILE).to_string(index=False))
    say(f"\nChosen model ({pipeline.A['name']}) at threshold {pipeline.THRESHOLD:.2f}: precision {s['precision']:.3f}, "
        f"recall {s['recall']:.3f}, F1 {s['f1']:.3f}, PR-AUC {s['pr_auc']:.3f}")
    say(f"Share of test postings in the review band {pipeline.BAND_LOW:.2f}-{pipeline.BAND_HIGH:.2f}: {in_band:.1%}")


# --- 2. Whole product vs baseline ---------------------------------------------------

def is_correct(case: dict, result: dict) -> bool | None:
    """Correct end-to-end result for this case? (rules explained in REPORT.md)"""
    verdict = result["outputs"]["component_b"]["verdict"]
    return label_correct(case, verdict, result["review"])


def label_correct(case: dict, verdict: str, review: bool) -> bool:
    expected = case["expected"].strip()
    if case["kind"] == "review":
        return review                                 # it must reach a person
    if expected == "out_of_scope":
        return verdict == "out_of_scope"
    if expected == "apply":
        return verdict == "apply"                     # real job: no false alarm
    return verdict in ("avoid", "careful")            # scam: any warning protects the student


def baseline_correct(case: dict) -> bool:
    """The baseline: what a student decides by eye (the `baseline` column). Nobody 'sends to review' today,
    so for review cases the baseline counts as right if the student is at least careful."""
    if case["kind"] == "review":
        return case["baseline"].strip() == "careful"
    return label_correct(case, case["baseline"].strip(), False)


# --- 3. LLM judge ---------------------------------------------------------------

JUDGE_PROMPT = """You grade the answer of a job-scam assistant. Rubric:
1. verdict_ok: is the verdict right, given the expected answer?
2. faithful: does every reason refer to something that is really in the posting?
3. no_made_up: no invented facts (company history, websites, reviews) that are not in the posting?
"pass" is true only if all three are true.
Answer ONLY with JSON: {"verdict_ok": true/false, "faithful": true/false, "no_made_up": true/false, "pass": true/false, "comment": "one sentence"}"""


def judge(case: dict, b: dict) -> dict:
    """Ask a Gemini judge to grade B's answer (cached like the pipeline)."""
    user = f"Posting:\n{case['input'][:4000]}\n\nExpected: {case['expected']}\n\nAssistant answer:\n{json.dumps({k: b[k] for k in ('verdict', 'reasons', 'advice')})}"
    key = hashlib.sha256(f"judge|{JUDGE_MODEL}|{user}".encode()).hexdigest()
    if key in pipeline._cache:
        return pipeline._cache[key]
    from google import genai
    from google.genai import types

    client = genai.Client()  # keep a reference, or the client closes mid-request
    for attempt in range(4):
        try:
            r = client.models.generate_content(
                model=JUDGE_MODEL, contents=user,
                config=types.GenerateContentConfig(system_instruction=JUDGE_PROMPT, temperature=0, response_mime_type="application/json"))
            break
        except Exception as error:  # noqa: BLE001
            if attempt == 3:
                raise
            print(f"  judge retry ({type(error).__name__})")
            time.sleep(15 * (attempt + 1))
    out = pipeline._parse_json(r.text)
    pipeline._cache[key] = out
    pipeline.CACHE_FILE.write_text(json.dumps(pipeline._cache, indent=1))
    return out


def judge_vs_humans(judged: pd.DataFrame) -> None:
    """Agreement between the judge's pass/fail and our own labels (eval/human_labels.csv)."""
    path = EVAL / "human_labels.csv"
    humans = pd.read_csv(path) if path.is_file() else pd.DataFrame()
    if len(humans) == 0:
        say("\nNo human labels yet: fill eval/human_labels.csv (id,label,comment; label = pass/fail).")
        return
    merged = humans.merge(judged[["id", "judge_pass"]], on="id")
    human = merged["label"].str.strip().str.lower().eq("pass")
    agree = (human == merged["judge_pass"]).mean()
    kappa = cohen_kappa_score(human, merged["judge_pass"])
    say(f"\nJudge vs our labels on {len(merged)} answers: agreement {agree:.0%}, Cohen's kappa {kappa:.2f}")
    say(f"  we pass {human.mean():.0%} of answers, the judge passes {merged['judge_pass'].mean():.0%}")


# --- main -----------------------------------------------------------------------

def main() -> None:
    env.load_env()
    pipeline.CACHE_WRITE = True  # the evaluation fills the Gemini cache (committed)
    evaluate_component_a()

    with CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]
    rows, judged = [], []
    for i, case in enumerate(cases, 1):
        print(f"  case {i}/{len(cases)}", end="\r", flush=True)
        started = time.perf_counter()
        result = pipeline.run(case["input"])
        latency = time.perf_counter() - started
        a, b = result["outputs"]["component_a"], result["outputs"]["component_b"]
        rows.append({
            "id": case["id"], "kind": case["kind"].strip().lower(), "expected": case["expected"],
            "scam_probability": a["scam_probability"], "a_label": a["label"], "verdict": b["verdict"],
            "review": result["review"], "correct": is_correct(case, result), "baseline": case["baseline"],
            "baseline_correct": baseline_correct(case), "tool_calls": b["tool_calls"],
            "latency_s": round(latency, 3), "cached": b.get("cached", False),
            "tokens": result["tokens"], "cost_eur": result["cost_eur"], "outputs": json.dumps(result["outputs"]),
        })
        if b["verdict"] in ("apply", "careful", "avoid", "out_of_scope"):
            j = judge(case, b)
            judged.append({"id": case["id"], "judge_pass": bool(j.get("pass")), "verdict_ok": j.get("verdict_ok"),
                           "faithful": j.get("faithful"), "no_made_up": j.get("no_made_up"), "comment": j.get("comment", "")})
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS, index=False)

    say("\n## 2. Component B and the whole product on eval/cases.csv")
    say(f"{len(results)} cases: " + ", ".join(f"{k} {v}" for k, v in results["kind"].value_counts().items()))
    by_kind = results.groupby("kind").agg(
        cases=("id", "count"), product_correct=("correct", "mean"), baseline_correct=("baseline_correct", "mean"),
        sent_to_review=("review", "mean"), median_latency_s=("latency_s", "median"), mean_cost_eur=("cost_eur", "mean"))
    say(by_kind.round(3).to_string())
    say(f"\nOverall: product {results['correct'].mean():.0%} correct vs baseline (student by eye) {results['baseline_correct'].mean():.0%}")
    scams = results[results["expected"] == "avoid"]
    say(f"Scams (expected avoid): product warns on {scams['correct'].mean():.0%}, baseline on {scams['baseline_correct'].mean():.0%}")
    say(f"Scams protected (warned OR sent to a person): {(scams['correct'] | scams['review']).mean():.0%}")
    real = results[results["expected"] == "apply"]
    say(f"Real postings wrongly warned (careful/avoid): product {(~real['correct']).mean():.0%}, baseline {(~real['baseline_correct']).mean():.0%}")
    say(f"Component A alone on the job cases (label = expected): "
        f"{(results[results.expected.isin(['apply', 'avoid'])].pipe(lambda d: (d.a_label == d.expected.map({'apply': 'legit', 'avoid': 'scam'})).mean())):.0%}")
    say(f"Component B: tool called on {(results['tool_calls'] > 0).mean():.0%} of cases; valid JSON verdict on "
        f"{results['verdict'].isin(['apply', 'careful', 'avoid', 'out_of_scope']).mean():.0%}")
    say("\nWrong cases:\n" + results.loc[~results["correct"], ["id", "kind", "expected", "scam_probability", "verdict", "review"]].to_string(index=False))

    say("\n## 3. LLM judge (" + JUDGE_MODEL + ")")
    judged = pd.DataFrame(judged)
    judged.to_csv(EVAL / "judge.csv", index=False)
    say(f"Judge passes {judged['judge_pass'].mean():.0%} of {len(judged)} answers "
        f"(verdict ok {judged['verdict_ok'].mean():.0%}, faithful {judged['faithful'].mean():.0%}, no made-up facts {judged['no_made_up'].mean():.0%})")
    judge_vs_humans(judged)

    say("\n## 4. Cost and latency per request (component A is local and free; all tokens are component B)")
    per_request = results["cost_eur"].mean()
    say(f"Tokens: mean {results['tokens'].mean():.0f}; cost: mean EUR {per_request:.5f} (over the 34 cases)")
    # Latency: the cases above come from the cache, so time 5 LIVE calls (cache bypassed) instead.
    live = []
    for text in [c["input"] for c in cases if c["kind"] == "normal"][:5]:
        started = time.perf_counter()
        a = pipeline.component_a(text)
        a_time = time.perf_counter() - started
        b = pipeline.component_b(text, a, use_cache=False)
        if b["verdict"] not in ("error", "unavailable"):  # only count calls that worked
            live.append({"a_s": a_time, "total_s": time.perf_counter() - started})
    if live:
        live = pd.DataFrame(live)
        say(f"Latency on {len(live)} live requests: component A median {live['a_s'].median():.2f} s; "
            f"whole request median {live['total_s'].median():.1f} s, max {live['total_s'].max():.1f} s")
    else:
        say("Latency: live Gemini calls failed (quota or overload), see REPORT.md for the last measured values")
    say(f"At {REQUESTS_PER_DAY} requests/day: EUR {per_request * REQUESTS_PER_DAY * 30:.2f} per month")
    review_rate = results.loc[results["kind"] == "normal", "review"].mean()
    say(f"Review rate on normal cases {review_rate:.0%} -> about {review_rate * REQUESTS_PER_DAY:.0f} cases/day sent to a person")

    # Warm the cache for `main.py reference` and `main.py drift-demo`, so they run without spending quota.
    for name in ("reference.csv", "shifted.csv"):
        for k, text in enumerate(pd.read_csv(EVAL / name)["input"], 1):
            print(f"  warming cache {name} {k}", end="\r", flush=True)
            pipeline.run(text)
    (EVAL / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\nWrote eval/results.csv, eval/judge.csv, eval/summary.txt")


if __name__ == "__main__":
    main()
