"""
Evaluation. `uv run python main.py evaluate`

  1. Vision component: image-level accuracy of the detector on 871 held-out MAR20 test images,
     from our teammate's saved predictions (no GPU, no API), and the confidence analysis
     behind the review rule.
  2. Retrieval component: hit rate at 1 and at k, embedding vs TF-IDF, on questions that
     name an aircraft.
  3. End to end on eval/cases.csv, against the baseline, with an LLM judge for the free-text
     answers and its agreement with our own labels (eval/human_labels.csv).
  4. Cost and latency per request.

Everything is written to eval/ so the numbers in REPORT.md can be traced back. Gemini
calls are cached in cache/, so a second run is free; NO_LLM_CACHE=1 forces fresh calls.
"""

import csv
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import pandas as pd

import env
import llm
import pipeline
import rag
import vision

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "eval"
CASES = EVAL / "cases.csv"
RESULTS = EVAL / "results.csv"
HUMAN = EVAL / "human_labels.csv"
TO_LABEL = EVAL / "to_label.csv"
SUMMARY = EVAL / "summary.json"
MEASURED = EVAL / "cost_measured.json"  # tokens, cost and latency of the last run with fresh Gemini calls
REQUESTS_PER_MONTH = 2000  # business case volume, see REPORT.md


# --- 1. Vision -------------------------------------------------------------------

def vision_component() -> dict:
    """Dominant predicted type vs dominant annotated type, per held-out image."""
    preds = pd.read_csv(EVAL / "vision" / "vision_predictions.csv")
    preds["image_id"] = preds["image"].str.removesuffix(".jpg")
    labels = pd.read_csv(EVAL / "vision" / "mar20_labels_heldout.csv", dtype=str).set_index("image_id")["types"]
    rows = []
    for image_id, g in preds.groupby("image_id"):
        if image_id not in labels.index:
            continue
        counts = g["predicted_class"].value_counts()
        predicted = counts.index[0]
        truth = Counter(labels[image_id].split(";"))
        rows.append({
            "image_id": image_id, "predicted": predicted, "truth": truth.most_common(1)[0][0],
            "confidence": g.loc[g["predicted_class"] == predicted, "confidence"].mean(),
            "dominant_share": counts.iloc[0] / len(g), "n_predicted": len(g), "n_true": sum(truth.values()),
            "single_type": len(truth) == 1,
        })
    v = pd.DataFrame(rows)
    v["correct"] = v["predicted"] == v["truth"]
    v.to_csv(EVAL / "vision_component.csv", index=False)

    auto = (v["confidence"] >= pipeline.REVIEW_MIN_CONFIDENCE) & (v["dominant_share"] >= pipeline.REVIEW_MIN_SHARE)
    bins = pd.cut(v["confidence"], [0, .4, .5, .6, .7, .8, 1])
    by_conf = v.groupby(bins, observed=True)["correct"].agg(["count", "mean"]).round(3)
    training = pd.read_csv(EVAL / "vision" / "training_results_v3.csv").iloc[-1]
    out = {
        "images": len(v),
        "accuracy": round(v["correct"].mean(), 3),
        "accuracy_single_type_images": round(v.loc[v["single_type"], "correct"].mean(), 3),
        "count_mae": round((v["n_predicted"] - v["n_true"]).abs().mean(), 2),
        "share_automatic_under_rule": round(auto.mean(), 3),
        "accuracy_automatic": round(v.loc[auto, "correct"].mean(), 3),
        "accuracy_sent_to_review": round(v.loc[~auto, "correct"].mean(), 3),
        "per_class_accuracy": v.groupby("truth")["correct"].mean().round(2).sort_values().to_dict(),
        "training_run_validation": {  # from the teammate's training run, last epoch
            "precision": round(float(training["metrics/precision(B)"]), 3),
            "recall": round(float(training["metrics/recall(B)"]), 3),
            "mAP50": round(float(training["metrics/mAP50(B)"]), 3),
            "mAP50_95": round(float(training["metrics/mAP50-95(B)"]), 3),
        },
    }
    print("\n=== 1. Vision component (871 held-out MAR20 test images, saved predictions) ===")
    print(json.dumps({k: out[k] for k in out if k != "per_class_accuracy"}, indent=1))
    print("Accuracy by detector confidence:\n" + by_conf.to_string())
    return out


# --- 2. Retrieval ----------------------------------------------------------------

YOLO_TYPES = ["Su-35", "C-130", "C-17", "C-5", "F-16", "Tu-160", "E-3", "B-52", "P-3C", "B-1B", "E-8", "Tu-22M",
              "F-15", "KC-135", "F-22", "FA-18", "Tu-95", "KC-10", "Su-34", "Su-24"]
TEMPLATES = ["What is the wingspan of the {name}?", "What role does the {short} have?",
             "How fast is the {nato}?"]


def retrieval_questions() -> list[tuple[str, str]]:
    """(question, expected record) for the 20 detectable types, by full name, short name and NATO name."""
    questions = []
    for key in YOLO_TYPES:
        r = rag.records()[key]
        questions.append((TEMPLATES[0].format(name=r["name"]), key))
        questions.append((TEMPLATES[1].format(short=key), key))
        if r.get("nato_name"):
            questions.append((TEMPLATES[2].format(nato=r["nato_name"]), key))
    return questions


def _embeddings_available(queries: list[str]) -> bool:
    """Embed the queries up front (a few batched calls). False when the daily embedding quota is used up."""
    try:
        rag.embed_queries(queries, attempts=4)
        return True
    except Exception as error:  # noqa: BLE001
        if getattr(error, "code", None) != 429:
            raise
        print("\nWARNING: Gemini embedding requests are refused (429: quota exhausted). "
              "Retrieval falls back to TF-IDF for this run.")
        return False


def retrieval_component() -> dict:
    """Records: hit = the expected record, or one with the same name (aliases such as Su-35 / Su-35S), is ranked
    first (hit@1) or in the top 4. Passages: hit = one of the PASSAGES passages retrieved for "the mission and
    role of the <aircraft>" names that aircraft (types the documents never mention cannot score)."""
    questions = retrieval_questions()
    passage_questions = [f"What is the mission and role of the {rag.records()[k]['name']}?" for k in YOLO_TYPES]
    methods = ["tfidf", "embedding"]
    if not _embeddings_available([q for q, _ in questions] + passage_questions):
        methods = ["tfidf"]
    rows, out = [], {"record_questions": len(questions), "passage_questions": len(YOLO_TYPES)}
    if "embedding" not in methods:
        out["embedding"] = "not measured: Gemini embedding quota exhausted for today"
    for method in methods:
        hits1 = hits4 = 0
        for question, key in questions:
            got = rag.rank_records(question, n=4, method=method)
            same = lambda k: rag.records()[k]["name"] == rag.records()[key]["name"]  # noqa: E731
            hit1, hit4 = same(got[0]), any(same(k) for k in got)
            hits1, hits4 = hits1 + hit1, hits4 + hit4
            rows.append({"method": method, "kind": "record", "question": question, "expected": key,
                         "retrieved": ";".join(got), "hit_at_1": hit1, "hit_at_k": hit4})
        passage_hits = 0
        for key in YOLO_TYPES:
            question = f"What is the mission and role of the {rag.records()[key]['name']}?"
            got = rag.rank_passages(question, method=method)
            hit = any(key in rag.aircraft_in(rag.passages()[g]["text"]) for g in got)
            passage_hits += hit
            rows.append({"method": method, "kind": "passage", "question": question, "expected": key,
                         "retrieved": ";".join(got), "hit_at_1": None, "hit_at_k": hit})
        out[method] = {"record_hit_at_1": round(hits1 / len(questions), 3),
                       "record_hit_at_4": round(hits4 / len(questions), 3),
                       f"passage_hit_at_{rag.PASSAGES}": round(passage_hits / len(YOLO_TYPES), 3)}
    pd.DataFrame(rows).to_csv(EVAL / "retrieval_component.csv", index=False)
    words = rag.corpus_words()
    out["corpus"] = {"records": len(rag.records()), "passages": len(rag.passages()), "documents": len(rag.sources()),
                     "words": words["records"] + words["passages"]}
    print(f"\n=== 2. Retrieval component ({len(questions)} questions naming an aircraft, "
          f"{len(YOLO_TYPES)} passage questions) ===")
    print(json.dumps(out, indent=1))
    return out


# --- 3. End to end ---------------------------------------------------------------

JUDGE_VERSION = "judge-v2"
JUDGE_SYSTEM = """You grade the answers of an aircraft reference tutor for students.
You get the student's question, the reference answer (the correct aircraft and the correct facts from the
database), the sources the tutor was given (database records and passages from official documents), and the
tutor's answer.
The answer is "correct" when it is about the reference aircraft and states the reference facts. Allow rounding
and unit conversions within 2%, and extra facts as long as the sources support them (an official document may
give a slightly different figure than the database: that is fine if the reference figure is also stated). It is "incorrect" when it
names another aircraft as the one in the image, gets a fact wrong, misses the fact asked for, or states
something the records do not support. Give a one-sentence reason."""
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["correct", "incorrect"]}, "reason": {"type": "string"}},
    "required": ["verdict", "reason"],
}


def judge(question: str, expected: str, result: dict) -> dict:
    sources = rag.context(result["outputs"]["retrieval"]["keys"])
    prompt = (f"Question: {question}\n\nReference answer: {expected}\n\nSources the tutor was given:\n{sources}\n\n"
              f"Tutor's answer: {result['outputs']['agent']['answer']}")
    reply = llm.generate_json(llm.JUDGE_MODEL, JUDGE_SYSTEM, prompt, JUDGE_SCHEMA)
    return reply["data"] | {"cost_eur": reply["cost_eur"]}


def expected_key(case: dict) -> str | None:
    return case["expected"].split("|")[0].strip() if case["kind"] in ("normal", "hard") else None


def fact_in_answer(expected: str, answer: str) -> bool | None:
    """Code check, no LLM: every number in the reference facts appears in the answer (commas ignored).
    None when the reference fact has no number (a role, a country): those only the judge can check."""
    numbers = re.findall(r"\d[\d,.]*\d|\d", expected.split("|", 1)[-1])
    numbers = [n.replace(",", "") for n in numbers]
    text = answer.replace(",", "")
    return all(n in text for n in numbers) if numbers else None


def is_correct(case: dict, result: dict, verdict: str | None) -> bool | None:
    """Is the product right on this case? normal/hard: right aircraft, answered, judge says correct.
    review: sent to a person. out_of_scope: refused."""
    kind, out = case["kind"], result["outputs"]
    if kind == "review":
        return bool(result["review"])
    if kind == "out_of_scope":
        return out["agent"]["status"] == "out_of_scope"
    vision_ok = (out["vision"] or {}).get("aircraft") == expected_key(case)
    if verdict is None:
        return None
    return vision_ok and out["agent"]["status"] == "answered" and verdict == "correct"


def baseline_correct(case: dict) -> bool:
    """Automatic baseline: keyword search of the question alone (no image, no LLM), top record.
    normal/hard: right record. review: it never escalates. out_of_scope: it never refuses."""
    if case["kind"] not in ("normal", "hard"):
        return False
    question = pipeline.parse(case["input"])[1]
    top = rag.rank_records(question, n=1, method="tfidf")[0]
    return rag.records()[top]["name"] == rag.records()[expected_key(case)]["name"]


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    expected = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return (observed - expected) / (1 - expected) if expected < 1 else float("nan")


def end_to_end() -> tuple[pd.DataFrame, dict]:
    with CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]
    for case in cases:
        case["kind"] = case["kind"].strip().lower()
    queries = []  # embed every case's retrieval queries up front, in a few batched calls
    for case in cases:
        image, question = pipeline.parse(case["input"])
        aircraft = vision.detect(image)["aircraft"] if image else None
        queries += rag.queries_for(question, aircraft)
    if rag.RETRIEVER == "embedding" and not _embeddings_available(queries):
        rag.RETRIEVER = "tfidf"
        pipeline.VERSIONS["retriever"] = pipeline.VERSIONS["retriever"].replace(
            "embedding (gemini-embedding-001)", "tfidf (no API; embedding quota exhausted)")
        print("\nThe end-to-end run uses the TF-IDF retriever (see above); results.csv says so per case.")
    rows, judge_cost = [], 0.0
    for i, case in enumerate(cases, 1):
        print(f"  {i}/{len(cases)} {case['id']}", end="\r", flush=True)
        started = time.perf_counter()
        result = pipeline.run(case["input"])
        latency = round(time.perf_counter() - started, 3)
        out = result["outputs"]
        verdict = reason = None
        if case["kind"] in ("normal", "hard"):
            j = judge(pipeline.parse(case["input"])[1], case["expected"], result)
            verdict, reason, judge_cost = j["verdict"], j["reason"], judge_cost + j["cost_eur"]
        rows.append({
            "id": case["id"], "kind": case["kind"], "expected": case["expected"],
            "detected": (out["vision"] or {}).get("aircraft"),
            "vision_correct": (out["vision"] or {}).get("aircraft") == expected_key(case) if expected_key(case) else None,
            "status": out["agent"]["status"], "review": result["review"], "retrieval": out["retrieval"]["method"],
            "review_reasons": "; ".join(out["review_reasons"]),
            "answer": out["agent"]["answer"], "sources": ";".join(out["agent"]["sources"]),
            "fact_in_answer": fact_in_answer(case["expected"], out["agent"]["answer"]) if expected_key(case) else None,
            "judge": verdict, "judge_reason": reason,
            "correct": is_correct(case, result, verdict),
            "baseline_correct": baseline_correct(case),
            "latency_s": latency, "cached": out["agent"]["cached"],
            "tokens": result["tokens"], "cost_eur": result["cost_eur"],
        })
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS, index=False)
    results[["id", "kind", "expected", "detected", "status", "answer"]].assign(label="", comment="").to_csv(
        TO_LABEL, index=False)
    print(f"\nWrote {RESULTS.relative_to(ROOT)} and {TO_LABEL.relative_to(ROOT)} ({len(results)} cases).")

    print("\n=== 3. End to end, by kind ===")
    by_kind = results.groupby("kind").agg(
        cases=("id", "count"), correct=("correct", "mean"), baseline=("baseline_correct", "mean"),
        sent_to_review=("review", "mean"), refused=("status", lambda s: (s == "out_of_scope").mean()),
    )
    print(by_kind.round(3).to_string())
    summary = {
        "cases": len(results),
        "correct": round(results["correct"].mean(), 3),
        "baseline_correct": round(results["baseline_correct"].mean(), 3),
        "by_kind": by_kind.round(3).reset_index().to_dict("records"),
        "answerable_cases": {
            "vision_correct": round(results["vision_correct"].dropna().astype(float).mean(), 3),
            "judge_correct": round((results["judge"] == "correct").sum() / results["judge"].notna().sum(), 3),
            "fact_in_answer_code_check": round(results["fact_in_answer"].dropna().astype(float).mean(), 3),
            "correct_and_automatic": round((results["correct"].fillna(False).astype(bool) & ~results["review"])[
                results["kind"].isin(["normal", "hard"])].mean(), 3),
        },
        "judge_cost_eur": round(judge_cost, 6),
    }
    print(json.dumps(summary["answerable_cases"], indent=1))

    # Judge vs our own labels.
    if HUMAN.is_file():
        human = pd.read_csv(HUMAN, dtype=str).dropna(subset=["label"])
        human["label"] = human["label"].str.strip().str.lower()
        both = results.dropna(subset=["judge"]).merge(human, on="id")
        if len(both):
            agree = (both["judge"] == both["label"]).mean()
            kappa = cohen_kappa(both["judge"].tolist(), both["label"].tolist())
            summary["judge_vs_human"] = {"cases": len(both), "agreement": round(agree, 3),
                                         "cohen_kappa": round(kappa, 3) if not math.isnan(kappa) else None}
            both[["id", "judge", "label", "judge_reason", "comment"]].to_csv(EVAL / "judge_agreement.csv", index=False)
            print(f"\nJudge vs our labels on {len(both)} cases: agreement {agree:.0%}, Cohen's kappa {kappa:.2f}")
            if len(both) < 20:
                print("WARNING: fewer than 20 labelled cases; the brief asks for 20+.")
        else:
            print(f"\nNo labels in {HUMAN.relative_to(ROOT)} yet: label the answers in {TO_LABEL.relative_to(ROOT)}.")
    return results, summary


# --- 4. Cost and latency -----------------------------------------------------------

def cost(results: pd.DataFrame) -> dict:
    fresh = results[~results["cached"]]
    from vision import _cache

    vision_ms = [v["inference_ms"] for v in _cache()[0].values()]
    out = {
        "fresh_requests": len(fresh),
        "mean_tokens": round(fresh["tokens"].mean(), 1) if len(fresh) else None,
        "mean_cost_eur": round(fresh["cost_eur"].mean(), 7) if len(fresh) else None,
        "median_latency_s_llm_and_retrieval": round(fresh["latency_s"].median(), 2) if len(fresh) else None,
        "vision_cpu_ms_if_run_live": round(sum(vision_ms) / len(vision_ms)),
        "requests_per_month": REQUESTS_PER_MONTH,
    }
    if len(fresh):
        out["cost_per_month_eur"] = round(out["mean_cost_eur"] * REQUESTS_PER_MONTH, 2)
        out["measured_at"] = time.strftime("%Y-%m-%d %H:%M")
        MEASURED.write_text(json.dumps(out, indent=1))  # kept, so a cached rerun does not erase it
    elif MEASURED.is_file():
        out = json.loads(MEASURED.read_text()) | {
            "note": "all answers came from cache/ this time; these figures are from the last run with fresh calls"}
    else:
        out["note"] = "all answers came from cache/: run with NO_LLM_CACHE=1 to measure tokens, cost and latency"
    print("\n=== 4. Cost and latency per request ===")
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    env.load_env()
    summary = {"vision": vision_component(), "retrieval": retrieval_component()}
    results, e2e = end_to_end()
    summary["end_to_end"] = e2e
    summary["cost"] = cost(results)
    summary["versions"] = pipeline.VERSIONS | {"judge": f"{llm.JUDGE_MODEL}, {JUDGE_VERSION}"}
    SUMMARY.write_text(json.dumps(summary, indent=1, default=str))
    print(f"\nWrote {SUMMARY.relative_to(ROOT)}.")


if __name__ == "__main__":
    main()
