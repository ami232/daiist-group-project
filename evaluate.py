"""
Evaluation. `uv run python main.py evaluate`

1. Each component on its own:
   A1 embedding   same-artist hit@5 and genre of the nearest neighbour, holdout
                  paintings vs the searchable collection, against chance.
   A2 motifs      Gemini's tags vs Wikidata `depicts` (mapped to the vocabulary),
                  micro precision / recall / F1 on holdout paintings with depicts.
   A3 measures    unit-checked in build (port of MdP code); here only reported.
   B1 classifiers grouped-by-artist CV and holdout accuracy (from training,
                  eval/component_metrics.json) + accuracy on the cases below.
   B3 link model  PR-AUC and hit@5 (from training) + same-artist hit@5 here.
2. The whole product on eval/cases.csv vs the baseline (majority guess, no
   related works, ~45 min of a curator).
3. The review threshold: a sweep over REVIEW_BELOW_CONFIDENCE on the normal
   inputs (reference + normal cases) -> eval/threshold_sweep.csv.
4. Cost per request: tokens, euros and seconds.

No component writes free text, so there is no LLM judge (see REPORT.md).
Writes eval/results.csv, eval/summary.json, eval/motif_eval.csv,
eval/threshold_sweep.csv. Gemini answers are cached in eval/gemini_cache.json,
so a re-run is free and gives the same numbers.
"""

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import env
import pipeline
import tabular
import vision

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "eval" / "cases.csv"
RESULTS = ROOT / "eval" / "results.csv"
MAJORITY = {"school": "Spanish", "period": "1600-1649", "genre": "Religious"}
BASELINE_MINUTES = 45


def parse_expected(text: str) -> dict:
    out = {}
    for part in text.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def period_ok(pred: str, exp: dict) -> bool | None:
    """Period counts as right within +-50 years (one half-century bin)."""
    if "period" not in exp:
        return None
    return tabular._period_gap(pred, exp["period"]) <= 1


def school_ok(ctx: dict, exp: dict) -> bool | None:
    if exp.get("school", "unknown") == "unknown":
        return None
    return ctx["school"]["label"] == exp["school"]


def is_correct(case: dict, result: dict) -> bool | None:
    """Did the product do the right thing with this case?

    out_of_scope -> flagged as not a painting of the collection.
    review       -> sent to a curator.
    normal/hard  -> if handled automatically, school right AND date within +-50 years;
                    if sent to review, that was warranted (the prediction was wrong).
    """
    kind = case["kind"].strip().lower()
    d = result["outputs"]["decision"]
    if kind == "out_of_scope":
        return bool(d["out_of_scope"])
    if kind == "review":
        return bool(result["review"])
    exp = parse_expected(case["expected"])
    ctx = result["outputs"]["component_b"]["context"]
    right = school_ok(ctx, exp) is not False and period_ok(ctx["period"]["label"], exp)
    return right if not result["review"] else not right


def component_a1(data) -> dict:
    """Embedding alone: nearest neighbours of every autograph holdout painting."""
    col, E = data["col"], data["E"]
    hold = col[col["holdout"] & (col["attribution_status"] == "autograph_or_unqualified")]
    hits5, genre1, chance5 = [], [], []
    search_creators = col["creator_qid"].to_numpy()[data["search"]]
    for i in hold.index:
        idx, _ = tabular.candidates(E[i], data, k=5)
        cq = col.at[i, "creator_qid"]
        if (search_creators == cq).any():
            hits5.append(bool((col["creator_qid"].to_numpy()[idx] == cq).any()))
            p = (search_creators == cq).mean()
            chance5.append(1 - (1 - p) ** 5)
        if pd.notna(col.at[i, "genre"]):
            genre1.append(col.at[idx[0], "genre"] == col.at[i, "genre"])
    gshare = col.iloc[data["search"]]["genre"].value_counts(normalize=True)
    return {"n_holdout": int(len(hold)), "same_artist_hit@5": round(float(np.mean(hits5)), 3),
            "same_artist_hit@5_chance": round(float(np.mean(chance5)), 3),
            "nn_same_genre": round(float(np.mean(genre1)), 3),
            "nn_same_genre_chance": round(float((gshare ** 2).sum()), 3)}


def component_a2(index: pd.DataFrame, data) -> tuple[dict, pd.DataFrame]:
    """Gemini motif tags vs Wikidata depicts, on untouched holdout images with depicts."""
    col = data["col"].set_index("key")
    rows = index[index["input"].str.contains(r"/(?:n|ref)\d+\.jpg$")]
    rows = rows[rows["key"].map(col["has_depicts"]).fillna(False).astype(bool)]
    tp = fp = fn = 0
    per = {m: {"tp": 0, "fp": 0, "fn": 0} for m in vision.MOTIF_NAMES}
    n, statuses = 0, []
    for r in rows.itertuples():
        m = vision.motifs(vision.load_image(ROOT / r.input))
        statuses.append(m["status"])
        if m["status"] not in ("ok", "cached"):
            continue
        n += 1
        pred = vision.motif_flags(m["tags"])
        for name in vision.MOTIF_NAMES:
            truth = int(col.at[r.key, f"m_{name}"])
            p = pred[name]
            per[name]["tp"] += p & truth
            per[name]["fp"] += p & (1 - truth)
            per[name]["fn"] += (1 - p) & truth
    vision.save_cache()
    table = pd.DataFrame(per).T
    tp, fp, fn = table["tp"].sum(), table["fp"].sum(), table["fn"].sum()
    table["precision"] = (table["tp"] / (table["tp"] + table["fp"])).round(3)
    table["recall"] = (table["tp"] / (table["tp"] + table["fn"])).round(3)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return ({"n_images": n, "statuses": pd.Series(statuses).value_counts().to_dict(),
             "micro_precision_vs_depicts": round(float(prec), 3), "micro_recall_vs_depicts": round(float(rec), 3),
             "micro_f1": round(float(2 * prec * rec / (prec + rec)), 3) if tp else 0.0,
             "note": "Wikidata depicts is incomplete (absence is not proof), so precision is a lower bound."},
            table.reset_index(names="motif"))


def run_all(inputs: list[str]) -> list[dict]:
    out = []
    for i, inp in enumerate(inputs, 1):
        print(f"  {i}/{len(inputs)}", end="\r", flush=True)
        t = time.perf_counter()
        r = pipeline.run(inp)
        r["latency_s"] = round(time.perf_counter() - t, 3)
        out.append(r)
        if r["outputs"]["component_a"]["motifs"]["status"] == "ok":
            vision.save_cache()          # keep Gemini answers even if the run is interrupted
    return out


def main() -> None:
    env.load_env()
    data = tabular.load()
    with CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]
    index = pd.read_csv(ROOT / "eval/inputs_index.csv")
    creator_of = dict(zip(index["input"], index["key"].map(data["col"].set_index("key")["creator_qid"])))

    print("End to end on eval/cases.csv")
    results = run_all([c["input"] for c in cases])
    rows = []
    for case, r in zip(cases, results):
        exp = parse_expected(case["expected"])
        ctx = r["outputs"]["component_b"]["context"]
        cq = creator_of.get(case["input"])
        related_creators = [data["col"].set_index("key").at[x["key"], "creator_qid"] for x in r["outputs"]["component_b"]["related"]]
        rows.append({
            "id": case["id"], "kind": case["kind"].strip().lower(), "review": r["review"],
            "out_of_scope": r["outputs"]["decision"]["out_of_scope"],
            "correct": is_correct(case, r),
            "school_ok": school_ok(ctx, exp),
            "period_ok": period_ok(ctx["period"]["label"], exp),
            "period_exact_ok": ctx["period"]["label"] == exp.get("period") if "period" in exp else None,
            "genre_ok": ctx["genre"]["label"] == exp.get("genre") if "genre" in exp else None,
            "baseline_school_ok": MAJORITY["school"] == exp.get("school") if exp.get("school", "unknown") != "unknown" else None,
            "baseline_period_ok": period_ok(MAJORITY["period"], exp),
            "baseline_genre_ok": MAJORITY["genre"] == exp.get("genre") if "genre" in exp else None,
            "same_artist_hit@5": (cq in related_creators) if isinstance(cq, str) else None,
            "n_hidden": len(r["outputs"]["component_b"]["hidden_connections"]),
            "confidence": r["outputs"]["decision"]["confidence"], "top_similarity": r["features"]["top_similarity"],
            "latency_s": r["latency_s"], "tokens": r["tokens"], "cost_eur": r["cost_eur"],
            "outputs": json.dumps(r["outputs"], ensure_ascii=False),
        })
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS, index=False)
    print(f"Wrote {RESULTS.relative_to(ROOT)} ({len(res)} cases).\n")

    def rate(s):
        s = s.dropna()
        return round(float(s.astype(float).mean()), 3) if len(s) else None

    by_kind = res.groupby("kind").agg(cases=("id", "count"), sent_to_review=("review", "mean"),
                                      correct=("correct", lambda s: rate(s)),
                                      median_latency_s=("latency_s", "median"), mean_cost_eur=("cost_eur", "mean"))
    print(by_kind.round(3).to_string())
    paint = res[res["kind"].isin(["normal", "hard"])]
    e2e = {
        "cases": int(len(res)),
        "correct_decision_rate": rate(res["correct"]),
        "by_kind": json.loads(by_kind.round(3).to_json(orient="index")),
        "paintings_normal_hard": {
            "school_acc": rate(paint["school_ok"]), "period_pm50y_acc": rate(paint["period_ok"]),
            "period_exact_acc": rate(paint["period_exact_ok"]), "genre_acc": rate(paint["genre_ok"]), "same_artist_hit@5": rate(paint["same_artist_hit@5"]),
            "auto_handled_share": rate(~paint["review"]),
            "auto_handled_school_and_period_acc": rate((paint["school_ok"].fillna(True) & paint["period_ok"])[~paint["review"]]),
        },
        "baseline_normal_hard": {
            "school_acc": rate(paint["baseline_school_ok"]), "period_pm50y_acc": rate(paint["baseline_period_ok"]),
            "genre_acc": rate(paint["baseline_genre_ok"]), "same_artist_hit@5": 0.0,
            "minutes_per_case": BASELINE_MINUTES,
        },
    }

    print("\nThreshold sweep on normal inputs (reference + normal cases)")
    ref_inputs = pd.read_csv(ROOT / "eval/reference.csv")["input"].tolist()
    normal_inputs = [c["input"] for c in cases if c["kind"] == "normal"]
    sweep_inputs = ref_inputs + normal_inputs
    sweep_res = run_all(sweep_inputs)
    col = data["col"].set_index("key")
    key_of = dict(zip(index["input"], index["key"]))
    conf = np.array([r["outputs"]["decision"]["confidence"] for r in sweep_res])
    ok = np.array([r["outputs"]["component_b"]["context"]["school"]["label"] == col.at[key_of[i], "school"]
                   and period_ok(r["outputs"]["component_b"]["context"]["period"]["label"],
                                 {"period": col.at[key_of[i], "period"]})
                   for i, r in zip(sweep_inputs, sweep_res)])
    sweep = []
    for t in np.round(np.arange(0.25, 0.71, 0.05), 2):
        auto = conf >= t
        sweep.append({"threshold": t, "share_to_review": round(float((~auto).mean()), 3),
                      "acc_auto_handled": round(float(ok[auto].mean()), 3) if auto.any() else None,
                      "acc_sent_to_review": round(float(ok[~auto].mean()), 3) if (~auto).any() else None})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(ROOT / "eval/threshold_sweep.csv", index=False)
    print(sweep.to_string(index=False))
    sims = np.array([r["features"]["top_similarity"] for r in sweep_res])
    oos = res[res["kind"] == "out_of_scope"]["top_similarity"]

    print("\nComponent A1 (embedding) on the holdout")
    a1 = component_a1(data)
    print(a1)
    print("\nComponent A2 (Gemini motifs) vs Wikidata depicts")
    a2, motif_table = component_a2(index, data)
    motif_table.to_csv(ROOT / "eval/motif_eval.csv", index=False)
    print(a2)

    lat = pd.Series([r["latency_s"] for r in results + sweep_res])
    tokens = pd.Series([r["tokens"] for r in results + sweep_res])
    cost = pd.Series([r["cost_eur"] for r in results + sweep_res])
    paid = tokens > 0                     # requests that really called Gemini (not cache hits)
    summary = {
        "components": {"A1_embedding": a1, "A2_motifs": a2,
                       "B_tabular_training": json.loads((ROOT / "eval/component_metrics.json").read_text())},
        "end_to_end": e2e,
        "out_of_scope_rule": {"threshold": pipeline.OUT_OF_SCOPE_BELOW_SIMILARITY,
                              "top_similarity_paintings_min": round(float(sims.min()), 3),
                              "top_similarity_paintings_p05": round(float(np.percentile(sims, 5)), 3),
                              "top_similarity_non_paintings_max": round(float(oos.max()), 3)},
        "review_rule": {"threshold": pipeline.REVIEW_BELOW_CONFIDENCE,
                        "sweep": json.loads(sweep.to_json(orient="records"))},
        "cost_per_request": {
            "latency_s_median": round(float(lat.median()), 3), "latency_s_p95": round(float(lat.quantile(0.95)), 3),
            "tokens_mean_uncached": round(float(tokens[paid].mean()), 1) if paid.any() else None,
            "eur_mean_uncached": round(float(cost[paid].mean()), 6) if paid.any() else None,
            "eur_per_1000_requests": round(float(cost[paid].mean()) * 1000, 3) if paid.any() else None,
            "note": "Cached Gemini answers cost 0; first-time numbers are the uncached ones.",
        },
    }
    (ROOT / "eval/summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print("\nEnd to end:", json.dumps(e2e["paintings_normal_hard"]), "\nBaseline:", json.dumps(e2e["baseline_normal_hard"]))
    print("Cost:", summary["cost_per_request"])
    print("Wrote eval/summary.json")


if __name__ == "__main__":
    main()
