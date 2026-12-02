"""
What the curator's visitor weight changes, and what the idea mode proposes.

    uv run python build/eval_curator.py

For every painting case in eval/cases.csv (normal + hard), run the pipeline once (not
logged; Gemini answers come from eval/gemini_cache.json) and rebuild the 6-work
exhibition at each λ the website offers. For each λ: mean coherence, mean expected
visitors and their change against the λ = 0 (curatorial-only) room, how many works the
visitor term swapped in, and how many works are "discoveries" (no Wikipedia article).
Then the website's eight example ideas at λ = 0.2 and λ = 0. Last, what the variety term
does: the same rooms at λ = 0.2 with and without it (genres per room, single-genre rooms,
coherence, works changed).

Writes eval/curator_eval.json. There is no ground truth for "a good room", so this
measures behaviour (the trade-off the slider makes), not quality.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import curator  # noqa: E402
import env  # noqa: E402
import pipeline  # noqa: E402
import tabular  # noqa: E402

LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
K = 6
IDEAS = [
    ("The penitent Magdalene", {"subject": "Magdalene"}),
    ("Spanish still lifes", {"school": "Spanish", "genre": "Still life"}),
    ("Saints and skulls", {"genre": "Religious", "motif": "skull"}),
    ("Goya's portraits", {"artist": "Francisco de Goya", "genre": "Portrait"}),
    ("Flemish landscapes", {"school": "Flemish", "genre": "Landscape"}),
    ("Music in painting", {"motif": "musical_instrument"}),
    ("Dogs", {"subject": "dog"}),
    ("Court portraits, 1600s", {"genre": "Portrait", "motif": "order_insignia", "year_from": 1600, "year_to": 1699}),
]


def discoveries(c: dict) -> int:
    return sum(w["role"].startswith("discovery") for w in c["works"])


def main() -> None:
    env.load_env()
    with (ROOT / "eval" / "cases.csv").open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if r["kind"] in ("normal", "hard")]
    per = {lam: [] for lam in LAMBDAS}
    col = tabular.load()["col"].set_index("key")
    var = {"with": [], "without": []}
    for i, r in enumerate(cases, 1):
        print(f"  {i}/{len(cases)}", end="\r", flush=True)
        c = (pipeline.run(str(ROOT / r["input"]))["outputs"].get("component_c") or {})
        if not c.get("collection"):
            continue
        for lam in LAMBDAS:
            x = pipeline.rebuild_collection(c["query_id"], lam, K)
            per[lam].append({"coherence": x["coherence"], "visitors": x["payoff"]["visitors"],
                             "swapped": len(x["changed_by_payoff"]), "discoveries": discoveries(x)})
        for name, beta in (("with", curator.VARIETY_WEIGHT), ("without", 0.0)):
            keep, curator.VARIETY_WEIGHT = curator.VARIETY_WEIGHT, beta
            x = pipeline.rebuild_collection(c["query_id"], 0.2, K)
            curator.VARIETY_WEIGHT = keep
            keys = [w["key"] for w in x["works"]]
            rows = col.loc[keys].reset_index()
            genres = rows["genre"].dropna().nunique()
            var[name].append({"keys": keys, "coherence": x["coherence"], "genres": genres,
                              "variety": curator.variety(range(len(keys)), curator._variety_codes(rows, curator.VARIETY_COLS)),
                              "schools": rows["school"].dropna().nunique(), "periods": rows["period"].dropna().nunique()})
    base = np.array([p["visitors"] for p in per[0.0]], dtype=float)
    by_lambda = []
    for lam in LAMBDAS:
        rows = per[lam]
        v = np.array([p["visitors"] for p in rows], dtype=float)
        sw = np.array([p["swapped"] for p in rows])
        by_lambda.append({
            "lambda": lam, "rooms": len(rows),
            "mean_coherence": round(float(np.mean([p["coherence"] for p in rows])), 3),
            "mean_visitors": int(round(v.mean(), -2)),
            "visitors_vs_lambda0_pct": round(float(np.mean(v / base - 1) * 100), 1),
            "mean_works_swapped": round(float(sw.mean()), 2),
            "share_rooms_changed": round(float((sw > 0).mean()), 2),
            "mean_discoveries": round(float(np.mean([p["discoveries"] for p in rows])), 2)})
    data = tabular.load()
    ideas = []
    for name, brief in IDEAS:
        c = curator.build_from_brief(brief, data, lam=0.2, k=K)
        c0 = curator.build_from_brief(brief, data, lam=0.0, k=K)
        ideas.append({"idea": name, "brief": c["brief"], "matches": c["matches"], "coherence": c["coherence"],
                      "visitors": c["payoff"]["visitors"], "lo80": c["payoff"]["lo80"], "hi80": c["payoff"]["hi80"],
                      "visitors_lambda0": c0["payoff"]["visitors"], "swapped": len(c["changed_by_payoff"]),
                      "discoveries": discoveries(c), "artists": len({w["creator"] for w in c["works"]})})
    def summ(rows):
        return {"mean_coherence": round(float(np.mean([p["coherence"] for p in rows])), 3),
                "mean_variety": round(float(np.mean([p["variety"] for p in rows])), 3),
                "genres_per_room": round(float(np.mean([p["genres"] for p in rows])), 2),
                "single_genre_rooms": round(float(np.mean([p["genres"] <= 1 for p in rows])), 2),
                "schools_per_room": round(float(np.mean([p["schools"] for p in rows])), 2),
                "periods_per_room": round(float(np.mean([p["periods"] for p in rows])), 2)}
    variety = {"lambda": 0.2, "variety_weight": curator.VARIETY_WEIGHT, "columns": list(curator.VARIETY_COLS),
               "without": summ(var["without"]), "with": summ(var["with"]),
               "mean_works_changed": round(float(np.mean([len(set(a["keys"]) - set(b["keys"]))
                                                          for a, b in zip(var["with"], var["without"])])), 2)}
    out = ROOT / "eval" / "curator_eval.json"
    out.write_text(json.dumps({"k": K, "cases": "eval/cases.csv normal + hard", "by_lambda": by_lambda,
                               "ideas_lambda_0.2": ideas, "variety_term": variety}, ensure_ascii=False, indent=1))
    print(f"\nWrote {out.relative_to(ROOT)}")
    for b in by_lambda:
        print(b)
    for x in ideas:
        print(x)
    print(variety)


if __name__ == "__main__":
    main()
