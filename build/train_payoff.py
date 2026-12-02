"""Train the visitor-payoff model (payoff.py) on visitors per exhibition.

Rows: exhibitions the Prado counts (Jerónimos rooms) whose run fell mostly outside the
COVID capacity limits, with a published visitor figure (the Prado's annual reports;
interim figures scaled to the full run). Inferred figures (2026 shows) are not used for
training: they come from the attendance model, not from counts. Target: log capture
rate = log(visitors / museum traffic during the run).

Model (payoff.py): linear base on room + log run length, plus a content adjustment:
SHRINK × distance-weighted mean residual of the K most similar past shows (school,
genre and period mix). Everything is scored leave-one-out on the published rows:

  constant                      one capture rate for every show
  base                          room + run length
  base_plus_similar_shows       the chosen model
  ridge_all_features            the full candidate set (school, genre, period, star power)
  base_plus_star_power_nonneg   non-negative weight on the best-known artist's reach

    uv run python build/train_payoff.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import payoff  # noqa: E402
import visitors  # noqa: E402

D = ROOT / "data" / "exhibitions"


def record_features(e: dict, fame: dict) -> dict:
    ex = visitors.exposure(e.get("start_date"), e.get("end_date") or e.get("planned_end_date"))
    fmt = "major" if e.get("format") == "major" else "medium"
    return payoff.features(schools=e.get("schools") or [], genres=[g.lower() for g in (e.get("genres") or [])],
                           years=[e.get("period_start_year"), e.get("period_end_year")], fmt=fmt,
                           open_days=90 if pd.isna(ex["open_days"]) else int(ex["open_days"]),
                           artist_fame=[fame.get(a) for a in (e.get("main_artists") or [])])


def fit(F: pd.DataFrame, y: np.ndarray, rows: np.ndarray) -> dict:
    """Base regression + similarity table on the given rows (the runtime model pieces)."""
    A = F[payoff.BASE].to_numpy()
    lr = LinearRegression().fit(A[rows], y[rows])
    fill = F.loc[rows, payoff.CONTENT].median().fillna(0)
    Z = F[payoff.CONTENT].fillna(fill).to_numpy()
    mu, sd = Z[rows].mean(0), Z[rows].std(0) + 1e-9
    return {"base_intercept": float(lr.intercept_), "base_coef": dict(zip(payoff.BASE, map(float, lr.coef_))),
            "content_fill": fill.to_dict(), "content_mu": mu, "content_sd": sd,
            "train_Z": (Z[rows] - mu) / sd, "train_resid": y[rows] - lr.predict(A[rows])}


def loo_scores(F: pd.DataFrame, y: np.ndarray, rows: np.ndarray, v: pd.DataFrame) -> tuple[dict, float]:
    idx = np.flatnonzero(rows)
    yi = y[idx]
    names = ["constant", "base", "base_plus_similar_shows", "ridge_all_features", "base_plus_star_power_nonneg"]
    preds = {k: [] for k in names}
    cand = payoff.BASE + payoff.CONTENT + ["fame_max"]
    Xc = F[cand].fillna(F[cand].median()).to_numpy()
    Xs = F[payoff.BASE + ["fame_max"]].fillna(F["fame_max"].median()).to_numpy()
    for i in idx:
        tr = rows.copy()
        tr[i] = False
        preds["constant"].append(y[tr].mean())
        m = fit(F, y, tr) | {"train_ids": v["id"].to_numpy()[tr], "train_titles": v["id"].to_numpy()[tr],
                             "train_visitors": v["visitors"].to_numpy()[tr]}
        preds["base"].append(m["base_intercept"] + sum(m["base_coef"][c] * F.at[i, c] for c in payoff.BASE))
        preds["base_plus_similar_shows"].append(payoff.log_capture(F.iloc[i].to_dict(), m)[0])
        r = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3.5, 40))).fit(Xc[tr], y[tr])
        preds["ridge_all_features"].append(r.predict(Xc[i:i + 1])[0])
        mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-9
        rp = Ridge(alpha=1.0, positive=True).fit((Xs[tr] - mu) / sd, y[tr])
        preds["base_plus_star_power_nonneg"].append(rp.predict((Xs[i:i + 1] - mu) / sd)[0])
    out = {}
    for k, p in preds.items():
        e = np.asarray(p) - yi
        out[k] = {"mean_abs_log_error": round(float(np.mean(np.abs(e))), 3),
                  "typical_factor_off": round(float(np.exp(np.mean(np.abs(e)))), 2),
                  "spearman": None if k == "constant" else round(float(spearmanr(p, yi).statistic), 3)}
    sd_chosen = float(np.std(np.asarray(preds["base_plus_similar_shows"]) - yi, ddof=1))
    return out, sd_chosen


def main():
    recs = {e["id"]: e for e in json.loads((D / "exhibitions.json").read_text())["exhibitions"]}
    v = pd.read_csv(D / "visitors_per_exhibition.csv")
    v = v[v["counted"] & (v["visitors"] > 0) & (v["traffic"] > 0)].reset_index(drop=True)
    covid = pd.Series([visitors.exposure(s, e)["covid_share"] for s, e in zip(v["start_date"], v["end_date"])])
    v = v[(covid.fillna(0) < 0.5).to_numpy()].reset_index(drop=True)
    fame = pd.read_csv(D / "artist_fame.csv").set_index("name")["sitelinks"].to_dict()

    F = pd.DataFrame([record_features(recs[i], fame) for i in v["id"]])
    y = np.log(v["capture_rate"].to_numpy())
    rows = v["visitors_basis"].str.startswith("published").to_numpy()

    scores, loo_sd = loo_scores(F, y, rows, v)
    print(pd.DataFrame(scores).T.to_string())

    m = fit(F, y, rows)
    sl = pd.read_csv(D / "wikidata_sitelinks.csv").set_index("qid")["sitelinks"].to_dict()
    cat = pd.read_csv(D / "catalogue_wikidata.csv")
    medium = (v["format"] == "medium").to_numpy() & rows
    titles = np.array([recs[i].get("title_es") or recs[i].get("title_en") or i for i in v["id"]])
    joblib.dump(m | {
        "loo_sd": loo_sd, "train_logc": y[rows].tolist(),
        "train_ids": v["id"].to_numpy()[rows].tolist(), "train_titles": titles[rows].tolist(),
        "train_visitors": v["visitors"].to_numpy()[rows],
        "cabinet_logc_q10_q90": (float(np.percentile(y[medium], 10)), float(np.percentile(y[medium], 90))),
        "traffic_by_days": {d: visitors.projected_traffic(d) for d in (30, 60, 90, 120, 180)},
        "fame_by_qid": {q: int(n) for q, n in sl.items()},
        "work_fame_by_qid": cat.set_index("qid")["n_wikipedia_articles"].fillna(0).astype(int).to_dict(),
    }, ROOT / "assets" / "payoff.joblib", compress=3)
    (ROOT / "eval" / "payoff_model_eval.json").write_text(json.dumps({
        "chosen": "base_plus_similar_shows", "k": payoff.K, "shrink": payoff.SHRINK,
        "rows": "counted (Jerónimos) shows, published figures, run mostly outside COVID limits",
        "n": int(rows.sum()), "leave_one_out_on_log_capture": scores, "loo_sd": round(loo_sd, 3),
        "base_coef": m["base_coef"], "base_intercept": m["base_intercept"],
        "residual_vs_base_by_show": dict(zip(v["id"][rows], np.round(m["train_resid"], 3).tolist())),
    }, indent=1, ensure_ascii=False))
    print("saved; LOO sd", round(loo_sd, 3))


if __name__ == "__main__":
    main()
