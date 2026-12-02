"""Infer visitors per exhibition from monthly museum attendance, and choose the method.

No ticket type corresponds to temporary exhibitions (the general ticket includes them),
so visitors per exhibition must be inferred. Ground truth: the exhibitions whose visitor
figure was published (closing-day press, the Prado's yearly attendance release). Every
method is scored leave-one-out on those, on the same scale: log of the CAPTURE RATE,

    capture_e = visitors_e / museum visitors on the days the exhibition was open.

Methods compared
  M0  constant         one capture rate for every exhibition (the median).
  M1  capture by space the proposed "capture-rate ratio": median capture of exhibitions
                       of the same format (major / medium / cabinet / single work /
                       works on paper / collection display), applied to museum traffic
                       during the run. (Monthly, not weekly: weekly totals exist only
                       for November 2026.)
  M2  otros spike      the proposed "otros precios" proxy: capture explained by how far
                       the otros-precios bucket ran above its seasonal norm during the run.
  M3  seasonal lift    the proposed regression lift: excess museum visitors over the
                       seasonal/trend baseline during the run, shared among the major and
                       medium shows open at the time, times a factor fitted on the
                       ground truth (excess visitors are only the extra people a show
                       pulls in, not everyone who sees it).
  M4  hybrid           ridge regression of log capture on format, log size, log length,
                       and both lift signals (M1 + M2 + M3 as features, calibrated on
                       the published figures).

Scope: the Prado counts visitors only in the temporary-exhibition rooms of the
Jerónimos building; its annual reports give no count for displays hung in the
Villanueva galleries, which visitors cross on their way through the collection. Those
displays have no ground truth and no analogue among the counted shows, so no visitor
figure is invented for them: they get the museum traffic during their run (an upper
bound: everyone who could have walked past) and visitors_basis = "not_counted".

Output: data/exhibitions/visitors_per_exhibition.csv   (final figure per exhibition:
        published if available, otherwise the chosen method's estimate, 80 % interval)
        eval/exhibition_visitors_eval.json             (leave-one-out scores per method)

    uv run python build/infer_exhibition_visitors.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import visitors  # noqa: E402

D = ROOT / "data" / "exhibitions"
FORMATS = ["major", "medium", "cabinet", "single_work", "works_on_paper", "collection_display", "other"]
Z80 = 1.2816


def table() -> pd.DataFrame:
    recs = json.loads((D / "exhibitions.json").read_text())["exhibitions"]
    df = pd.DataFrame(recs)
    df["start"] = pd.to_datetime(df["start_date"], errors="coerce")
    df["end"] = pd.to_datetime(df["end_date"].fillna(df["planned_end_date"]), errors="coerce")
    df["format"] = df["format"].where(df["format"].isin(FORMATS), "other")
    df["n_works"] = pd.to_numeric(df["n_works_total"], errors="coerce")
    df["reported_visitors"] = pd.to_numeric(df["reported_visitors"], errors="coerce")
    df["as_of"] = pd.to_datetime(df["visitors_as_of"], errors="coerce")
    # exposure over the whole run, and up to the date of the published figure
    full = pd.DataFrame([visitors.exposure(s, e) for s, e in zip(df["start"], df["end"])])
    upto_end = [min(e, a) if pd.notna(a) and pd.notna(e) else e for e, a in zip(df["end"], df["as_of"])]
    upto = pd.DataFrame([visitors.exposure(s, e) for s, e in zip(df["start"], upto_end)]).add_suffix("_obs")
    df = pd.concat([df, full, upto], axis=1)
    df["excess_share"] = _excess_share(df)
    df["counted"] = df["building"].fillna("").str.startswith("Jer")
    obs = df["counted"] & df["reported_visitors"].notna() & (df["traffic_obs"] > 0)
    df["log_capture_obs"] = np.where(obs, np.log(df["reported_visitors"] / df["traffic_obs"]), np.nan)
    return df


def _excess_share(df: pd.DataFrame) -> np.ndarray:
    """M3: excess museum visitors (above seasonal baseline) on each day, split among the
    major/medium exhibitions open that day."""
    irr = visitors.irregular("total")
    daily = visitors.daily_traffic()
    big = df["format"].isin(["major", "medium"]).to_numpy()
    days = pd.date_range(df["start"].min(), df["end"].max(), freq="D")
    open_ = np.array([[(s <= d <= e) if pd.notna(s) and pd.notna(e) else False
                       for d in days] for s, e in zip(df["start"], df["end"])])
    n_big = (open_ & big[:, None]).sum(0)
    m = days.to_period("M").to_timestamp()
    lift = irr.reindex(m).to_numpy()
    traffic = daily.reindex(m).to_numpy()
    excess = np.where(np.isfinite(lift) & (lift > 1), traffic * (1 - 1 / np.where(lift > 0, lift, 1)), 0.0)
    covid = np.array([visitors.in_covid(t) for t in m])
    excess[covid] = 0.0
    share = np.where(n_big > 0, excess / np.maximum(n_big, 1), 0.0)
    return np.array([(share * (open_[i] & big[i])).sum() for i in range(len(df))])


def _hybrid_X(df: pd.DataFrame, suffix: str = "") -> np.ndarray:
    fmt = pd.get_dummies(df["format"]).reindex(columns=FORMATS, fill_value=0).astype(float)
    n = np.log(df["n_works"].fillna(df.groupby("format")["n_works"].transform("median")).fillna(20).clip(lower=1))
    return np.column_stack([fmt.to_numpy(), n, np.log(df[f"open_days{suffix}"].fillna(100).clip(lower=1)),
                            np.log(df[f"lift_total{suffix}"].fillna(1).clip(0.5, 2)),
                            np.log(df[f"lift_otros{suffix}"].fillna(1).clip(0.3, 3)),
                            df[f"covid_share{suffix}"].fillna(0)])


def loo(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Leave-one-out predictions of log capture for the ground-truth rows, per method."""
    g = df[df["log_capture_obs"].notna()].reset_index(drop=True)
    y = g["log_capture_obs"].to_numpy()
    n = len(g)
    pred = {k: np.full(n, np.nan) for k in ["M0_constant", "M1_capture_by_space", "M2_otros_spike",
                                              "M3_seasonal_lift", "M4_hybrid"]}
    X4 = _hybrid_X(g, "_obs")
    for i in range(n):
        tr = np.arange(n) != i
        pred["M0_constant"][i] = np.median(y[tr])
        same = tr & (g["format"] == g.at[i, "format"]).to_numpy()
        pred["M1_capture_by_space"][i] = np.median(y[same]) if same.sum() >= 2 else np.median(y[tr])
        x2 = np.log(g["lift_otros_obs"].fillna(1).clip(0.3, 3)).to_numpy()
        A = np.column_stack([np.ones(tr.sum()), x2[tr]])
        b = np.linalg.lstsq(A, y[tr], rcond=None)[0]
        pred["M2_otros_spike"][i] = b[0] + b[1] * x2[i]
        # M3: visitors = k * attributed excess; k = median ratio on the training rows with excess > 0
        ex = g["excess_share"].to_numpy()
        vis = g["reported_visitors"].to_numpy()
        ok = tr & (ex > 0)
        k = np.median(vis[ok] / ex[ok]) if ok.sum() >= 2 else np.nan
        floor = np.percentile(vis[tr], 10)
        v3 = k * ex[i] if (np.isfinite(k) and ex[i] > 0) else floor
        pred["M3_seasonal_lift"][i] = np.log(max(v3, 1) / g.at[i, "traffic_obs"])
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
        m.fit(X4[tr], y[tr])
        pred["M4_hybrid"][i] = m.predict(X4[i:i + 1])[0]
    return g, y, pred


def score(y, p) -> dict:
    e = p - y
    return {"n": int(len(y)),
            "mean_abs_log_error": round(float(np.mean(np.abs(e))), 3),
            "median_abs_log_error": round(float(np.median(np.abs(e))), 3),
            "p90_abs_log_error": round(float(np.quantile(np.abs(e), 0.9)), 3),
            "typical_factor_off": round(float(np.exp(np.median(np.abs(e)))), 2),
            "share_within_x1_5": round(float(np.mean(np.abs(e) <= np.log(1.5))), 3),
            "spearman_visitors": round(float(spearmanr(y, p).statistic), 3) if len(y) > 2 else None,
            "rmse_log": round(float(np.sqrt(np.mean(e ** 2))), 3)}


def main():
    df = table()
    g, y, pred = loo(df)
    # score on visitors (log capture + log traffic = log visitors), same ranking as capture
    lt = np.log(g["traffic_obs"].to_numpy())
    scores = {k: score(y + lt, p + lt) for k, p in pred.items()}
    # mean (not median) absolute error: with ~23 shows the median ignores the large misses
    # (COVID-era capture rates), which are exactly what a usable method must avoid
    best = min(scores, key=lambda k: scores[k]["mean_abs_log_error"])
    resid_sd = float(np.std(pred[best] - y, ddof=1))
    print(pd.DataFrame(scores).T.to_string())
    print("chosen:", best)

    # fit the chosen method on all ground truth and apply to every exhibition (full run)
    if best == "M4_hybrid":
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))).fit(_hybrid_X(g, "_obs"), y)
        logc = m.predict(_hybrid_X(df))
    elif best == "M1_capture_by_space":
        med = g.groupby("format")["log_capture_obs"].median()
        logc = df["format"].map(med).fillna(np.median(y)).to_numpy()
    elif best == "M2_otros_spike":
        x = np.log(g["lift_otros_obs"].fillna(1).clip(0.3, 3))
        b = np.polyfit(x, y, 1)
        logc = np.polyval(b, np.log(df["lift_otros"].fillna(1).clip(0.3, 3)))
    elif best == "M3_seasonal_lift":
        ok = g["excess_share"] > 0
        k = np.median(g.loc[ok, "reported_visitors"] / g.loc[ok, "excess_share"])
        v = np.where(df["excess_share"] > 0, k * df["excess_share"], np.percentile(g["reported_visitors"], 10))
        logc = np.log(v / df["traffic"])
    else:
        logc = np.full(len(df), np.median(y))
    est = np.exp(logc) * df["traffic"]

    final, source, lo, hi = [], [], [], []
    for i, r in df.iterrows():
        if not r["counted"]:
            final.append(np.nan); source.append("not_counted"); lo.append(np.nan); hi.append(np.nan)
        elif pd.notna(r["reported_visitors"]) and r.get("visitors_is_final") is not False:
            final.append(r["reported_visitors"]); source.append("published"); lo.append(np.nan); hi.append(np.nan)
        elif pd.notna(r["reported_visitors"]) and r["traffic_obs"] > 0:
            # interim figure: keep its capture rate for the rest of the run
            v = r["reported_visitors"] * r["traffic"] / r["traffic_obs"]
            final.append(v); source.append("published_interim_scaled")
            lo.append(r["reported_visitors"]); hi.append(np.nan)
        else:
            final.append(est[i]); source.append(f"inferred_{best}")
            lo.append(np.exp(logc[i] - Z80 * resid_sd) * r["traffic"])
            hi.append(np.exp(logc[i] + Z80 * resid_sd) * r["traffic"])
    out = df[["id", "title_es", "title_en", "start_date", "end_date", "building", "room", "format", "counted",
              "n_works", "open_days", "traffic", "lift_total", "lift_otros", "excess_share",
              "reported_visitors", "visitors_is_final", "visitors_as_of", "visitors_source"]].copy()
    out["visitors_estimate_model"] = np.where(df["counted"], np.round(est, -2), np.nan)
    out["visitors"] = np.round(final, -2)
    out["visitors_lo80"] = np.round(lo, -2)
    out["visitors_hi80"] = np.round(hi, -2)
    out["visitors_basis"] = source
    out["capture_rate"] = out["visitors"] / out["traffic"]
    out["visitors_per_day"] = out["visitors"] / out["open_days"]
    out.round(4).to_csv(D / "visitors_per_exhibition.csv", index=False)

    (ROOT / "eval" / "exhibition_visitors_eval.json").write_text(json.dumps({
        "ground_truth_n": int(len(g)), "chosen": best, "loo_resid_sd_log": round(resid_sd, 3),
        "scores_on_log_visitors": scores,
        "ground_truth": [{"id": a, "reported": int(b), **{k: int(round(float(np.exp(p[j] + lt[j])), -2))
                          for k, p in pred.items()}} for j, (a, b) in enumerate(zip(g["id"], g["reported_visitors"]))],
    }, indent=1, ensure_ascii=False))
    print(out["visitors_basis"].value_counts().to_string())


if __name__ == "__main__":
    main()
