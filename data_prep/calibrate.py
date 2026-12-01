"""
Calibration of component A: when the model says 40%, do about 40% of those connections miss?

    uv run python data_prep/calibrate.py measure   # check the current model on the test months
    uv run python data_prep/calibrate.py fit       # out-of-fold calibration on 2025, then measure again
    uv run python data_prep/calibrate.py cutoffs   # value of each cut-off per hub (input for the RL bonus)

Charts need matplotlib, which is not a project dependency (the app doesn't need it, and
Render installs exactly uv.lock). Add it for one run only:

    uv run --with matplotlib python data_prep/calibrate.py fit

Why it matters: the keep-or-act decision compares the raw probability with a cut-off
(40% flag, 37% break-even in the agent's compare_costs tool), so a risk that reads 44%
when the truth is 35% flips the decision.

`measure` scores the Jan-Mar 2026 test connections, per hub and overall:
  - Brier score, AUC, and expected calibration error (ECE, 10 quantile bins);
  - a reliability table with fixed 5-point bins over 25-55% (the decision zone), with
    counts and 95% Wilson intervals: quantile bins alone put almost nothing in 30-50%,
    because only about 8% of connections miss.

`fit` (only if the check fails): the current model was trained on ALL of 2025, so its
predictions on 2025 are in-sample and over-confident, and fitting a calibrator on them
(or on any 2025 month) would leak. Instead, for each month of 2025 it trains the same
model on the other 11 months and predicts the held-out month: honest predictions for the
whole year, every season included. A per-hub isotonic calibrator is fitted on those and
applied on top of the CURRENT model (the one teammates use), so the test window stays
Jan-Mar 2026 before and after. This is what CalibratedClassifierCV(ensemble=False) does.

Writes eval/calibration_summary.csv, eval/calibration_reliability.csv,
eval/calibration_reliability.png (if matplotlib is installed) and, with `fit`,
models/miss_risk_calibrator.joblib.

`cutoffs` writes eval/cutoff_value_by_hub.csv: net value per 1,000 connections at each
cut-off, per hub, with the business-case costs (input for the RL bonus).

Result (30 Nov 2026), decision zone 30-50%:
  - Out of fold on 2025 the model is well calibrated at both hubs (DEN 39.5% predicted
    vs 39.2% observed; ORD 39.3% vs 38.3%), with month-to-month swings of +-5-10 points.
  - On the test months, ORD is calibrated (every 5-point bin inside its 95% CI), but DEN
    over-predicts by 8-11 points (e.g. 37% predicted, 26% observed).
  - The out-of-fold per-hub isotonic calibrator does not fix DEN (still 6-11 points over),
    because the DEN shift appears only in Jan-Mar 2026: a calibrator fitted on the past
    cannot learn it. It also creates step artefacts (ORD's 35-40% bin empties), which would
    make nearby cut-offs behave the same. So the calibrator is NOT used; the current model
    stays. The shift is something to monitor once outcomes arrive, and a reason to learn
    the cut-off online per hub (the RL bonus): the best cut-off on the test months is 45%
    at DEN and 40% at ORD, by small margins.
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_connections import FEATURES, LABEL  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "connections.csv.gz"
MODEL = ROOT / "models" / "miss_risk.joblib"
CALIBRATOR = ROOT / "models" / "miss_risk_calibrator.joblib"
OOF_CACHE = ROOT / "data" / "oof_risk_2025.csv.gz"  # out-of-fold predictions; rebuilt by `fit` if missing
TEST_FROM = "2026-01-01"
ZONE_EDGES = np.round(np.arange(0.25, 0.551, 0.05), 2)  # 25-30, 30-35, ..., 50-55%


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with quantile bins: the count-weighted average |predicted - observed|."""
    order = np.argsort(p)
    total = 0.0
    for chunk in np.array_split(order, bins):
        total += len(chunk) * abs(p[chunk].mean() - y[chunk].mean())
    return total / len(y)


def summary_rows(df: pd.DataFrame, col: str, version: str) -> list[dict]:
    rows = []
    for hub, g in [("all", df), *df.groupby("hub")]:
        y, p = g[LABEL].to_numpy(), g[col].to_numpy()
        zone = g[(g[col] >= 0.30) & (g[col] < 0.50)]
        rows.append({
            "version": version, "hub": hub, "connections": len(g),
            "missed_rate": round(y.mean(), 4), "mean_risk": round(p.mean(), 4),
            "auc": round(roc_auc_score(y, p), 4), "brier": round(brier_score_loss(y, p), 5),
            "ece": round(ece(y, p), 4),
            "zone_30_50_n": len(zone),
            "zone_30_50_mean_risk": round(zone[col].mean(), 4) if len(zone) else np.nan,
            "zone_30_50_missed_rate": round(zone[LABEL].mean(), 4) if len(zone) else np.nan,
        })
    return rows


def reliability_rows(df: pd.DataFrame, col: str, version: str) -> list[dict]:
    rows = []
    for hub, g in [("all", df), *df.groupby("hub")]:
        for lo, hi in zip(ZONE_EDGES[:-1], ZONE_EDGES[1:]):
            b = g[(g[col] >= lo) & (g[col] < hi)]
            k, n = int(b[LABEL].sum()), len(b)
            ci_lo, ci_hi = wilson(k, n)
            rows.append({
                "version": version, "hub": hub, "bin": f"{lo:.0%}-{hi:.0%}", "n": n,
                "mean_risk": round(b[col].mean(), 4) if n else np.nan,
                "missed_rate": round(k / n, 4) if n else np.nan,
                "ci95_low": round(ci_lo, 4), "ci95_high": round(ci_hi, 4),
                "gap_points": round(100 * (k / n - b[col].mean()), 1) if n else np.nan,
                "mean_inside_ci": bool(n and ci_lo <= b[col].mean() <= ci_hi),
            })
    return rows


def load() -> tuple[pd.DataFrame, pd.DataFrame, object]:
    df = pd.read_csv(DATA)
    train, test = df[df["date"] < TEST_FROM].copy(), df[df["date"] >= TEST_FROM].copy()
    model = joblib.load(MODEL)
    test["risk_raw"] = model.predict_proba(test[FEATURES])[:, 1]
    return train, test, model


def out_of_fold(train: pd.DataFrame, model) -> pd.DataFrame:
    if OOF_CACHE.is_file():
        print(f"Using cached out-of-fold predictions: {OOF_CACHE.relative_to(ROOT)}")
        return pd.read_csv(OOF_CACHE)
    month = train["date"].str[:7]
    parts = []
    for m in sorted(month.unique()):
        fold = clone(model).fit(train.loc[month != m, FEATURES], train.loc[month != m, LABEL])
        held = train.loc[month == m, ["hub", LABEL]].copy()
        held["risk_oof"] = fold.predict_proba(train.loc[month == m, FEATURES])[:, 1]
        parts.append(held)
        print(f"  fold {m}: trained on {int((month != m).sum()):,}, predicted {len(held):,}", flush=True)
    oof = pd.concat(parts)
    oof.to_csv(OOF_CACHE, index=False)
    return oof


def plot(rel: pd.DataFrame) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipped the chart (the CSV has the same numbers).")
        return
    hubs = list(dict.fromkeys(rel["hub"]))
    fig, axes = plt.subplots(1, len(hubs), figsize=(4.2 * len(hubs), 4), sharey=True)
    for ax, hub in zip(np.atleast_1d(axes), hubs):
        for version, marker in zip(dict.fromkeys(rel["version"]), "os"):
            r = rel[(rel["hub"] == hub) & (rel["version"] == version) & (rel["n"] >= 30)]  # tiny bins: CI too wide to read
            ax.errorbar(r["mean_risk"], r["missed_rate"],
                        yerr=[r["missed_rate"] - r["ci95_low"], r["ci95_high"] - r["missed_rate"]],
                        fmt=marker, capsize=3, label=version)
        ax.plot([0.2, 0.6], [0.2, 0.6], color="grey", lw=1, ls="--")
        ax.set(title=hub, xlabel="predicted risk", xlim=(0.2, 0.6), ylim=(0, 0.8))
    np.atleast_1d(axes)[0].set_ylabel("observed missed rate (95% CI)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("Calibration in the decision zone, test Jan-Mar 2026")
    fig.tight_layout()
    fig.savefig(ROOT / "eval" / "calibration_reliability.png", dpi=130)
    print("Wrote eval/calibration_reliability.png")


def plot_cutoffs(wide: pd.DataFrame) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipped the chart (uv run --with matplotlib ...).")
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for hub in ["DEN", "ORD"]:
        line = wide[hub]
        ax.plot(100 * line.index, line.values, marker="o", label=hub)
        best = line.idxmax()
        ax.annotate(f"best {best:.0%}", (100 * best, line[best]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set(xlabel="cut-off: act when risk is at least (%)", ylabel="net value, EUR per 1,000 connections",
           title="Value of each cut-off by hub, test Jan-Mar 2026")
    ax.margins(y=0.12)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "eval" / "cutoff_value_by_hub.png", dpi=130)
    print("Wrote eval/cutoff_value_by_hub.png")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["measure", "fit", "cutoffs"])
    args = p.parse_args()

    train, test, model = load()
    if args.command == "cutoffs":
        saving, false_alarm = 225 * 0.30, 40  # business-case costs, as in pipeline.py
        rows = []
        for hub, g in [("all", test), *test.groupby("hub")]:
            y, risk = g[LABEL].to_numpy(), g["risk_raw"].to_numpy()
            for c in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
                flagged = risk >= c
                caught, alarms = int((flagged & (y == 1)).sum()), int((flagged & (y == 0)).sum())
                rows.append({"hub": hub, "cutoff": c, "misses_caught": caught, "false_alarms": alarms,
                             "net_eur_per_1000": round(1000 * (caught * saving - alarms * false_alarm) / len(y))})
        table = pd.DataFrame(rows)
        table.to_csv(ROOT / "eval" / "cutoff_value_by_hub.csv", index=False)
        wide = table.pivot(index="cutoff", columns="hub", values="net_eur_per_1000")
        print(wide.to_string())
        print("Wrote eval/cutoff_value_by_hub.csv")
        plot_cutoffs(wide)
        return

    print(f"Test: {len(test):,} connections {test['date'].min()} to {test['date'].max()}, {test[LABEL].mean():.1%} missed")
    summary = summary_rows(test, "risk_raw", "current")
    rel = reliability_rows(test, "risk_raw", "current")

    if args.command == "fit":
        oof = out_of_fold(train, model)
        calibrators = {}
        for hub, g in oof.groupby("hub"):
            calibrators[hub] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(g["risk_oof"], g[LABEL])
        joblib.dump(calibrators, CALIBRATOR)
        print(f"Wrote {CALIBRATOR.relative_to(ROOT)} (per-hub isotonic, fitted on out-of-fold 2025)")
        test["risk_cal"] = test["risk_raw"]
        for hub, cal in calibrators.items():
            mask = test["hub"] == hub
            test.loc[mask, "risk_cal"] = cal.predict(test.loc[mask, "risk_raw"])
        summary += summary_rows(test, "risk_cal", "calibrated")
        rel += reliability_rows(test, "risk_cal", "calibrated")

    summary, rel = pd.DataFrame(summary), pd.DataFrame(rel)
    summary.to_csv(ROOT / "eval" / "calibration_summary.csv", index=False)
    rel.to_csv(ROOT / "eval" / "calibration_reliability.csv", index=False)
    print("\nSummary:\n" + summary.to_string(index=False))
    print("\nDecision zone, 5-point bins:\n" + rel.to_string(index=False))
    plot(rel)


if __name__ == "__main__":
    main()
