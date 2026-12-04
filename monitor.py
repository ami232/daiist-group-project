"""
Monitoring: quality signals over time, drift against the reference set, alerts.

Thresholds, and why (also in REPORT.md, "Operations"): an alert should fire on a
shift large enough to change the product's decisions, and almost never on normal
traffic, because a claims team ignores an alert that cries wolf.

Alerts: drift in an input feature (PSI, see `drift`), share of 👎, and share of
requests sent to review.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCE_FILE = ROOT / "monitoring" / "reference_features.csv"

PSI_BINS = 5           # quantile bins of the reference; few, because samples are small
PSI_ALERT = 0.25       # alert when a feature's PSI exceeds this (the usual "large shift" line)...
NULL_QUANTILE = 0.99   # ...and the 99th percentile of PSI under a permutation test (psi_null_threshold)
N_PERMUTATIONS = 500   # shuffles for that test; fixed seed, so the threshold is reproducible
SMOOTHING = 0.5        # added to every bin count, so one empty bin in a small sample does not blow PSI up
WINDOW = 100           # the drift check looks at the last WINDOW requests...
MIN_WINDOW = 20        # ...and stays silent with fewer than this
THUMBS_DOWN_ALERT = 0.4  # alert when this share of rated requests is 👎 (well above the ~10% error the business case accepts)
# Alert when more than this share of recent requests goes to a person. The business
# case needs >= 50% automation (REPORT.md), so a review rate above 60% means the product no
# longer pays for itself; check it against the review rate measured in `main.py evaluate`.
REVIEW_RATE_ALERT = 0.6

# Features that can fire the drift alert. All features are still shown in the drift table.
# `confidence` is shown but does not alert: it depends on which model is deployed, so a
# model change (as from damaged-box-auh4b to boxcondition) would look like input drift.
# Low confidence is already
# handled per request by the review rule and tracked over time in the quality chart.
# `sharpness` is shown but does not alert either: fine texture differs enough between phone
# photos and reference crops that PSI fires on normal traffic, while brightness/contrast
# catch the darkened and blurred shifted inputs the demo cares about.
ALERT_FEATURES = ("has_photo", "brightness", "contrast")


def _bin(values: np.ndarray, reference: np.ndarray, bins: int) -> np.ndarray:
    """Bin index of each value, with bins defined by the reference.

    A feature with few distinct values in the reference (counts, labels coded as
    numbers) gets one bin per value plus one for anything else; a continuous one
    gets quantile bins, so each holds about the same share of the reference.
    """
    distinct = np.unique(reference)
    if len(distinct) <= bins:
        index = np.searchsorted(distinct, values)
        found = (index < len(distinct)) & (distinct[np.minimum(index, len(distinct) - 1)] == values)
        return np.where(found, index, len(distinct))
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    return np.searchsorted(edges, values, side="right")


def psi(reference, current, bins: int = PSI_BINS) -> float:
    """Population stability index of `current` against `reference`.

    0 means the same distribution; the usual rule of thumb is < 0.1 stable,
    0.1-0.25 moderate, > 0.25 a large shift. With small samples, though, PSI is
    large by chance alone: see `psi_noise`.
    """
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    ref_bins, cur_bins = _bin(reference, reference, bins), _bin(current, reference, bins)
    n_bins = max(ref_bins.max(), cur_bins.max()) + 1
    # Additive smoothing: the earlier clip of empty bins to 1e-4 added ~+1.5 PSI for a
    # single empty bin, so two random halves of the reference set itself "drifted".
    expected = (np.bincount(ref_bins, minlength=n_bins) + SMOOTHING) / (len(reference) + SMOOTHING * n_bins)
    actual = (np.bincount(cur_bins, minlength=n_bins) + SMOOTHING) / (len(current) + SMOOTHING * n_bins)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_null_threshold(reference, current, bins: int = PSI_BINS) -> float:
    """PSI that chance alone exceeds only (1 - NULL_QUANTILE) of the time, for these samples.

    Permutation test: pool the reference and current values, shuffle, split them back
    into groups of the same sizes, and compute PSI. With small samples PSI is large by
    chance, and this measures exactly how large, instead of an approximate formula
    (the earlier `2 x (bins - 1) x (1/n_ref + 1/n_cur)` was too strict at ~20-40 inputs).
    """
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    pool, n_ref = np.concatenate([reference, current]), len(reference)
    rng = np.random.default_rng(0)
    null = [psi(p[:n_ref], p[n_ref:], bins) for p in (rng.permutation(pool) for _ in range(N_PERMUTATIONS))]
    return float(np.quantile(null, NULL_QUANTILE))


def load_reference() -> pd.DataFrame | None:
    """Features of the reference inputs (`main.py reference` writes them)."""
    return pd.read_csv(REFERENCE_FILE) if REFERENCE_FILE.is_file() else None


def drift(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """PSI per feature, and whether it alerts. Both frames have one column per feature (no `f_` prefix).

    The rule: alert when PSI exceeds PSI_ALERT *and* what chance alone exceeds only
    1% of the time with these sample sizes (psi_null_threshold).
    """
    rows = []
    for feature in reference.columns:
        if feature in current.columns:
            value = psi(reference[feature], current[feature])
            threshold = max(PSI_ALERT, psi_null_threshold(reference[feature], current[feature]))
            alert = bool(value > threshold) and feature in ALERT_FEATURES
            rows.append({"feature": feature, "psi": round(value, 3), "threshold": round(threshold, 3), "alert": alert})
    return pd.DataFrame(rows, columns=["feature", "psi", "threshold", "alert"])


def live_features(logs: pd.DataFrame) -> pd.DataFrame:
    """The features of the last WINDOW logged requests, without the `f_` prefix."""
    columns = [c for c in logs.columns if c.startswith("f_")]
    return logs[columns].tail(WINDOW).rename(columns=lambda c: c[2:])


def quality(logs: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Quality signals per period, in long format (time, signal, value) for a line plot."""
    if logs.empty:
        return pd.DataFrame(columns=["time", "signal", "value"])
    df = logs.set_index("timestamp")
    rated = df["feedback"].dropna().astype(float)
    decisions = df["outputs"].map(
        lambda o: (o.get("component_b") or {}).get("decision") if isinstance(o, dict) else None
    ) if "outputs" in df else pd.Series(index=df.index, dtype=object)
    signals = pd.DataFrame({
        "share sent to review": df["review"].astype(float).resample(freq).mean(),
        "share 👎 (of rated)": (rated < 0).astype(float).resample(freq).mean(),
        "share escalated by the LLM": (decisions == "escalate").astype(float).resample(freq).mean(),
    })
    if "f_confidence" in df:
        signals["mean confidence"] = df["f_confidence"].resample(freq).mean()
    long = signals.reset_index(names="time").melt("time", var_name="signal", value_name="value")
    return long.dropna()


def summary(logs: pd.DataFrame) -> pd.DataFrame:
    if logs.empty:
        return pd.DataFrame({"metric": ["requests"], "value": [0]})
    rated = logs["feedback"].dropna().astype(float)
    rows = {
        "requests": len(logs),
        "sent to review": f"{logs['review'].mean():.0%}",
        "rated 👍/👎": len(rated),
        "share 👎 (of rated)": f"{(rated < 0).mean():.0%}" if len(rated) else "-",
        "median latency (s)": round(float(logs["latency_s"].median()), 2),
        "mean cost per request (€)": round(float(logs["cost_eur"].mean()), 5),
        "total cost (€)": round(float(logs["cost_eur"].sum()), 4),
    }
    return pd.DataFrame({"metric": list(rows), "value": [str(v) for v in rows.values()]})


def alerts(logs: pd.DataFrame, reference: pd.DataFrame | None) -> list[str]:
    """The alert rules. Each fired alert is one message."""
    fired = []
    window = logs.tail(WINDOW)
    if reference is not None and len(window) >= MIN_WINDOW:
        report = drift(reference, live_features(window))
        for row in report[report["alert"]].itertuples():
            fired.append(f"Drift in `{row.feature}`: PSI {row.psi} > {row.threshold} over the last {len(window)} requests.")
    rated = window["feedback"].dropna().astype(float) if not window.empty else pd.Series(dtype=float)
    if len(rated) >= MIN_WINDOW and (rated < 0).mean() > THUMBS_DOWN_ALERT:
        fired.append(f"{(rated < 0).mean():.0%} of the last {len(rated)} rated requests are 👎 (> {THUMBS_DOWN_ALERT:.0%}).")
    if len(window) >= MIN_WINDOW and window["review"].astype(float).mean() > REVIEW_RATE_ALERT:
        fired.append(f"{window['review'].astype(float).mean():.0%} of the last {len(window)} requests went to a person "
                     f"(> {REVIEW_RATE_ALERT:.0%}): the automation the business case relies on is gone.")
    return fired


def feature_comparison(reference: pd.DataFrame, live: pd.DataFrame | None) -> pd.DataFrame:
    """Mean and 10/50/90th percentiles of each feature, reference set vs recent requests.

    Shows *how* a feature drifted (darker? blurrier?), which the PSI number alone does not.
    """
    rows = []
    for name, frame in (("reference", reference), ("recent", live)):
        if frame is None or frame.empty:
            continue
        for feature in reference.columns:
            if feature not in frame.columns:
                continue
            values = pd.to_numeric(frame[feature], errors="coerce").dropna()
            if values.empty:
                continue
            rows.append({
                "feature": feature, "set": name, "n": len(values),
                "mean": round(values.mean(), 3),
                "p10": round(values.quantile(0.1), 3),
                "p50": round(values.quantile(0.5), 3),
                "p90": round(values.quantile(0.9), 3),
            })
    out = pd.DataFrame(rows, columns=["feature", "set", "n", "mean", "p10", "p50", "p90"])
    return out.sort_values(["feature", "set"]).reset_index(drop=True)


def decision_mix(logs: pd.DataFrame, recent: int = WINDOW) -> pd.DataFrame:
    """Share of approve / deny / escalate, all time vs the last `recent` requests (long format, for a bar plot)."""
    if logs.empty or "outputs" not in logs.columns:
        return pd.DataFrame(columns=["decision", "share", "period"])
    decisions = logs["outputs"].map(
        lambda o: (o.get("component_b") or {}).get("decision") if isinstance(o, dict) else None
    ).dropna()
    rows = []
    for period, values in (("all time", decisions), (f"last {min(recent, len(decisions))}", decisions.tail(recent))):
        shares = values.value_counts(normalize=True)
        rows += [{"decision": d, "share": round(float(shares.get(d, 0.0)), 3), "period": period}
                 for d in ("approve", "deny", "escalate")]
    return pd.DataFrame(rows)
