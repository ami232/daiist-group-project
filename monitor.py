"""
Monitoring: quality signals over time, drift against the reference set, alerts.

The thresholds below are PLACEHOLDERS. Choose yours and justify them in
REPORT.md: how many false alarms on normal inputs you accept, and how big a
shift has to be before it matters for your product.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCE_FILE = ROOT / "monitoring" / "reference_features.csv"

PSI_BINS = 5           # quantile bins of the reference; few, because samples are small
PSI_ALERT = 0.25       # alert when a feature's PSI exceeds 0.25 (the usual "large shift" level)...
NOISE_MULTIPLE = 3     # ...and 3 times the PSI expected by chance (psi_noise): with 40 reference and 20 live inputs, 0.9
PSI_SMOOTHING = 0.5    # half a count added to every bin: with 20 inputs and 5 bins a bin is often empty by chance,
                       # and an empty bin alone gives PSI ~1.5
MIN_FEATURES = 1       # a drift alert needs at least this many features over their threshold at once
# Chosen with data_prep/drift_settings.py (eval/drift_settings.csv): on 500 random batches of 20 everyday
# ORD/DEN connections this gives 5% false alarms (template settings: 76%), and it caught 100% of batches of
# 12 LAX connections. Smoothing alone: 34% false alarms; requiring 2 features at once: 8%, but only 88% of LAX.
WINDOW = 100           # the drift check looks at the last WINDOW requests...
MIN_WINDOW = 20        # ...and stays silent with fewer than this
THUMBS_DOWN_ALERT = 0.3  # alert when more than 30% of the rated requests (at least MIN_WINDOW) are 👎.
# The agent was right in 82% of the evaluation cases, so about 18% 👎 is normal. If that holds, 20 ratings go
# above 30% by chance 5% of the time (binomial); if the 👎 share doubles to 40%, the alert fires 75% of the
# time with 20 ratings and 90% with 50. The template's 40% would catch that only 40-44% of the time.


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


def psi(reference, current, bins: int = PSI_BINS, smoothing: float | None = None) -> float:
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
    smoothing = PSI_SMOOTHING if smoothing is None else smoothing
    expected = np.bincount(ref_bins, minlength=n_bins) + smoothing
    actual = np.bincount(cur_bins, minlength=n_bins) + smoothing
    expected, actual = expected / expected.sum(), actual / actual.sum()
    expected, actual = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_noise(n_reference: int, n_current: int, bins: int = PSI_BINS) -> float:
    """PSI you would expect by chance, with no drift at all, for these sample sizes.

    About (bins - 1) * (1/n_reference + 1/n_current): with 40 reference inputs and
    20 live ones that is already 0.3. An alert below this is a coin toss.
    """
    return (bins - 1) * (1 / n_reference + 1 / n_current)


def load_reference() -> pd.DataFrame | None:
    """Features of the reference inputs (`main.py reference` writes them)."""
    return pd.read_csv(REFERENCE_FILE) if REFERENCE_FILE.is_file() else None


def drift(reference: pd.DataFrame, current: pd.DataFrame, smoothing: float | None = None,
          multiple: float | None = None, min_features: int | None = None) -> pd.DataFrame:
    """PSI per feature, and whether it alerts. Both frames have one column per feature (no `f_` prefix).

    The rule: a feature is over its threshold when its PSI exceeds PSI_ALERT *and*
    NOISE_MULTIPLE times what chance alone would give with these sample sizes; it
    alerts when at least MIN_FEATURES features are over their thresholds at once.
    The keyword arguments override the settings above (data_prep/drift_settings.py uses them).
    """
    multiple = NOISE_MULTIPLE if multiple is None else multiple
    min_features = MIN_FEATURES if min_features is None else min_features
    rows = []
    for feature in reference.columns:
        if feature in current.columns:
            value = psi(reference[feature], current[feature], smoothing=smoothing)
            noise = psi_noise(reference[feature].notna().sum(), max(current[feature].notna().sum(), 1))
            threshold = max(PSI_ALERT, multiple * noise)
            rows.append({"feature": feature, "psi": round(value, 3), "threshold": round(threshold, 3), "alert": bool(value > threshold)})
    report = pd.DataFrame(rows, columns=["feature", "psi", "threshold", "alert"])
    if report["alert"].sum() < min_features:
        report["alert"] = False
    return report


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
    signals = pd.DataFrame({
        "share sent to review": df["review"].astype(float).resample(freq).mean(),
        "share 👎 (of rated)": (rated < 0).astype(float).resample(freq).mean(),
    })
    if "f_risk" in df:  # our model's mean predicted risk: a sudden change is worth a look
        signals["mean risk"] = df["f_risk"].resample(freq).mean()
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
    return fired
