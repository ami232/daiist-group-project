"""
Monitoring: quality signals over time, drift against the reference set, alerts.

Thresholds are justified in REPORT.md ("Operations") and calibrated with
scripts/false_alarm_rate.py on held-out images (eval/false_alarms.csv).

Every feature is logged and shown, but the drift alert watches only the four tied to
a failure we can act on: image brightness and contrast (night, haze, another sensor),
the share of common English words in the question (another language) and the
detector's confidence (the model itself is less sure). The number of detections and
the question length vary a lot from one normal request to the next and caused most
false alarms in the calibration.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCE_FILE = ROOT / "monitoring" / "reference_features.csv"

PSI_BINS = 5           # quantile bins of the reference; few, because samples are small
PSI_ALERT = 0.25       # alert when a feature's PSI exceeds this (the usual "large shift" level)...
NOISE_MULTIPLE = 4     # ...and this many times the PSI expected by chance (psi_noise): ~6% false alarms at 30 requests
WINDOW = 100           # the drift check looks at the last WINDOW requests...
MIN_WINDOW = 30        # ...and stays silent with fewer than this (with 20, PSI noise gave false alarms in 20-70% of windows)
WATCHED = ["brightness", "contrast", "english_share", "confidence"]  # features the drift alert fires on
THUMBS_DOWN_ALERT = 0.4  # alert when this share of rated requests is 👎
REVIEW_ALERT = 0.6     # alert when this share of requests goes to an instructor (35% expected, see REPORT.md)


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
    expected = np.bincount(ref_bins, minlength=n_bins) / len(reference)
    actual = np.bincount(cur_bins, minlength=n_bins) / len(current)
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


def drift(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """PSI per feature, and whether it alerts. Both frames have one column per feature (no `f_` prefix).

    The rule: alert when PSI exceeds PSI_ALERT *and* NOISE_MULTIPLE times what
    chance alone would give with these sample sizes.
    """
    rows = []
    for feature in reference.columns:
        if feature in current.columns:
            value = psi(reference[feature], current[feature])
            noise = psi_noise(reference[feature].notna().sum(), max(current[feature].notna().sum(), 1))
            threshold = max(PSI_ALERT, NOISE_MULTIPLE * noise)
            watched = feature in WATCHED
            rows.append({"feature": feature, "psi": round(value, 3), "threshold": round(threshold, 3),
                         "watched": watched, "alert": bool(watched and value > threshold)})
    return pd.DataFrame(rows, columns=["feature", "psi", "threshold", "watched", "alert"])


def live_features(logs: pd.DataFrame) -> pd.DataFrame:
    """The features of the last WINDOW logged requests, without the `f_` prefix."""
    columns = [c for c in logs.columns if c.startswith("f_")]
    return logs[columns].tail(WINDOW).rename(columns=lambda c: c[2:])


def quality(logs: pd.DataFrame, freq: str | None = "h") -> pd.DataFrame:
    """Quality signals per period, in long format (time, signal, value) for a line plot.

    With freq=None, each request is one data point (useful with few logs).
    """
    if logs.empty:
        return pd.DataFrame(columns=["time", "signal", "value"])
    df = logs.set_index("timestamp")
    rated = df["feedback"].dropna().astype(float)

    if freq is None:
        # Per-request: each request as its own data point
        rows = []
        for _, row in df.iterrows():
            t = row.name.strftime("%H:%M:%S")
            rows.append({"time": t, "signal": "sent to review", "value": float(row["review"])})
            if "f_confidence" in row and pd.notna(row.get("f_confidence")):
                rows.append({"time": t, "signal": "detector confidence", "value": float(row["f_confidence"])})
            if pd.notna(row.get("feedback")):
                rows.append({"time": t, "signal": "thumbs down", "value": 1.0 if float(row["feedback"]) < 0 else 0.0})
            status = _status(row.get("outputs"))
            if status == "out_of_scope":
                rows.append({"time": t, "signal": "refused (out of scope)", "value": 1.0})
        return pd.DataFrame(rows).dropna()

    signals = pd.DataFrame({
        "share sent to review": df["review"].astype(float).resample(freq).mean(),
        "share \U0001f44e (of rated)": (rated < 0).astype(float).resample(freq).mean(),
    })
    if "f_confidence" in df:
        signals["mean detector confidence"] = df["f_confidence"].resample(freq).mean()
    statuses = df["outputs"].apply(_status)
    signals["share refused (out of scope)"] = (statuses == "out_of_scope").astype(float).resample(freq).mean()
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
        "refused as out of scope": f"{(logs['outputs'].apply(_status) == 'out_of_scope').mean():.0%}",
        "not in database": f"{(logs['outputs'].apply(_status) == 'not_in_database').mean():.0%}",
        "mean detector confidence": round(float(logs["f_confidence"].mean()), 3) if "f_confidence" in logs else "-",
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
    if len(window) >= MIN_WINDOW and window["review"].mean() > REVIEW_ALERT:
        fired.append(f"{window['review'].mean():.0%} of the last {len(window)} requests went to review (> {REVIEW_ALERT:.0%}).")
    return fired


def _status(outputs) -> str:
    return (outputs or {}).get("agent", {}).get("status", "") if isinstance(outputs, dict) else ""


def recent(logs: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """The last n requests, newest first, for a quick look."""
    columns = ["time", "input", "detected", "status", "review", "feedback"]
    if logs.empty:
        return pd.DataFrame(columns=columns)
    last = logs.tail(n).iloc[::-1]
    return pd.DataFrame({
        "time": last["timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
        "input": last["input_summary"],
        "detected": last["outputs"].apply(lambda o: ((o or {}).get("vision") or {}).get("aircraft")),
        "status": last["outputs"].apply(_status),
        "review": last["review"],
        "feedback": last["feedback"].map({1: "👍", -1: "👎", 1.0: "👍", -1.0: "👎"}).fillna(""),
    })
