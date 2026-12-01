"""
Monitoring: quality signals over time, queues per day, drift against the reference set, alerts.

The thresholds are justified next to each one (tasks 6.2 and 6.3) and in REPORT.md:
how many false alarms on normal inputs we accept, and how big a shift has to be
before it matters for the product.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCE_FILE = ROOT / "monitoring" / "reference_features.csv"

PSI_BINS = 5           # quantile bins of the reference; few, because samples are small
PSI_SMOOTHING = 0.5    # counts added to every bin before shares are taken (Jeffreys; task 6.3)
PSI_ALERT = 0.25       # alert when a feature's PSI exceeds this...
NOISE_MULTIPLE = 2     # ...and this many times the PSI expected by chance (psi_noise)
# Task 6.3: with the template's clip (an empty bin counted as a share of 0.0001), 13 inputs
# that had not drifted at all raised an alert 72 % of the time: one empty bin alone added
# ~1.5 to the PSI. With half a count in every bin, false_alarm_rate() measures ~1-2 %.
WINDOW = 100           # the drift check looks at the last WINDOW requests...
MIN_WINDOW = 20        # ...and stays silent with fewer than this
THUMBS_DOWN_ALERT = 0.2  # alert when more than this share of the last 20+ rated requests is 👎
# Task 6.2: end to end the product got 1 of 33 cases wrong (3 %, eval/summary.md). Live
# receipts are harder, so allow up to 10 % wrong: with 20 ratings and 10 % truly wrong,
# more than 4 👎 happens 4 % of the time (binomial); at 30 % wrong it fires 76 % of the time.
TIMEZONE = "Europe/Madrid"  # days in the queues table are the clerk's days
DECISIONS = ("to_pay", "pending_review", "rejected")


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

    Every bin gets PSI_SMOOTHING extra counts on both sides before the shares are
    taken, so a bin that a small sample leaves empty is not read as a share of ~0
    (whose log blows the PSI up).
    """
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    reference, current = reference[~np.isnan(reference)], current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    ref_bins, cur_bins = _bin(reference, reference, bins), _bin(current, reference, bins)
    n_bins = max(ref_bins.max(), cur_bins.max()) + 1
    expected = np.bincount(ref_bins, minlength=n_bins) + PSI_SMOOTHING
    actual = np.bincount(cur_bins, minlength=n_bins) + PSI_SMOOTHING
    expected, actual = expected / expected.sum(), actual / actual.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_noise(n_reference: int, n_current: int, bins: int = PSI_BINS) -> float:
    """PSI you would expect by chance, with no drift at all, for these sample sizes.

    About (bins - 1) * (1/n_reference + 1/n_current): with 40 reference inputs and
    20 live ones that is already 0.3. An alert below this is a coin toss.
    """
    return (bins - 1) * (1 / n_reference + 1 / n_current)


def false_alarm_rate(reference: pd.DataFrame, n_current: int, draws: int = 2000, seed: int = 0) -> float:
    """Share of samples with NO drift that would still raise a drift alert (task 6.3).

    Draws `draws` samples of `n_current` rows from the reference itself (with
    replacement), runs `drift()` on each, and counts how often any feature alerts.
    This is the number REPORT.md quotes for the alert rule.
    """
    rng = np.random.default_rng(seed)
    alarms = 0
    for _ in range(draws):
        sample = reference.iloc[rng.integers(0, len(reference), n_current)].reset_index(drop=True)
        alarms += bool(drift(reference, sample)["alert"].any())
    return alarms / draws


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
            rows.append({"feature": feature, "psi": round(value, 3), "threshold": round(threshold, 3), "alert": bool(value > threshold)})
    return pd.DataFrame(rows, columns=["feature", "psi", "threshold", "alert"])


def live_features(logs: pd.DataFrame) -> pd.DataFrame:
    """The features of the last WINDOW logged requests, without the `f_` prefix."""
    columns = [c for c in logs.columns if c.startswith("f_")]
    return logs[columns].tail(WINDOW).rename(columns=lambda c: c[2:])


def _has_code(logs: pd.DataFrame, code: str) -> pd.Series:
    """Whether each request's reason codes include `code` (False when the column is missing)."""
    if "reason_codes" not in logs:
        return pd.Series(False, index=logs.index)
    return logs["reason_codes"].apply(lambda codes: isinstance(codes, list) and code in codes)


def quality(logs: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Quality signals per period, in long format (time, signal, value) for a line plot (REQ-10.1)."""
    if logs.empty:
        return pd.DataFrame(columns=["time", "signal", "value"])
    df = logs.assign(not_a_receipt=_has_code(logs, "NOT_A_RECEIPT").astype(float)).set_index("timestamp")
    rated = df["feedback"].dropna().astype(float)
    signals = pd.DataFrame({
        "share sent to review": df["review"].astype(float).resample(freq).mean(),
        "share 👎 (of rated)": (rated < 0).astype(float).resample(freq).mean(),
        "share not a receipt": df["not_a_receipt"].resample(freq).mean(),
    })
    if "f_min_confidence" in df:
        signals["mean lowest field confidence"] = df["f_min_confidence"].astype(float).resample(freq).mean()
    long = signals.reset_index(names="time").melt("time", var_name="signal", value_name="value")
    return long.dropna()


def _day(logs: pd.DataFrame) -> pd.Series:
    return logs["timestamp"].dt.tz_convert(TIMEZONE).dt.strftime("%Y-%m-%d")


def queues(logs: pd.DataFrame) -> pd.DataFrame:
    """Requests per day and decision, in long format (day, decision, requests) for a bar plot (REQ-10.2)."""
    if logs.empty or "decision" not in logs:
        return pd.DataFrame(columns=["day", "decision", "requests"])
    counts = logs.assign(day=_day(logs)).groupby(["day", "decision"]).size()
    return counts.rename("requests").reset_index()


def per_day(logs: pd.DataFrame) -> pd.DataFrame:
    """One row per day: requests per decision and the € approved automatically (REQ-10.2)."""
    columns = ["day", *DECISIONS, "€ approved automatically"]
    if logs.empty or "decision" not in logs:
        return pd.DataFrame(columns=columns)
    df = logs.assign(day=_day(logs))
    table = df.groupby(["day", "decision"]).size().unstack(fill_value=0).reindex(columns=DECISIONS, fill_value=0)
    paid = df[df["decision"] == "to_pay"].groupby("day")["amount_eur"].sum()
    table["€ approved automatically"] = paid.reindex(table.index, fill_value=0).round(2)
    table.columns.name = None
    return table.reset_index().sort_values("day", ascending=False)[columns]


def summary(logs: pd.DataFrame) -> pd.DataFrame:
    if logs.empty:
        return pd.DataFrame({"metric": ["requests"], "value": [0]})
    rated = logs["feedback"].dropna().astype(float)
    rows = {
        "requests": len(logs),
        "sent to review": f"{logs['review'].mean():.0%}",
        "rejected": f"{(logs['decision'] == 'rejected').mean():.0%}" if "decision" in logs else "-",
        "not a receipt": f"{_has_code(logs, 'NOT_A_RECEIPT').mean():.0%}",
        "€ approved automatically": round(float(logs.loc[logs["decision"] == "to_pay", "amount_eur"].sum()), 2)
        if "decision" in logs else "-",
        "prompt variant of the last request": logs["variant"].iloc[-1] if "variant" in logs else "-",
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
