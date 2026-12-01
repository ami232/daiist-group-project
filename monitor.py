"""
Monitoring for Maintenance Triage: quality over time, drift against the reference set, alerts.

Quality signal: the share of requests sent to a person (any queue other than
`monitor`). On normal readings the fault model alone forces roughly one request
in six into review, and Gemini can add a few more, so a share that climbs well
above that means either the inputs changed or the agent is failing (with no key
or an API error the pipeline falls back to `review`).

Drift check: tool wear (`wear_min`). Wear is the reading most tied to tool wear
failures, and a plant that stops replacing tools on time shows up here first.
Readings with wear up to 253 min are still inside the model's training range, so
the model's own out-of-range rule does not catch this shift. The drift alert does.
PSI is still computed and shown for the other features, but only the features in
DRIFT_FEATURES can raise an alert.

Thresholds, in plain words:
- Drift alert: we compare where the live wear readings fall against five equal
  slices of the reference wear readings. PSI measures how far that spread has
  moved. Small samples move it by chance, so the alert needs PSI above 0.4 and
  above three times what chance alone would give for these sample sizes. In
  simulations with 60 reference readings this fired on fewer than 1 in 100
  windows of normal readings and on every window of 12 readings with wear of
  205 to 250 min.
- Review share alert: more than 40% of the last requests sent to review, once
  there are at least MIN_WINDOW of them.

Helper for the reference set (does not change main.py):
    python monitor.py sample-reference /path/to/ai4i2020.csv
writes eval/reference.csv from normal rows of the data the fault model was trained on.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCE_FILE = ROOT / "monitoring" / "reference_features.csv"
REFERENCE_INPUTS = ROOT / "eval" / "reference.csv"

DRIFT_FEATURES = ("wear_min",)  # only these features can raise the drift alert
PSI_BINS = 5           # quantile bins of the reference; few, because samples are small
PSI_SMOOTHING = 0.5    # pseudo count added to every bin, so one empty bin in a small window is not an alert by itself
PSI_ALERT = 0.4        # alert when the PSI of a monitored feature exceeds this...
NOISE_MULTIPLE = 3     # ...and this many times the PSI expected by chance (psi_noise)
WINDOW = 100           # the checks look at the last WINDOW requests...
MIN_WINDOW = 20        # ...and stay silent with fewer than this
REVIEW_SHARE_ALERT = 0.40  # alert when more than this share of the last requests went to review
THUMBS_DOWN_ALERT = 0.4    # alert when this share of rated requests is 👎

N_REFERENCE = 60       # rows sampled by `python monitor.py sample-reference`
TRAINING_SHARE = 0.70  # the fault model was refit on the first 70% of the AI4I rows
SAMPLE_SEED = 2026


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

    Every bin gets PSI_SMOOTHING extra counts on both sides. Without this, a bin
    that happens to be empty in a window of 10 normal readings adds about 1.5 to
    the PSI on its own, which would make the alert fire on normal traffic.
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

    About (bins - 1) * (1/n_reference + 1/n_current): with 60 reference inputs and
    20 live ones that is 0.27. An alert below this is a coin toss.
    """
    return (bins - 1) * (1 / n_reference + 1 / n_current)


def load_reference() -> pd.DataFrame | None:
    """Features of the reference inputs (`main.py reference` writes them)."""
    return pd.read_csv(REFERENCE_FILE) if REFERENCE_FILE.is_file() else None


def drift(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """PSI per feature, and whether it alerts. Both frames have one column per feature (no `f_` prefix).

    The rule: a feature in DRIFT_FEATURES alerts when its PSI exceeds PSI_ALERT
    *and* NOISE_MULTIPLE times what chance alone would give with these sample
    sizes. Other features are reported for context and never alert.
    """
    rows = []
    for feature in reference.columns:
        if feature in current.columns:
            ref_values = pd.to_numeric(reference[feature], errors="coerce")
            cur_values = pd.to_numeric(current[feature], errors="coerce")
            value = psi(ref_values, cur_values)
            noise = psi_noise(ref_values.notna().sum(), max(cur_values.notna().sum(), 1))
            threshold = max(PSI_ALERT, NOISE_MULTIPLE * noise)
            monitored = feature in DRIFT_FEATURES
            rows.append({
                "feature": feature,
                "monitored": monitored,
                "reference median": round(float(ref_values.median()), 3),
                "current median": round(float(cur_values.median()), 3) if cur_values.notna().any() else None,
                "psi": round(value, 3),
                "threshold": round(threshold, 3),
                "alert": bool(monitored and value > threshold),
            })
    columns = ["feature", "monitored", "reference median", "current median", "psi", "threshold", "alert"]
    return pd.DataFrame(rows, columns=columns)


def live_features(logs: pd.DataFrame) -> pd.DataFrame:
    """The features of the last WINDOW logged requests, without the `f_` prefix."""
    columns = [c for c in logs.columns if c.startswith("f_")]
    return logs[columns].tail(WINDOW).rename(columns=lambda c: c[2:])


def quality(logs: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Quality signals per period, in long format (time, signal, value) for a line plot.

    The main signal is the share of requests sent to review. The alert threshold
    is drawn as a flat line so the chart shows how close each period is to it.
    """
    if logs.empty:
        return pd.DataFrame(columns=["time", "signal", "value"])
    df = logs.set_index("timestamp")
    rated = df["feedback"].dropna().astype(float)
    review = df["review"].astype(float).resample(freq).mean()
    signals = pd.DataFrame({
        "share sent to review": review,
        "review alert threshold": pd.Series(REVIEW_SHARE_ALERT, index=review.index),
        "share 👎 (of rated)": (rated < 0).astype(float).resample(freq).mean(),
    })
    if "f_confidence" in df:
        signals["mean confidence"] = df["f_confidence"].resample(freq).mean()
    long = signals.reset_index(names="time").melt("time", var_name="signal", value_name="value")
    return long.dropna()


def summary(logs: pd.DataFrame) -> pd.DataFrame:
    if logs.empty:
        return pd.DataFrame({"metric": ["requests"], "value": [0]})
    rated = logs["feedback"].dropna().astype(float)
    window = logs.tail(WINDOW)
    rows = {
        "requests": len(logs),
        "sent to review": f"{logs['review'].mean():.0%}",
        f"sent to review (last {len(window)})": f"{window['review'].mean():.0%}",
        "rated 👍/👎": len(rated),
        "share 👎 (of rated)": f"{(rated < 0).mean():.0%}" if len(rated) else "-",
        "median latency (s)": round(float(logs["latency_s"].median()), 2),
        "mean cost per request (€)": round(float(logs["cost_eur"].mean()), 5),
        "total cost (€)": round(float(logs["cost_eur"].sum()), 4),
    }
    if "f_wear_min" in logs:
        rows[f"median tool wear, last {len(window)} (min)"] = round(float(window["f_wear_min"].median()), 1)
    return pd.DataFrame({"metric": list(rows), "value": [str(v) for v in rows.values()]})


def alerts(logs: pd.DataFrame, reference: pd.DataFrame | None) -> list[str]:
    """The alert rules. Each fired alert is one message."""
    fired = []
    window = logs.tail(WINDOW)
    if reference is not None and len(window) >= MIN_WINDOW:
        report = drift(reference, live_features(window))
        for row in report[report["alert"]].to_dict("records"):
            fired.append(
                f"Drift in `{row['feature']}`: PSI {row['psi']} > {row['threshold']} over the last {len(window)} requests "
                f"(median {row['current median']} now, {row['reference median']} in the reference)."
            )
    if len(window) >= MIN_WINDOW:
        share = float(window["review"].astype(float).mean())
        if share > REVIEW_SHARE_ALERT:
            fired.append(
                f"{share:.0%} of the last {len(window)} requests were sent to review (> {REVIEW_SHARE_ALERT:.0%}). "
                "Check for drift above and for agent errors (missing key, API errors)."
            )
    rated = window["feedback"].dropna().astype(float) if not window.empty else pd.Series(dtype=float)
    if len(rated) >= MIN_WINDOW and (rated < 0).mean() > THUMBS_DOWN_ALERT:
        fired.append(f"{(rated < 0).mean():.0%} of the last {len(rated)} rated requests are 👎 (> {THUMBS_DOWN_ALERT:.0%}).")
    return fired


# --- Reference set helper ---------------------------------------------------

AI4I_COLUMNS = ("Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]")


def sample_reference(ai4i_csv: str, n: int = N_REFERENCE, out: Path = REFERENCE_INPUTS) -> None:
    """Write `n` normal readings from the AI4I training rows to eval/reference.csv.

    Normal means no machine failure. Only the first TRAINING_SHARE of rows are
    used, the same rows the fault model was fitted on, so the reference shows the
    inputs the model was built for. The sample is fixed by SAMPLE_SEED.
    """
    data = pd.read_csv(ai4i_csv)
    training = data.iloc[: int(len(data) * TRAINING_SHARE)]
    normal = training[training["Machine failure"] == 0]
    rows = normal.sample(n=n, random_state=SAMPLE_SEED).sort_index()
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["input"])
        for _, row in rows.iterrows():
            air, process, speed, torque, wear = (row[c] for c in AI4I_COLUMNS)
            writer.writerow([f"{row['Type']},{air:g},{process:g},{int(speed)},{torque:g},{int(wear)}"])
    print(f"Wrote {len(rows)} normal readings to {out.relative_to(ROOT)}. "
          f"Tool wear median {rows['Tool wear [min]'].median():g} min, range {rows['Tool wear [min]'].min():g}-{rows['Tool wear [min]'].max():g}.")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "sample-reference":
        sample_reference(sys.argv[2])
    else:
        raise SystemExit("Usage: python monitor.py sample-reference /path/to/ai4i2020.csv")
