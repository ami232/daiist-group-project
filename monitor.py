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
PSI_SMOOTHING = 0.5    # added to every bin count before computing shares, so an empty bin is not log(0)
PSI_ALERT = 0.25       # PLACEHOLDER: alert when a feature's PSI exceeds this...
NOISE_MULTIPLE = 2     # ...and this many times the PSI expected by chance (psi_noise)
MIN_DRIFTING_FEATURES = 2  # ...and only when at least this many features do so in the same window
WINDOW = 50            # the drift check looks at the last WINDOW requests...
MIN_WINDOW = 20        # ...and stays silent with fewer than this
THUMBS_DOWN_ALERT = 0.30  # alert when > 30% of the last WINDOW rated requests are 👎 (needs MIN_WINDOW rated)
DRIFT_EXCLUDE = {"input_valid"}  # not tested with PSI: refused inputs have their own alert below
REFUSED_ALERT = 0.20   # alert when more than this share of the window's requests were refused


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

    Every bin count, in both samples, gets PSI_SMOOTHING added before it becomes
    a share. Without it, a bin that is empty in a small window (very common with
    15 inputs and 5 bins) had to be clipped to a tiny share, and log(share) then
    blew up the PSI of a perfectly normal window.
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


def load_reference() -> pd.DataFrame | None:
    """Features of the reference inputs (`main.py reference` writes them)."""
    return pd.read_csv(REFERENCE_FILE) if REFERENCE_FILE.is_file() else None


def drift(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """PSI per feature, and whether it alerts. Both frames have one column per feature (no `f_` prefix).

    The rule, in two steps:
    1. A feature *exceeds* (column `exceeds`) when its PSI is above its threshold:
       the larger of PSI_ALERT and NOISE_MULTIPLE times the PSI that chance
       alone would give with these sample sizes.
    2. A feature *alerts* (column `alert`) only if it exceeds AND at least
       MIN_DRIFTING_FEATURES features exceed in the same window. With several
       features tested at once, one of them crossing its threshold by chance is
       common; two at once on normal traffic is rare, while a real shift in who
       the students are moves several features together.

    Features in DRIFT_EXCLUDE (`input_valid`) are left out: a rise in refused
    inputs is watched by its own alert in `alerts()`, not by PSI.
    """
    rows = []
    for feature in reference.columns:
        if feature in current.columns and feature not in DRIFT_EXCLUDE:
            value = psi(reference[feature], current[feature])
            noise = psi_noise(reference[feature].notna().sum(), max(current[feature].notna().sum(), 1))
            threshold = max(PSI_ALERT, NOISE_MULTIPLE * noise)
            rows.append({"feature": feature, "psi": round(value, 3), "threshold": round(threshold, 3), "exceeds": bool(value > threshold)})
    report = pd.DataFrame(rows, columns=["feature", "psi", "threshold", "exceeds"])
    report["alert"] = (report["exceeds"] & (report["exceeds"].sum() >= MIN_DRIFTING_FEATURES)).astype(bool)
    return report


def drift_rule_text(n_live: int, n_reference: int) -> str:
    """The drift rule in plain words, built from the constants above so it never goes stale."""
    excluded = ", ".join(f"`{f}`" for f in sorted(DRIFT_EXCLUDE))
    return (
        f"**How the drift check works.** It compares the last {WINDOW} requests (now {n_live}) with the "
        f"{n_reference} students of the reference set, one feature at a time, using PSI "
        f"(population stability index: 0 means the same mix of students). "
        f"A feature *exceeds* when its PSI is above its threshold: {PSI_ALERT} or {NOISE_MULTIPLE}× the PSI "
        f"that chance alone gives with this many requests, whichever is higher (so small windows need a bigger "
        f"change). The **alert** fires only when at least {MIN_DRIFTING_FEATURES} features exceed at the same "
        f"time: one feature alone crosses its threshold by chance too often, while a real change in who the "
        f"students are moves several. {excluded} is not part of this check: refused inputs have their own alert "
        f"(more than {REFUSED_ALERT:.0%} of the window). Nothing is checked until there are {MIN_WINDOW} requests."
    )


def dropout_histogram(reference: pd.DataFrame, current: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Share of students per dropout-probability bin, reference set vs live window, for a bar chart."""
    edges = np.linspace(0, 1, bins + 1)
    labels = [f"{low:.0%}–{high:.0%}" for low, high in zip(edges[:-1], edges[1:])]
    rows = []
    for name, frame in (("reference set", reference), ("live window", current)):
        values = frame["dropout_probability"].dropna().astype(float) if "dropout_probability" in frame else pd.Series(dtype=float)
        counts = pd.cut(values.clip(0, 1), edges, labels=labels, include_lowest=True).value_counts().reindex(labels, fill_value=0)
        shares = counts / max(len(values), 1)
        rows += [{"dropout probability": label, "set": f"{name} ({len(values)})", "share": round(float(s), 3)}
                 for label, s in shares.items()]
    return pd.DataFrame(rows)


def live_features(logs: pd.DataFrame) -> pd.DataFrame:
    """The features of the last WINDOW logged requests, without the `f_` prefix."""
    columns = [c for c in logs.columns if c.startswith("f_")]
    return logs[columns].tail(WINDOW).rename(columns=lambda c: c[2:])


def quality_period(timestamps: pd.Series) -> tuple[str, str]:
    """(pandas frequency, label) for the quality plot, from how long the logs span.

    Daily from 2 days of logs, hourly from 3 hours. Shorter spans (a demo, a replay of
    test inputs) get 5-minute, 1-minute, 10-second or 1-second periods, so the plot has
    more than one point; only requests all within the same second give a single point.
    """
    span = timestamps.max() - timestamps.min() if len(timestamps) else pd.Timedelta(0)
    for minimum, freq, label in ((pd.Timedelta(days=2), "D", "day"), (pd.Timedelta(hours=3), "h", "hour"),
                                 (pd.Timedelta(minutes=15), "5min", "5 minutes"), (pd.Timedelta(minutes=3), "min", "minute"),
                                 (pd.Timedelta(seconds=30), "10s", "10 seconds")):
        if span >= minimum:
            return freq, label
    return "s", "second"


def quality(logs: pd.DataFrame, freq: str | None = None) -> pd.DataFrame:
    """Quality signals per period, in long format (time, signal, value) for a line plot.

    - sent to a person: share of requests sent to review
    - 👎: share of rated requests rated 👎
    - mean dropout probability: component A's average score of the valid requests
    - refused inputs: share of requests refused as invalid (input_valid == 0)
    The period is chosen by `quality_period` unless `freq` is given.
    """
    if logs.empty:
        return pd.DataFrame(columns=["time", "signal", "value"])
    freq = freq or quality_period(logs["timestamp"])[0]
    df = logs.set_index("timestamp")
    rated = df["feedback"].dropna().astype(float)
    signals = pd.DataFrame({"sent to a person (share)": df["review"].astype(float).resample(freq).mean()})
    signals["👎 (share of rated)"] = (rated < 0).astype(float).resample(freq).mean()
    if "f_dropout_probability" in df:
        signals["mean dropout probability"] = df["f_dropout_probability"].astype(float).resample(freq).mean()
    if "f_input_valid" in df:
        signals["refused inputs (share)"] = (df["f_input_valid"].astype(float) == 0).astype(float).resample(freq).mean()
    long = signals.reset_index(names="time").melt("time", var_name="signal", value_name="value")
    return long.dropna()


def _intervention_names() -> dict[str, str]:
    """Catalogue id -> name (components/interventions.json), for the summary."""
    try:
        from components import agent
        return {i["id"]: i["name"] for i in agent.catalogue()}
    except Exception:  # noqa: BLE001 - the summary still works with the ids
        return {}


def summary(logs: pd.DataFrame) -> pd.DataFrame:
    """Headline numbers of all logged requests, plus the mix of interventions proposed."""
    if logs.empty:
        return pd.DataFrame({"metric": ["requests"], "value": ["0"]})
    rated = logs["feedback"].dropna().astype(float)
    refused = (logs["f_input_valid"].astype(float) == 0) if "f_input_valid" in logs else pd.Series(False, index=logs.index)
    rows = {
        "requests": len(logs),
        "sent to a person": f"{logs['review'].mean():.0%}",
        "refused inputs": f"{refused.mean():.0%}",
        "rated 👍/👎": len(rated),
        "share 👎 (of rated)": f"{(rated < 0).mean():.0%}" if len(rated) else "-",
        "median latency (s)": round(float(logs["latency_s"].median()), 2),
        "p95 latency (s)": round(float(logs["latency_s"].quantile(0.95)), 2),
        "mean tokens per request": round(float(logs["tokens"].mean())),
        "mean cost per request (€)": round(float(logs["cost_eur"].mean()), 5),
        "total cost (€)": round(float(logs["cost_eur"].sum()), 4),
    }
    # what B proposed for the valid requests (refused ones are counted above)
    plans = logs.loc[~refused, "outputs"].map(lambda o: (o or {}).get("component_b", {}).get("intervention"))
    names = _intervention_names()
    for intervention, count in plans.dropna().value_counts().items():
        rows[f"proposed: {names.get(intervention, intervention)}"] = f"{count} ({count / len(plans):.0%})"
    return pd.DataFrame({"metric": list(rows), "value": [str(v) for v in rows.values()]})


# What the office should do when each alert fires (shown under the alert in the Monitoring tab).
NEXT_STEPS = {
    "drift": "Check where these records come from (a new cohort, programme or export?) and re-check "
             "component A on the new students before trusting its scores.",
    "refused": "Check the form and the data export: fields renamed or missing, free text, or personal data "
               "in the records.",
    "thumbs_down": "Read the briefs rated 👎 and pass the pattern to the agent's owner (prompt or catalogue).",
}


def alerts(logs: pd.DataFrame, reference: pd.DataFrame | None) -> list[str]:
    """The alert rules. Each fired alert is one message, followed by what to do next.

    - Drift: see `drift()` (at least MIN_DRIFTING_FEATURES features above their threshold).
    - Refused inputs: more than REFUSED_ALERT of the last requests were refused
      (input_valid == 0), e.g. free text or records with personal data.
    - 👎: more than THUMBS_DOWN_ALERT of the last WINDOW *rated* requests (ratings are
      fewer than requests, so they get their own window rather than the ratings that
      happen to fall among the last WINDOW requests).
    All of them wait until there are MIN_WINDOW requests (or, for 👎, MIN_WINDOW ratings).
    """
    def message(text: str, step: str) -> str:
        return f"{text}  \n  ➜ *What to do:* {NEXT_STEPS[step]}"

    fired = []
    window = logs.tail(WINDOW)
    if reference is not None and len(window) >= MIN_WINDOW:
        report = drift(reference, live_features(window))
        drifting = report[report["alert"]]
        if len(drifting):
            details = ", ".join(f"`{r.feature}` (PSI {r.psi} > {r.threshold})" for r in drifting.itertuples())
            fired.append(message(f"**Drift:** {len(drifting)} features changed together over the last "
                                 f"{len(window)} requests: {details}.", "drift"))
    if len(window) >= MIN_WINDOW and "f_input_valid" in window:
        refused = (window["f_input_valid"].astype(float) == 0).mean()
        if refused > REFUSED_ALERT:
            fired.append(message(f"**Refused inputs:** {refused:.0%} of the last {len(window)} requests were "
                                 f"refused as invalid (> {REFUSED_ALERT:.0%}).", "refused"))
    rated = logs["feedback"].dropna().astype(float).tail(WINDOW) if not logs.empty else pd.Series(dtype=float)
    if len(rated) >= MIN_WINDOW and (rated < 0).mean() > THUMBS_DOWN_ALERT:
        fired.append(message(f"**👎 ratings:** {(rated < 0).sum()} of the last {len(rated)} rated requests "
                             f"({(rated < 0).mean():.0%}) are 👎 (> {THUMBS_DOWN_ALERT:.0%}).", "thumbs_down"))
    return fired
