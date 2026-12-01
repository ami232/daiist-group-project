"""Drift rule (task 6.3): smoothed PSI, its measured false-alarm rate, one row per photo in the demo."""

import numpy as np
import pandas as pd

import main
import monitor


def test_no_drift_gives_a_psi_near_zero():
    ref = np.linspace(0, 100, 32)
    assert monitor.psi(ref, ref) < 0.01


def test_an_empty_bin_no_longer_explodes():
    ref = np.linspace(0, 100, 32)
    current = np.array([10, 12, 30, 35, 50, 55, 60, 62, 70, 75.0])  # nothing in the top bin
    smoothed = monitor.psi(ref, current)
    # the template's clip: an empty share of 0.0001
    edges = np.quantile(ref, [0.2, 0.4, 0.6, 0.8])
    e = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=5) / len(ref)
    a = np.bincount(np.searchsorted(edges, current, side="right"), minlength=5) / len(current)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    clipped = float(np.sum((a - e) * np.log(a / e)))
    assert clipped > 1.5 and smoothed < 0.6


def test_a_real_shift_is_still_large():
    ref = np.linspace(100, 200, 32)
    dark = np.linspace(20, 60, 10)  # all far below the reference
    assert monitor.psi(ref, dark) > 1.0


def test_discrete_features_still_work():
    ref = np.array([1.0] * 32)
    assert monitor.psi(ref, np.array([1.0] * 10)) < 0.01
    assert monitor.psi(ref, np.array([0.0] * 10)) > 1.0  # every receipt foreign


def test_false_alarm_rate_on_the_committed_reference():
    ref = monitor.load_reference()
    assert ref is not None and len(ref) == 32
    rate = monitor.false_alarm_rate(ref, 10, draws=500)
    assert rate < 0.05


def test_false_alarm_rate_is_reproducible():
    ref = pd.DataFrame({"x": np.linspace(0, 1, 32)})
    assert monitor.false_alarm_rate(ref, 10, draws=200, seed=1) == monitor.false_alarm_rate(ref, 10, draws=200, seed=1)


def test_one_per_photo():
    inputs = ["eval/inputs/r15a__T-101.jpg", "eval/inputs/r15a__T-114.jpg", "eval/inputs/r21a__T-101.jpg",
              "eval/inputs/r15a__T-105.jpg", "eval/inputs/foreign/f01__T-112.jpg"]
    assert main.one_per_photo(inputs) == [inputs[0], inputs[2], inputs[4]]


# --- Task 6.2: the Monitoring tab's views ---------------------------------------

def _logs():
    """Four requests over two Madrid days, as logbook.load() returns them."""
    return pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-11-29T10:00Z", "2026-11-29T11:00Z", "2026-11-29T23:30Z", "2026-11-30T09:00Z"], utc=True),
        "decision": ["to_pay", "pending_review", "to_pay", "rejected"],
        "amount_eur": [26.67, 0.0, 40.0, 0.0],
        "reason_codes": [["OVER_CAP"], ["CLIENT_MEAL_SUSPECTED"], ["OK"], ["NOT_A_RECEIPT"]],
        "review": [False, True, False, False],
        "feedback": [1.0, -1.0, None, None],
        "f_min_confidence": [0.9, 0.8, 1.0, 0.95],
        "variant": ["balanced"] * 4,
        "latency_s": [4.0] * 4,
        "cost_eur": [0.0024] * 4,
    })


def test_quality_plots_the_four_signals():
    signals = set(monitor.quality(_logs())["signal"])
    assert signals == {"share sent to review", "share 👎 (of rated)", "share not a receipt", "mean lowest field confidence"}


def test_not_a_receipt_share_comes_from_the_reason_code():
    q = monitor.quality(_logs(), freq="D")
    share = q[q["signal"] == "share not a receipt"]["value"]
    assert share.sum() == 1.0  # the one fine, on the day it was logged


def test_queues_count_per_madrid_day():
    # 23:30 UTC on the 29th is already the 30th in Madrid
    q = monitor.queues(_logs()).set_index(["day", "decision"])["requests"]
    assert q[("2026-11-29", "to_pay")] == 1 and q[("2026-11-30", "to_pay")] == 1
    assert q[("2026-11-30", "rejected")] == 1


def test_per_day_sums_only_what_was_approved_automatically():
    table = monitor.per_day(_logs()).set_index("day")
    assert table.loc["2026-11-29", "€ approved automatically"] == 26.67
    assert table.loc["2026-11-30", "€ approved automatically"] == 40.0
    assert table.loc["2026-11-29", "pending_review"] == 1


def test_views_survive_empty_logs():
    empty = pd.DataFrame()
    assert monitor.queues(empty).empty and monitor.per_day(empty).empty and monitor.quality(empty).empty


def test_thumbs_down_alert_needs_20_ratings():
    logs = pd.concat([_logs()] * 5, ignore_index=True)  # 20 requests, 10 rated, half 👎
    assert monitor.alerts(logs, None) == []
    logs = pd.concat([_logs()] * 10, ignore_index=True)  # 20 rated, half 👎 > 20 %
    assert any("👎" in message for message in monitor.alerts(logs, None))
