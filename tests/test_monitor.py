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
