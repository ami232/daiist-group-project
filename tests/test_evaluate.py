"""The evaluation's scoring helpers: a wrong scorer would skew every number in REPORT.md."""

import pandas as pd
import pytest

import evaluate


@pytest.mark.parametrize(
    "predicted, expected, value",
    [("GOIKO", "Goiko", 0.0), ("Mediterranea S.L.", "Mediterranea", 0.0), ("Óptica", "Optica 2000", 5 / 11),
     ("MAKOTO MADRID", "International Mako Madrid", None), (None, "Galp", 1.0), (None, "", 0.0), ("Galp", "", 1.0)],
)
def test_cer(predicted, expected, value):
    got = evaluate.cer(predicted, expected)
    if value is None:
        assert 0.3 < got < 1.0
    else:
        assert got == pytest.approx(value)


@pytest.mark.parametrize(
    "name, expected, got, ok",
    [("total", 59.5, 59.50, True), ("total", 52.16, 52.15, False), ("date", None, None, True),
     ("date", "2026-11-05", None, False), ("time", None, "15:55", False), ("city", "Malaga", "MÁLAGA", True),
     ("category", "meals", "meals", True)],
)
def test_same_value(name, expected, got, ok):
    assert evaluate.same_value(name, expected, got) is ok


def test_calibration_bands_and_thresholds():
    table = pd.DataFrame({
        **{f"{n}_ok": [True, True, False] for n in evaluate.CALIBRATED_FIELDS},
        **{f"{n}_conf": [1.0, 0.95, 0.5] for n in evaluate.CALIBRATED_FIELDS},
    })
    c = evaluate.calibration_table(table).set_index("band")
    assert c.loc["[0.00, 0.60)", "accuracy"] == 0.0 and c.loc["[0.95, 1.00]", "values"] == 2 * len(evaluate.CALIBRATED_FIELDS)
    assert c.loc["T = 0.60", "accuracy"] == 1.0
