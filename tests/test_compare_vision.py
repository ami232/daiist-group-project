"""The vision comparison's helpers (task 5.2): amount parsing, box choice and cropping."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

_PATH = Path(__file__).resolve().parent.parent / "eval" / "compare_vision.py"
_spec = importlib.util.spec_from_file_location("compare_vision", _PATH)
cv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cv)


@pytest.mark.parametrize(
    "token, value, formatted",
    [("23,50", 23.5, True), ("9.60", 9.6, True), ("1.234,50", 1234.5, True), ("1,234.50", 1234.5, True),
     ("10,000", 10000.0, True), ("2018", 2018.0, False), ("7", 7.0, False), ("146.7", 146.7, True)],
)
def test_parse_amount(token, value, formatted):
    assert cv.parse_amount(token) == (pytest.approx(value), formatted)


@pytest.mark.parametrize(
    "text, total",
    [("TOTAL 23,50 €", 23.5), ("Subtotal 65.90\nTax 5.68\nTotal $71.58", 71.58),
     ("17-03-2018 TOTAL: 9.60", 9.6), ("Total : 10,000", 10000.0), ("TOTAL", None), ("TOTAL 12", 12.0),
     ("TOTAL COMPRA E 55, 99", 55.99), ("8 Articulos 1, 2", 8.0)],
)
def test_total_from_text(text, total):
    assert cv.total_from_text(text) == (None if total is None else pytest.approx(total))


def test_best_total_box_ignores_other_classes():
    predictions = [
        {"class": "Date", "confidence": 0.99},
        {"class": "TotalPrice", "confidence": 0.42},
        {"class": "TotalPrice", "confidence": 0.86},
    ]
    assert cv.best_total_box(predictions)["confidence"] == 0.86
    assert cv.best_total_box([{"class": "Date", "confidence": 0.9}]) is None


def test_crop_pads_and_stays_inside_the_photo():
    img = Image.new("RGB", (200, 100))
    piece = cv.crop(img, {"x": 100, "y": 50, "width": 100, "height": 20})
    assert piece.size == (130, 36)  # 15 px each side (15 % of 100), 8 px minimum vertically
    edge = cv.crop(img, {"x": 5, "y": 95, "width": 20, "height": 20})
    assert edge.size[0] <= 23 and edge.size[1] <= 23


def test_same_total():
    assert cv.same_total(52.47, 52.47) and not cv.same_total(52.47, 52.46) and not cv.same_total(9.6, None)


def test_summary_counts_no_box_as_wrong():
    table = pd.DataFrame({
        "group": ["phone photo", "phone photo", "foreign"],
        "detector_ran": [True, True, True],
        "det_conf": [0.9, None, 0.8],
        "det_s": [0.1, 0.1, 0.1],
        "tess_ok": [True, False, False], "tess_s": [0.2, None, 0.2],
        "crop_ok": [True, False, True], "crop_s": [1.0, None, 1.0], "crop_eur": [0.0005, None, 0.0005],
        "full_ok": [True, True, True], "full_s": [2.0, 2.0, 2.0], "full_eur": [0.001, 0.001, 0.001],
    })
    s = cv.summary(table, use_tesseract=True).set_index(["method", "photos"])
    crop = s.loc[(cv.METHODS["crop"], "Spanish receipts")]
    assert crop.box_rate == 0.5 and crop.total_accuracy == 0.5 and crop.accuracy_when_box == 1.0
    assert s.loc[(cv.METHODS["full"], "Spanish receipts")].total_accuracy == 1.0
    assert pd.isna(s.loc[(cv.METHODS["full"], "Spanish receipts")].box_rate)
