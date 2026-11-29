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


# --- agent evaluation (task 5.3) ----------------------------------------------------------

def test_case_photo_strips_the_trip():
    assert evaluate.case_photo("eval/inputs/r15a__T-101.jpg") == "eval/inputs/r15a.jpg"
    assert evaluate.case_photo(" eval/inputs/n01a__T-111.jpg ") == "eval/inputs/n01a.jpg"


def test_labelled_fields_are_the_labels_at_full_confidence():
    label = {"is_receipt": "true", "document_type": "pre_bill", "merchant": "La Marca", "city": "Malaga",
             "category": "meals", "date": "2026-11-26", "time": "21:55", "total": "207.70", "currency": "EUR",
             "diners": "3"}
    f = evaluate.labelled_fields(label)
    assert (f.total, f.diners, f.document_type, f.vat) == (207.7, 3, "pre_bill", None)
    assert set(f.confidence.model_dump().values()) == {1.0}


def test_labelled_fields_for_a_non_receipt_and_missing_values():
    f = evaluate.labelled_fields({"is_receipt": "false", "document_type": "other", "date": "", "total": "",
                                  "category": "", "diners": ""})
    assert not f.is_receipt and f.category == "unknown" and f.date is None and f.total is None and f.diners is None


def test_every_case_photo_is_labelled():
    import csv
    with evaluate.VISION_LABELS.open(newline="", encoding="utf-8") as fh:
        labelled = {r["image"]: r for r in csv.DictReader(fh)}
    with evaluate.CASES.open(newline="", encoding="utf-8") as fh:
        photos = [evaluate.case_photo(r["input"]) for r in csv.DictReader(fh) if r["input"].strip()]
    assert all(p in labelled for p in photos)
    assert all(labelled[p]["document_type"] for p in photos)


@pytest.mark.parametrize("expected, correct, value",
                         [("to_pay", True, 1.0), ("rejected", True, 1.0), ("pending_review", True, 0.5),
                          ("to_pay", False, 0.0), ("pending_review", False, 0.0)])
def test_reward(expected, correct, value):
    assert evaluate.reward(expected, correct) == value


def test_confusion_tables():
    table = pd.DataFrame({
        "variant": ["strict"] * 3, "expected": ["to_pay", "to_pay", "rejected"],
        "decision": ["to_pay", "pending_review", "rejected"],
        "agent_recommendation": ["to_pay", "to_pay", None],
    })
    c = evaluate.confusion_tables(table).set_index(["scored", "expected"])
    assert c.loc[("final", "to_pay"), "pending_review"] == 1 and c.loc[("final", "rejected"), "rejected"] == 1
    assert c.loc[("agent", "rejected"), "other"] == 1


def test_same_value_diners_and_document_type():
    assert evaluate.same_value("diners", 2, 2) and not evaluate.same_value("diners", 3, 2)
    assert evaluate.same_value("diners", None, None) and not evaluate.same_value("diners", None, 2)
    assert evaluate.same_value("document_type", "pre_bill", "pre_bill")
    assert evaluate._label_value({"diners": "3"}, "diners") == 3
