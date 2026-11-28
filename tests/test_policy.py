"""Unit tests for receipts/policy.py against the real data/*.csv (they are the evaluation's data)."""

import json
import typing

import pytest

from receipts import policy, vision


@pytest.fixture(autouse=True)
def fresh():
    policy.reload()
    yield
    policy.reload()


def test_policy_categories_match_the_vision_schema():
    assert set(policy.categories()) == set(typing.get_args(vision.Category))


def test_every_trip_loads():
    assert len(policy.trip_ids()) == 16
    t = policy.trip("T-101")
    assert (t.destination, t.days, t.overnight, t.transport) == ("Madrid", 3, True, "company_car")


# --- get_trip -----------------------------------------------------------------------

def test_get_trip():
    t = policy.get_trip("T-104")
    assert t["found"] and t["destination"] == "Madrid" and t["days"] == 1 and t["overnight"] is False
    assert t["transport"] == "train"


def test_get_trip_tolerates_case_and_spaces():
    assert policy.get_trip(" t-101 ")["trip_id"] == "T-101"


def test_get_trip_never_shows_the_employee():
    assert "employee_id" not in policy.get_trip("T-101")
    assert "E-017" not in json.dumps(policy.get_trip("T-101"))


def test_unknown_trip():
    t = policy.get_trip("T-999")
    assert t["found"] is False and "error" in t


# --- get_policy ---------------------------------------------------------------------

def test_get_policy_meals():
    p = policy.get_policy("meals")
    assert p["allowed"] and p["cap_per_receipt_day_trip_eur"] == 26.67 and p["cap_per_receipt_overnight_eur"] == 53.34
    assert p["rules_for_every_receipt"]["review_above_eur"] == 150.0


def test_get_policy_encodings():
    assert policy.get_policy("unknown")["always_review"] is True
    assert policy.get_policy("fuel")["only_with_company_car"] is True and policy.get_policy("fuel")["review_above_eur"] == 120
    assert policy.get_policy("personal")["allowed"] is False
    assert policy.get_policy("hotel")["allowed"] is False


def test_unknown_category():
    p = policy.get_policy("restaurant")
    assert p["found"] is False and "meals" in p["error"]


# --- caps ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "category, trip_id, expected",
    [
        ("meals", "T-101", 53.34),  # overnight
        ("meals", "T-104", 26.67),  # day trip (c14 is capped here via T-103)
        ("meals", "T-103", 26.67),
        ("supermarket", "T-101", 53.34),  # counted as meals
        ("parking_tolls", "T-101", 40.0),
        ("fuel", "T-101", None),
        ("taxi_transport", "T-104", None),
        ("personal", "T-101", None),
    ],
)
def test_cap(category, trip_id, expected):
    assert policy.cap(category, policy.trip(trip_id)) == expected


def test_cap_without_a_trip_is_the_stricter_one():
    assert policy.cap("meals", None) == 26.67
    assert policy.cap("bogus", policy.trip("T-101")) is None


# --- check_duplicate ----------------------------------------------------------------

def test_c11_galp_already_paid():
    d = policy.check_duplicate("Galp", "2026-10-09", 52.16)
    assert d["duplicate"] and d["matches"][0]["trip_id"] == "T-109"


def test_c16_beata_pasta_as_vision_writes_it():
    assert policy.check_duplicate("beata pasta", "2026-10-06", 35.7)["duplicate"]


def test_c13_galp_on_another_day_is_not_a_duplicate():
    d = policy.check_duplicate("Galp", "2026-05-31", 58.73)
    assert not d["duplicate"]
    assert {m["date"] for m in d["same_merchant_other_date_or_total"]} == {"2026-06-02", "2026-10-09"}


def test_goiko_the_day_before_is_not_a_duplicate():
    d = policy.check_duplicate("GOIKO", "2026-11-23", 68.3)
    assert not d["duplicate"] and d["same_merchant_other_date_or_total"][0]["date"] == "2026-11-24"


def test_same_merchant_and_date_but_another_total_is_not_a_duplicate():
    assert not policy.check_duplicate("Galp", "2026-10-09", 52.15)["duplicate"]


def test_no_merchant_reports_a_possible_match_only():
    d = policy.check_duplicate("", "2026-10-09", 52.16)
    assert not d["duplicate"] and d["same_merchant_other_date_or_total"][0]["merchant"] == "Galp"


def test_bad_duplicate_arguments():
    assert "error" in policy.check_duplicate("Galp", "09/10/2026", 52.16)
    assert "error" in policy.check_duplicate("Galp", "2026-10-09", "a lot")


@pytest.mark.parametrize(
    "a, b, same",
    [
        ("GOIKO", "Goiko", True),
        ("Mediterranea S.L.", "Mediterranea", True),
        ("Óptica 2000", "optica 2000", True),
        ("Galp", "Galp Energia España SA", True),
        ("Galp", "Repsol", False),
        ("Goiko", "Goiko Grill Bar", True),
        ("", "Goiko", False),
    ],
)
def test_same_merchant(a, b, same):
    assert policy.same_merchant(a, b) is same


# --- run_tool -----------------------------------------------------------------------

def test_run_tool_dispatches():
    assert policy.run_tool("get_trip", {"trip_id": "T-101"})["destination"] == "Madrid"


def test_run_tool_never_raises():
    assert "error" in policy.run_tool("delete_ledger", {})
    assert "error" in policy.run_tool("get_trip", {})
    assert "error" in policy.run_tool("get_trip", {"trip_id": "T-101", "extra": 1})
    assert "error" in policy.run_tool("check_duplicate", None)


def test_tool_results_are_json():
    for name, args in [
        ("get_trip", {"trip_id": "T-101"}),
        ("get_policy", {"category": "meals"}),
        ("check_duplicate", {"merchant": "Galp", "date": "2026-10-09", "total": 52.16}),
    ]:
        json.dumps(policy.run_tool(name, args), allow_nan=False)
