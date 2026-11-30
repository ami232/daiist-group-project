"""Guardrails: one test per reason code (design §7.4), plus the precedence of §7.3 (design §13)."""

import re
from pathlib import Path

import pytest

from receipts import policy, rules, vision

CONF = {k: 0.95 for k in vision.Confidence.model_fields}
PAY = {"recommendation": "to_pay", "reason_codes": ["OK"]}


def receipt(conf: dict | None = None, **overrides) -> vision.VisionFields:
    """A €20 lunch in Madrid on day 2 of T-101 (3 days by company car): pays as it is."""
    fields = {
        "is_receipt": True, "document_type": "invoice", "merchant": "Casa Paco", "city": "Madrid",
        "category": "meals", "date": "2026-11-26", "time": "14:30", "total": 20.0,
        "currency": "EUR", "vat": 1.82, "diners": 1, "confidence": {**CONF, **(conf or {})},
    }
    fields.update(overrides)
    return vision.VisionFields.model_validate(fields)


def decide(fields=None, quality_failed=None, trip_id="T-101", agent=PAY):
    return rules.apply(receipt() if fields is None else fields, quality_failed or [], trip_id, agent)


@pytest.fixture(autouse=True)
def fresh():
    policy.reload()


def test_the_baseline_receipt_pays_in_full():
    d = decide()
    assert (d.decision, d.amount_eur, d.reason_codes) == ("to_pay", 20.0, ["OK"])


# --- one test per code-owned reason code -----------------------------------------

def test_NOT_A_RECEIPT():
    d = decide(receipt(is_receipt=False, document_type="other"))
    assert d.decision == "rejected" and d.reason_codes == ["NOT_A_RECEIPT"] and d.amount_eur == 0.0


def test_CATEGORY_NOT_ALLOWED():
    d = decide(receipt(category="personal"))
    assert d.decision == "rejected" and "CATEGORY_NOT_ALLOWED" in d.reason_codes


@pytest.mark.parametrize("category", ["hotel", "train_flight"])
def test_CATEGORY_OUT_OF_SCOPE(category):
    d = decide(receipt(category=category))
    assert d.decision == "rejected" and "CATEGORY_OUT_OF_SCOPE" in d.reason_codes


def test_DATE_OUTSIDE_TRIP():
    d = decide(receipt(date="2026-11-29"))  # T-101 ends on the 27th: 2 days after
    assert d.decision == "rejected" and "DATE_OUTSIDE_TRIP" in d.reason_codes


def test_DUPLICATE():
    fuel = receipt(merchant="GALP", category="fuel", date="2026-10-09", total=52.16)
    d = decide(fuel, trip_id="T-109")
    assert d.decision == "rejected" and d.reason_codes == ["DUPLICATE"]


def test_NO_TRIP():
    d = decide(trip_id="T-999")
    assert d.decision == "pending_review" and "NO_TRIP" in d.reason_codes
    assert decide(trip_id=None).reason_codes[0] == "NO_TRIP"


def test_LOW_IMAGE_QUALITY():
    d = decide(quality_failed=["blur"])
    assert d.decision == "pending_review" and d.reason_codes == ["LOW_IMAGE_QUALITY"]
    assert "blur" in d.hits[0].detail


def test_LOW_CONFIDENCE():
    d = decide(receipt(conf={"total": 0.4}))
    assert d.decision == "pending_review" and d.reason_codes == ["LOW_CONFIDENCE"]


def test_low_confidence_on_a_field_no_rule_uses_is_fine():
    assert decide(receipt(conf={"city": 0.1, "diners": 0.2, "vat": 0.3})).decision == "to_pay"


def test_MISSING_FIELD():
    d = decide(receipt(date=None, time=None))  # c25, c26: photocopy cut at the bottom
    assert d.decision == "pending_review" and d.reason_codes == ["MISSING_FIELD"]


def test_NOT_EUR():
    d = decide(receipt(currency="USD", total=18.0))
    assert d.decision == "pending_review" and "NOT_EUR" in d.reason_codes


def test_DATE_NEAR_TRIP_EDGE():
    d = decide(receipt(date="2026-11-28"))  # 1 day after T-101
    assert d.decision == "pending_review" and d.reason_codes == ["DATE_NEAR_TRIP_EDGE"]


@pytest.mark.parametrize("time, odd", [("00:51", True), ("05:59", True), ("06:00", False), ("23:23", False)])
def test_ODD_HOUR(time, odd):
    assert ("ODD_HOUR" in decide(receipt(time=time)).reason_codes) is odd


def test_OVER_AUTO_LIMIT():
    d = decide(receipt(total=150.01))
    assert d.decision == "pending_review" and "OVER_AUTO_LIMIT" in d.reason_codes
    assert "OVER_AUTO_LIMIT" not in decide(receipt(total=150.0)).reason_codes


@pytest.mark.parametrize(
    "category, total, fires",
    [("fuel", 120.01, True), ("fuel", 120.0, False), ("taxi_transport", 61.0, True),
     ("supermarket", 15.5, True), ("supermarket", 14.0, False), ("unknown", 3.0, True)],
)
def test_OVER_CATEGORY_THRESHOLD(category, total, fires):
    d = decide(receipt(category=category, total=total))
    assert ("OVER_CATEGORY_THRESHOLD" in d.reason_codes) is fires


def test_TRANSPORT_MISMATCH():
    d = decide(receipt(category="fuel", total=58.73), trip_id="T-114")  # c27: fuel on a train trip
    assert d.decision == "pending_review" and d.reason_codes == ["TRANSPORT_MISMATCH"]
    assert decide(receipt(category="parking_tolls", total=12.0), trip_id="T-102").reason_codes == ["TRANSPORT_MISMATCH"]


def test_TOOL_ERROR_from_vision():
    d = rules.apply(None, [], "T-101", PAY)
    assert d.decision == "pending_review" and d.reason_codes == ["TOOL_ERROR"] and d.proposed_eur is None


@pytest.mark.parametrize(
    "agent",
    [None, {"error": "Gemini call failed"}, {"recommendation": "maybe"}, {"reason_codes": ["OK"]}],
)
def test_TOOL_ERROR_from_the_agent(agent):
    d = decide(agent=agent)
    assert d.decision == "pending_review" and d.reason_codes == ["TOOL_ERROR"]


def test_OVER_CAP():
    d = decide(receipt(total=59.5, date="2026-11-05"), trip_id="T-103")  # c14: €59.50 meal on a day trip
    assert (d.decision, d.amount_eur, d.reason_codes) == ("to_pay", 26.67, ["OVER_CAP"])
    assert decide(receipt(total=80.0)).amount_eur == 53.34  # overnight trip T-101


def test_AGENT_REQUESTED_REVIEW():
    d = decide(agent={"recommendation": "rejected", "reason_codes": ["CITY_MISMATCH"]})
    assert d.decision == "pending_review" and d.reason_codes == ["AGENT_REQUESTED_REVIEW", "CITY_MISMATCH"]


def test_an_agent_only_review_is_never_shown_as_OK():
    # c14 on strict (task 7.4): the agent's only code is OVER_CAP, which the code owns and drops
    d = decide(receipt(total=59.5, date="2026-11-05"), trip_id="T-103",
               agent={"recommendation": "pending_review", "reason_codes": ["OVER_CAP"]})
    assert (d.decision, d.reason_codes, d.ignored_agent_codes) == ("pending_review", ["AGENT_REQUESTED_REVIEW"], ["OVER_CAP"])
    assert d.proposed_eur == 26.67  # the reviewer still sees what would be paid


def test_an_agent_review_with_its_own_reason_gets_no_extra_code():
    d = decide(agent={"recommendation": "pending_review", "reason_codes": ["CITY_MISMATCH"]})
    assert d.reason_codes == ["CITY_MISMATCH"]


# --- the agent's codes ------------------------------------------------------------

@pytest.mark.parametrize("code", ["CLIENT_MEAL_SUSPECTED", "NOT_AN_INVOICE", "NOT_A_MEAL"])
def test_agent_review_codes_force_review_even_with_to_pay(code):
    d = decide(agent={"recommendation": "to_pay", "reason_codes": [code]})
    assert d.decision == "pending_review" and d.reason_codes == [code] and d.amount_eur == 0.0


def test_CITY_MISMATCH_follows_the_agent():
    ok = decide(agent={"recommendation": "to_pay", "reason_codes": ["CITY_MISMATCH"]})
    assert ok.decision == "to_pay" and ok.reason_codes == ["CITY_MISMATCH"]
    assert decide(agent={"recommendation": "pending_review", "reason_codes": ["CITY_MISMATCH"]}).review


def test_agent_pending_review():
    assert decide(agent={"recommendation": "pending_review", "reason_codes": []}).decision == "pending_review"


def test_code_owned_codes_from_the_agent_are_ignored():
    d = decide(agent={"recommendation": "to_pay", "reason_codes": ["DUPLICATE", "MADE_UP"]})
    assert d.decision == "to_pay" and d.reason_codes == ["OK"]
    assert d.ignored_agent_codes == ["DUPLICATE", "MADE_UP"]


# --- precedence (§7.3) ------------------------------------------------------------

def test_rejection_beats_review():
    # c17: glasses, personal, one day before the trip and over €150
    d = decide(receipt(category="personal", total=1534.0, date="2026-11-26"), trip_id="T-115")
    assert d.decision == "rejected"
    assert {"CATEGORY_NOT_ALLOWED", "DATE_NEAR_TRIP_EDGE", "OVER_AUTO_LIMIT"} <= set(d.reason_codes)


def test_rejection_beats_the_agent():
    d = decide(receipt(category="personal"), agent={"recommendation": "to_pay", "reason_codes": ["OK"]})
    assert d.decision == "rejected"


def test_a_rejection_on_a_doubtful_field_goes_to_review():
    d = decide(receipt(category="personal", conf={"category": 0.4}))
    assert d.decision == "pending_review" and {"CATEGORY_NOT_ALLOWED", "LOW_CONFIDENCE"} <= set(d.reason_codes)


def test_a_doubtful_non_receipt_goes_to_review():
    d = decide(receipt(is_receipt=False, conf={"is_receipt": 0.5}))
    assert d.decision == "pending_review" and d.reason_codes == ["NOT_A_RECEIPT", "LOW_CONFIDENCE"]


def test_a_confident_rejection_wins_even_with_another_doubtful_field():
    d = decide(receipt(category="personal", conf={"total": 0.3}))
    assert d.decision == "rejected"


def test_review_beats_the_agent_to_pay():
    assert decide(receipt(time="02:10")).decision == "pending_review"


def test_the_agent_can_never_reject_alone():
    for codes in (["OK"], ["CITY_MISMATCH"], []):
        assert decide(agent={"recommendation": "rejected", "reason_codes": codes}).decision == "pending_review"


def test_never_pays_more_than_the_cap_or_the_total():
    for total in (0.75, 26.67, 26.68, 53.34, 99.0):
        for trip_id in ("T-101", "T-103"):
            d = decide(receipt(total=total), trip_id=trip_id)
            if d.decision == "to_pay":
                assert d.amount_eur <= min(total, policy.cap("meals", policy.trip(trip_id)))


def test_review_and_rejection_pay_nothing_but_show_the_proposed_amount():
    d = decide(receipt(total=80.0, time="01:00"))
    assert d.amount_eur == 0.0 and d.proposed_eur == 53.34


def test_every_rule_that_fired_is_listed():
    d = decide(receipt(total=200.0, time="03:00", currency="GBP", date="2026-11-28"), quality_failed=["contrast"])
    assert {"LOW_IMAGE_QUALITY", "NOT_EUR", "ODD_HOUR", "OVER_AUTO_LIMIT", "DATE_NEAR_TRIP_EDGE"} <= set(d.reason_codes)
    assert len(d.reason_codes) == len(set(d.reason_codes))


def test_summary_is_loggable():
    import json

    s = decide(receipt(total=59.5, date="2026-11-05"), trip_id="T-103").summary()
    json.dumps(s, allow_nan=False)
    assert s["decision"] == "to_pay" and s["hits"][-1]["code"] == "OVER_CAP"


def test_every_code_in_design_7_4_is_handled():
    """The codes in docs/design.md §7.4 are exactly those rules.py can produce or accept."""
    design = (Path(__file__).resolve().parent.parent / "docs" / "design.md").read_text(encoding="utf-8")
    table = design.split("### 7.4 Reason codes")[1].split("###")[0]
    documented = set()
    for line in table.splitlines():
        documented |= set(re.findall(r"`([A-Z_]+)`", line.split("|")[1] if line.startswith("|") else ""))
    source = (Path(rules.__file__)).read_text(encoding="utf-8")
    produced = set(re.findall(r'"([A-Z][A-Z_]+)"', source)) - {"EUR"}
    assert documented == produced | rules.AGENT_CODES
