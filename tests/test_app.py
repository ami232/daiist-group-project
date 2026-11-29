"""App tab handlers (REQ-1, REQ-7, REQ-9), with serve() replaced: no Gemini, no logs."""

import hashlib
import os
import tempfile
import typing
from pathlib import Path

import gradio as gr
import pytest

os.environ.setdefault("LOG_DIR", tempfile.mkdtemp(prefix="test-logs-"))  # never the real logs
import app  # noqa: E402
from receipts import agent  # noqa: E402

PHOTO = Path(__file__).resolve().parent.parent / "eval" / "inputs" / "r15a.jpg"


def record(decision="to_pay", amount=18.54, codes=("OK",), **extra) -> dict:
    fields = {"is_receipt": True, "document_type": "invoice", "merchant": "MIGAMIA", "city": "Madrid",
              "category": "meals", "date": "2026-11-26", "time": "19:10", "total": 18.54,
              "currency": "EUR", "vat": 1.69, "diners": None}
    base = {
        "id": "abc123", "decision": decision, "amount_eur": amount, "reason_codes": list(codes),
        "review": decision == "pending_review", "variant": "balanced", "bandit_state": "not_built",
        "trip_id": "T-101", "latency_s": 2.34, "cost_eur": 0.0022, "tokens": 4800, "cache_hit": False,
        "outputs": {
            "quality": {"passed": True, "failed": []},
            "vision": {"fields": fields, "confidence": {k: 0.9 for k in fields}, "eur": 0.001, "error": None},
            "agent": {"explanation": "Bakery on day 2 of the trip.", "eur": 0.0012, "error": None},
            "guardrails": {"proposed_eur": amount},
        },
    }
    return base | extra


@pytest.fixture
def served(monkeypatch):
    """Replace serve(): remember the path it got, and the file's name and hash at that moment."""
    seen = {}

    def fake_serve(path):
        p = Path(path)
        seen.update(path=p, name=p.name, sha=hashlib.sha256(p.read_bytes()).hexdigest())
        return record()

    monkeypatch.setattr(app, "serve", fake_serve)
    return seen


def test_run_copies_the_photo_as_upload_trip(served):
    app.on_run(str(PHOTO), "T-103")
    assert served["name"] == "upload__T-103.jpg"
    assert served["sha"] == hashlib.sha256(PHOTO.read_bytes()).hexdigest()  # byte for byte: same cache key
    assert not served["path"].exists()  # the temporary copy is gone afterwards
    assert PHOTO.exists()


def test_run_needs_a_photo_and_a_trip(served):
    with pytest.raises(gr.Error):
        app.on_run(None, "T-101")
    with pytest.raises(gr.Error):
        app.on_run(str(PHOTO), None)
    assert served == {}


def test_the_api_keeps_the_filename(served):
    path = PHOTO.parent / "r15a__T-101.jpg"
    app.on_run_api(str(path))
    assert served["name"] == "r15a__T-101.jpg"


def test_an_unreadable_file_is_an_error_not_a_crash(tmp_path):
    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(gr.Error):
        app.on_run(str(bad), "T-101")


def test_to_pay_shows_the_amount_and_the_cap():
    headline, reasons, *_ = app.render(record(amount=26.67, codes=["OVER_CAP"]))
    assert "To pay: €26.67" in headline and "€18.54" in headline
    assert "**OVER_CAP**" in reasons and "cap" in reasons


def test_pending_review_is_said_clearly():
    headline, reasons, *_ = app.render(record("pending_review", 0.0, ["CLIENT_MEAL_SUSPECTED"]))
    assert "Pending review" in headline and "A person must check" in headline
    assert "3 or more people" in reasons


def test_rejected():
    headline, *_ = app.render(record("rejected", 0.0, ["CATEGORY_NOT_ALLOWED"]))
    assert "Rejected" in headline


def test_every_output_req_7_asks_for():
    headline, reasons, explanation, fields, details, rid, note = app.render(record())
    assert list(fields["Field"])[:3] == ["is receipt", "document type", "merchant"]
    assert "MIGAMIA" in set(fields["Value"]) and "0.90" in set(fields["Confidence"])
    assert explanation == "Bakery on day 2 of the trip."
    assert "balanced" in details and "2.3 s" in details and "€0.0022" in details
    assert rid == "abc123" and note == ""


def test_errors_are_shown_with_the_explanation():
    r = record("pending_review", 0.0, ["TOOL_ERROR"])
    r["outputs"]["vision"] = {"fields": None, "confidence": None, "eur": 0.0, "error": "GEMINI_API_KEY is not set"}
    r["outputs"]["agent"] = {"explanation": "", "eur": 0.0, "error": "no vision fields to check"}
    _, _, explanation, fields, *_ = app.render(r)
    assert "GEMINI_API_KEY" in explanation  # REQ-18.5: say which key
    assert "could not be read" in fields["Field"][0]


def test_every_reason_code_has_an_explanation():
    assert set(app.REASONS) == set(typing.get_args(agent.ReasonCode))


def test_the_trip_dropdown_lists_the_register():
    choices = app.trip_choices()
    assert len(choices) == 16 and choices[0][1] == "T-101"
    assert choices[0][0].startswith("T-101 · Madrid · 2026-11-25 → 2026-11-27")


def test_feedback_needs_a_request(monkeypatch):
    saved = []
    monkeypatch.setattr(app.logbook, "log_feedback", lambda rid, v: saved.append((rid, v)))
    assert app.on_feedback("", +1) == "" and saved == []
    assert "👎" in app.on_feedback("abc123", -1) and saved == [("abc123", -1)]
