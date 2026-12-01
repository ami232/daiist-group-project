"""Unit tests for receipts/vision.py with a fake Gemini: schema, tidying, privacy, errors, cache key."""

import json

import pytest
from google.genai import types
from pydantic import ValidationError

from receipts import llm, quality, vision

CONF = {k: 0.9 for k in vision.Confidence.model_fields}


def answer(**overrides) -> dict:
    fields = {
        "is_receipt": True, "document_type": "invoice", "merchant": "Goiko", "city": "Madrid",
        "category": "meals", "date": "2026-11-23", "time": "16:56", "total": 68.3,
        "currency": "EUR", "vat": 6.21, "diners": 3, "confidence": dict(CONF),
    }
    fields.update(overrides)
    return fields


def reply(payload) -> types.GenerateContentResponse:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=text)]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=1100, candidates_token_count=120),
    )


def fake_quality() -> quality.Quality:
    return quality.Quality(passed=True, failed=[], stats={}, jpeg=b"\xff\xd8jpeg", source_sha256="ab" * 32)


@pytest.fixture
def gemini(tmp_path, monkeypatch):
    """Replace the Gemini client with a script of replies; record what it was sent."""
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.delenv("DISABLE_CACHE", raising=False)
    sent = []

    class Fake:
        models = None
        script: list = []

        def generate_content(self, model, contents, config=None):
            sent.append((model, contents, config))
            return self.script.pop(0)

    fake = Fake()
    fake.models = fake
    monkeypatch.setattr(llm, "_client", lambda: fake)
    fake.sent = sent
    return fake


def test_a_valid_answer(gemini):
    gemini.script = [reply(answer())]
    v = vision.extract(fake_quality())
    assert v.error is None and not v.cache_hit
    assert v.fields.total == 68.3 and v.fields.diners == 3 and v.fields.document_type == "invoice"
    assert v.usage["in"] == 1100


def test_what_gemini_is_sent(gemini):
    gemini.script = [reply(answer())]
    vision.extract(fake_quality())
    model, contents, config = gemini.sent[0]
    assert model == llm.MODEL
    assert contents[0].inline_data.mime_type == "image/jpeg" and contents[0].inline_data.data == b"\xff\xd8jpeg"
    assert config.response_schema is vision.VisionFields and config.temperature == 0.0
    assert "Never transcribe card numbers" in config.system_instruction  # REQ-4.1


def test_the_second_call_comes_from_the_cache(gemini):
    gemini.script = [reply(answer())]
    vision.extract(fake_quality())
    again = vision.extract(fake_quality())
    assert again.cache_hit and again.usage["eur"] == 0 and again.fields.total == 68.3


def test_invalid_json_twice_is_a_tool_error_with_its_cost(gemini):
    gemini.script = [reply("not json"), reply({"is_receipt": True})]
    v = vision.extract(fake_quality())
    assert v.fields is None and "Gemini call failed" in v.error
    assert v.usage["in"] == 2200 and v.summary()["tokens"] == 2 * (1100 + 120)


def test_invalid_once_then_valid(gemini):
    gemini.script = [reply({"is_receipt": True}), reply(answer())]
    assert vision.extract(fake_quality()).fields.total == 68.3


def test_no_image_no_call(gemini):
    v = vision.extract(quality.Quality(passed=False, failed=["unreadable"]))
    assert v.fields is None and v.error and gemini.sent == []


def test_badly_formatted_values_become_null_with_zero_confidence():
    f = vision.VisionFields.model_validate(
        answer(date="23/11/2026", time="25:99", currency="euros", total=-3.0, diners=0)
    )
    assert (f.date, f.time, f.currency, f.total, f.diners) == (None, None, None, None, None)
    assert f.confidence.date == f.confidence.time == f.confidence.currency == f.confidence.total == 0.0


def test_formats_that_are_fixed():
    f = vision.VisionFields.model_validate(answer(time="9.05", currency=" eur "))
    assert f.time == "09:05" and f.currency == "EUR"
    assert vision.VisionFields.model_validate(answer(currency="€")).currency == "EUR"


def test_card_numbers_and_personal_ids_are_removed():
    f = vision.VisionFields.model_validate(
        answer(merchant="Bar Paco 4111 1111 1111 1111", city="Madrid 12345678Z")
    )
    assert f.merchant == "Bar Paco" and f.city == "Madrid"
    assert vision.VisionFields.model_validate(answer(merchant="**** 1234")).merchant is None
    assert vision.VisionFields.model_validate(answer(merchant="Optica 2000")).merchant == "Optica 2000"


def test_missing_keys_and_bad_categories_are_rejected():
    with pytest.raises(ValidationError):
        vision.VisionFields.model_validate({k: v for k, v in answer().items() if k != "diners"})
    with pytest.raises(ValidationError):
        vision.VisionFields.model_validate(answer(category="restaurant"))
    with pytest.raises(ValidationError):
        vision.VisionFields.model_validate(answer(confidence={**CONF, "total": 1.4}))


def test_nulls_are_allowed():
    f = vision.VisionFields.model_validate(
        answer(is_receipt=False, document_type="other", merchant=None, city=None, category="unknown",
               date=None, time=None, total=None, currency=None, vat=None, diners=None)
    )
    assert f.total is None and not f.is_receipt


def test_summary_is_loggable_and_has_no_image(gemini):
    gemini.script = [reply(answer())]
    s = vision.extract(fake_quality()).summary()
    text = json.dumps(s, allow_nan=False)
    assert "jpeg" not in text and s["fields"]["total"] == 68.3 and "confidence" not in s["fields"]
    assert set(s) >= {"fields", "confidence", "tokens", "eur", "s", "cache_hit", "error"}


def test_min_confidence():
    f = vision.VisionFields.model_validate(answer(confidence={**CONF, "total": 0.4, "city": 0.1}))
    assert f.min_confidence() == 0.4  # city does not decide anything
    cut = vision.VisionFields.model_validate(answer(date=None, confidence={**CONF, "date": 0.0}))
    assert cut.min_confidence() == 0.9  # a missing date counts in n_missing, not here


def test_cache_key_ignores_line_endings_and_changes_with_the_prompt():
    sha = "ab" * 32
    assert vision.cache_key(sha, "a\nb") == vision.cache_key(sha, "a\nb")
    assert vision.cache_key(sha, "a\nb") != vision.cache_key(sha, "a\nc")
    assert "\r" not in vision.prompt_text()


def test_the_schema_converts_for_gemini():
    from google import genai
    from google.genai import _transformers

    schema = _transformers.t_schema(genai.Client(api_key="x")._api_client, vision.VisionFields)
    dumped = schema.model_dump(exclude_none=True)
    assert set(dumped["required"]) == set(vision.VisionFields.model_fields)
    assert dumped["properties"]["category"]["enum"][0] == "meals"
