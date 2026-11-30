"""pipeline.run() end to end with a fake Gemini: the record, the trip ID, errors, features (REQ-1.3, REQ-8)."""

import json
import math

import numpy as np
import pytest
from google.genai import types
from PIL import Image

import logbook
import pipeline
from receipts import agent, llm, policy, vision

CONF = {k: 0.95 for k in vision.Confidence.model_fields}
LUNCH = {
    "is_receipt": True, "document_type": "invoice", "merchant": "Casa Paco", "city": "Madrid",
    "category": "meals", "date": "2026-11-26", "time": "14:30", "total": 20.0,
    "currency": "EUR", "vat": 1.82, "diners": 1, "confidence": CONF,
}


def reply(payload, tokens_in=1000, tokens_out=100):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=json.dumps(payload))]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=tokens_in, candidates_token_count=tokens_out),
    )


@pytest.fixture
def gemini(tmp_path, monkeypatch):
    """Answers the vision call with `vision_answer` and the agent with `agent_answer`."""
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.delenv("DISABLE_CACHE", raising=False)
    policy.reload()

    class Fake:
        def __init__(self):
            self.models = self
            self.vision_answer = LUNCH
            self.agent_answer = {"recommendation": "to_pay", "reason_codes": ["OK"], "explanation": "Lunch on the trip."}
            self.calls = []

        def generate_content(self, model, contents, config=None):
            kind = "vision" if config.response_schema is vision.VisionFields else "agent"
            self.calls.append(kind)
            answer = self.vision_answer if kind == "vision" else self.agent_answer
            if isinstance(answer, Exception):
                raise answer
            return reply(answer, 1000 if kind == "vision" else 3000, 100)

    fake = Fake()
    monkeypatch.setattr(llm, "_client", lambda: fake)
    return fake


def photo(tmp_path, name="receipt__T-101.png", size=(600, 1000)) -> str:
    a = np.full((size[1], size[0]), 240, dtype=np.uint8)
    for y in range(40, size[1] - 40, 30):
        a[y : y + 8, 40 : size[0] - 40 : 3] = 20
    path = tmp_path / name
    Image.fromarray(a).convert("RGB").save(path)
    return str(path)


def test_a_record_the_logbook_accepts(gemini, tmp_path):
    r = pipeline.run(photo(tmp_path))
    full = {"id": "x", "timestamp": "t", "latency_s": 1.0} | r
    assert logbook.validate(full) == []
    assert set(r["outputs"]) == {"quality", "vision", "agent", "guardrails", "bandit"}  # a live request
    assert (r["decision"], r["amount_eur"], r["reason_codes"], r["review"]) == ("to_pay", 20.0, ["OK"], False)
    json.dumps(r, allow_nan=False)


def test_input_summary_has_no_personal_data(gemini, tmp_path):
    assert pipeline.run(photo(tmp_path))["input_summary"] == "receipt image 600x1000, trip T-101"


def test_tokens_and_cost_add_up_both_components(gemini, tmp_path):
    r = pipeline.run(photo(tmp_path))
    assert r["tokens"] == (1000 + 100) + (3000 + 100) and isinstance(r["tokens"], int)
    assert r["cost_eur"] == pytest.approx(llm.cost_eur(llm.MODEL, 1000, 100) + llm.cost_eur(llm.MODEL, 3000, 100))


def test_versions(gemini, tmp_path):
    v = pipeline.run(photo(tmp_path), variant="strict")["versions"]
    assert v["vision_prompt"] == vision.PROMPT_VERSION and v["agent_prompt"] == agent.PROMPT_VERSION
    assert v["variant"] == "strict" and v["policy"] == policy.POLICY_VERSION
    assert {"vision_model", "agent_model", "bandit", "rules", "quality"} <= set(v)


def test_features_are_numbers_never_nan(gemini, tmp_path):
    f = pipeline.run(photo(tmp_path))["features"]
    assert set(f) == {"brightness", "contrast", "blur", "min_confidence", "is_eur", "log_total", "n_missing"}
    assert all(isinstance(x, float) and math.isfinite(x) for x in f.values())
    assert f["is_eur"] == 1.0 and f["n_missing"] == 0.0 and f["log_total"] == pytest.approx(math.log1p(20.0), abs=1e-4)


def test_missing_fields_drop_their_features(gemini, tmp_path):
    gemini.vision_answer = LUNCH | {"total": None, "currency": None, "city": None}
    r = pipeline.run(photo(tmp_path))
    assert "log_total" not in r["features"] and "is_eur" not in r["features"]
    assert r["features"]["n_missing"] == 3.0 and r["decision"] == "pending_review"


def test_a_vision_failure_is_logged_and_reviewed(gemini, tmp_path):
    gemini.vision_answer = {"is_receipt": True}  # invalid twice → TOOL_ERROR
    r = pipeline.run(photo(tmp_path))
    assert r["decision"] == "pending_review" and "TOOL_ERROR" in r["reason_codes"]
    assert gemini.calls == ["vision", "vision"]  # no agent call without fields
    assert "min_confidence" not in r["features"] and "brightness" in r["features"]
    assert r["tokens"] == 2 * 1100  # the failed attempts are still counted


@pytest.mark.parametrize(
    "name, trip",
    [
        ("r15a__T-101.jpg", "T-101"),
        ("upload__t-104.png", "T-104"),
        ("my__receipt__T-112.jpeg", "T-112"),  # the last __ counts
        ("receipt.jpg", None),
        ("receipt__T-1.jpg", None),
        ("receipt__Trip-101.jpg", None),
    ],
)
def test_trip_id_from_the_filename(name, trip):
    assert pipeline.trip_id_from(name) == trip


def test_no_trip_goes_to_review(gemini, tmp_path):
    r = pipeline.run(photo(tmp_path, "receipt.png"))
    assert r["decision"] == "pending_review" and r["reason_codes"][0] == "NO_TRIP"
    assert r["trip_id"] is None and r["input_summary"].endswith("trip none")


def test_an_unknown_trip_goes_to_review(gemini, tmp_path):
    assert pipeline.run(photo(tmp_path, "r__T-999.png"))["reason_codes"][0] == "NO_TRIP"


def test_live_requests_get_a_variant_and_evaluation_a_fixed_one(gemini, tmp_path):
    live = pipeline.run(photo(tmp_path))
    fixed = pipeline.run(photo(tmp_path), variant=pipeline.EVAL_VARIANT)
    assert live["variant"] in agent.VARIANTS and live["bandit_state"] in ("thompson", "prior_only")
    assert set(live["outputs"]["bandit"]["draws"]) == set(agent.VARIANTS)
    assert live["versions"]["bandit"] == "thompson-v1"
    assert fixed["variant"] == "balanced" and fixed["bandit_state"] == "fixed"
    assert "bandit" not in fixed["outputs"]


def test_the_second_run_comes_from_the_cache(gemini, tmp_path):
    path = photo(tmp_path)
    first = pipeline.run(path, variant="balanced")
    again = pipeline.run(path, variant="balanced")
    assert not first["cache_hit"] and again["cache_hit"] and again["cost_eur"] == 0.0
    assert again["decision"] == first["decision"] and len(gemini.calls) == 2


@pytest.mark.parametrize("raw", ["Lunch for two at Casa Paco, 20 euros", "eval/inputs/nope__T-101.jpg"])
def test_text_or_a_missing_file_is_an_input_error(raw):
    with pytest.raises(pipeline.InputError):
        pipeline.run(raw)


def test_a_file_that_is_not_an_image(tmp_path):
    bad = tmp_path / "fake__T-101.jpg"
    bad.write_bytes(b"not a jpeg")
    with pytest.raises(pipeline.InputError):
        pipeline.run(str(bad))
    pdf = tmp_path / "invoice__T-101.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    with pytest.raises(pipeline.InputError):
        pipeline.run(str(pdf))


def test_eval_inputs_resolve_from_the_repo_root(gemini, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # run from elsewhere
    r = pipeline.run("eval/inputs/r15a__T-101.jpg")
    assert r["trip_id"] == "T-101" and r["input_summary"].startswith("receipt image 1536x2048")
