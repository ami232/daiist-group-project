"""Unit tests for receipts/agent.py with a scripted fake Gemini: the tool loop, limits, errors, cache."""

import json
import re
import typing
from pathlib import Path

import pytest
from google.genai import types

from receipts import agent, llm, policy, rules, vision

CONF = {k: 0.95 for k in vision.Confidence.model_fields}


def fields(**overrides) -> vision.VisionFields:
    base = {
        "is_receipt": True, "document_type": "invoice", "merchant": "Goiko", "city": "Madrid",
        "category": "meals", "date": "2026-11-23", "time": "16:56", "total": 68.3,
        "currency": "EUR", "vat": 6.21, "diners": 4, "confidence": CONF,
    }
    return vision.VisionFields.model_validate({**base, **overrides})


def tool_round(*calls) -> types.GenerateContentResponse:
    parts = [types.Part(function_call=types.FunctionCall(name=n, args=a, id=f"call_{i}")) for i, (n, a) in enumerate(calls)]
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=900, candidates_token_count=40),
    )


def answer(recommendation="pending_review", codes=("CLIENT_MEAL_SUSPECTED",), explanation="Burgers for 4.") -> types.GenerateContentResponse:
    text = json.dumps({"recommendation": recommendation, "reason_codes": list(codes), "explanation": explanation})
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=text)]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=1200, candidates_token_count=60),
    )


THREE_TOOLS = tool_round(
    ("get_trip", {"trip_id": "T-105"}),
    ("get_policy", {"category": "meals"}),
    ("check_duplicate", {"merchant": "Goiko", "date": "2026-11-23", "total": 68.3}),
)


@pytest.fixture
def gemini(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.delenv("DISABLE_CACHE", raising=False)
    policy.reload()

    class Fake:
        def __init__(self):
            self.models, self.script, self.sent = self, [], []

        def generate_content(self, model, contents, config=None):
            self.sent.append((list(contents), config))
            return self.script.pop(0)

    fake = Fake()
    monkeypatch.setattr(llm, "_client", lambda: fake)
    return fake


def test_the_usual_two_rounds(gemini):
    gemini.script = [THREE_TOOLS, answer()]
    a = agent.decide(fields(), "T-105")
    assert a.error is None and a.rounds == 2
    assert a.recommendation == "pending_review" and a.reason_codes == ["CLIENT_MEAL_SUSPECTED"]
    assert a.tool_calls == ["get_trip", "get_policy", "check_duplicate"]
    assert a.usage["in"] == 900 + 1200 and a.usage["out"] == 100 and a.usage["eur"] > 0


def test_the_tool_results_go_back_to_the_model(gemini):
    gemini.script = [THREE_TOOLS, answer()]
    agent.decide(fields(), "T-105")
    second_call = gemini.sent[1][0]
    replies = second_call[-1].parts
    assert [p.function_response.name for p in replies] == ["get_trip", "get_policy", "check_duplicate"]
    assert replies[0].function_response.response["destination"] == "Madrid"
    assert replies[0].function_response.id == "call_0"
    goiko = replies[2].function_response.response
    assert goiko["duplicate"] is False and goiko["same_merchant_other_date_or_total"][0]["date"] == "2026-11-24"


def test_the_model_sees_fields_and_confidences_only(gemini):
    gemini.script = [answer()]
    agent.decide(fields(), "T-105")
    first, config = gemini.sent[0]
    message = first[0].parts[0].text
    payload = json.loads(message.split("\n", 1)[1])
    assert payload["trip_id"] == "T-105" and payload["receipt"]["total"] == 68.3
    assert payload["confidence"]["total"] == 0.95
    assert all(p.inline_data is None for p in first[0].parts)  # no image
    assert config.automatic_function_calling.disable is True
    assert config.response_schema is agent.AgentAnswer


def test_tool_limit_is_a_tool_error(gemini):
    gemini.script = [tool_round(("get_trip", {"trip_id": "T-105"}))] * agent.MAX_ROUNDS
    a = agent.decide(fields(), "T-105")
    assert a.recommendation is None and "limit" in a.error and a.rounds == agent.MAX_ROUNDS
    assert rules.apply(fields(), [], "T-105", a.as_input()).reason_codes == ["TOOL_ERROR"]


def test_a_bad_tool_call_is_answered_with_an_error_not_a_crash(gemini):
    gemini.script = [tool_round(("get_trip", {"trip": "T-105"})), answer()]
    a = agent.decide(fields(), "T-105")
    assert a.error is None
    assert "error" in gemini.sent[1][0][-1].parts[0].function_response.response


def test_invented_codes_are_an_invalid_answer(gemini):
    gemini.script = [answer(codes=["VALID_TRIP"]), answer(codes=["VALID_TRIP"])]
    a = agent.decide(fields(), "T-105")
    assert a.error and a.recommendation is None and a.usage["in"] == 2400  # both attempts billed


def test_invalid_once_then_valid(gemini):
    gemini.script = [answer(codes=["VALID_TRIP"]), answer()]
    assert agent.decide(fields(), "T-105").recommendation == "pending_review"


def test_gemini_failure_is_a_tool_error(gemini, monkeypatch):
    monkeypatch.setattr(llm, "_client", lambda: (_ for _ in ()).throw(llm.LLMError("GEMINI_API_KEY is not set")))
    a = agent.decide(fields(), "T-105")
    assert a.error and "GEMINI_API_KEY" in a.error
    assert rules.apply(fields(), [], "T-105", a.as_input()).decision == "pending_review"


def test_a_cached_run_replays_exactly_and_costs_nothing(gemini):
    gemini.script = [THREE_TOOLS, answer()]
    first = agent.decide(fields(), "T-105")
    again = agent.decide(fields(), "T-105")  # the script is empty: any live call would fail
    assert again.cache_hit and not first.cache_hit
    assert again.as_input() == first.as_input() and again.tool_calls == first.tool_calls
    assert again.usage["eur"] == 0 and again.usage["live"]["in"] == first.usage["in"]


def test_another_variant_or_trip_is_another_run(gemini):
    gemini.script = [answer(), answer(), answer()]
    agent.decide(fields(), "T-105", "balanced")
    agent.decide(fields(), "T-105", "strict")
    agent.decide(fields(), "T-101", "balanced")
    assert len(gemini.sent) == 3


def test_variants_have_their_own_style():
    prompts = {v: agent.system_prompt(v) for v in agent.VARIANTS}
    assert all(p.startswith("You are the policy agent") for p in prompts.values())
    assert "STYLE: strict" in prompts["strict"] and "STYLE: lenient" in prompts["lenient"]
    assert len(set(prompts.values())) == 3


def test_no_vision_fields_no_call(gemini):
    a = agent.decide(None, "T-105")
    assert a.error and a.rounds == 0 and gemini.sent == []


def test_unknown_variant():
    with pytest.raises(ValueError):
        agent.decide(fields(), "T-105", "reckless")


def test_get_policy_offers_the_policy_categories():
    decl = agent._declarations()[1]
    assert decl["parameters_json_schema"]["properties"]["category"]["enum"] == policy.categories()
    assert [d["name"] for d in agent._declarations()] == list(policy.TOOLS)


def test_reason_codes_are_those_of_design_7_4():
    design = (Path(__file__).resolve().parent.parent / "docs" / "design.md").read_text(encoding="utf-8")
    table = design.split("### 7.4 Reason codes")[1].split("###")[0]
    documented = set()
    for line in table.splitlines():
        if line.startswith("|"):
            documented |= set(re.findall(r"`([A-Z_]+)`", line.split("|")[1]))
    assert set(typing.get_args(agent.ReasonCode)) == documented


def test_summary_is_loggable(gemini):
    gemini.script = [THREE_TOOLS, answer()]
    s = agent.decide(fields(), "T-105").summary()
    json.dumps(s, allow_nan=False)
    assert s["tool_calls"] == ["get_trip", "get_policy", "check_duplicate"] and s["variant"] == "balanced"
