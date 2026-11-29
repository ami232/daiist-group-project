"""Unit tests for receipts/llm.py with a fake Gemini client: no network, no key, no waiting."""

import json

import pytest
from google.genai import errors, types

from receipts import llm


def reply(text: str = '{"total": 23.5}', tokens_in: int = 1000, tokens_out: int = 50, thinking: int = 10):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=text)]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=tokens_in, candidates_token_count=tokens_out, thoughts_token_count=thinking
        ),
    )


class FakeClient:
    """Plays back a script of responses or exceptions, one per generate_content call."""

    def __init__(self, *script):
        self.script = list(script)
        self.calls = 0
        self.models = self

    def generate_content(self, model, contents, config=None):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def must_be_json(response):
    json.loads(response.text)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.delenv("DISABLE_CACHE", raising=False)
    monkeypatch.setattr(llm, "_CLIENT", None)


def use(monkeypatch, client):
    monkeypatch.setattr(llm, "_client", lambda: client)
    return client


def test_cost_counts_thinking_as_output():
    eur_in, eur_out = llm.PRICES[llm.MODEL]
    assert llm.cost_eur(llm.MODEL, 1000, 60) == pytest.approx((1000 * eur_in + 60 * eur_out) / 1e6)


def test_live_call_reports_tokens_and_eur(monkeypatch):
    use(monkeypatch, FakeClient(reply()))
    response, usage, seconds, hit = llm.call(llm.MODEL, "x")
    assert not hit and response.text == '{"total": 23.5}'
    assert (usage["in"], usage["out"]) == (1000, 60)
    assert usage["eur"] == pytest.approx(llm.cost_eur(llm.MODEL, 1000, 60))
    assert usage["live"]["in"] == 1000 and seconds >= 0


def test_retries_once_on_503_and_sums_nothing_for_the_failed_attempt(monkeypatch):
    client = use(monkeypatch, FakeClient(errors.ServerError(503, {"error": {"message": "busy"}}), reply()))
    _, usage, _, _ = llm.call(llm.MODEL, "x")
    assert client.calls == 2 and usage["in"] == 1000


def test_gives_up_after_one_retry(monkeypatch):
    busy = errors.ServerError(503, {"error": {"message": "busy"}})
    client = use(monkeypatch, FakeClient(busy, busy, reply()))
    with pytest.raises(llm.LLMError, match="503"):
        llm.call(llm.MODEL, "x")
    assert client.calls == 2


def test_no_retry_on_400(monkeypatch):
    client = use(monkeypatch, FakeClient(errors.ClientError(400, {"error": {"message": "bad"}}), reply()))
    with pytest.raises(llm.LLMError):
        llm.call(llm.MODEL, "x")
    assert client.calls == 1


def test_no_retry_when_429_asks_for_a_long_wait(monkeypatch):
    quota = errors.ClientError(429, {"error": {"message": "quota", "details": [{"retryDelay": "45s"}]}})
    client = use(monkeypatch, FakeClient(quota, reply()))
    with pytest.raises(llm.LLMError, match="45"):
        llm.call(llm.MODEL, "x")
    assert client.calls == 1


def test_retries_429_with_a_short_wait(monkeypatch):
    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    quota = errors.ClientError(429, {"error": {"message": "quota", "details": [{"retryDelay": "7s"}]}})
    use(monkeypatch, FakeClient(quota, reply()))
    llm.call(llm.MODEL, "x")
    assert waits == [7.0]


def test_patient_runs_wait_out_the_quota_without_using_the_retry(monkeypatch):
    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    monkeypatch.setattr(llm, "PATIENT", True)
    quota = errors.ClientError(429, {"error": {"message": "quota", "details": [{"retryDelay": "45s"}]}})
    busy = errors.ServerError(503, {"error": {"message": "busy"}})
    client = use(monkeypatch, FakeClient(quota, quota, busy, reply()))
    _, usage, seconds, _ = llm.call(llm.MODEL, "x")
    assert client.calls == 4  # 2 quota waits, then the 503 still gets its one retry
    assert waits[:2] == [46.0, 46.0] and usage["in"] == 1000
    assert usage["live"]["seconds"] < 1  # the waits are not latency


def test_patient_runs_give_up_after_too_many_quota_waits(monkeypatch):
    monkeypatch.setattr(llm, "PATIENT", True)
    quota = errors.ClientError(429, {"error": {"message": "daily quota"}})
    client = use(monkeypatch, FakeClient(*[quota] * (llm.QUOTA_WAITS + 2)))
    with pytest.raises(llm.LLMError, match="429"):
        llm.call(llm.MODEL, "x")
    assert client.calls == llm.QUOTA_WAITS + 2  # the waits, then the call and its one retry


def test_invalid_json_is_retried_charged_and_not_cached(monkeypatch):
    client = use(monkeypatch, FakeClient(reply("not json"), reply()))
    _, usage, _, _ = llm.call(llm.MODEL, "x", cache_key="k", component="vision", check=must_be_json)
    assert client.calls == 2
    assert usage["in"] == 2000  # both attempts were billed
    files = list((llm.CACHE_DIR / "vision").glob("*.json"))
    assert len(files) == 1 and "not json" not in files[0].read_text(encoding="utf-8")


def test_invalid_twice_raises_with_the_cost(monkeypatch):
    use(monkeypatch, FakeClient(reply("nope"), reply("nope")))
    with pytest.raises(llm.LLMError) as caught:
        llm.call(llm.MODEL, "x", cache_key="k", check=must_be_json)
    assert caught.value.usage["in"] == 2000 and caught.value.usage["eur"] > 0
    assert not llm.CACHE_DIR.exists()


def test_cache_hit_costs_nothing_and_needs_no_key(monkeypatch):
    use(monkeypatch, FakeClient(reply()))
    first, usage1, _, hit1 = llm.call(llm.MODEL, "x", cache_key="k", component="vision")

    def no_client():
        raise llm.LLMError("GEMINI_API_KEY is not set")

    monkeypatch.setattr(llm, "_client", no_client)
    again, usage2, _, hit2 = llm.call(llm.MODEL, "x", cache_key="k", component="vision")
    assert (hit1, hit2) == (False, True)
    assert again.text == first.text
    assert (usage2["in"], usage2["out"], usage2["eur"]) == (0, 0, 0.0)
    assert usage2["live"]["in"] == usage1["in"] and usage2["live"]["eur"] == usage1["eur"]


def test_model_is_part_of_the_key(monkeypatch):
    client = use(monkeypatch, FakeClient(reply(), reply()))
    llm.call(llm.MODEL, "x", cache_key="k")
    llm.call("gemini-3.6-flash", "x", cache_key="k")
    assert client.calls == 2


def test_disable_cache_skips_reading_and_writing(monkeypatch):
    client = use(monkeypatch, FakeClient(reply(), reply()))
    monkeypatch.setenv("DISABLE_CACHE", "1")
    llm.call(llm.MODEL, "x", cache_key="k")
    _, _, _, hit = llm.call(llm.MODEL, "x", cache_key="k")
    assert client.calls == 2 and not hit and not llm.CACHE_DIR.exists()


def test_a_cached_answer_that_now_fails_check_is_a_miss(monkeypatch):
    client = use(monkeypatch, FakeClient(reply("old"), reply()))
    llm.call(llm.MODEL, "x", cache_key="k")
    _, _, _, hit = llm.call(llm.MODEL, "x", cache_key="k", check=must_be_json)
    assert client.calls == 2 and not hit


def test_function_calls_survive_the_cache(monkeypatch):
    call = types.Part(function_call=types.FunctionCall(name="get_trip", args={"trip_id": "T-101"}))
    tool_reply = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[call]))]
    )
    use(monkeypatch, FakeClient(tool_reply))
    llm.call(llm.MODEL, "x", cache_key="agent-round-1", component="agent")
    cached, _, _, hit = llm.call(llm.MODEL, "x", cache_key="agent-round-1", component="agent")
    assert hit and cached.function_calls[0].args == {"trip_id": "T-101"}


def test_missing_key_is_a_clear_llm_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr("env.load_env", lambda: None)
    with pytest.raises(llm.LLMError, match="GEMINI_API_KEY"):
        llm.call(llm.MODEL, "x")


def test_make_key_is_stable_and_unambiguous():
    assert llm.make_key(b"img", "vision_v1") == llm.make_key(b"img", "vision_v1")
    assert llm.make_key("ab", "c") != llm.make_key("a", "bc")
    assert llm.make_key({"b": 1, "a": 2}) == llm.make_key({"a": 2, "b": 1})
