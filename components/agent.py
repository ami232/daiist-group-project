"""
Component B — agentic LLM: turns component A's risk assessment into an action plan.

OWNER: Julián. A Gemini agent with tools (function calling) that reads component A's
output, checks the intervention catalogue, eligibility and capacity, and returns a
structured plan (response_schema). Design reused from Julián's assignment 3 agent
(github.com/julianconsuegraa/daiist-assignment-3): retries plus a fallback model, a call
limit, and guardrails in code that check the model's answer before anyone sees it.

Input  : the validated student record and component A's output (see pipeline.py).
Output : {
    "decision": "intervene" | "no_action",
    "intervention": one of the ids in interventions.json,
    "priority": "high" | "medium" | "low" | "none",
    "rationale": str,          # why this intervention, citing A's factors
    "brief": str,              # 3-5 sentences for the tutor who will contact the student
    "needs_review": bool,      # the agent's own reason to send the case to a person
    "review_reason": str | None,
    "tokens": int,             # tokens spent (0 when the LLM is not called)
    "cost_eur": float,
    "version": str,            # model + prompt version, e.g. "gemini-3.1-flash-lite/prompt-v1"
  added keys:
    "confidence": "high" | "medium" | "low",
    "cited_factors": [feature names of A's risk factors that the rationale relies on],
    "tool_calls": [names of the tools the agent called, in order],
    "model": str,              # the model that actually answered ("rules" if no LLM)
    "cached": bool,            # True if the plan came from the local cache
    "call_seconds": [float],   # seconds of each Gemini call (only when Gemini ran)
}

Design choices (see REPORT.md, Architecture):
- Students below A's threshold get "no_action" without calling Gemini: nothing to choose,
  and it saves tokens on about half of the cohort.
- If GEMINI_API_KEY is missing or Gemini fails, a rule-based plan is returned and the case
  is sent to review, so the app never crashes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOGUE_PATH = Path(__file__).resolve().parent / "interventions.json"
PROMPT_VERSION = "prompt-v3"
# v1: first version. v2: brief for the tutor, plain rationale, review unusual records, parallel tool calls.
# v3: catalogue in the prompt and one tool (check_interventions) for several ids at once: 2 Gemini calls instead of 3-6.
PROMPT_PATH = ROOT / "prompts" / "agent_v3.md"
CACHE_DIR = ROOT / ".cache" / "agent"

MODEL = "gemini-3.1-flash-lite"       # cheapest current Gemini model with function calling
FALLBACK_MODEL = "gemini-3.5-flash"  # used if the main model is overloaded or unavailable (the "-latest" aliases return 404)
VERSION = f"{MODEL}/{PROMPT_VERSION}"

MAX_MODEL_CALLS = 4  # hard limit on Gemini calls per student (tool loop + final answer)
# Time limits for the live app. The offline evaluation raises them (scripts/evaluate_agent.py),
# because there we measure the quality of Gemini's answers, not how fast a busy free tier is.
CALL_TIMEOUT_S = float(os.environ.get("AGENT_CALL_TIMEOUT_S", 10))   # one Gemini call; normal calls take 2-7 s
TOTAL_BUDGET_S = float(os.environ.get("AGENT_TOTAL_BUDGET_S", 22))   # whole agent, both models; then rules + review

# Paid-tier price per 1M tokens in USD (ai.google.dev/gemini-api/docs/pricing, 30 Nov 2026).
# The free tier costs nothing; we report what the same requests would cost on the paid tier.
PRICES_USD_PER_M = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "default": (0.75, 4.50),  # any other model (e.g. the fallback): Flash prices, conservative
}
USD_TO_EUR = 0.86  # assumption, check before submitting

# The SDK warns when a reply mixes tool calls and text; that is expected in the tool loop.
logging.getLogger("google_genai.types").setLevel(logging.ERROR)

PRIORITY_BY_BAND = {"high": "high", "medium": "medium", "borderline": "low", "low": "none"}


# ----------------------------------------------------------------------------- catalogue

def catalogue() -> list[dict]:
    return json.loads(CATALOGUE_PATH.read_text())["interventions"]


def intervention_ids() -> list[str]:
    return [i["id"] for i in catalogue()]


def eligibility(intervention_id: str, record: dict) -> dict:
    """Hard eligibility rules of the office (team decision, see REPORT.md)."""
    if intervention_id not in intervention_ids():
        return {"eligible": False, "reason": f"unknown intervention '{intervention_id}'"}
    if intervention_id == "financial_support" and record["scholarship"]:
        return {"eligible": False, "reason": "the student already holds a scholarship"}
    if intervention_id == "working_student_mentoring" and not (
        record["age_at_enrollment"] >= 23 or record["evening"]
    ):
        return {"eligible": False, "reason": "only for mature (23+) or evening students"}
    return {"eligible": True, "reason": "meets the criteria"}


def places_used(intervention_id: str) -> int:
    """Places already assigned this cohort, counted from the request logs."""
    try:
        import logbook

        logs = logbook.load()
        if logs.empty:
            return 0
        chosen = logs["outputs"].map(
            lambda o: (o or {}).get("component_b", {}).get("intervention") if isinstance(o, dict) else None
        )
        return int((chosen == intervention_id).sum())
    except Exception:
        return 0


def capacity(intervention_id: str) -> dict:
    item = next((i for i in catalogue() if i["id"] == intervention_id), None)
    if item is None:
        return {"error": f"unknown intervention '{intervention_id}'"}
    total = item["capacity_per_cohort"]
    if total is None:
        return {"places_per_cohort": None, "places_used": 0, "places_left": None}
    used = places_used(intervention_id)
    return {"places_per_cohort": total, "places_used": used, "places_left": max(total - used, 0)}


# ----------------------------------------------------------------------------- helpers

def _price(model: str, prompt_tokens: int, output_tokens: int) -> float:
    key = next((k for k in PRICES_USD_PER_M if k != "default" and model.startswith(k)), "default")
    price_in, price_out = PRICES_USD_PER_M[key]
    usd = prompt_tokens / 1e6 * price_in + output_tokens / 1e6 * price_out
    return round(usd * USD_TO_EUR, 6)


def _cache_key(record: dict, risk: dict) -> str:
    payload = json.dumps({"record": record, "risk": risk, "version": VERSION}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def _cache_get(key: str) -> dict | None:
    if os.environ.get("AGENT_CACHE", "1") == "0":
        return None
    path = CACHE_DIR / f"{key}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def _cache_put(key: str, plan: dict) -> None:
    if os.environ.get("AGENT_CACHE", "1") == "0":
        return
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / f"{key}.json").write_text(json.dumps(plan, indent=2))
    except OSError:
        pass  # a read-only disk must not break a request


def _rule_plan(record: dict, risk: dict, review_reason: str | None = None) -> dict:
    """Plan without the LLM: no_action below the threshold, otherwise the intervention that
    matches A's strongest risk factor. Used when Gemini is not available (then sent to review)."""
    base = {"tokens": 0, "cost_eur": 0.0, "version": VERSION, "confidence": "high",
            "cited_factors": [], "tool_calls": [], "model": "rules", "cached": False}
    if not risk["at_risk"]:
        return base | {
            "decision": "no_action", "intervention": "none", "priority": "none",
            "rationale": f"Dropout probability {risk['dropout_probability']:.0%} is below the "
                         f"{risk['threshold']:.0%} threshold.",
            "brief": "No contact needed this semester.",
            "needs_review": False, "review_reason": None,
        }
    factor_map = {
        "s1_failed_units": "academic_tutoring", "s1_approval_rate": "academic_tutoring",
        "s1_grade": "academic_tutoring", "s1_no_grade": "academic_tutoring",
        "s1_evals_per_unit": "academic_tutoring", "s1_no_evaluations": "academic_tutoring",
        "s1_units_without_eval": "academic_tutoring", "s1_enrolled": "academic_tutoring",
        "scholarship": "financial_support", "displaced": "financial_support",
        "course": "career_guidance", "application_order": "career_guidance",
        "application_mode": "career_guidance", "prev_qualification": "career_guidance",
        "prev_qual_grade": "career_guidance", "admission_grade": "career_guidance",
        "mature_student": "working_student_mentoring", "evening": "working_student_mentoring",
        "log_age_at_enrollment": "working_student_mentoring",
    }
    factors = risk["risk_factors"]
    intervention = "academic_tutoring"
    for f in factors:
        candidate = factor_map.get(f["feature"])
        if candidate and eligibility(candidate, record)["eligible"]:
            intervention = candidate
            break
    names = {i["id"]: i["name"] for i in catalogue()}
    reasons = "; ".join(f["description"] for f in factors) or "no single dominant factor"
    return base | {
        "decision": "intervene", "intervention": intervention,
        "priority": PRIORITY_BY_BAND[risk["risk_band"]],
        "rationale": f"Main risk factors: {reasons}. {names[intervention]} addresses the strongest one.",
        "brief": f"Dropout risk {risk['dropout_probability']:.0%} ({risk['risk_band']}). "
                 f"Offer {names[intervention].lower()}. Key facts: {reasons}.",
        "confidence": "low" if review_reason else "medium",
        "cited_factors": [f["feature"] for f in factors[:1]],
        "needs_review": bool(review_reason) or not factors,
        "review_reason": review_reason or ("no clear risk factor to act on" if not factors else None),
    }


def _student_message(record: dict, risk: dict) -> str:
    def lines(items):
        return "\n".join(f"- {f['feature']}: {f['description']}" for f in items) or "- (none)"

    return (
        "Student record (anonymous, end of 1st semester):\n"
        f"{json.dumps(record, indent=2, default=str)}\n\n"
        "Component A (dropout model):\n"
        f"- dropout probability: {risk['dropout_probability']:.1%} (threshold {risk['threshold']:.0%})\n"
        f"- risk band: {risk['risk_band']}\n"
        f"Risk factors (feature: description), strongest first:\n{lines(risk['risk_factors'])}\n"
        f"Protective factors:\n{lines(risk['protective_factors'])}\n\n"
        "Intervention catalogue (id, name, who it is for, cost in euros, places per cohort):\n"
        f"{json.dumps(catalogue(), indent=1)}\n\n"
        "Choose the intervention for this student."
    )


def _answer_schema(risk: dict) -> dict:
    """JSON schema of the final answer. Enums keep the model inside the catalogue and A's factors."""
    factor_names = [f["feature"] for f in risk["risk_factors"]] or ["none"]
    return {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": ["intervene", "no_action"]},
            "intervention": {"type": "string", "enum": intervention_ids()},
            "priority": {"type": "string", "enum": ["high", "medium", "low", "none"]},
            "cited_factors": {"type": "array", "items": {"type": "string", "enum": factor_names}},
            "rationale": {"type": "string"},
            "brief": {"type": "string"},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            "needs_review": {"type": "boolean"},
            "review_reason": {"type": "string"},
        },
        "required": ["decision", "intervention", "priority", "cited_factors", "rationale",
                     "brief", "confidence", "needs_review"],
    }


# ----------------------------------------------------------------------------- the agent

class OutOfTime(Exception):
    """The agent's time budget ran out: fall back to the rules and send the case to review."""


def _run_gemini(record: dict, risk: dict, model: str, deadline: float) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(
            # no retries: if Gemini is slow or down, fail fast (the backup model, then the rules)
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )

    # The tool the model may call. The record is bound here, so the model cannot change it.
    def check_interventions(intervention_ids: list[str]) -> dict:
        """For each intervention id, whether this student is eligible and how many places are left this cohort."""
        return {i: eligibility(i, record) | capacity(i) for i in intervention_ids}

    tools = {"check_interventions": check_interventions}
    system = PROMPT_PATH.read_text(encoding="utf-8")
    contents: list = [types.Content(role="user", parts=[types.Part(text=_student_message(record, risk))])]
    prompt_tokens = output_tokens = calls = 0
    tool_calls: list[str] = []
    call_seconds: list[float] = []  # how long each Gemini call took, to find where the time goes

    def call_options():
        """Timeout of the next call: CALL_TIMEOUT_S, or less if the total budget is almost spent."""
        remaining = deadline - time.monotonic()
        if remaining < 2:
            raise OutOfTime(f"time budget of {TOTAL_BUDGET_S} s spent")
        return types.HttpOptions(timeout=int(min(CALL_TIMEOUT_S, remaining) * 1000))

    def count(response):
        nonlocal prompt_tokens, output_tokens, calls
        calls += 1
        usage = response.usage_metadata
        if usage:
            prompt_tokens += usage.prompt_token_count or 0
            output_tokens += (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)

    # 1) Tool loop. Gemini 3 models can call tools AND answer in the response_schema in the same
    #    conversation, so the turn without tool calls is usually already the final JSON answer.
    schema = _answer_schema(risk)
    tool_config = types.GenerateContentConfig(
        system_instruction=system, temperature=0.2, tools=list(tools.values()),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        thinking_config=types.ThinkingConfig(thinking_level="LOW"),  # faster; the choice is simple
        response_mime_type="application/json", response_json_schema=schema,
    )
    response = None
    while calls < MAX_MODEL_CALLS - 1:
        started = time.perf_counter()
        tool_config.http_options = call_options()
        response = client.models.generate_content(model=model, contents=contents, config=tool_config)
        call_seconds.append(round(time.perf_counter() - started, 1))
        count(response)
        if not response.function_calls:
            break
        contents.append(response.candidates[0].content)
        results = []
        for call in response.function_calls:
            tool_calls.append(call.name)
            try:
                result = tools[call.name](**(call.args or {}))
            except Exception as error:  # unknown tool or bad arguments: tell the model
                result = {"error": str(error)}
            results.append(types.Part.from_function_response(name=call.name, response={"result": result}))
        contents.append(types.Content(role="user", parts=results))

    # 2) If that turn was not valid JSON (or the call limit was hit), ask once more without tools.
    try:
        answer = json.loads(response.text) if response is not None and not response.function_calls else None
    except (TypeError, ValueError):
        answer = None
    if answer is None:
        contents.append(types.Content(role="user", parts=[types.Part(text="Give your final plan now.")]))
        started = time.perf_counter()
        response = client.models.generate_content(
            model=model, contents=contents,
            config=types.GenerateContentConfig(
                http_options=call_options(),
                system_instruction=system, temperature=0.2,
                thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                response_mime_type="application/json", response_json_schema=schema,
            ),
        )
        call_seconds.append(round(time.perf_counter() - started, 1))
        count(response)
        answer = json.loads(response.text)
    answer["review_reason"] = answer.get("review_reason") or None
    return answer | {
        "tokens": prompt_tokens + output_tokens,
        "cost_eur": _price(model, prompt_tokens, output_tokens),
        "tool_calls": tool_calls,
        "call_seconds": call_seconds,
        "model": response.model_version or model,
    }


def _guardrails(answer: dict, record: dict, risk: dict) -> dict:
    """Check the model's answer in code. Problems send the case to review; they don't crash."""
    problems = []
    if answer["intervention"] not in intervention_ids():
        problems.append(f"unknown intervention '{answer['intervention']}'")
        answer["intervention"] = "none"
    if answer["decision"] == "intervene" and answer["intervention"] == "none":
        problems.append("decision 'intervene' without an intervention")
    if answer["decision"] == "no_action":
        answer["intervention"], answer["priority"] = "none", "none"
    else:
        answer["priority"] = PRIORITY_BY_BAND[risk["risk_band"]]  # priority follows A's risk band (team rule)
    if answer["decision"] == "intervene":
        real = {f["feature"] for f in risk["risk_factors"]}
        invented = [f for f in answer["cited_factors"] if f not in real]
        if invented:
            problems.append(f"cites factors component A did not give: {', '.join(invented)}")
        if not answer["cited_factors"]:
            problems.append("the rationale cites none of component A's risk factors")
        check = eligibility(answer["intervention"], record)
        if not check["eligible"]:
            problems.append(f"not eligible for {answer['intervention']}: {check['reason']}")
        places = capacity(answer["intervention"])
        if places.get("places_left") == 0:
            problems.append(f"no places left for {answer['intervention']}")
    if answer["decision"] == "intervene" and (record["s1_units_enrolled"] == 0 or record["s1_units_evaluated"] == 0):
        problems.append("unusual record (no units enrolled or no evaluations taken): check what happened first")
    if answer["confidence"] == "low" and not answer["needs_review"]:
        answer["needs_review"] = True
        answer["review_reason"] = answer.get("review_reason") or "the agent's confidence is low"
    if problems:
        answer["needs_review"] = True
        reason = "; ".join(problems)
        answer["review_reason"] = f"{answer['review_reason'].rstrip('. ')}; {reason}" if answer.get("review_reason") else reason
    return answer


def plan(record: dict, risk: dict) -> dict:
    """Component B: the action plan for one student, given component A's output."""
    if not risk["at_risk"]:
        return _rule_plan(record, risk)  # below the threshold: nothing to choose, no LLM call

    key = _cache_key(record, risk)
    cached = _cache_get(key)
    if cached:
        return cached | {"cached": True}

    if not os.environ.get("GEMINI_API_KEY", "").strip():
        return _rule_plan(record, risk, review_reason="GEMINI_API_KEY is not set: rule-based plan, check by hand")

    errors = []
    deadline = time.monotonic() + TOTAL_BUDGET_S
    for model in (MODEL, FALLBACK_MODEL):
        if deadline - time.monotonic() < 3:
            errors.append(f"{model}: skipped, time budget of {TOTAL_BUDGET_S} s spent")
            continue
        try:
            answer = _run_gemini(record, risk, model, deadline)
            result = _guardrails(answer, record, risk) | {"version": VERSION, "cached": False}
            _cache_put(key, result)
            return result
        except Exception as error:
            errors.append(f"{model}: {type(error).__name__}: {str(error)[:120]}")
    return _rule_plan(record, risk, review_reason="Gemini unavailable (" + " | ".join(errors) + "): rule-based plan, check by hand")
