"""
Policy agent (COMP-5): Gemini with three tools checks the vision fields against the trip,
the policy and the paid ledger, and recommends to_pay / pending_review / rejected.

    a = agent.decide(vision_fields, "T-101", variant="balanced")
    a.recommendation, a.reason_codes, a.explanation, a.tool_calls
    rules.apply(..., agent=a.as_input())      # the guardrails have the last word
    a.summary()                               # outputs["agent"] in the log record

- The agent sees the fields and their confidences, never the image (design §6).
- Our own tool loop (automatic function calling off): each tool call runs locally against
  receipts/policy.py and is logged; at most MAX_ROUNDS model calls (REQ-5.5). If the model is
  still calling tools at the limit, `error` is set → TOOL_ERROR in the guardrails.
- `tool_calls` is filled by this code from what actually ran, not from what the model says.
- The answer is the JSON of AgentAnswer (design §7.2), enforced with `response_schema`
  (it works together with tools on gemini-3.5-flash-lite) and validated with Pydantic.
  The reason codes are an enum, so the model can't invent codes.
- System prompt = prompts/agent_base_v1.txt + prompts/agent_<variant>_v1.txt.
- Cache: each round is keyed by the whole conversation so far (fields, trip ID, tool results),
  the variant, the prompts and the tool declarations. A cached run replays exactly; editing a
  CSV or a prompt changes the key.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from receipts import llm, policy

PROMPT_VERSION = "agent_v1"
PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
MODEL = llm.MODEL
VARIANTS = ("strict", "balanced", "lenient")
MAX_ROUNDS = 4  # model calls per receipt; the usual run is 2 (tools, then the answer)

# Every code of design §7.4 (the guardrails ignore the code-owned ones; they recompute them).
ReasonCode = Literal[
    "OK", "NOT_A_RECEIPT", "CATEGORY_NOT_ALLOWED", "CATEGORY_OUT_OF_SCOPE", "DATE_OUTSIDE_TRIP",
    "DUPLICATE", "NO_TRIP", "LOW_IMAGE_QUALITY", "LOW_CONFIDENCE", "MISSING_FIELD", "NOT_EUR",
    "DATE_NEAR_TRIP_EDGE", "ODD_HOUR", "OVER_AUTO_LIMIT", "OVER_CATEGORY_THRESHOLD",
    "TRANSPORT_MISMATCH", "TOOL_ERROR", "OVER_CAP", "CITY_MISMATCH", "CLIENT_MEAL_SUSPECTED",
    "NOT_AN_INVOICE", "NOT_A_MEAL", "AGENT_REQUESTED_REVIEW",
]


class AgentAnswer(BaseModel):
    """Design §7.2, without tool_calls (this code records those)."""

    recommendation: Literal["to_pay", "pending_review", "rejected"]
    reason_codes: list[ReasonCode] = Field(description="Every code that applies; OK if none")
    explanation: str = Field(description="At most 2 short sentences for the reviewer")


# The tools, declared by hand so the declarations (and so the cache key) never change with
# the SDK version. Their behaviour is in receipts/policy.py.
TOOL_DECLARATIONS = [
    {
        "name": "get_trip",
        "description": "The trip the receipt was submitted for: origin, destination, start and end dates, "
                       "number of days, whether there is an overnight stay, and the transport.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {"trip_id": {"type": "string", "description": "e.g. T-101"}},
            "required": ["trip_id"],
        },
    },
    {
        "name": "get_policy",
        "description": "The expense policy for one category: allowed or not, cap per receipt for a day trip "
                       "and for a trip with an overnight stay, review threshold, whether it needs a company "
                       "car, and the rules for every receipt.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {"category": {"type": "string", "enum": None}},
            "required": ["category"],
        },
    },
    {
        "name": "check_duplicate",
        "description": "Whether this receipt is already in the paid ledger. Only the same merchant, date and "
                       "total is a duplicate; the same merchant on another date or total is listed apart.",
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "merchant": {"type": "string"},
                "date": {"type": "string", "description": "YYYY-MM-DD"},
                "total": {"type": "number", "description": "€"},
            },
            "required": ["merchant", "date", "total"],
        },
    },
]


@dataclass
class AgentResult:
    variant: str
    recommendation: str | None = None
    reason_codes: list[str] = field(default_factory=list)
    explanation: str = ""
    tool_calls: list[str] = field(default_factory=list)  # names, in the order they ran
    tool_trace: list[dict] = field(default_factory=list)  # {"name", "args"} for each call
    rounds: int = 0
    usage: dict = field(default_factory=lambda: _zero())
    seconds: float = 0.0
    cache_hit: bool = False  # True only if every round came from the cache
    error: str | None = None

    def as_input(self) -> dict:
        """What rules.apply() reads."""
        return {"recommendation": self.recommendation, "reason_codes": self.reason_codes, "error": self.error}

    def summary(self) -> dict:
        """outputs["agent"] in the log record (§7.5)."""
        return {
            "recommendation": self.recommendation,
            "reason_codes": self.reason_codes,
            "explanation": self.explanation,
            "tool_calls": self.tool_calls,
            "tool_trace": self.tool_trace,
            "rounds": self.rounds,
            "variant": self.variant,
            "tokens": self.usage["in"] + self.usage["out"],
            "tokens_in": self.usage["in"],
            "tokens_out": self.usage["out"],
            "eur": self.usage["eur"],
            "s": round(self.seconds, 3),
            "cache_hit": self.cache_hit,
            "live": self.usage["live"],
            "error": self.error,
        }


def decide(fields, trip_id: str | None, variant: str = "balanced") -> AgentResult:
    """Run the agent on one receipt's vision fields (receipts.vision.VisionFields)."""
    from google.genai import types

    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; variants: {VARIANTS}")
    result = AgentResult(variant=variant)
    if fields is None:  # the vision step failed: nothing to check (the guardrails say TOOL_ERROR)
        result.error = "no vision fields to check"
        return result
    system = system_prompt(variant)
    config = types.GenerateContentConfig(
        system_instruction=system,
        tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**d) for d in _declarations()])],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        response_mime_type="application/json",
        response_schema=AgentAnswer,
        temperature=0.0,
    )
    contents = [types.Content(role="user", parts=[types.Part(text=user_message(fields, trip_id))])]
    all_hits = True

    for _ in range(MAX_ROUNDS):
        key = llm.make_key(
            PROMPT_VERSION, variant, system, _declarations(),
            [c.model_dump(mode="json", exclude_none=True) for c in contents],
        )
        try:
            response, usage, seconds, hit = llm.call(
                MODEL, contents, config, cache_key=key, component="agent", check=_check
            )
        except llm.LLMError as error:
            _add(result, error.usage, error.seconds)
            result.error = str(error)
            result.cache_hit = False
            return result
        _add(result, usage, seconds)
        result.rounds += 1
        all_hits = all_hits and hit

        calls = response.function_calls or []
        if not calls:
            answer = AgentAnswer.model_validate_json(response.text)
            result.recommendation = answer.recommendation
            result.reason_codes = list(dict.fromkeys(answer.reason_codes))
            result.explanation = answer.explanation.strip()
            result.cache_hit = all_hits
            return result

        contents.append(response.candidates[0].content)
        replies = []
        for call in calls:
            args = dict(call.args or {})
            result.tool_calls.append(call.name)
            result.tool_trace.append({"name": call.name, "args": args})
            replies.append(types.Part(function_response=types.FunctionResponse(
                name=call.name, id=call.id, response=policy.run_tool(call.name, args),
            )))
        contents.append(types.Content(role="user", parts=replies))

    result.error = f"tool-call limit reached ({MAX_ROUNDS} rounds without an answer)"
    result.cache_hit = all_hits
    return result


def user_message(fields, trip_id: str | None) -> str:
    """The fields and confidences as JSON. No image, no OCR text."""
    payload = {
        "trip_id": trip_id or "(none given)",
        "receipt": fields.model_dump(exclude={"confidence"}),
        "confidence": fields.confidence.model_dump(),
    }
    return "Check this receipt.\n" + json.dumps(payload, ensure_ascii=False)


def system_prompt(variant: str) -> str:
    base = _read(PROMPTS / "agent_base_v1.txt")
    style = _read(PROMPTS / f"agent_{variant}_v1.txt")
    return f"{base}\n\n{style}"


def _declarations() -> list[dict]:
    """TOOL_DECLARATIONS with the policy's categories filled into get_policy's enum."""
    decls = json.loads(json.dumps(TOOL_DECLARATIONS))
    decls[1]["parameters_json_schema"]["properties"]["category"]["enum"] = policy.categories()
    return decls


def _check(response) -> None:
    """A round is valid if it calls tools or gives a valid answer. Raises otherwise."""
    if response.function_calls:
        return
    text = getattr(response, "text", None)
    if not text:
        raise ValueError("empty response")
    AgentAnswer.model_validate_json(text)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()


def _zero() -> dict:
    return {"in": 0, "out": 0, "eur": 0.0, "live": {"in": 0, "out": 0, "eur": 0.0, "seconds": 0.0}}


def _add(result: AgentResult, usage: dict, seconds: float) -> None:
    u = result.usage
    for k in ("in", "out", "eur"):
        u[k] += usage.get(k, 0)
    live = usage.get("live") or {**{k: usage.get(k, 0) for k in ("in", "out", "eur")}, "seconds": seconds}
    for k in ("in", "out", "eur", "seconds"):
        u["live"][k] += live.get(k, 0)
    result.seconds += seconds
