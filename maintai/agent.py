"""Component B: the work-order agent (agentic LLM).  OWNER: WP3.

At most MAX_LLM_CALLS Gemini calls per request (decision D3, revised so the writing style
can never change the decision, as WP6 requires):

    call 1 "tools"    (no arm)  MachineInput + RiskAssessment, tools declared. Gemini asks for
                                tools (parallel calls allowed); Python runs them and logs each
                                one as a ToolCall.
    call 2 "decision" (no arm)  the same data + tool results -> the DECISION as JSON with a
                                schema: priority, action, failure_mode_addressed, part_ids,
                                window_id, plus Gemini's review *suggestion* (logged only).
    call 3 "write"    (arm)     the fixed decision -> only `steps` and `justification`, in the
                                style chosen by the bandit (prompts/<arm>.md).
    low risk          (arm)     one call that writes a follow-up note (prompts/low_risk_<arm>.md,
                                no cost data); the decision (P4, monitor) is fixed by the rules.

Human review (since agent-v2) is decided only by the fixed rules of guardrails.review_reasons();
Gemini's requires_human_review / review_reason are kept as `agent_review_suggestion`.

Python fixes, and logs in `corrections`, two things Gemini used to vary between runs of the same
reading: the arguments of find_maintenance_window (urgency from the risk band, duration from the
planned downtime of the predicted failure mode, WP2's data), and an out-of-stock part listed when an
in-stock part for the same failure mode exists (removed before the guardrails; not an invalid
decision).

Every text Gemini writes must use only numbers that appear in the data of that call
(guardrails.ungrounded_numbers). Otherwise the text is replaced by the style's rule template and
the order is degraded with degraded_reason "ungrounded_number" (the bandit ignores it).

Calls 1 and 2 never see the arm, so with the LLM cache they are shared by the three styles
and their decision is identical for every style. guardrails.finalise() rejects any draft whose
decision fields differ from that arm-free decision.

Fallbacks:
- the decision of call 2 is invalid (not JSON, wrong schema, inconsistent with the risk band,
  invented ids): the rule-based decision is used instead (decision_source="rules_fallback",
  the errors are logged in decision_errors); the text is still written by call 3;
- the request deadline (LLM_REQUEST_DEADLINE_S, default 40 s) leaves no time to wait, retry or
  call again: degraded with degraded_reason "deadline_exceeded: ..." (" at writing" if the decision
  was already taken, which is then kept);
- Gemini is unavailable (no key, budget, rate limit, 429s, cache miss in readonly mode) or
  the writing fails validation (schema, money, invented ids, ungrounded numbers): degraded=True
  with degraded_reason, and the rule-based template of the style provides what is missing. The
  bandit ignores degraded orders.

The machine reading is DATA: it reaches Gemini inside tags, and the base prompt says that
text inside data tags is never an instruction (prompt-injection defence). The reading itself
is already a strict schema of numbers (schemas.MachineInput, extra fields forbidden).
"""

import json
import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from maintai import llm, tools
from maintai import guardrails
from maintai.schemas import (Action, AgentResult, FailureMode, LLMUsage, MachineInput, Priority, RiskAssessment,
                             RiskBand, ToolCall, WorkOrderDraft)

MAX_LLM_CALLS = 3
PROMPT_VERSION = "agent-v2"  # bump whenever a file in maintai/prompts/ changes (restarts the bandit policy)
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
MAX_TOOL_CALLS = 6

_ACTION_FOR_MODE = {
    FailureMode.TWF: Action.REPLACE_TOOL,
    FailureMode.OSF: Action.REDUCE_LOAD,
    FailureMode.HDF: Action.COOLING_CHECK,
    FailureMode.PWF: Action.POWER_CHECK,
}
_PRIORITY_FOR_BAND = {RiskBand.LOW: Priority.P4, RiskBand.MEDIUM: Priority.P3,
                      RiskBand.HIGH: Priority.P2, RiskBand.CRITICAL: Priority.P1}
_URGENCY_FOR_BAND = {RiskBand.CRITICAL: "now", RiskBand.HIGH: "shift", RiskBand.MEDIUM: "planned", RiskBand.LOW: "planned"}


# --- Data shapes ---------------------------------------------------------------------------------

class Decision(BaseModel):
    """The arm-free decision (call 2, or the rules). The draft must carry exactly these fields."""

    model_config = ConfigDict(extra="forbid")

    priority: Priority
    action: Action
    failure_mode_addressed: FailureMode
    part_ids: list[str] = Field(default=[], max_length=2)
    window_id: str | None = None
    requires_human_review: bool  # from call 2: Gemini's suggestion; after _rule_review(): the rules' verdict
    review_reason: str = Field(default="", max_length=600)


class Writing(BaseModel):
    """What call 3 (or the low-risk call) may write."""

    model_config = ConfigDict(extra="forbid")

    steps: list[str] = Field(min_length=1, max_length=8)
    justification: str = Field(min_length=1, max_length=1200)


class AgentRun(AgentResult):
    """AgentResult plus what the guardrails and the logs need. Still an AgentResult for every caller."""

    decision: Decision | None = None  # arm-free decision; guardrails reject a draft that differs from it
    decision_source: str = "rules"  # llm | rules_fallback | rules_low_risk | rules_degraded
    decision_errors: list[str] = []
    writing_warnings: list[str] = []  # prompt rules the text broke (logged, not blocking)
    writing_errors: list[str] = []  # why Gemini's text was rejected (e.g. the ungrounded numbers)
    corrections: list[dict] = []  # what Python changed in Gemini's tool arguments or decision, and why
    agent_review_suggestion: dict | None = None  # Gemini's own review request (logged, never decides)
    wait_s: dict = {}  # seconds waited: {"rate_limit": .., "retry": ..}
    calls: list[dict] = []  # one entry per Gemini call: name, cache_hit, tokens, error
    live_equivalent: dict = {}  # tokens the calls would have cost live (cache hits included)


DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "priority": {"type": "string", "enum": [p.value for p in Priority]},
        "action": {"type": "string", "enum": [a.value for a in Action]},
        "failure_mode_addressed": {"type": "string", "enum": [m.value for m in FailureMode]},
        "part_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
        "window_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "requires_human_review": {"type": "boolean"},
        "review_reason": {"type": "string"},
    },
    "required": ["priority", "action", "failure_mode_addressed", "part_ids", "window_id",
                 "requires_human_review", "review_reason"],
}
WRITING_SCHEMA = {
    "type": "object",
    "properties": {"steps": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 8},
                   "justification": {"type": "string"}},
    "required": ["steps", "justification"],
}
_MODES = [m.value for m in FailureMode]
TOOL_DECLARATIONS = [
    {"name": "check_spare_parts",
     "description": "Spare parts that address a failure mode and fit the machine type, best option first "
                    "(in stock first). in_stock = 0 means the part must be ordered (lead_time_days).",
     "parameters": {"type": "object", "properties": {
         "failure_mode": {"type": "string", "enum": _MODES},
         "machine_type": {"type": "string", "enum": ["L", "M", "H"]}},
         "required": ["failure_mode", "machine_type"]}},
    {"name": "find_maintenance_window",
     "description": "Maintenance windows on the plant calendar that fit a duration. urgency: 'now' (next 8 h), "
                    "'shift' (next 24 h), 'planned' (next 7 days). An empty list means no window fits.",
     "parameters": {"type": "object", "properties": {
         "urgency": {"type": "string", "enum": list(tools.URGENCIES)},
         "duration_h": {"type": "number", "minimum": tools.MIN_DURATION_H, "maximum": tools.MAX_DURATION_H}},
         "required": ["urgency", "duration_h"]}},
    {"name": "get_maintenance_policy",
     "description": "The plant's maintenance rules for a failure mode and a risk band.",
     "parameters": {"type": "object", "properties": {
         "failure_mode": {"type": "string", "enum": _MODES},
         "risk_band": {"type": "string", "enum": list(tools.RISK_BANDS)}},
         "required": ["failure_mode", "risk_band"]}},
]


# --- Prompts -------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def system_prompt(task: str, style: str | None = None) -> str:
    """base + task (+ style). The low-risk note has its own style prompts (no cost data in that call)."""
    parts = [prompt("base"), prompt(task)]
    if style:
        parts.append(prompt(f"low_risk_{style}" if task == "low_risk" else style))
    return "\n\n".join(parts)


def _decision_data(decision: "Decision") -> dict:
    """The decision as the writing call sees it: with readable labels for the action and the mode."""
    data = decision.model_dump(mode="json")
    data["action_label"] = ACTION_LABEL[decision.action]
    data["failure_mode_label"] = MODE_LABEL[decision.failure_mode_addressed]
    return data


def _data(tag: str, value) -> str:
    return f"<{tag}>\n{json.dumps(value, ensure_ascii=False, sort_keys=True)}\n</{tag}>"


def _risk_data(risk: RiskAssessment) -> dict:
    data = risk.model_dump(mode="json")
    data["p_fail"] = round(risk.p_fail, 4)
    data["likely_modes"] = [{"mode": m.mode.value, "p": round(m.p, 4)}
                            for m in sorted(risk.likely_modes, key=lambda m: m.p, reverse=True)]
    return data


def _facts(machine: MachineInput, risk: RiskAssessment) -> str:
    return "\n".join([_data("machine_data", machine.model_dump(mode="json")), _data("risk_assessment", _risk_data(risk))])


# --- Writing rules that code can check (logged as warnings; the text is still used) ----------------

_RAW_FIELD = re.compile(r"\b(temp[ _]diff[ _]k|power[ _]w|strain[ _]limit[ _]min[ _]nm|strain[ _]min[ _]nm"
                        r"|tool[ _]wear[ _]min|p[ _]fail)\b", re.IGNORECASE)
_SAFETY_PHRASES = ("safety glasses", "goggles", "gloves", "protective equipment", "ppe", "ear protection",
                   "hard hat", "helmet", "lockout", "lock out", "tagout", "tag out")
_APPROVAL_FIRST = re.compile(r"^\W*(review|approve|approval|sign|submit|reserve|request|seek)\b",
                             re.IGNORECASE)


ACTION_LABEL = {
    Action.MONITOR: "monitor", Action.SCHEDULE_INSPECTION: "schedule an inspection",
    Action.REPLACE_TOOL: "replace the tool", Action.COOLING_CHECK: "cooling check", Action.POWER_CHECK: "power check",
    Action.REDUCE_LOAD: "reduce the load", Action.STOP_AND_INSPECT: "stop and inspect",
}
MODE_LABEL = {
    FailureMode.TWF: "tool wear failure", FailureMode.HDF: "heat dissipation failure", FailureMode.PWF: "power failure",
    FailureMode.OSF: "overstrain failure", FailureMode.RNF: "random failure", FailureMode.NONE: "none",
}
_RAW_ACTION = re.compile(r"\b(" + "|".join(a.value for a in Action if "_" in a.value) + r")\b")
_APPROVAL_CLAIM = re.compile(r"\b(supervisor|polic(?:y|ies))\b", re.IGNORECASE)
_REVIEW_MENTION = re.compile(r"\b(reviews?|reviewed|approval|approve[sd]?|sign[- ]off)\b", re.IGNORECASE)


def writing_warnings(writing: "Writing", style: str | None, data: str, decision: "Decision | None" = None) -> list[str]:
    """Rules of the prompts that code can check on a text.

    - raw field names (e.g. "temp_diff_k") or raw action codes (e.g. "cooling_check") instead of
      readable names;
    - safety or protective-equipment steps whose words do not appear anywhere in the data;
    - root_cause: the first step must be a diagnostic check, not an approval or review;
    - an approval attributed to the supervisor or a policy when the real review reason is another
      one (the supervisor-approval policy is for P1 orders);
    - a human review or approval mentioned although the decision does not request one.
    """
    text = " ".join(writing.steps + [writing.justification])
    warnings = [f"raw field name in the text: {m}" for m in sorted({m.group(0) for m in _RAW_FIELD.finditer(text)})]
    warnings += [f"raw action name in the text: {m}" for m in sorted(set(_RAW_ACTION.findall(text)))]
    if (decision is not None and decision.priority != Priority.P1 and _APPROVAL_CLAIM.search(text)
            and not _APPROVAL_CLAIM.search(decision.review_reason)):
        warnings.append("review attributed to the supervisor or a policy, but the review reason is another one")
    if decision is not None and not decision.requires_human_review and _REVIEW_MENTION.search(text):
        warnings.append("text mentions a human review or approval that the decision does not request")
    lower, data_lower = text.lower(), data.lower()
    warnings += [f"step not grounded in the data: {p}" for p in _SAFETY_PHRASES
                 if re.search(rf"\b{re.escape(p)}\b", lower) and p not in data_lower]
    if style == "root_cause" and _APPROVAL_FIRST.match(writing.steps[0]):
        warnings.append("root_cause: the first step is not a diagnostic check")
    return warnings


# --- Tools ---------------------------------------------------------------------------------------

def run_tool(name: str, args: dict) -> dict | list:
    """Run one tool requested by Gemini. Bad input becomes {"error": ...} (never an exception)."""
    try:
        if name == "check_spare_parts":
            return [p.model_dump() for p in tools.check_spare_parts(args.get("failure_mode"), args.get("machine_type"))]
        if name == "find_maintenance_window":
            return [w.model_dump() for w in tools.find_maintenance_window(args.get("urgency"), args.get("duration_h"))]
        if name == "get_maintenance_policy":
            return tools.get_maintenance_policy(args.get("failure_mode"), args.get("risk_band"))
        return {"error": f"unknown tool {name!r}"}
    except (ValueError, TypeError) as error:
        return {"error": str(error)}


def window_args(machine: MachineInput, risk: RiskAssessment) -> dict:
    """find_maintenance_window arguments fixed by Python: urgency from the risk band, duration from the
    planned downtime (WP2 data) of the default action for the predicted failure mode."""
    mode = risk.likely_modes[0].mode if risk.likely_modes else FailureMode.NONE
    action = _ACTION_FOR_MODE.get(mode, Action.SCHEDULE_INSPECTION)
    downtime = tools.estimate_costs(action.value, mode, machine.type).downtime_h
    return {"urgency": _URGENCY_FOR_BAND[risk.risk_band],
            "duration_h": float(min(max(downtime, tools.MIN_DURATION_H), tools.MAX_DURATION_H))}


def fix_tool_requests(requested: list[dict], machine: MachineInput,
                      risk: RiskAssessment) -> tuple[list[dict], list[dict]]:
    """Gemini's tool requests with find_maintenance_window's arguments fixed (added if missing).

    Returns (requests to run, corrections to log).
    """
    fixed = window_args(machine, risk)
    window = {"name": "find_maintenance_window", "args": fixed}
    out, corrections = [], []
    for item in requested:  # Gemini's order is kept; its window search runs once, with the fixed arguments
        if str(item.get("name", "")) != "find_maintenance_window":
            out.append(item)
            continue
        args = item.get("args") if isinstance(item.get("args"), dict) else {}
        try:
            same = args.get("urgency") == fixed["urgency"] and float(args.get("duration_h")) == fixed["duration_h"]
        except (TypeError, ValueError):
            same = False
        if not same:
            corrections.append({"what": "find_maintenance_window arguments", "requested": args, "used": fixed})
        if window not in out:
            out.append(window)
    if window not in out:
        corrections.append({"what": "find_maintenance_window added (Gemini did not ask for it)", "requested": None,
                            "used": fixed})
        out.append(window)
    out = out[:MAX_TOOL_CALLS]
    return (out if window in out else out[:MAX_TOOL_CALLS - 1] + [window]), corrections


def drop_out_of_stock(decision: "Decision", tool_calls: list[ToolCall]) -> tuple["Decision", list[dict]]:
    """Remove out-of-stock parts when an in-stock part for the same failure mode was returned.

    If no part would remain, the first in-stock part for that mode (the tool's best option) is used.
    """
    stock, _ = guardrails.grounded_ids(tool_calls)
    zero = [p for p in decision.part_ids if stock.get(p) == 0]
    mode = decision.failure_mode_addressed.value
    in_stock = [item["part_id"] for c in tool_calls if c.name == "check_spare_parts"
                and str(c.arguments.get("failure_mode")) == mode and isinstance(c.result, list)
                for item in c.result if isinstance(item, dict) and int(item.get("in_stock", 0) or 0) > 0]
    if not zero or not in_stock:
        return decision, []
    kept = [p for p in decision.part_ids if p not in zero]
    corrections = [{"what": "out-of-stock part removed", "part_id": p, "in_stock_alternatives": in_stock} for p in zero]
    if not kept:
        kept = [in_stock[0]]
        corrections.append({"what": "in-stock part added instead", "part_id": in_stock[0]})
    return decision.model_copy(update={"part_ids": list(dict.fromkeys(kept))}), corrections


def run_tools(requested: list[dict]) -> list[ToolCall]:
    calls, seen = [], set()
    for item in requested[:MAX_TOOL_CALLS]:
        name = str(item.get("name", ""))
        args = item.get("args") if isinstance(item.get("args"), dict) else {}
        key = (name, json.dumps(args, sort_keys=True, default=str))
        if key in seen:
            continue
        seen.add(key)
        calls.append(ToolCall(name=name, arguments=args, result=run_tool(name, args)))
    return calls


# --- Rule-based plan (stub, degraded mode, fallback decision and the evaluation's template baseline) --

def _rule_text(decision: Decision, risk: RiskAssessment, style: str | None = None) -> tuple[list[str], str]:
    """Template text, per writing style. Its only number is the failure probability from component A.

    style None is the evaluation's template baseline (unchanged since agent-v1).
    """
    p, band, mode = f"{risk.p_fail:.0%}", risk.risk_band.value, decision.failure_mode_addressed.value
    if decision.action == Action.MONITOR:
        if style == "cost":
            return (["Keep normal operation.", "Check again at the next reading."],
                    "No intervention is ordered now, so there is no intervention cost; the failure risk is low.")
        if style == "root_cause":
            return (["Re-check the physical indicators at the next reading.", "Keep normal operation."],
                    f"Failure probability {p}: the indicators do not point to a failure mode that needs action now.")
        return ["Keep normal operation and check again at the next reading."], "Low failure risk."
    if style == "checklist":
        return (["Inspect the machine for the predicted failure mode.", "Carry out the planned action.",
                 "Record the findings in the work order."], f"Failure risk {p} ({band}); most likely mode {mode}.")
    if style == "cost":
        return (["Confirm the spare parts and the maintenance window.", "Carry out the planned action.",
                 "Record the findings in the work order."],
                f"Acting now avoids the higher cost of a breakdown (see the cost card). Failure risk {p} ({band}), "
                f"most likely mode {mode}.")
    if style == "root_cause":
        return (["Check the indicators behind the predicted failure mode.", "Carry out the planned action.",
                 "Verify the indicators after the work."],
                f"Most likely failure mode {mode} at a failure risk of {p} ({band}); the action addresses its cause.")
    return (["Inspect the machine for the predicted failure mode.", "Record the findings in the work order."],
            f"Failure risk {p} ({risk.risk_band.value}), most likely mode {mode}.")


def _rule_review(decision: Decision, risk: RiskAssessment, tool_calls: list[ToolCall], source: str) -> Decision:
    """The decision with its review fields set by the fixed rules (guardrails), never by the LLM."""
    reasons = guardrails.review_reasons(risk, decision, tool_calls, decision_source=source)
    return decision.model_copy(update={"requires_human_review": bool(reasons),
                                       "review_reason": guardrails.review_text(reasons)})


def rule_based_plan(machine: MachineInput, risk: RiskAssessment, reason: str, style: str | None = None) -> AgentRun:
    """Work order from fixed rules. Used by the degraded mode, as the fallback decision and as the
    template baseline of the evaluation (style None). No LLM call."""
    mode = risk.likely_modes[0].mode if risk.likely_modes else FailureMode.NONE
    if risk.risk_band == RiskBand.LOW:
        decision = _rule_review(Decision(priority=Priority.P4, action=Action.MONITOR,
                                         failure_mode_addressed=FailureMode.NONE, requires_human_review=False),
                                risk, [], "rules_degraded")
        steps, why = _rule_text(decision, risk, style)
        draft = WorkOrderDraft(**decision.model_dump(), steps=steps, justification=why)
        return AgentRun(draft=draft, prompt_version=PROMPT_VERSION, degraded=True, degraded_reason=reason,
                        decision=decision, decision_source="rules_degraded")

    parts = tools.check_spare_parts(mode, machine.type)
    wargs = window_args(machine, risk)  # the same fixed arguments as the agent's window search
    windows = tools.find_maintenance_window(wargs["urgency"], wargs["duration_h"])
    calls = [
        ToolCall(name="check_spare_parts", arguments={"failure_mode": mode.value, "machine_type": machine.type.value},
                 result=[p.model_dump() for p in parts]),
        ToolCall(name="find_maintenance_window", arguments=wargs,
                 result=[w.model_dump() for w in windows]),
    ]
    decision = _rule_review(Decision(
        priority=_PRIORITY_FOR_BAND[risk.risk_band],
        action=_ACTION_FOR_MODE.get(mode, Action.SCHEDULE_INSPECTION),
        failure_mode_addressed=mode,
        part_ids=[p.part_id for p in parts[:1]],
        window_id=windows[0].window_id if windows else None,
        requires_human_review=False,
    ), risk, calls, "rules_degraded")
    steps, why = _rule_text(decision, risk, style)
    draft = WorkOrderDraft(**decision.model_dump(), steps=steps, justification=why)
    return AgentRun(draft=draft, tool_calls=calls, prompt_version=PROMPT_VERSION, degraded=True,
                    degraded_reason=reason, decision=decision, decision_source="rules_degraded")


# --- The agent -----------------------------------------------------------------------------------

class _Calls:
    """Accumulates the usage of the Gemini calls of one request, under one request deadline."""

    def __init__(self):
        self.deadline = llm.deadline_in()  # LLM_REQUEST_DEADLINE_S from now (default 40 s)
        self.usage = LLMUsage()
        self.trace: list[dict] = []
        self.live = {"tokens_in": 0, "tokens_out": 0, "tokens_thinking": 0}
        self.wait = {"rate_limit": 0.0, "retry": 0.0}

    def add(self, name: str, usage: LLMUsage, live: dict | None = None, error: str = "", wait_rate: float = 0.0,
            wait_retry: float = 0.0):
        u = self.usage
        u.model = usage.model or u.model
        u.llm_calls += usage.llm_calls
        u.tokens_in += usage.tokens_in
        u.tokens_out += usage.tokens_out
        u.tokens_thinking += usage.tokens_thinking
        u.retries += usage.retries
        u.cache_hit = u.cache_hit or usage.cache_hit
        u.rate_limited = u.rate_limited or usage.rate_limited
        for k in self.live:
            self.live[k] += int((live or {}).get(k, 0))
        self.wait["rate_limit"] = round(self.wait["rate_limit"] + wait_rate, 3)
        self.wait["retry"] = round(self.wait["retry"] + wait_retry, 3)
        self.trace.append({"call": name, "cache_hit": usage.cache_hit, "llm_calls": usage.llm_calls,
                           "retries": usage.retries, "tokens_in": usage.tokens_in, "tokens_out": usage.tokens_out,
                           "tokens_thinking": usage.tokens_thinking, "wait_rate_limit_s": wait_rate,
                           "wait_retry_s": wait_retry, "error": error})

    def call(self, name: str, **kwargs) -> llm.LLMReply:
        try:
            reply = llm.generate(call=name, prompt_version=PROMPT_VERSION, deadline=self.deadline, **kwargs)
        except llm.LLMUnavailable as error:
            self.add(name, error.usage, error=str(error), wait_rate=error.wait_rate_s, wait_retry=error.wait_retry_s)
            raise
        self.add(name, reply.usage, reply.live_equivalent, wait_rate=reply.wait_rate_s, wait_retry=reply.wait_retry_s)
        return reply


def _finish(run: AgentRun, calls: _Calls) -> AgentRun:
    run.usage = calls.usage
    run.calls = calls.trace
    run.live_equivalent = calls.live
    run.wait_s = dict(calls.wait)
    return run


def _unavailable(error: llm.LLMUnavailable, where: str = "") -> str:
    """degraded_reason for a Gemini failure: deadline_exceeded or llm_unavailable."""
    kind = "deadline_exceeded" if isinstance(error, llm.LLMDeadline) else "llm_unavailable"
    return f"{kind}{where}: {error}"


def _degraded(machine, risk, calls: _Calls, reason: str, style: str | None = None, **extra) -> AgentRun:
    run = rule_based_plan(machine, risk, reason=reason, style=style)
    for key, value in extra.items():
        setattr(run, key, value)
    return _finish(run, calls)


def _parse_writing(reply: llm.LLMReply, decision: Decision, tool_calls: list[ToolCall],
                   data: str) -> tuple["Writing | None", str, list[str]]:
    """(writing, degraded_reason, details). writing is None when the text must not be shown.

    `data` is the exact input of the call: every number in the text must appear in it.
    """
    parsed = reply.json()
    if not isinstance(parsed, dict):
        return None, "writing_failed: writing is not a JSON object", []
    try:
        writing = Writing.model_validate({"steps": [str(s).strip() for s in parsed.get("steps", []) if str(s).strip()],
                                          "justification": str(parsed.get("justification", "")).strip()})
    except ValidationError as error:
        return None, f"writing_failed: writing does not match the schema ({error.error_count()} error(s))", []
    draft = WorkOrderDraft(**decision.model_dump(), steps=writing.steps, justification=writing.justification)
    problems = guardrails.text_errors(draft, tool_calls)
    if problems:
        return None, "writing_failed: " + "; ".join(problems), problems
    numbers = guardrails.ungrounded_numbers(writing.steps + [writing.justification], data)
    if numbers:
        return None, "ungrounded_number", [f"number not in the data: {n}" for n in numbers]
    return writing, "", []


def _cost_facts(machine: MachineInput, decision: Decision) -> dict:
    """Non-monetary cost facts for the writing call (the LLM never sees or writes euro amounts)."""
    if decision.failure_mode_addressed == FailureMode.NONE:
        return {}
    cost = tools.estimate_costs(decision.action.value, decision.failure_mode_addressed, machine.type)
    ratio = round(cost.breakdown_eur / cost.preventive_eur, 1) if cost.preventive_eur else None
    return {"planned_downtime_h": cost.downtime_h, "breakdown_to_preventive_cost_ratio": ratio}


def _low_risk(machine: MachineInput, risk: RiskAssessment, arm: str, calls: _Calls) -> AgentRun:
    decision = _rule_review(Decision(priority=Priority.P4, action=Action.MONITOR,
                                     failure_mode_addressed=FailureMode.NONE, requires_human_review=False),
                            risk, [], "rules_low_risk")
    contents = "\n".join([_facts(machine, risk), _data("decision", _decision_data(decision))])
    try:
        reply = calls.call("low_risk", system=system_prompt("low_risk", arm), contents=contents,
                           style=arm, response_schema=WRITING_SCHEMA, max_output_tokens=1024)
    except llm.LLMUnavailable as error:
        return _degraded(machine, risk, calls, _unavailable(error), style=arm)
    writing, reason, details = _parse_writing(reply, decision, [], contents)
    if writing is None:
        return _degraded(machine, risk, calls, reason, style=arm, writing_errors=details)
    draft = WorkOrderDraft(**decision.model_dump(), steps=writing.steps, justification=writing.justification)
    return _finish(AgentRun(draft=draft, prompt_version=PROMPT_VERSION, decision=decision,
                            decision_source="rules_low_risk",
                            writing_warnings=writing_warnings(writing, arm, contents, decision)), calls)


def decide(machine: MachineInput, risk: RiskAssessment,
           calls: _Calls) -> tuple[Decision, list[ToolCall], str, list[str], dict | None, list[dict]]:
    """Calls 1 and 2, WITHOUT the arm.

    Returns (decision, tool calls, source, errors, review suggestion, corrections).

    The returned decision's review fields come from the fixed rules; Gemini's own review request is
    returned separately as the suggestion. Raises llm.LLMUnavailable if Gemini cannot be used.
    """
    facts = _facts(machine, risk)
    reply = calls.call("tools", system=system_prompt("tools"), contents=facts, tools=TOOL_DECLARATIONS,
                       max_output_tokens=1024)
    requests, corrections = fix_tool_requests(reply.function_calls, machine, risk)
    tool_calls = run_tools(requests)
    results = [c.model_dump(mode="json") for c in tool_calls]
    reply = calls.call("decision", system=system_prompt("decision"), contents=facts + "\n" + _data("tool_results", results),
                       response_schema=DECISION_SCHEMA, max_output_tokens=1024)
    data = reply.json()
    errors: list[str] = []
    decision = None
    if not isinstance(data, dict):
        errors.append("decision is not a JSON object")
    else:
        try:
            decision = Decision.model_validate(data)
        except ValidationError as error:
            errors += [f"schema: {'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()][:5]
    suggestion = None
    if decision is not None:
        suggestion = {"requires_human_review": decision.requires_human_review, "review_reason": decision.review_reason}
        decision, dropped = drop_out_of_stock(decision, tool_calls)
        corrections += dropped
        errors += guardrails.decision_errors(risk, decision, tool_calls)
    if not errors:
        return _rule_review(decision, risk, tool_calls, "llm"), tool_calls, "llm", [], suggestion, corrections
    rules = rule_based_plan(machine, risk, reason="")
    merged = tool_calls + [c for c in rules.tool_calls if c not in tool_calls]
    return (_rule_review(rules.decision, risk, merged, "rules_fallback"), merged, "rules_fallback", errors, suggestion,
            corrections)


def plan(machine: MachineInput, risk: RiskAssessment, arm: str) -> AgentRun:
    calls = _Calls()
    if risk.risk_band == RiskBand.LOW:
        return _low_risk(machine, risk, arm, calls)
    try:
        decision, tool_calls, source, errors, suggestion, corrections = decide(machine, risk, calls)  # no arm here
    except llm.LLMUnavailable as error:
        return _degraded(machine, risk, calls, _unavailable(error), style=arm)

    def result(steps, justification, degraded=False, reason="", warnings=(), writing_errors=()):
        draft = WorkOrderDraft(**decision.model_dump(), steps=steps, justification=justification)
        return _finish(AgentRun(draft=draft, tool_calls=tool_calls, prompt_version=PROMPT_VERSION, degraded=degraded,
                                degraded_reason=reason, decision=decision, decision_source=source,
                                decision_errors=errors, writing_warnings=list(warnings),
                                writing_errors=list(writing_errors), agent_review_suggestion=suggestion,
                                corrections=corrections), calls)

    contents = "\n".join([_facts(machine, risk), _data("tool_results", [c.model_dump(mode="json") for c in tool_calls]),
                          _data("decision", _decision_data(decision)),
                          _data("cost_facts", _cost_facts(machine, decision))])
    try:
        reply = calls.call("write", system=system_prompt("write", arm), contents=contents, style=arm,
                           response_schema=WRITING_SCHEMA)
    except llm.LLMUnavailable as error:
        return result(*_rule_text(decision, risk, arm), degraded=True, reason=_unavailable(error, " at writing"))
    writing, reason, details = _parse_writing(reply, decision, tool_calls, contents)
    if writing is None:
        return result(*_rule_text(decision, risk, arm), degraded=True, reason=reason, writing_errors=details)
    return result(writing.steps, writing.justification, warnings=writing_warnings(writing, arm, contents, decision))
