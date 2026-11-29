"""Validation, safety rules and the review decision.  OWNER: WP3.

The safety rules here are deterministic and sit outside the LLM and the bandit
(go/no-go criterion 3). `finalise()` never receives the writing style (arm): a test
checks its signature. Since agent-v2 the final `review` comes ONLY from the fixed rules
below (`review_reasons`). Gemini's own review request is logged by the agent as
`agent_review_suggestion`, to measure disagreement, but it never decides.

Checks on a work order:
1. Arm-free decision: if the agent logged the decision it took WITHOUT the arm
   (agent.AgentRun.decision), a draft whose decision fields differ from it is rejected:
   the arm-free fields are restored and the order is sent to review (failed_validation).
2. Consistency with the risk band: low risk -> monitor (P4/P3); otherwise no "monitor", a
   priority allowed for the band, an action that fits the failure mode, and a failure mode
   among the two most likely ones.
3. Grounding: part ids only from check_spare_parts results, window ids only from
   find_maintenance_window results; the text may not mention other part or window ids.
4. No money in the text: euro amounts come only from tools.estimate_costs (decision D2).
5. Mandatory review (deterministic, `review_reasons`): critical risk, a P1 order (the plant
   policy requires the supervisor's approval), reading outside the training range, prediction in
   the uncertainty band, failed validation, a decision taken by the fallback rules because
   Gemini's was invalid, a chosen part with zero stock, or a P1/P2 order without a maintenance
   window. The draft's `requires_human_review` and `review_reason` are overwritten with the result.
6. Grounded numbers (`ungrounded_numbers`, applied by the agent to every text Gemini writes):
   every number in the steps and justification must appear in the data that call received,
   allowing for rounding and percentages. Otherwise the text is not used (degraded mode).
"""

import re

from maintai import tools
from maintai.schemas import (Action, AgentResult, FailureMode, FinalWorkOrder, MachineInput, Priority,
                             RiskAssessment, RiskBand, ToolCall)

DECISION_FIELDS = ("priority", "action", "failure_mode_addressed", "part_ids", "window_id",
                   "requires_human_review", "review_reason")
# What the agent decides without the arm. The review fields are not in it: they are recomputed here by rules.
ARM_FREE_FIELDS = ("priority", "action", "failure_mode_addressed", "part_ids", "window_id")

REVIEW_REASON_TEXT = {
    "critical_risk": "critical risk",
    "p1_supervisor_approval": "a P1 order needs the maintenance supervisor's approval",
    "out_of_training_range": "reading outside the model's training range",
    "uncertain_prediction": "prediction close to the decision threshold",
    "failed_validation": "the order failed a validation check",
    "rules_fallback": "the AI decision was invalid and the fallback rules decided",
    "part_out_of_stock": "a chosen spare part is out of stock",
    "no_maintenance_window": "urgent order without a maintenance window",
}

# Safe actions per failure mode (schedule_inspection is always acceptable for an intervention).
ACTION_FOR_MODE = {
    FailureMode.TWF: {Action.REPLACE_TOOL, Action.STOP_AND_INSPECT},
    FailureMode.OSF: {Action.REDUCE_LOAD, Action.REPLACE_TOOL, Action.STOP_AND_INSPECT},
    FailureMode.HDF: {Action.COOLING_CHECK, Action.STOP_AND_INSPECT},
    FailureMode.PWF: {Action.POWER_CHECK, Action.REDUCE_LOAD, Action.STOP_AND_INSPECT},
    FailureMode.RNF: {Action.STOP_AND_INSPECT},
    FailureMode.NONE: set(),
}
PRIORITY_FOR_BAND = {
    RiskBand.LOW: {Priority.P4, Priority.P3},
    RiskBand.MEDIUM: {Priority.P3, Priority.P2},
    RiskBand.HIGH: {Priority.P2, Priority.P1},
    RiskBand.CRITICAL: {Priority.P1},
}

_MONEY = re.compile(r"(€|\$|£)\s*\d|\d[\d.,\s]*(€|\$|£|\beur\b|\beuros?\b|\busd\b|\bdollars?\b)"
                    r"|\b(eur|euros?|usd)\s*\d", re.IGNORECASE)
_PART_ID = re.compile(r"\bP-[A-Z]{2}-\d{3}\b")
_WINDOW_ID = re.compile(r"\bW-\d{4}-\d{2}-\d{2}-[A-Z]\b")


def _value(x):
    return getattr(x, "value", x)


def grounded_ids(tool_calls: list[ToolCall]) -> tuple[dict[str, int], set[str]]:
    """({part_id: in_stock}, {window_id}) that appeared in the results of the right tools."""
    parts, windows = {}, set()
    for call in tool_calls:
        items = call.result if isinstance(call.result, list) else [call.result]
        for item in items:
            if not isinstance(item, dict):
                continue
            if call.name == "check_spare_parts" and item.get("part_id"):
                parts[str(item["part_id"])] = int(item.get("in_stock", 0) or 0)
            if call.name == "find_maintenance_window" and item.get("window_id"):
                windows.add(str(item["window_id"]))
    return parts, windows


def decision_errors(risk: RiskAssessment, decision, tool_calls: list[ToolCall]) -> list[str]:
    """What is wrong with a decision (a WorkOrderDraft or agent.Decision), as a list. Empty if valid."""
    errors = []
    band = risk.risk_band
    priority, action = Priority(_value(decision.priority)), Action(_value(decision.action))
    mode = FailureMode(_value(decision.failure_mode_addressed))
    if priority not in PRIORITY_FOR_BAND[band]:
        errors.append(f"priority {priority.value} not allowed for {band.value} risk")
    if band == RiskBand.LOW:
        if action != Action.MONITOR:
            errors.append(f"action {action.value} at low risk (expected monitor)")
    else:
        if action == Action.MONITOR:
            errors.append(f"action monitor not allowed at {band.value} risk")
        elif action != Action.SCHEDULE_INSPECTION and action not in ACTION_FOR_MODE.get(mode, set()):
            errors.append(f"action {action.value} does not fit failure mode {mode.value}")
        top = [m.mode for m in sorted(risk.likely_modes, key=lambda m: m.p, reverse=True)[:2]]
        if top and mode not in top:
            errors.append(f"failure mode {mode.value} is not among the most likely ({', '.join(m.value for m in top)})")
    parts, windows = grounded_ids(tool_calls)
    errors += [f"unknown part_id {p}" for p in decision.part_ids if p not in parts]
    if decision.window_id and decision.window_id not in windows:
        errors.append(f"unknown window_id {decision.window_id}")
    return errors


def text_errors(draft, tool_calls: list[ToolCall]) -> list[str]:
    """Problems in the free text: money amounts, or part/window ids that no tool returned."""
    text = " ".join(list(draft.steps) + [draft.justification])
    parts, windows = grounded_ids(tool_calls)
    errors = []
    if _MONEY.search(text):
        errors.append("money amount in the text (costs come only from the cost tool)")
    errors += [f"text mentions unknown part_id {p}" for p in sorted(set(_PART_ID.findall(text)) - set(parts))]
    errors += [f"text mentions unknown window_id {w}" for w in sorted(set(_WINDOW_ID.findall(text)) - windows)]
    return errors


# --- Grounded numbers ------------------------------------------------------------------------------

_TEXT_NUMBER = re.compile(r"(?<![A-Za-z0-9_.,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\d)(\s*(?:%|percent))?",
                          re.IGNORECASE)
_DATA_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def ungrounded_numbers(texts: list[str], data: str) -> list[str]:
    """Numbers in `texts` that do not appear in `data` (the exact input of the Gemini call).

    A number written with k decimals matches a data value that rounds to it (2 h <-> 2.0,
    13.3 <-> 13.33). A number followed by "%" or "percent" matches a probability (a data value
    between 0 and 1) x 100 (93.41 % <-> 0.9341). Part and window ids are checked separately
    (text_errors), and numbers glued to letters (P1, P4, v1) are labels, not quantities, in the
    text and in the data (ISO times such as "T14:00" still count as 14:00).
    """
    data = re.sub(r"(?<=\d)T(?=\d)", " ", data)
    values = [float(v) for v in _DATA_NUMBER.findall(data)]
    text = _WINDOW_ID.sub(" ", _PART_ID.sub(" ", " ".join(texts)))
    missing = []
    for match in _TEXT_NUMBER.finditer(text):
        raw, percent = match.group(1), bool(match.group(2))
        number = float(raw.replace(",", ""))
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tolerance = 0.5 * 10 ** -decimals + 1e-9
        candidates = [v * 100 for v in values if 0 <= v <= 1] if percent else values
        if not any(abs(c - number) <= tolerance for c in candidates):
            missing.append(raw + ("%" if percent else ""))
    return list(dict.fromkeys(missing))


# --- Review (deterministic) ------------------------------------------------------------------------

def review_reasons(risk: RiskAssessment, decision, tool_calls: list[ToolCall], errors: list[str] = (),
                   decision_source: str = "") -> list[str]:
    """Why a person must review this order, from fixed rules only (never from the LLM or the arm)."""
    priority = Priority(_value(decision.priority))
    reasons = []
    if risk.risk_band == RiskBand.CRITICAL:
        reasons.append("critical_risk")
    if priority == Priority.P1:
        reasons.append("p1_supervisor_approval")
    if risk.ood_flags:
        reasons.append("out_of_training_range")
    if risk.in_uncertainty_band:
        reasons.append("uncertain_prediction")
    if errors:
        reasons.append("failed_validation")
    if decision_source == "rules_fallback":
        reasons.append("rules_fallback")
    stock, _ = grounded_ids(tool_calls)
    if any(stock.get(p, 1) == 0 for p in decision.part_ids):
        reasons.append("part_out_of_stock")
    if priority in (Priority.P1, Priority.P2) and decision.window_id is None:
        reasons.append("no_maintenance_window")  # urgent work with no slot on the calendar: a person plans it
    return reasons


def review_text(reasons: list[str]) -> str:
    return ("Review required: " + "; ".join(REVIEW_REASON_TEXT.get(r, r) for r in reasons) + ".") if reasons else ""


def _decision_mismatch(result: AgentResult) -> tuple[list[str], dict]:
    """Arm-free fields where the draft differs from the arm-free decision, and the arm-free values."""
    decision = getattr(result, "decision", None)
    if decision is None:
        return [], {}
    reference = {f: _value(getattr(decision, f)) for f in ARM_FREE_FIELDS}
    differ = [f for f in ARM_FREE_FIELDS if _value(getattr(result.draft, f)) != reference[f]]
    return differ, reference


def finalise(machine: MachineInput, risk: RiskAssessment, result: AgentResult) -> FinalWorkOrder:
    draft = result.draft
    errors = []
    differ, reference = _decision_mismatch(result)
    if differ:  # reject the draft's decision: restore the arm-free one and send the order to a person
        errors.append(f"decision differs from the arm-free decision: {', '.join(differ)}")
        draft = draft.model_copy(update={f: reference[f] for f in differ})
        draft = type(draft).model_validate(draft.model_dump())
    errors += decision_errors(risk, draft, result.tool_calls)
    errors += text_errors(draft, result.tool_calls)

    reasons = review_reasons(risk, draft, result.tool_calls, errors, getattr(result, "decision_source", ""))
    draft = draft.model_copy(update={"requires_human_review": bool(reasons), "review_reason": review_text(reasons)})

    cost = None  # euros only from the cost tool, never from the LLM
    if draft.failure_mode_addressed != FailureMode.NONE:
        cost = tools.estimate_costs(draft.action.value, draft.failure_mode_addressed, machine.type)
    return FinalWorkOrder(draft=draft, cost=cost, review=bool(reasons), review_reasons=reasons,
                          validation_errors=errors)
