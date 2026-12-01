"""Component B: Gemini function calling chooses a maintenance planner queue.

The fault model (component A) sends a fault score, an out-of-range flag and the
maintenance context. This module decides which queues the assessment allows,
asks Gemini to pick one of them by calling the `route_case` tool, and validates
that call before using it. Users only see the fixed queue descriptions in
POLICIES (and app.py's fixed labels), never text written by Gemini.

`route(assessment, maintenance_context)` returns ({"action", "status", "reply"}, tokens):
- status "agent": Gemini chose `action` with a valid `route_case` call.
- any other status is the manual-review fallback: "missing_key", "api_http_<code>",
  "agent_unavailable" or "invalid_tool_call". The action is "review" and the reply
  says that Gemini did not choose a queue, so a planner must route the reading by hand.

Quick check: `uv run python routing_agent.py` routes four sample readings and says
whether each answer came from Gemini or from the fallback.
"""

import http.client
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = "gemini-3.1-flash-lite"
POLICY_VERSION = "prototype-queue-v2"
ENDPOINT = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
TIMEOUT_S = 20
RETRY_HTTP_CODES = {500, 502, 503, 504}  # transient Gemini server errors are retried once
RETRY_DELAY_S = 1.0

# Queue IDs and the fixed description shown for each one. app.py, the logs and the
# evaluation read these IDs: do not rename them.
POLICIES = {
    "monitor": "Keep in the routine monitoring queue.",
    "review": "Ask the maintenance planner to inspect this reading.",
    "priority_review": "Send to the maintenance planner's priority review queue.",
    "data_review": "Ask the maintenance planner to check the sensor data before routing.",
}

# Fault score bands. 0.25 is the prototype review threshold in audit_risk.py; both
# values are among the thresholds evaluated in train_risk.py.
PRIORITY_SCORE = 0.25  # at or above: high risk, priority review only
REVIEW_SCORE = 0.08    # at or above: review or priority review; below: low risk

# Manual-review fallback, used whenever Gemini did not make a valid choice.
FALLBACK_ACTION = "review"
FALLBACK_REPLY = (
    "Manual review (fallback): Gemini did not choose a queue. "
    "Ask the maintenance planner to route this reading by hand."
)
FALLBACK_STATUSES = ("missing_key", "agent_unavailable", "invalid_tool_call")  # plus "api_http_<code>"

SYSTEM_INSTRUCTION = (
    "You assist a maintenance planner. Select exactly one allowed queue by calling route_case once, "
    "and do not answer in text. The fault score ranks readings (higher means look sooner); it is not a "
    "probability of failure. The allowed queues already apply the plant's score and sensor-range rules, "
    "so never choose a queue outside them. Within the allowed options, repeat alerts favor a "
    "higher-priority queue. A recent service without a repeat alert favors the least urgent allowed "
    "queue. Consider the score and context together. Your actions only select a planner queue."
)


def allowed_policies(assessment):
    """The queue IDs Gemini may choose for this assessment, least urgent first."""
    if assessment["outside_training_range"]:
        return ["data_review"]
    score = assessment["fault_score"]
    if score >= PRIORITY_SCORE:
        return ["priority_review"]
    if score >= REVIEW_SCORE:
        return ["review", "priority_review"]
    return ["monitor", "review"]


def is_fallback(decision):
    """True when the decision is the manual-review fallback, not a queue Gemini chose."""
    status = decision.get("status", "")
    return status in FALLBACK_STATUSES or status.startswith("api_http_")


def route(assessment, maintenance_context):
    """Return the validated queue decision and Gemini's reported token count."""
    allowed = allowed_policies(assessment)
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return _fallback("missing_key")
    try:
        response = _call_gemini(_payload(assessment, maintenance_context, allowed), key)
    except HTTPError as error:
        return _fallback(f"api_http_{error.code}")
    except (URLError, TimeoutError, OSError, http.client.HTTPException, ValueError):
        return _fallback("agent_unavailable")

    tokens = _token_count(response)
    policy = _chosen_policy(response, allowed)
    if policy is None:
        return _fallback("invalid_tool_call", tokens)
    return {"action": policy, "status": "agent", "reply": POLICIES[policy]}, tokens


def _fallback(status, tokens=0):
    return {"action": FALLBACK_ACTION, "status": status, "reply": FALLBACK_REPLY}, tokens


def _payload(assessment, maintenance_context, allowed):
    context = {
        "assessment": assessment,
        "maintenance_context": maintenance_context,
        "available_policies": {name: POLICIES[name] for name in allowed},
    }
    return {
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": [{"role": "user", "parts": [{"text": json.dumps(context)}]}],
        "tools": [{"functionDeclarations": [{
            "name": "route_case",
            "description": "Apply one maintenance queue policy to the model assessment.",
            "parameters": {"type": "OBJECT", "properties": {
                "policy_id": {
                    "type": "STRING",
                    "enum": allowed,
                    "description": "One of the allowed queue IDs in available_policies.",
                },
            }, "required": ["policy_id"]},
        }]}],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["route_case"]}},
    }


def _call_gemini(payload, key):
    """POST the request and return the decoded JSON, retrying once after a transient server error."""
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "x-goog-api-key": key}
    for attempt in range(2):
        request = Request(ENDPOINT, data=body, headers=headers, method="POST")
        try:
            with urlopen(request, timeout=TIMEOUT_S) as stream:
                return json.load(stream)
        except HTTPError as error:
            if attempt == 0 and error.code in RETRY_HTTP_CODES:
                time.sleep(RETRY_DELAY_S)
                continue
            raise
    raise AssertionError("unreachable")


def _chosen_policy(response, allowed):
    """The queue ID from Gemini's route_case call, or None if the call is missing, invalid or ambiguous."""
    if not isinstance(response, dict):
        return None
    candidates = response.get("candidates")
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        return None
    content = candidates[0].get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    if not isinstance(parts, list):
        return None
    choices = set()
    for part in parts:
        call = part.get("functionCall") if isinstance(part, dict) else None
        if not isinstance(call, dict):
            continue  # text or thought parts are ignored; only the tool call counts
        args = call.get("args")
        policy = args.get("policy_id") if isinstance(args, dict) else None
        if call.get("name") != "route_case" or policy not in allowed:
            return None
        choices.add(policy)
    return choices.pop() if len(choices) == 1 else None


def _token_count(response):
    usage = response.get("usageMetadata") if isinstance(response, dict) else None
    tokens = usage.get("totalTokenCount", 0) if isinstance(usage, dict) else 0
    return tokens if isinstance(tokens, int) and tokens >= 0 else 0


if __name__ == "__main__":
    import env
    import maintenance_model

    env.load_env()
    samples = {
        "normal": "H,298.2,308.3,1824,24.2,49",
        "high risk": "L,298.5,309.6,1300,65,220",
        "high risk, repeat alert": "L,298.9,308.4,1290,68.2,210,repeat_alert",
        "out of range": "L,310,320,1500,40,100",
    }
    print(f"GEMINI_API_KEY is {'set' if os.environ.get('GEMINI_API_KEY', '').strip() else 'NOT set'}")
    for name, raw in samples.items():
        values, context = maintenance_model.parse_readings(raw)
        assessment = maintenance_model.assess(values)
        decision, tokens = route(assessment, context)
        source = "manual-review fallback" if is_fallback(decision) else "live Gemini tool call"
        print(f"{name:<24} score {assessment['fault_score']:.3f}  out_of_range={assessment['outside_training_range']!s:<5}  "
              f"-> {decision['action']:<15} status={decision['status']:<18} tokens={tokens:<5} ({source})")
