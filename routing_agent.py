"""Use Gemini function calling to choose and apply a maintenance queue policy."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = "gemini-3.1-flash-lite"
POLICY_VERSION = "prototype-queue-v1"
POLICIES = {
    "monitor": "Keep in the routine monitoring queue.",
    "review": "Ask the maintenance planner to inspect this reading.",
    "priority_review": "Send to the maintenance planner's priority review queue.",
    "data_review": "Ask the maintenance planner to check the sensor data before routing.",
}


def route(assessment, maintenance_context):
    """Return the validated tool result and Gemini's reported token count."""
    if assessment["outside_training_range"]:
        allowed = ["data_review"]
    elif assessment["fault_score"] >= 0.25:
        allowed = ["priority_review"]
    elif assessment["fault_score"] >= 0.08:
        allowed = ["review", "priority_review"]
    else:
        allowed = ["monitor", "review"]

    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return {"action": "review", "status": "missing_key", "reply": POLICIES["review"]}, 0

    context = {
        "assessment": assessment,
        "maintenance_context": maintenance_context,
        "available_policies": {name: POLICIES[name] for name in allowed},
    }
    payload = {
        "systemInstruction": {"parts": [{"text": (
            "You assist a maintenance planner. Select one allowed queue by calling route_case. "
            "Within the allowed options, repeat alerts favor a higher-priority queue. A recent service "
            "without a repeat alert favors the least urgent allowed queue. Consider the score and context together. "
            "Your actions only select a planner queue."
        )}]},
        "contents": [{"role": "user", "parts": [{"text": json.dumps(context)}]}],
        "tools": [{"functionDeclarations": [{
            "name": "route_case",
            "description": "Apply a maintenance queue policy to the model assessment.",
            "parameters": {"type": "OBJECT", "properties": {
                "policy_id": {"type": "STRING", "enum": allowed},
            }, "required": ["policy_id"]},
        }]}],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["route_case"]}},
    }
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    try:
        with urlopen(request, timeout=20) as stream:
            response = json.load(stream)
    except HTTPError as error:
        return {"action": "review", "status": f"api_http_{error.code}", "reply": POLICIES["review"]}, 0
    except (URLError, TimeoutError, ValueError):
        return {"action": "review", "status": "agent_unavailable", "reply": POLICIES["review"]}, 0

    tokens = response.get("usageMetadata", {}).get("totalTokenCount", 0)
    candidates = response.get("candidates", [])
    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
    for part in parts:
        call = part.get("functionCall", {})
        policy = call.get("args", {}).get("policy_id")
        if call.get("name") == "route_case" and policy in allowed:
            return {"action": policy, "status": "agent", "reply": POLICIES[policy]}, tokens
    return {"action": "review", "status": "invalid_tool_call", "reply": POLICIES["review"]}, tokens
