"""Chain numeric fault scoring and agent-assisted maintenance queue routing."""

from time import perf_counter

import maintenance_model
import routing_agent

VERSIONS = {
    "component_a": maintenance_model.MODEL_VERSION,
    "component_b": f"{routing_agent.MODEL}/{routing_agent.POLICY_VERSION}",
}


def run(raw_input: str) -> dict:
    started = perf_counter()
    try:
        values, context = maintenance_model.parse_readings(str(raw_input))
    except ValueError as error:
        return {
            "input_summary": "Invalid maintenance readings",
            "features": {},
            "outputs": {
                "component_a": {"status": "invalid_input"},
                "component_b": {"action": "out_of_scope", "status": "invalid_input", "reply": str(error)},
            },
            "versions": VERSIONS,
            "review": False,
            "tokens": 0,
            "cost_eur": 0.0,
        }

    assessment = maintenance_model.assess(values)
    model_seconds = perf_counter() - started
    started = perf_counter()
    decision, tokens = routing_agent.route(assessment, context)
    agent_seconds = perf_counter() - started
    features = dict(zip(maintenance_model.FEATURES[:5], values[:5], strict=True))
    features["fault_score"] = assessment["fault_score"]
    return {
        "input_summary": f"Machine readings with maintenance context {context}",
        "features": features,
        "outputs": {"component_a": assessment, "component_b": decision},
        "versions": VERSIONS,
        "review": decision["action"] != "monitor",
        "tokens": tokens,
        "cost_eur": 0.0,  # Prototype uses the Gemini free tier.
        "component_metrics": {
            "component_a": {"latency_s": round(model_seconds, 6), "tokens": 0, "cost_eur": 0.0},
            "component_b": {"latency_s": round(agent_seconds, 6), "tokens": tokens, "cost_eur": 0.0},
        },
    }
