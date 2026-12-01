"""Your product's logic: the two components and how one feeds the other.

Component A (component_a.py): Gemini vision classifies a solar-panel photo into
Clean / Dusty / Bird-drop / Electrical-damage / Physical-Damage.
Component B (component_b.py): an agentic LLM (Gemini with tools). It receives A's label and
confidence, looks up the policy and the service prices (knowledge/service_policy.json) and writes
the reply to the customer.

run(raw_input) keeps the contract that app.py, evaluate.py, main.py and check.py read.
`raw_input` is a path to a photo (gr.Image(type="filepath"), or the `input` column of eval/cases.csv).
"""

import component_a
import component_b

VERSIONS = {
    "component_a": component_a.VERSION,
    "component_b": component_b.version(),
}

# Review rule (justified in REPORT.md, "Decision"): Gemini's confidence is not informative
# (0.94 when right, 0.90 when wrong), so the rule uses the predicted label. A photo is handled
# automatically only if A says Clean or Dusty; everything else goes to a person.
AUTO_LABELS = {"Clean", "Dusty"}

# Rough price estimate for component A's tokens (mostly the image).
# [CHECK Google's price page for the model in use.] Component B counts its own cost, per input and output token.
EUR_PER_1K_TOKENS = 0.0004


def run(raw_input: str) -> dict:
    path = str(raw_input)
    a = component_a.classify(path)
    automatic = a["label"] in AUTO_LABELS
    b = component_b.respond(a, automatic=automatic)  # B's input is A's output
    tokens = int(a.get("tokens", 0)) + int(b["tokens"])
    cost_a = int(a.get("tokens", 0)) / 1000 * EUR_PER_1K_TOKENS
    features = component_a.image_features(path)
    return {
        "input_summary": f"photo {path.rsplit('/', 1)[-1]}",
        "features": features,
        "outputs": {
            "component_a": {"label": a["label"], "confidence": a["confidence"]},
            "component_b": b,
        },
        "versions": VERSIONS | {"component_b": component_b.version()},
        # A person reviews every label outside AUTO_LABELS, and also any photo A is not sure about
        # (B sets `escalate` when A's confidence is below component_b.LOW_CONFIDENCE).
        "review": (not automatic) or b["escalate"],
        "tokens": tokens,
        "cost_eur": round(cost_a + b["cost_eur"], 6),
    }
