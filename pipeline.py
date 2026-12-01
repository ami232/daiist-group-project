"""Your product's logic: the two components and how one feeds the other.

Component A (component_a.py): Gemini vision classifies a solar-panel photo into
Clean / Dusty / Bird-drop / Electrical-damage / Physical-Damage.
Component B: PLACEHOLDER (part 3 replaces it with the agentic LLM). It receives A's label.

run(raw_input) keeps the contract that app.py, evaluate.py, main.py and check.py read.
`raw_input` is a path to a photo (gr.Image(type="filepath"), or the `input` column of eval/cases.csv).
"""

import component_a

VERSIONS = {
    "component_a": component_a.VERSION,
    "component_b": "placeholder-template-v0",
}

# Review rule (justified in REPORT.md, "Decision"): Gemini's confidence is not informative
# (0.94 when right, 0.90 when wrong), so the rule uses the predicted label. A photo is handled
# automatically only if A says Clean or Dusty; everything else goes to a person.
AUTO_LABELS = {"Clean", "Dusty"}

# Rough price estimate for the cost column. [CHECK Google's price page for the model in use.]
EUR_PER_1K_TOKENS = 0.0004


def component_b(a: dict) -> dict:
    """PLACEHOLDER second component: turns A's label into a recommendation."""
    replies = {
        "Clean": "The panel looks clean. No action is needed.",
        "Dusty": "The panel is dusty. We recommend a cleaning.",
        "Bird-drop": "There are bird droppings on the panel. We recommend a cleaning.",
        "Electrical-damage": "Possible electrical damage. A technician will contact you; this may be covered by the warranty.",
        "Physical-Damage": "Possible physical damage. A technician will contact you; this may be covered by the warranty.",
    }
    return {"reply": replies[a["label"]], "tokens": 0}


def run(raw_input: str) -> dict:
    path = str(raw_input)
    a = component_a.classify(path)
    b = component_b(a)
    tokens = int(a.get("tokens", 0)) + int(b["tokens"])
    features = component_a.image_features(path)
    return {
        "input_summary": f"photo {path.rsplit('/', 1)[-1]}",
        "features": features,
        "outputs": {
            "component_a": {"label": a["label"], "confidence": a["confidence"]},
            "component_b": b,
        },
        "versions": VERSIONS,
        "review": a["label"] not in AUTO_LABELS,
        "tokens": tokens,
        "cost_eur": round(tokens / 1000 * EUR_PER_1K_TOKENS, 6),
    }
