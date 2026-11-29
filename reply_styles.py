"""
The reply styles the RL bandit chooses between (RL bonus), and the step that applies them.

The arms:
  - standard   : component B's own reply (prompts/decision_v1.txt), untouched. No extra call.
  - concise    : the same reply rewritten shorter and more direct.
  - empathetic : the same reply rewritten warmer, acknowledging the problem first.

How a style is applied: AFTER component B has decided, a second, small Gemini call
(prompts/restyle_v1.txt) rewrites only the reply text. That call never sees the claim
text, the photo or the vision output, and it cannot return a decision. So the style
cannot change the decision, by construction, and the customer's text cannot inject
instructions into it.

Rules for editing:
- Bump `version` whenever you change an instruction or prompts/restyle_v1.txt. The
  bandit only counts feedback given to the current version of each style.
- DEFAULT is what evaluate.py, check.py and the /run endpoint use: no bandit, no
  extra call, exactly component B's output.
"""

from pathlib import Path

import decision
import gemini

ROOT = Path(__file__).resolve().parent
PROMPT_VERSION = "restyle_v1"

VARIANTS = {
    "standard": {
        "version": f"standard+{decision.PROMPT_VERSION}",
        "instruction": None,  # component B's reply as it is
    },
    "concise": {
        "version": f"concise-v1+{PROMPT_VERSION}",
        "instruction": "Concise: 2 short, direct sentences: the outcome, then what happens next. No greeting, no filler.",
    },
    "empathetic": {
        "version": f"empathetic-v1+{PROMPT_VERSION}",
        "instruction": (
            "Empathetic: open with one sentence acknowledging that receiving a damaged order is frustrating, "
            "then give the outcome and the next step in a warm, personal tone. 3 to 4 sentences. Do not over-apologise."
        ),
    },
}
DEFAULT = "standard"

SCHEMA = {
    "type": "OBJECT",
    "properties": {"reply": {"type": "STRING"}},
    "required": ["reply"],
}


def version(style: str) -> str:
    return VARIANTS[style]["version"]


def restyle(decision_name: str, reply: str, style: str) -> dict:
    """Rewrite `reply` in `style`. Never raises.

    Returns {"reply", "style", "tokens", "cost_eur", "latency_s"} plus "error" if the call failed.
    `style` in the result is the style ACTUALLY served: if the rewrite fails, the
    original reply is kept and the style is "standard", so the reward goes to what
    the agent really saw.
    """
    instruction = VARIANTS[style]["instruction"]
    if instruction is None:
        return {"reply": reply, "style": style, "tokens": 0, "cost_eur": 0.0, "latency_s": 0.0}
    system = (ROOT / "prompts" / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8")
    prompt = f"Style: {instruction}\n\nDecision: {decision_name}\n\nReply to rewrite:\n<reply>\n{reply}\n</reply>"
    try:
        result = gemini.generate_json(decision.MODELS, system, prompt, SCHEMA, use_cache=True)
        new_reply = str(result["answer"].get("reply", "")).strip()
        if not new_reply:
            raise gemini.GeminiError("empty reply")
    except gemini.GeminiError as error:
        return {"reply": reply, "style": DEFAULT, "tokens": 0, "cost_eur": 0.0, "latency_s": 0.0,
                "error": f"restyle to {style} failed: {error}"}
    return {"reply": new_reply, "style": style, "tokens": result["tokens"],
            "cost_eur": result["cost_eur"], "latency_s": result["latency_s"]}
