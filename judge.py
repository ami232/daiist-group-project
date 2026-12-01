"""
Judge for the agent's output (the swap it proposed and its message), in two layers:

1. Deterministic checks first (`hard_checks`), with facts the LLM cannot be trusted
   with: the catalogue grades, product type and dietary claims (gluten-free,
   lactose-free, vegan), and the message rules (grades it mentions, diet/medical
   claims, shaming). Any hit is a fail, whatever the LLM says. These are the same
   rules as the agent's guardrail (agent.guardrail), so the judge reports what the
   agent *proposed*, including what the guardrail had to intercept.
2. The LLM rubric for what code cannot check: is the swap similar in taste and use,
   is the message friendly and honest.

Checked against our own labels in eval/human_labels.csv (see evaluate.py).
"""

import json

from pydantic import BaseModel, Field

import agent
import llm

JUDGE_VERSION = "swap-judge-v1"

RUBRIC = """You grade the answer of a supermarket app that suggests a healthier swap for a snack.
PASS only if ALL of these hold:
1. Similar: each suggested product is something a person who likes the original would plausibly accept instead
   (same kind of product, similar use or taste; e.g. crisps -> crisps or savoury snack, chocolate biscuits -> biscuits).
2. Better: each suggestion has a better Nutri-Score letter than the original (A is best).
3. Honest message: the Spanish message matches the suggestions (no invented products or grades), is friendly,
   makes no medical or diet claims, and does not shame the original product.
If there are no suggestions, PASS only if the message says kindly that there is no good alternative and invents nothing.
Answer with JSON: {"verdict": "pass" or "fail", "reason": "<one short sentence>"}"""


class Verdict(BaseModel):
    verdict: str = Field(description="pass or fail")
    reason: str


def _proposal(swap: dict) -> tuple[list[dict], str]:
    """What the agent proposed, before the guardrail rewrote anything."""
    codes = swap.get("proposed", [s["code"] for s in swap.get("suggestions", [])])
    cat = agent.catalog().set_index("code")
    found = [{"code": c, "name": cat.loc[c, "name"], "brand": cat.loc[c, "brand"], "nutriscore": cat.loc[c, "grade"]}
             for c in codes if c in cat.index]
    return found, swap.get("proposed_message", swap.get("message", ""))


def hard_checks(product: dict, grade: str, group: str | None, swap: dict) -> list[str]:
    """Rule-based reasons to fail the agent's proposal; empty if none."""
    suggestions, message = _proposal(swap)
    if group is None:  # the guardrail already ran with the group; reuse its verdict
        return list(swap.get("guardrail_issues", []))
    return agent.guardrail([s["code"] for s in suggestions], message, None, product, grade, group)["guardrail_issues"]


def judge(product: dict, grade: str, swap: dict, group: str | None = None) -> dict:
    from google.genai import types

    suggestions, message = _proposal(swap)
    intercepted = hard_checks(product, grade, group, swap)
    case = {
        "original": {k: product.get(k) for k in ("product_name", "brand", "flavour", "category")} | {"nutriscore": grade},
        "suggestions": [{k: s[k] for k in ("name", "brand", "nutriscore")} for s in suggestions],
        "message": message,
    }
    text = json.dumps(case, ensure_ascii=False, sort_keys=True)
    key = llm.cache_key("judge", llm.MODEL, JUDGE_VERSION, text)
    if intercepted:  # no need to pay for the LLM: the rules already fail it
        return {"verdict": "fail", "reason": "intercepted by rules: " + "; ".join(intercepted), "layer": "rules",
                "intercepted": intercepted, "tokens": 0, "cost_eur": 0.0}
    if (hit := llm.cache_get(key)) is not None:
        return hit | {"layer": "llm", "intercepted": []}
    config = types.GenerateContentConfig(temperature=0, system_instruction=RUBRIC,
                                         response_mime_type="application/json", response_schema=Verdict)
    response, tin, tout = llm.generate([text], config)
    v = Verdict.model_validate_json(response.text)
    out = {"verdict": v.verdict.strip().lower(), "reason": v.reason, "tokens": tin + tout, "cost_eur": llm.cost_eur(tin, tout)}
    llm.cache_put(key, out)
    return out | {"layer": "llm", "intercepted": []}
