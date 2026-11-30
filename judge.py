"""
LLM judge for the agent's free-text output (the swap suggestion and its message).
Checked against our own labels in eval/human_labels.csv (see evaluate.py).
"""

import json

from pydantic import BaseModel, Field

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


def judge(product: dict, grade: str, swap: dict) -> dict:
    from google.genai import types

    case = {
        "original": {k: product.get(k) for k in ("product_name", "brand", "flavour", "category")} | {"nutriscore": grade},
        "suggestions": [{k: s[k] for k in ("name", "brand", "nutriscore")} for s in swap.get("suggestions", [])],
        "message": swap.get("message", ""),
    }
    text = json.dumps(case, ensure_ascii=False, sort_keys=True)
    key = llm.cache_key("judge", llm.MODEL, JUDGE_VERSION, text)
    if (hit := llm.cache_get(key)) is not None:
        return hit
    config = types.GenerateContentConfig(temperature=0, system_instruction=RUBRIC,
                                         response_mime_type="application/json", response_schema=Verdict)
    response, tin, tout = llm.generate([text], config)
    v = Verdict.model_validate_json(response.text)
    out = {"verdict": v.verdict.strip().lower(), "reason": v.reason, "tokens": tin + tout, "cost_eur": llm.cost_eur(tin, tout)}
    llm.cache_put(key, out)
    return out
