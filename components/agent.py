"""
Component B — agentic LLM: turns component A's risk assessment into an action plan.

OWNER: Julián. Everything below is a PLACEHOLDER (rules, no LLM) so the product runs
end to end today. Replace `plan()` with the Gemini agent (tools: the intervention
catalogue, capacity, eligibility…) but KEEP THE OUTPUT KEYS of `plan()`: app.py,
evaluate.py and monitor.py read them. You may add keys.

Input  : the validated student record and component A's output (see pipeline.py).
Output : {
    "decision": "intervene" | "no_action",
    "intervention": one of the ids in interventions.json,
    "priority": "high" | "medium" | "low" | "none",
    "rationale": str,          # why this intervention, citing A's factors
    "brief": str,              # 3-5 sentences for the tutor who will contact the student
    "needs_review": bool,      # the agent's own reason to send the case to a person
    "review_reason": str | None,
    "tokens": int,             # tokens spent (0 for the placeholder)
    "cost_eur": float,
    "version": str,            # model + prompt version, e.g. "gemini-3.5-flash/prompt-v1"
}
"""

from __future__ import annotations

import json
from pathlib import Path

CATALOGUE_PATH = Path(__file__).resolve().parent / "interventions.json"
VERSION = "placeholder-rules-v0"

# Which intervention addresses which kind of risk factor (placeholder logic).
_FACTOR_TO_INTERVENTION = {
    "s1_failed_units": "academic_tutoring", "s1_approval_rate": "academic_tutoring",
    "s1_grade": "academic_tutoring", "s1_no_grade": "academic_tutoring",
    "s1_evals_per_unit": "academic_tutoring", "s1_no_evaluations": "academic_tutoring",
    "s1_units_without_eval": "academic_tutoring", "s1_enrolled": "academic_tutoring",
    "scholarship": "financial_support", "displaced": "financial_support",
    "course": "career_guidance", "application_order": "career_guidance",
    "application_mode": "career_guidance", "prev_qualification": "career_guidance",
    "prev_qual_grade": "career_guidance", "admission_grade": "career_guidance",
    "mature_student": "working_student_mentoring", "evening": "working_student_mentoring",
    "log_age_at_enrollment": "working_student_mentoring",
}


def catalogue() -> list[dict]:
    return json.loads(CATALOGUE_PATH.read_text())["interventions"]


def plan(record: dict, risk: dict) -> dict:
    """PLACEHOLDER: pick the intervention that matches the strongest risk factor."""
    if not risk["at_risk"]:
        return {
            "decision": "no_action", "intervention": "none", "priority": "none",
            "rationale": f"Dropout probability {risk['dropout_probability']:.0%} is below the "
                         f"{risk['threshold']:.0%} threshold.",
            "brief": "No contact needed this semester.",
            "needs_review": False, "review_reason": None,
            "tokens": 0, "cost_eur": 0.0, "version": VERSION,
        }
    factors = risk["risk_factors"]
    top = factors[0] if factors else None
    intervention = _FACTOR_TO_INTERVENTION.get(top["feature"], "academic_tutoring") if top else "academic_tutoring"
    names = {i["id"]: i["name"] for i in catalogue()}
    priority = {"high": "high", "medium": "medium", "borderline": "low"}[risk["risk_band"]]
    reasons = "; ".join(f["description"] for f in factors) or "no single dominant factor"
    return {
        "decision": "intervene",
        "intervention": intervention,
        "priority": priority,
        "rationale": f"Main risk factors: {reasons}. {names[intervention]} addresses the strongest one.",
        "brief": f"Dropout risk {risk['dropout_probability']:.0%} ({risk['risk_band']}). "
                 f"Offer {names[intervention].lower()}. Key facts: {reasons}.",
        "needs_review": not factors,
        "review_reason": "no clear risk factor to act on" if not factors else None,
        "tokens": 0, "cost_eur": 0.0, "version": VERSION,
    }
