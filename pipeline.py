"""
Retention Copilot: the two components and how one feeds the other.

    student record (JSON) ──► A. dropout model (components/tabular.py)
                                 probability, risk band, risk / protective factors
                          ──► B. agent (components/agent.py)
                                 intervention, priority, rationale, brief for the tutor
                          ──► review? (A's borderline band, or B's own reason)

INPUT CONTRACT — `raw_input` is a JSON object with the student's anonymous data at the
end of the 1st semester (fields in `components.tabular.RECORD_FIELDS`), or the path of
a .json file holding one. Example:

    {"course": "Nursing", "age_at_enrollment": 19, "scholarship": false, "evening": false,
     "s1_units_enrolled": 6, "s1_units_evaluated": 8, "s1_units_approved": 3,
     "s1_grade_average": 11.2}

Anything else (free text, a record with personal data, missing or unknown fields) is refused:
component A returns {"valid": false, "error": ...} and B does not run.

OUTPUT CONTRACT — keep what `run()` returns (app.py, evaluate.py, main.py and check.py
read it):

    outputs["component_a"] = {"valid", "error", "dropout_probability", "threshold",
                              "at_risk", "risk_band", "in_review_band",
                              "risk_factors", "protective_factors", "model_version"}
    outputs["component_b"] = see components/agent.py
"""

import json
from pathlib import Path

from components import agent, tabular

# Input features the drift check watches. monitoring/reference_features.csv has these, plus
# dropout_probability (A's output) and input_valid (0 for refused inputs).
DRIFT_FEATURES = [
    "age_at_enrollment", "evening", "scholarship", "s1_units_enrolled",
    "s1_approval_rate", "s1_grade_average", "admission_grade",
]


def read_input(raw_input) -> str:
    """Text as it is; for a file path, the file's text."""
    path = Path(str(raw_input).strip())
    if len(str(raw_input)) < 300 and path.suffix == ".json" and path.is_file():
        return path.read_text(encoding="utf-8")
    return str(raw_input)


def input_features(record: dict, risk: dict) -> dict[str, float]:
    """Numbers that describe the input, for the drift check."""
    enrolled = record["s1_units_enrolled"]
    values = {
        "age_at_enrollment": record["age_at_enrollment"],
        "evening": int(record["evening"]),
        "scholarship": int(record["scholarship"]),
        "s1_units_enrolled": enrolled,
        "s1_approval_rate": record["s1_units_approved"] / enrolled if enrolled else 0.0,
        "s1_grade_average": record["s1_grade_average"],
        "admission_grade": record["admission_grade"],
    }
    return {k: round(float(values[k]), 4) for k in DRIFT_FEATURES} | {
        "dropout_probability": float(risk["dropout_probability"]),
    }


def summarize(record: dict) -> str:
    """Short, anonymous summary for the log."""
    return (f"{record['course']}, age {record['age_at_enrollment']}, "
            f"{'evening' if record['evening'] else 'day'}, "
            f"{'scholarship' if record['scholarship'] else 'no scholarship'}, "
            f"S1 {record['s1_units_approved']}/{record['s1_units_enrolled']} approved, "
            f"grade {record['s1_grade_average']}")


def run(raw_input: str) -> dict:
    text = read_input(raw_input)
    versions = {"component_a": tabular.VERSION, "component_b": agent.VERSION}
    try:
        record = tabular.parse_record(text)
    except tabular.InvalidRecord as error:
        refusal = {"decision": "refuse", "intervention": "none", "priority": "none",
                   "rationale": str(error), "brief": "", "needs_review": False,
                   "review_reason": None, "tokens": 0, "cost_eur": 0.0, "version": agent.VERSION}
        return {
            "input_summary": "invalid input" if text.strip().startswith("{") else "not a student record",
            "features": {"input_valid": 0.0},
            "outputs": {"component_a": {"valid": False, "error": str(error)}, "component_b": refusal},
            "versions": versions,
            "review": False,
            "tokens": 0,
            "cost_eur": 0.0,
        }

    risk = {"valid": True, "error": None} | tabular.predict(record)
    plan = agent.plan(record, risk)
    versions["component_b"] = plan.get("version", agent.VERSION)
    return {
        "input_summary": summarize(record),
        "features": input_features(record, risk) | {"input_valid": 1.0},
        "outputs": {"component_a": risk, "component_b": plan},
        "versions": versions,
        "review": bool(risk["in_review_band"] or plan["needs_review"]),
        "tokens": int(plan["tokens"]),
        "cost_eur": float(plan["cost_eur"]),
    }


if __name__ == "__main__":
    import sys
    print(json.dumps(run(sys.argv[1]), indent=2))
