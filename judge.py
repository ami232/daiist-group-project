"""
LLM judge for the agent's rationale and brief, and its agreement with eval/human_labels.csv.
`uv run python judge.py` (run evaluate.py first: it writes eval/results.csv;
make_extra_briefs.py writes eval/extra_briefs.csv)
"""

import ast
import csv
import json
import os
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

import env

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "eval" / "cases.csv"
RESULTS = ROOT / "eval" / "results.csv"
EXTRA = ROOT / "eval" / "extra_briefs.csv"
HUMAN = ROOT / "eval" / "human_labels.csv"
OUT = ROOT / "eval" / "judge_results.csv"

MODEL = "gemini-3.1-flash-lite"
FALLBACK_MODEL = "gemini-3.5-flash"

SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["yes", "no"]},
        "comment": {"type": "string"},
    },
    "required": ["label", "comment"],
}

INSTRUCTIONS = """You are a strict reviewer of an AI assistant that recommends a support \
intervention to a university student success office.

You get the student record, the output of the dropout model (probability, risk factors and \
protective factors) and the assistant's chosen intervention, rationale and brief for the tutor.

Answer "yes" only if ALL of these hold:
1. The rationale is correct: every statement about the student matches the record.
2. The rationale is supported by the dropout model's risk factors (it relies on them, \
it does not invent causes).
3. The intervention fits the rationale.
4. The brief is consistent with the rationale and does not add facts that are not in the record.

Answer "no" if any statement is wrong, invented or unsupported. \
Keep the comment to one or two sentences saying why."""


def ask_judge(prompt: str) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = types.GenerateContentConfig(
        system_instruction=INSTRUCTIONS, temperature=0,
        response_mime_type="application/json", response_json_schema=SCHEMA,
    )
    last_error = None
    for model in (MODEL, FALLBACK_MODEL):
        for attempt in range(3):
            try:
                response = client.models.generate_content(model=model, contents=prompt, config=config)
                return json.loads(response.text)
            except Exception as error:  # quota or overload: wait and retry
                last_error = error
                time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Judge failed: {last_error}")


def build_prompt(record: str, a: dict, b: dict) -> str:
    def lines(items):
        return "\n".join(f"- {f['feature']}: {f['description']}" for f in items) or "- (none)"

    return (
        f"Student record:\n{record}\n\n"
        f"Dropout model: probability {a['dropout_probability']:.1%}\n"
        f"Risk factors:\n{lines(a['risk_factors'])}\n"
        f"Protective factors:\n{lines(a['protective_factors'])}\n\n"
        f"Assistant's intervention: {b['intervention']}\n"
        f"Assistant's rationale: {b['rationale']}\n"
        f"Assistant's brief: {b['brief']}\n"
    )


def judge_all() -> pd.DataFrame:
    with CASES.open(newline="", encoding="utf-8") as f:
        records = {r["id"]: r["input"] for r in csv.DictReader(f)}
    items = [(r["id"], records[r["id"]], r["outputs"]) for _, r in pd.read_csv(RESULTS).iterrows()]
    if EXTRA.is_file():
        items += [(r["id"], r["input"], r["outputs"]) for _, r in pd.read_csv(EXTRA).iterrows()]
    rows = []
    for cid, record, raw in items:
        outputs = ast.literal_eval(raw)
        a, b = outputs.get("component_a") or {}, outputs.get("component_b") or {}
        # Skip refusals and rule-based plans: only briefs written by Gemini.
        if b.get("decision") == "refuse" or b.get("model") == "rules":
            continue
        verdict = ask_judge(build_prompt(record, a, b))
        rows.append({"id": cid, "label": verdict["label"], "comment": verdict["comment"]})
        print(f"  judged {cid}: {verdict['label']}")
        time.sleep(1)
    judged = pd.DataFrame(rows)
    judged.to_csv(OUT, index=False)
    print(f"\nWrote {OUT.relative_to(ROOT)} ({len(judged)} briefs).")
    return judged


def agreement(judged: pd.DataFrame) -> None:
    if not HUMAN.is_file():
        print("No eval/human_labels.csv yet: agreement not computed.")
        return
    human = pd.read_csv(HUMAN)
    human["label"] = human["label"].astype(str).str.strip().str.lower()
    both = human.merge(judged, on="id", suffixes=("_human", "_judge"))
    if both.empty:
        print("No ids in common between human_labels.csv and the judge: agreement not computed.")
        return
    accuracy = (both["label_human"] == both["label_judge"]).mean()
    kappa = cohen_kappa_score(both["label_human"], both["label_judge"])
    print(f"\nAgreement judge vs human on {len(both)} briefs: accuracy {accuracy:.2f}, Cohen's kappa {kappa:.2f}")
    print(f"Human 'yes' rate {(both['label_human'] == 'yes').mean():.2f}, "
          f"judge 'yes' rate {(both['label_judge'] == 'yes').mean():.2f}")
    diff = both[both["label_human"] != both["label_judge"]]
    if len(diff):
        print("\nDisagreements (read these for the REPORT):")
        print(diff[["id", "label_human", "label_judge", "comment_human", "comment_judge"]].to_string(index=False))


def main() -> None:
    env.load_env()
    agreement(judge_all())


if __name__ == "__main__":
    main()