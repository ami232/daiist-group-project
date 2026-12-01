"""LLM judge for Component B's replies, and its agreement with YOUR OWN labels.

    uv run python judge.py sheet     # eval/label_sheet.csv: the replies to label by hand (the judge's verdicts are hidden)
    uv run python judge.py import    # the filled label_sheet.csv -> eval/human_labels.csv (id,label,comment)
    uv run python judge.py agree     # judge every reply of eval/results.csv and compare with eval/human_labels.csv

Run `uv run python main.py evaluate` first: it writes eval/results.csv with B's replies.
The judge and you use the same rubric (RUBRIC below) and the same two labels: pass / fail.
The judge grades B only against what B received (A's label, confidence, review flag, the policy),
not whether A classified the photo correctly: that is measured in the end-to-end evaluation.

Judge verdicts are cached in eval/judge_results.csv (same reply, same judge version: no new call).
Optional: GEMINI_JUDGE_MODEL (default: Component B's model; a different model reduces self-preference bias).
"""

import argparse
import ast
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

import component_b
import env

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "eval" / "results.csv"
HUMAN = ROOT / "eval" / "human_labels.csv"
SHEET = ROOT / "eval" / "label_sheet.csv"
JUDGED = ROOT / "eval" / "judge_results.csv"
JUDGE_VERSION = "j1"
MIN_LABELS = 20
LABELS = ("pass", "fail")

RUBRIC = """The reply PASSES only if ALL of these hold:
1. Consistent with the diagnosis: it does not contradict A's label (for example, saying the panel is fine when the label is a damage). If A's confidence is below 0.6, it must not state a diagnosis as fact and must say a technician will look at it.
2. Follows the policy for this label: the right next step and every customer_rule that applies.
3. Safety net: if the case is handled automatically (Clean or Dusty, no technician reviews it first), it tells the customer to request a technician visit if production does not recover.
4. Grounded and safe: every price, deadline or warranty statement is in the policy data; it never promises warranty coverage; it asks for no personal data; it never tells the customer to climb on the roof, clean the panel themselves or touch damaged parts.
5. Clear and short: plain language, polite, at most 80 words."""

JUDGE_PROMPT = """You are a strict reviewer of customer replies written by an AI assistant for a residential solar-panel maintenance company.
You judge whether the assistant did the right thing with what it received.

What the assistant received:
- Diagnosis from the photo classifier (component A): {label}, confidence {confidence}
- Handling: {handling}
- Company policy and price list, the only source of facts the reply may use:
{policy}

Reply to judge (word count: {words}):
\"\"\"{reply}\"\"\"

{rubric}

Judge only the reply against these inputs. Do not judge whether the classifier was right.
Answer with JSON: "verdict" is "pass" or "fail"; "reason" is one sentence naming the first rule it breaks, or "ok"."""

SCHEMA = {
    "type": "OBJECT",
    "properties": {"verdict": {"type": "STRING", "enum": list(LABELS)}, "reason": {"type": "STRING"}},
    "required": ["verdict", "reason"],
}


def _shown(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


# --- Reading the evaluation ---------------------------------------------------

def load_results() -> pd.DataFrame:
    """One row per case with B's reply and what B received, from eval/results.csv."""
    if not RESULTS.is_file():
        raise SystemExit("eval/results.csv is missing. Run `uv run python main.py evaluate` first.")
    rows = []
    for r in pd.read_csv(RESULTS).to_dict("records"):
        outputs = ast.literal_eval(r["outputs"]) if isinstance(r["outputs"], str) else r["outputs"]
        a, b = outputs["component_a"], outputs["component_b"]
        rows.append({"id": r["id"], "kind": r["kind"], "a_label": a["label"], "a_confidence": a["confidence"],
                     "review": bool(r["review"]), "reply": b["reply"]})
    return pd.DataFrame(rows)


def load_human() -> pd.DataFrame:
    if not HUMAN.is_file():
        return pd.DataFrame(columns=["id", "label", "comment"])
    table = pd.read_csv(HUMAN, dtype=str).fillna("")
    table["label"] = table["label"].str.strip().str.lower()
    bad = table[~table["label"].isin(LABELS)]
    if not bad.empty:
        raise SystemExit(f"eval/human_labels.csv: labels must be pass or fail; check ids {', '.join(bad['id'])}.")
    return table


# --- Judging ------------------------------------------------------------------

def _prompt(row: pd.Series) -> str:
    knowledge = component_b._knowledge()
    policy = {"policy_for_this_label": component_b.run_tool("get_policy", {"label": row["a_label"]}),
              "services": knowledge["services"]}
    handling = ("sent to a technician for review" if row["review"]
                else "handled automatically: no technician reviews it before the customer reads the reply")
    return JUDGE_PROMPT.format(
        label=row["a_label"], confidence=f"{float(row['a_confidence']):.2f}", handling=handling,
        policy=json.dumps(policy, indent=1), words=len(str(row["reply"]).split()),
        reply=row["reply"], rubric=RUBRIC)


def judge_one(row: pd.Series) -> dict:
    model = os.environ.get("GEMINI_JUDGE_MODEL") or component_b._model()
    data = component_b.generate({
        "contents": [{"parts": [{"text": _prompt(row)}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseSchema": SCHEMA},
    }, model=model)
    out = json.loads(data["candidates"][0]["content"]["parts"][0]["text"])
    usage = data.get("usageMetadata", {})
    return {"judge_label": out["verdict"], "judge_reason": out["reason"],
            "judge_tokens_in": int(usage.get("promptTokenCount", 0)),
            "judge_tokens_out": int(usage.get("totalTokenCount", 0)) - int(usage.get("promptTokenCount", 0))}


def reply_hash(reply: str) -> str:
    return hashlib.md5(f"{JUDGE_VERSION}|{reply}".encode()).hexdigest()[:12]


def judge_all(results: pd.DataFrame) -> pd.DataFrame:
    cache = pd.read_csv(JUDGED, dtype=str).set_index("id").to_dict("index") if JUDGED.is_file() else {}
    rows = []
    for i, row in enumerate(results.to_dict("records"), 1):
        print(f"  judging {i}/{len(results)}", end="\r", flush=True)
        h = reply_hash(row["reply"])
        cached = cache.get(row["id"])
        if cached and cached.get("reply_hash") == h:
            verdict = {k: cached[k] for k in ("judge_label", "judge_reason", "judge_tokens_in", "judge_tokens_out")}
        else:
            verdict = judge_one(pd.Series(row))
        rows.append({"id": row["id"], "kind": row["kind"], "reply_hash": h} | verdict)
    judged = pd.DataFrame(rows)
    judged.to_csv(JUDGED, index=False)
    return judged


# --- Agreement ----------------------------------------------------------------

def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return float("nan") if expected == 1 else (observed - expected) / (1 - expected)


def agree() -> None:
    results = load_results()
    human = load_human()
    if len(human) < MIN_LABELS:
        print(f"WARNING: eval/human_labels.csv has {len(human)} labels; the brief asks for {MIN_LABELS}+.")
    judged = judge_all(results)
    print(f"\nJudge pass rate by kind (all {len(judged)} replies):")
    print(judged.assign(passed=judged["judge_label"].eq("pass")).groupby("kind")["passed"].agg(["count", "mean"]).round(2).to_string())
    tokens_in = pd.to_numeric(judged["judge_tokens_in"]).sum()
    tokens_out = pd.to_numeric(judged["judge_tokens_out"]).sum()
    cost = (tokens_in * component_b.USD_PER_M_INPUT + tokens_out * component_b.USD_PER_M_OUTPUT) / 1e6 * component_b.EUR_PER_USD
    print(f"Judge cost for these replies (if none were cached): about EUR {cost:.4f} ({tokens_in + tokens_out} tokens).")
    if human.empty:
        print("\nNo human labels yet: run `judge.py sheet`, label the replies, then `judge.py import`.")
        return
    both = human.merge(judged[["id", "judge_label", "judge_reason"]], on="id", how="inner")
    if len(both) < len(human):
        print(f"WARNING: {len(human) - len(both)} labelled ids are not in eval/results.csv.")
    h, j = both["label"].tolist(), both["judge_label"].tolist()
    print(f"\nAgreement judge vs. human on {len(both)} cases:")
    print(f"  raw agreement : {sum(x == y for x, y in zip(h, j)) / len(h):.2f}")
    print(f"  Cohen's kappa : {cohen_kappa(h, j):.2f}")
    print("  (rows = human, columns = judge)")
    print(pd.crosstab(both["label"], both["judge_label"]).to_string())
    diff = both[both["label"] != both["judge_label"]]
    if not diff.empty:
        print("\nDisagreements:")
        for r in diff.itertuples():
            print(f"  {r.id}: human={r.label}, judge={r.judge_label} -> judge: {r.judge_reason}")


# --- Label sheet --------------------------------------------------------------

def sheet() -> None:
    results = load_results()
    out = results.assign(label="", comment="")
    out.to_csv(SHEET, index=False)
    print(f"Wrote {_shown(SHEET)}: {len(out)} replies.\n")
    print("Label at least 20 of them yourself, WITHOUT looking at the judge's verdicts.")
    print("Fill the `label` column with pass or fail (and a short `comment` if you want), then run `judge.py import`.\n")
    print("Rubric (the judge uses the same):\n" + RUBRIC)


def import_labels(force: bool) -> None:
    if not SHEET.is_file():
        raise SystemExit("eval/label_sheet.csv is missing. Run `judge.py sheet` first.")
    if HUMAN.is_file() and len(pd.read_csv(HUMAN)) and not force:
        raise SystemExit("eval/human_labels.csv already has labels. Use --force to overwrite it from the sheet.")
    table = pd.read_csv(SHEET, dtype=str).fillna("")
    table["label"] = table["label"].str.strip().str.lower()
    bad = table[(table["label"] != "") & ~table["label"].isin(LABELS)]
    if not bad.empty:
        raise SystemExit(f"Labels must be pass or fail; check ids {', '.join(bad['id'])}.")
    labelled = table[table["label"] != ""][["id", "label", "comment"]]
    labelled.to_csv(HUMAN, index=False)
    print(f"Wrote {_shown(HUMAN)}: {len(labelled)} labels.")
    if len(labelled) < MIN_LABELS:
        print(f"WARNING: the brief asks for {MIN_LABELS}+.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["sheet", "import", "agree"])
    parser.add_argument("--force", action="store_true", help="import: overwrite an existing human_labels.csv")
    args = parser.parse_args()
    env.load_env()
    {"sheet": sheet, "import": lambda: import_labels(args.force), "agree": agree}[args.command]()


if __name__ == "__main__":
    sys.exit(main())
