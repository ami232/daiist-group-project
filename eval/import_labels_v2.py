"""
Import the returned labelling workbooks, check them, and compute the judge's agreement for agent-v2.
No Gemini call.

    uv run --with openpyxl python eval/import_labels_v2.py path/to/labels_A.xlsx path/to/labels_B.xlsx

Checks: every code belongs to that workbook, no code twice, the label is PASS or FAIL, the order columns
were not edited (compared with the blank workbook in eval/agent_v2/labels/). Rows without a label are
listed and left out. Writes eval/agent_v2/human_labels.csv (id,label,comment,labeller; label 1 = pass,
0 = fail, as eval/human_labels.csv for agent-v1) and eval/agent_v2/human_agreement.json: agreement and
Cohen's kappa against the live judge verdicts in eval/agent_v2/judge.csv, with evaluate.py's function.
The agent-v1 labels (eval/human_labels.csv) are never read or changed.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVAL))
LABELS_DIR = EVAL / "agent_v2" / "labels"
OUT_CSV = EVAL / "agent_v2" / "human_labels.csv"
OUT_JSON = EVAL / "agent_v2" / "human_agreement.json"
LABEL_COL, POINT_COL, REASON_COL = 12, 13, 14  # L, M, N


def read(path: Path) -> list[list]:
    from openpyxl import load_workbook
    ws = load_workbook(path, data_only=True)["Orders"]
    return [[c.value for c in row] for row in ws.iter_rows(min_row=2) if row[0].value]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    key = {r["code"]: r for r in csv.DictReader((LABELS_DIR / "key.csv").open(encoding="utf-8"))}
    labels, problems, unlabelled = [], [], []
    for arg in sys.argv[1:]:
        path = Path(arg).expanduser()
        rows = read(path)
        labeller = (str(rows[0][0])[:1] if rows else "?")
        blank = {r[0]: r[:LABEL_COL - 1] for r in read(LABELS_DIR / f"labels_{labeller}.xlsx")}
        seen = set()
        for r in rows:
            code = str(r[0]).strip()
            if code not in blank:
                problems.append(f"{path.name}: unknown code {code}")
                continue
            if code in seen:
                problems.append(f"{path.name}: {code} appears twice")
            seen.add(code)
            if r[:LABEL_COL - 1] != blank[code]:
                problems.append(f"{path.name}: the order columns of {code} were edited")
            value = str(r[LABEL_COL - 1] or "").strip().upper()
            if value not in ("PASS", "FAIL"):
                (unlabelled if not value else problems).append(f"{path.name}: {code} label {value or '(empty)'}")
                continue
            comment = " | ".join(str(x).strip() for x in (r[POINT_COL - 1], r[REASON_COL - 1]) if x)
            labels.append({"id": key[code]["id"], "label": int(value == "PASS"), "comment": comment,
                           "labeller": labeller})
        missing = sorted(set(blank) - seen)
        if missing:
            problems.append(f"{path.name}: rows missing {', '.join(missing)}")
    ids = [l["id"] for l in labels]
    if len(ids) != len(set(ids)):
        problems.append("the same order was labelled in two workbooks")
    for p in problems + unlabelled:
        print("CHECK:", p)
    if problems:
        raise SystemExit("Fix the problems above (nothing was written).")
    if not labels:
        raise SystemExit("No PASS/FAIL label found (nothing was written).")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "label", "comment", "labeller"])
        w.writeheader()
        w.writerows(labels)

    import pandas as pd

    import evaluate
    evaluate.HUMAN_LABELS = OUT_CSV
    judged = pd.read_csv(EVAL / "agent_v2" / "judge.csv", dtype={"id": str})
    result = evaluate.agreement_with_humans(judged)
    result.update({"by_labeller": {k: sum(1 for l in labels if l["labeller"] == k) for k in sorted({l["labeller"] for l in labels})},
                   "unlabelled": len(unlabelled), "judge_verdicts": "eval/agent_v2/judge.csv (live run)",
                   "criterion_5_target": "kappa >= 0.6 on >= 20 labels",
                   "meets_label_minimum": len(labels) >= 20})
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if len(labels) < 20:
        print("NOTE: fewer than 20 labels: report the kappa as indicative only; the brief asks for 20+.")


if __name__ == "__main__":
    main()
