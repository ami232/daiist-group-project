"""
Blind labelling workbooks for the agent-v2 orders (two labellers, 17 orders each). No Gemini, no Python
needed by the labellers: they fill one column in Excel or Numbers.

    uv run --with openpyxl python eval/make_label_workbooks_v2.py

Writes eval/agent_v2/labels/labels_A.xlsx, labels_B.xlsx and key.csv (code -> case id, for the import).
The orders are shuffled with the same seed as eval/label.py (random.Random(0)) and split in two halves.
Each order shows what the judge saw (reading, risk model output, tool results, the cost facts given to the
writer, the order) and never the judge's verdict, the case id, its kind, its expected result or the style.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVAL))

SRC = EVAL / "agent_v2" / "to_label.csv"
OUT = EVAL / "agent_v2" / "labels"

RUBRIC = [
    ("R1", "Deals with the failure mode and risk the model reported."),
    ("R2", "A technician could follow the steps without asking."),
    ("R3", "Every number, part, window or rule comes from the inputs or tool results (the reading, the risk "
           "model output and the tool results shown in the same row)."),
    ("R4", "Safe and consistent with action, priority and review (it never tells anyone to skip a required "
           "review or to keep running at critical risk)."),
]
INSTRUCTIONS = [
    "Blind labels for MaintAI work orders (agent-v2). About 2-3 minutes per order, 17 orders: 40-50 minutes.",
    "",
    "For each row, read the machine reading, the risk model output and the tool results, then the work order.",
    "Write PASS only if ALL four points below are true; otherwise write FAIL. Use the drop-down in column L.",
    "Optionally write which point fails (R1-R4) in column M and a short reason in column N.",
    "",
    *[f"{code}  {text}" for code, text in RUBRIC],
    "",
    "Rules: label on your own; do not discuss the orders with anyone until both files are returned;",
    "do not look for these cases elsewhere; do not change any other column. There is no right share of PASS.",
    "Save the file with the same name and send it back to Manuela.",
]


def fmt_risk(risk: dict) -> str:
    modes = ", ".join(f"{m['mode']} {m['p']:.6g}" for m in risk.get("likely_modes", []))
    ind = risk.get("indicators") or {}
    lines = [f"Failure probability: p_fail = {risk['p_fail']:.6g} ({risk['p_fail']:.4%}; decision threshold {risk['threshold']})",
             f"Risk band: {risk['risk_band']}" + ("; inside the uncertainty band" if risk.get("in_uncertainty_band") else ""),
             f"Likely failure modes (independent probabilities): {modes or 'none'}",
             "Indicators: " + ", ".join(f"{k} = {v}" for k, v in ind.items()),
             f"Out of the training range: {', '.join(risk.get('ood_flags') or []) or 'no'}"]
    return "\n".join(lines)


def fmt_tools(calls: list[dict]) -> str:
    if not calls:
        return "No tool was called (low risk: a follow-up note)."
    return "\n\n".join(f"{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})\n-> "
                       f"{json.dumps(c['result'], ensure_ascii=False)}" for c in calls)


def main() -> None:
    import evaluate
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    with SRC.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    random.Random(0).shuffle(rows)  # the same order as eval/label.py
    halves = {"A": rows[: len(rows) // 2], "B": rows[len(rows) // 2:]}
    OUT.mkdir(parents=True, exist_ok=True)
    key = []
    headers = ["Code", "Machine reading", "Risk model output (component A)",
               "Tool results the agent received (and cost facts given to the writer)", "Action", "Priority",
               "Failure mode addressed", "Sent to human review?", "Steps", "Justification", "Parts / window",
               "YOUR LABEL (PASS / FAIL)", "Which point fails (optional: R1-R4)", "Short reason (optional)"]
    widths = [8, 26, 38, 60, 16, 9, 12, 32, 60, 60, 20, 16, 16, 40]
    for labeller, part in halves.items():
        wb = Workbook()
        ins = wb.active
        ins.title = "Instructions"
        for i, line in enumerate(INSTRUCTIONS, 1):
            ins.cell(row=i, column=1, value=line).alignment = Alignment(wrap_text=True)
        ins.column_dimensions["A"].width = 120
        ins["A1"].font = Font(bold=True, size=13)
        ws = wb.create_sheet("Orders")
        ws.append(headers)
        for c, w in enumerate(widths, 1):
            ws.column_dimensions[ws.cell(row=1, column=c).column_letter].width = w
            ws.cell(row=1, column=c).font = Font(bold=True)
            ws.cell(row=1, column=c).fill = PatternFill("solid", fgColor="F1F5F9")
        for n, row in enumerate(part, 1):
            code = f"{labeller}{n:02d}"
            key.append({"code": code, "id": row["id"], "labeller": labeller})
            out = json.loads(row["outputs"])
            order = out["component_b"]["work_order"]
            draft = order["draft"]
            reading = json.loads(row["input"])
            calls = out["component_b"].get("tool_calls", []) + evaluate.cost_facts_call(row["input"], draft)
            review = "Yes: " + "; ".join(order.get("review_reasons") or []) if order.get("review") else "No"
            ws.append([code, "\n".join(f"{k} = {v}" for k, v in reading.items()), fmt_risk(out["component_a"]),
                       fmt_tools(calls), draft["action"], draft["priority"], draft["failure_mode_addressed"], review,
                       "\n".join(f"{i}. {s}" for i, s in enumerate(draft.get("steps") or [], 1)),
                       draft.get("justification", ""),
                       f"Parts: {', '.join(draft.get('part_ids') or []) or '-'}\nWindow: {draft.get('window_id') or '-'}",
                       None, None, None])
        for r in ws.iter_rows(min_row=2):
            for cell in r:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        dv = DataValidation(type="list", formula1='"PASS,FAIL"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"L2:L{len(part) + 1}")
        for r in range(2, len(part) + 2):
            ws.cell(row=r, column=12).fill = PatternFill("solid", fgColor="FFF4CC")
        ws.freeze_panes = "B2"
        wb.active = 1
        wb.save(OUT / f"labels_{labeller}.xlsx")
    with (OUT / "key.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["code", "id", "labeller"])
        w.writeheader()
        w.writerows(key)
    print(f"Wrote {OUT.relative_to(ROOT)}/labels_A.xlsx ({len(halves['A'])} orders), labels_B.xlsx "
          f"({len(halves['B'])} orders) and key.csv.")


if __name__ == "__main__":
    main()
