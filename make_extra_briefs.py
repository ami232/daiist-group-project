"""
Generates extra Gemini briefs for the human labels (not part of cases.csv).
Run: uv run python make_extra_briefs.py
Safe to re-run: it keeps the briefs already saved and only fills what is missing.
"""

import ast
import csv
import json
import subprocess
from pathlib import Path

import env
import pipeline

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "eval" / "extra_briefs.csv"
CASES = ROOT / "eval" / "cases.csv"
TARGET = 8          # how many extra briefs we want
SEED = 11           # different from 3, 5 and 7 used in cases.csv
HEADER = ["id", "input", "outcome", "dropout_probability", "outputs"]


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    env.load_env()
    done = read_csv(OUT)
    used = {r["input"] for r in read_csv(CASES)} | {r["input"] for r in done}
    if len(done) >= TARGET:
        print(f"Already {len(done)} extra briefs in {OUT.name}.")
        return

    out = subprocess.run(
        ["uv", "run", "python", "scripts/sample_students.py",
         "--cohorts", "2016", "2017", "--n", "80", "--seed", str(SEED)],
        capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout

    candidates = []
    for r in csv.DictReader(out.splitlines()):
        try:
            json.loads(r["input"])
            p = float(r["dropout_probability"])
        except Exception:
            continue
        # Only students above A's threshold (0.12): the others get no Gemini brief.
        if p >= 0.12 and r["input"] not in used:
            candidates.append(r)

    for r in candidates:
        if len(done) >= TARGET:
            break
        result = pipeline.run(r["input"])
        b = result["outputs"].get("component_b") or {}
        if b.get("decision") != "intervene" or b.get("model") == "rules":
            print(f"  skipped (no Gemini brief): p={r['dropout_probability']}")
            continue
        done.append({
            "id": f"extra_{len(done) + 1:02d}",
            "input": r["input"],
            "outcome": r["outcome"],
            "dropout_probability": r["dropout_probability"],
            "outputs": str(result["outputs"]),
        })
        print(f"  saved {done[-1]['id']} ({b['intervention']})")
        with OUT.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=HEADER)
            w.writeheader()
            w.writerows(done)

    print(f"\n{len(done)} of {TARGET} extra briefs in {OUT.relative_to(ROOT)}.")
    if len(done) < TARGET:
        print("Not enough yet (probably Gemini quota): wait 10-15 minutes and run again.")


if __name__ == "__main__":
    main()