"""
Label the tutor's answers yourself, one at a time. `uv run python scripts/label.py`

Shows each answerable case (normal and hard) from eval/to_label.csv: the question, the
correct answer from the database, what the detector saw and what the tutor said. You
type c (correct), i (incorrect), s (skip) or q (quit). Your verdicts go to
eval/human_labels.csv, which `main.py evaluate` compares with the LLM judge.

The judge's verdict is not shown, so it cannot influence you. Run it again to continue
where you stopped: cases you already labelled are skipped.
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TO_LABEL = ROOT / "eval" / "to_label.csv"
CASES = ROOT / "eval" / "cases.csv"
HUMAN = ROOT / "eval" / "human_labels.csv"

RULE = """Mark CORRECT only if a teacher would accept the answer:
  - it is about the right aircraft (the one in the 'correct answer' line), and
  - it gives the fact that was asked, right (rounding and unit conversions are fine), and
  - it says nothing false.
Mark INCORRECT if it names the wrong aircraft, gets the fact wrong, or does not answer what was asked
(for example a speed in km/h when the question asked for mph)."""


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    if not TO_LABEL.is_file():
        raise SystemExit("Run `uv run python main.py evaluate` first: it writes eval/to_label.csv.")
    questions = {r["id"]: r["input"].split("|", 1)[-1].strip() for r in read(CASES)}
    rows = [r for r in read(TO_LABEL) if r["kind"] in ("normal", "hard")]
    done = {r["id"] for r in read(HUMAN)} if HUMAN.is_file() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(RULE)
    print(f"\n{len(done)} labelled so far, {len(todo)} to go. The brief asks for at least 20.\n")

    new_file = not HUMAN.is_file() or HUMAN.stat().st_size == 0
    with HUMAN.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["id", "label", "comment"])
        for n, row in enumerate(todo, len(done) + 1):
            print("=" * 78)
            print(f"[{n}/{len(rows)}]  {row['id']} ({row['kind']})")
            print(f"  Question:        {questions.get(row['id'], '?')}")
            print(f"  Correct answer:  {row['expected']}")
            print(f"  Detector saw:    {row['detected']}")
            print(f"  Tutor's status:  {row['status']}")
            print(f"  Tutor's answer:  {row['answer']}")
            while (choice := input("  c = correct, i = incorrect, s = skip, q = quit > ").strip().lower()) not in {"c", "i", "s", "q"}:
                pass
            if choice == "q":
                break
            if choice == "s":
                continue
            comment = input("  Optional comment (Enter to skip) > ").strip()
            writer.writerow([row["id"], "correct" if choice == "c" else "incorrect", comment])
            f.flush()
    total = len(read(HUMAN))
    print(f"\n{total} labels saved in eval/human_labels.csv."
          + (" Now run `uv run python main.py evaluate` again." if total >= 20 else f" {20 - total} more to reach 20."))


if __name__ == "__main__":
    main()
