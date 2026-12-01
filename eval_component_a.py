"""Measure component A on eval/component_a_test/ (70 labelled photos).

    uv run python eval_component_a.py

Calls Gemini once per photo and caches the answers in
eval/component_a_test/predictions.csv, so re-running is free. Delete that file
to start again (for example after changing the prompt or the model).
"""

import csv
import time
from pathlib import Path

import numpy as np

import component_a as A

ROOT = Path(__file__).resolve().parent
D = ROOT / "eval" / "component_a_test"
PRED = D / "predictions.csv"


def load_env():
    env = ROOT / ".env"
    if env.is_file():
        import os
        for line in env.read_text().splitlines():
            line = line.split("#")[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                if v.strip():
                    os.environ.setdefault(k.strip(), v.strip())


def main():
    load_env()
    rows = list(csv.DictReader(open(D / "labels.csv")))
    cache = {}
    if PRED.is_file():
        cache = {r["file"]: r for r in csv.DictReader(open(PRED))}
    for i, r in enumerate(rows, 1):
        if r["file"] in cache:
            continue
        out = A.classify(str(ROOT / r["file"]))
        cache[r["file"]] = dict(file=r["file"], label=r["label"], pred=out["label"],
                                confidence=out["confidence"], tokens=out["tokens"], version=A.VERSION)
        print(f"{i}/{len(rows)} {r['file']}: {r['label']} -> {out['label']} ({out['confidence']})", flush=True)
        time.sleep(0.5)
        with open(PRED, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["file", "label", "pred", "confidence", "tokens", "version"])
            w.writeheader(); w.writerows(cache.values())
    res = [cache[r["file"]] for r in rows]
    y = [r["label"] for r in res]; p = [r["pred"] for r in res]
    conf = np.array([float(r["confidence"]) for r in res])
    ok = np.array([a == b for a, b in zip(y, p)])
    print(f"\nModel/prompt: {res[0]['version']}   n = {len(res)}")
    print(f"Accuracy: {ok.mean():.3f}")
    print(f"\n{'class':<20}{'precision':>10}{'recall':>8}{'f1':>6}{'n':>5}")
    for c in A.LABELS:
        tp = sum(a == c and b == c for a, b in zip(y, p))
        fp = sum(a != c and b == c for a, b in zip(y, p))
        fn = sum(a == c and b != c for a, b in zip(y, p))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        print(f"{c:<20}{pr:>10.2f}{rc:>8.2f}{f1:>6.2f}{y.count(c):>5}")
    print("\nConfusion matrix (rows = true, columns = predicted)")
    print(" " * 20 + "".join(f"{c[:7]:>9}" for c in A.LABELS))
    for t in A.LABELS:
        print(f"{t:<20}" + "".join(f"{sum(a == t and b == q for a, b in zip(y, p)):>9}" for q in A.LABELS))
    print(f"\nMean confidence: correct {conf[ok].mean():.2f}" + (f", wrong {conf[~ok].mean():.2f}" if (~ok).any() else ", no errors"))
    print("\nIf cases below a confidence go to a person (review rule):")
    print(f"{'threshold':>10}{'reviewed':>10}{'acc. of the rest':>18}")
    for th in (0.5, 0.6, 0.7, 0.8, 0.9):
        keep = conf >= th
        acc = ok[keep].mean() if keep.any() else float("nan")
        print(f"{th:>10.1f}{(~keep).mean():>10.0%}{acc:>18.3f}")


if __name__ == "__main__":
    main()
