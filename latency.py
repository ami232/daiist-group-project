"""
Latency benchmark: runs N eval photos through the pipeline WITHOUT the cache, so every
Gemini call is real, and writes eval/latency.csv (read by evaluate.py).

    uv run python latency.py [N]      # default 12; spends about 3 Gemini calls per photo
"""

import csv
import os
import sys
import time
from pathlib import Path

os.environ["NO_LLM_CACHE"] = "1"

import env  # noqa: E402
import pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parent


def main(n: int = 12) -> None:
    env.load_env()
    with (ROOT / "eval" / "cases.csv").open(encoding="utf-8") as f:
        inputs = [r["input"] for r in csv.DictReader(f) if r["kind"] in ("normal", "hard")][:n]
    rows = []
    for i, file in enumerate(inputs, 1):
        started = time.perf_counter()
        result = pipeline.run(file)
        t = result["outputs"]["timings"]
        rows.append({"input": file, "latency_s": round(time.perf_counter() - started, 3), "vision_s": t.get("vision_s"),
                     "model_s": t.get("model_s"), "agent_s": t.get("agent_s"), "tokens": result["tokens"], "cost_eur": result["cost_eur"]})
        print(i, rows[-1], flush=True)
    with (ROOT / "eval" / "latency.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Wrote eval/latency.csv")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
