"""
Replay a CSV's `input` column through the product, as real traffic, so its requests are logged.

    uv run python scripts/replay.py eval/cases.csv --kind normal              # locally, through app.serve()
    uv run python scripts/replay.py eval/shifted.csv --limit 5               # the first 5 shifted inputs
    uv run python scripts/replay.py eval/cases.csv --kind normal --url URL   # the deployed app's /run

Locally, requests are logged where the app logs them: set LOG_DIR to a temporary folder for
throwaway logs (`LOG_DIR=/tmp/replay-logs uv run python scripts/replay.py ...`). With --url
they go to the deployed app and end up in its logs, so its Monitoring tab shows them.

Prints one line per request: the request id, whether it was sent to review, and the latency.
"""

import argparse
import csv
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def read_inputs(path: Path, kind: str | None, limit: int | None) -> list[str]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]
    if kind:
        rows = [r for r in rows if (r.get("kind") or "").strip().lower() == kind.lower()]
    inputs = [r["input"].strip() for r in rows]
    return inputs[:limit] if limit else inputs


def replay_local(inputs: list[str]) -> None:
    import app  # builds the app and starts the logbook, like `uv run python app.py`

    print(f"Logging to: {app.LOG_TARGET}")
    for raw in inputs:
        record = app.serve(raw)
        print(f"{record['id'][:8]}  review={str(record['review']):<5}  {record['latency_s']:>6.2f} s  "
              f"{record['input_summary']}")


def replay_url(inputs: list[str], url: str) -> None:
    from gradio_client import Client

    url = url.strip().rstrip("/") + "/"
    client = Client(url if url.startswith("http") else "https://" + url, verbose=False)
    for raw in inputs:
        started = time.perf_counter()
        result = client.predict(raw, api_name="/run")
        latency = time.perf_counter() - started
        # /run returns the App tab's outputs without the request-id State: [0] is the banner and
        # [7] the rating line, "**Rate this result:** request `<first 8 chars of the id>` (...)".
        banner = str(result[0])
        match = re.search(r"request `([0-9a-f]+)`", str(result[7]))
        request_id = match.group(1) if match else "?"
        status = "refused" if "Not processed" in banner else str("Sent to a person" in banner)
        print(f"{request_id[:8]}  review={status:<5}  {latency:>6.2f} s  (round trip)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="a CSV with an `input` column (eval/cases.csv, eval/shifted.csv...)")
    parser.add_argument("--kind", help="only the rows of this `kind` (e.g. normal)")
    parser.add_argument("--url", help="send to the deployed app's /run instead of running locally")
    parser.add_argument("--limit", type=int, help="only the first N inputs")
    args = parser.parse_args()

    inputs = read_inputs(args.csv, args.kind, args.limit)
    if not inputs:
        raise SystemExit(f"No inputs in {args.csv}" + (f" of kind {args.kind!r}" if args.kind else "") + ".")
    print(f"Replaying {len(inputs)} inputs from {args.csv} {'to ' + args.url if args.url else 'locally'}.")
    replay_url(inputs, args.url) if args.url else replay_local(inputs)


if __name__ == "__main__":
    main()
