"""
The two prompts of the bonus bandit, side by side, on the same notices.

    uv run python scripts/compare_prompts.py

Runs the extraction accuracy check of evaluate.py with each prompt of bidsense/prompts.py on the
40 notices of eval/extraction_truth.csv (the ones already used to measure the default prompt)
and prints both columns: field accuracy, the share of notices with all key fields right, the
evidence quotes, tokens, cost and latency. This is what exploring the other prompt costs.

- The default prompt's column is eval/extraction_results.csv, as `main.py evaluate` wrote it.
- The other prompt's answers go to eval/extraction_results_<version>.csv; both columns go to
  eval/prompt_comparison.json. The agent's answers are cached (cache/), so a second run makes no
  Gemini call.
- "All key fields right" = CPV division, contract type and estimated value all match TED's
  official fields (config.KEY_FIELDS, with the CPV code checked at 2 digits, as the evaluation
  does). The same share with the CPV group (3 digits) is printed next to it.

--rpm raises the per-minute throttle for this run only (a key on the paid tier); the default is
the free-tier limit the app uses.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

import config  # noqa: E402
import env  # noqa: E402
import evaluate  # noqa: E402
from bidsense import agent, cache, prompts  # noqa: E402
from bidsense.redact import redact  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "prompt_comparison.json"
KEY_CHECKS = ("cpv_division", "contract_type", "estimated_value_eur (within 1%)")
KEY_CHECKS_GROUP = ("cpv_group (3 digits)", "contract_type", "estimated_value_eur (within 1%)")


def results_path(version: str) -> Path:
    return evaluate.EXTRACTION_RESULTS if version == config.PROMPT_VERSION else ROOT / "eval" / f"extraction_results_{version.replace('extract-', '')}.csv"


def read_first(version: str, workers: int) -> int:
    """Read, a few at a time, the notices this prompt has not read yet. Returns how many were sent to Gemini."""
    texts = [redact(row["input"])[0] for row in evaluate.read_rows(evaluate.TRUTH)[: evaluate.EXTRACTION_SAMPLE]]
    todo = []
    for text in texts:
        hit = cache.get("agent", cache.key(config.GEMINI_MODEL, config.GEMINI_THINKING, version, text[: config.MAX_INPUT_CHARS]))
        if not hit or hit.get("model") != config.GEMINI_MODEL:
            todo.append(text)

    def one(text: str) -> bool:
        try:
            agent.extract(text, version, default_model_only=True)
            return True
        except agent.AgentError as error:
            print(f"  agent error: {str(error)[:160]}", flush=True)
            return False

    if todo:
        print(f"{version}: reading {len(todo)} notices with {config.GEMINI_MODEL}...", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            done = sum(pool.map(one, todo))
        print(f"{version}: {done} of {len(todo)} read.", flush=True)
    return len(todo)


def all_right(table: pd.DataFrame, checks: tuple[str, ...]) -> float:
    """Share of notices where every one of these checks is right (a check with no official value does not count against)."""
    return float(table[list(checks)].apply(lambda row: all(v in (True, "True") or pd.isna(v) for v in row), axis=1).mean())


def column(version: str, metrics: dict | None) -> dict:
    table = pd.read_csv(results_path(version))
    accuracy = {}
    for check in evaluate.FIELD_CHECKS:
        scored = table[check].dropna()
        accuracy[check] = {"accuracy": round(float(scored.astype(float).mean()), 4), "n": int(len(scored))}
    quotes, missing = int(table["evidence_quotes"].sum()), int(table["evidence_not_found"].sum())
    cost = [agent.cost_eur(i, o, m) for i, o, m in zip(table["tokens_in"], table["tokens_out"], table["model"])]
    return {
        "prompt_version": version, "notices": int(len(table)), "agent_errors": (metrics or {}).get("errors", 0),
        "recognised_as_tender": round(float(table["is_tender"].mean()), 4),
        "field_accuracy": accuracy,
        "all_key_fields_right": round(all_right(table, KEY_CHECKS), 4),
        "all_key_fields_right_cpv_3_digits": round(all_right(table, KEY_CHECKS_GROUP), 4),
        "evidence_quotes": quotes, "evidence_not_found": missing,
        "mae_expected_bidders_with_agent_fields": round(float((table["bidders_from_agent_fields"] - table["offers"]).abs().mean()), 3),
        "tokens_in_mean": round(float(table["tokens_in"].mean()), 1), "tokens_out_mean": round(float(table["tokens_out"].mean()), 1),
        "cost_eur_per_notice": round(sum(cost) / len(cost), 6), "cost_eur_total": round(sum(cost), 4),
        "latency_s_mean": round(float(table["agent_latency_s"].mean()), 2), "latency_s_median": round(float(table["agent_latency_s"].median()), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=3, help="notices read at the same time")
    parser.add_argument("--rpm", type=int, default=None, help="requests per minute for this run only (paid tier); default: the free-tier limit")
    args = parser.parse_args()
    env.load_env()
    if args.rpm:
        config.FREE_TIER_LIMITS[config.GEMINI_MODEL] = (args.rpm / config.RPM_SAFETY, config.FREE_TIER_LIMITS[config.GEMINI_MODEL][1])

    versions = [config.PROMPT_VERSION] + [v for v in prompts.PROMPTS if v != config.PROMPT_VERSION]
    columns, sent = [], {}
    for version in versions:
        metrics = None
        if version != config.PROMPT_VERSION:          # the default prompt's column is the evaluation's own file
            sent[version] = read_first(version, args.workers)
            metrics = evaluate.evaluate_agent(version, results_path(version))
        columns.append(column(version, metrics))

    a, b = columns[0], columns[1]
    print(f"\n{'':<36}{a['prompt_version']:>14}{b['prompt_version']:>14}")
    for check in evaluate.FIELD_CHECKS:
        print(f"{check:<36}{a['field_accuracy'][check]['accuracy']:>14.1%}{b['field_accuracy'][check]['accuracy']:>14.1%}")
    rows = (("all key fields right (CPV 2 digits)", "all_key_fields_right", "{:.1%}"), ("all key fields right (CPV 3 digits)", "all_key_fields_right_cpv_3_digits", "{:.1%}"),
            ("recognised as a tender", "recognised_as_tender", "{:.1%}"), ("agent errors", "agent_errors", "{}"),
            ("evidence quotes", "evidence_quotes", "{}"), ("  not found in the text", "evidence_not_found", "{}"),
            ("MAE expected bidders", "mae_expected_bidders_with_agent_fields", "{}"),
            ("tokens in (mean)", "tokens_in_mean", "{:,.0f}"), ("tokens out (mean)", "tokens_out_mean", "{:,.0f}"),
            ("cost per notice (EUR)", "cost_eur_per_notice", "{:.4f}"), ("latency, mean (s)", "latency_s_mean", "{}"), ("latency, median (s)", "latency_s_median", "{}"))
    for label, key, fmt in rows:
        print(f"{label:<36}{fmt.format(a[key]):>14}{fmt.format(b[key]):>14}")
    OUT.write_text(json.dumps({"notices": "the first 40 of eval/extraction_truth.csv", "model": config.GEMINI_MODEL,
                               "all_key_fields_right": "CPV division, contract type and estimated value (within 1%) all match TED's official fields",
                               "prompts": columns}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {OUT.relative_to(ROOT)}.")
    total = 0.0
    for model, (requests, tokens_in, tokens_out) in sorted(agent.usage.items()):
        total += agent.cost_eur(tokens_in, tokens_out, model)
        print(f"Sent in this run, {model}: {requests} requests, {tokens_in:,} tokens in, {tokens_out:,} tokens out.")
    print(f"Notices sent to Gemini in this run: {sent}. Cost of this run at the paid prices: EUR {total:.4f}")


if __name__ == "__main__":
    main()
