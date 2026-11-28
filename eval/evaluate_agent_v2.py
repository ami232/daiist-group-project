"""
Re-evaluation of the work-order agent (component B) and the end-to-end cases with agent-v2.

    uv run python eval/evaluate_agent_v2.py                                   # plan: 0 Gemini calls
    uv run python eval/evaluate_agent_v2.py --run --i-authorise-gemini-calls  # spends quota (see the plan)
    uv run python eval/evaluate_agent_v2.py --run                             # replay from the caches: 0 calls

Why a separate script. evaluate.py (WP4) also scores component A and the economics on the 2,000-row
test split. Those numbers do not depend on the agent, and the test split must not be scored again.
This script runs ONLY the 41 cases of eval/cases.csv through the product (the end-to-end evaluation,
which includes component A on those 41 inputs, as in any request) and the LLM judge. It reuses the
checks of evaluate.py unchanged, so agent-v1 and agent-v2 are measured in the same way.

What it never touches. The agent-v1 results in eval/ (summary.json, results.csv, judge.csv,
errors.csv, to_label.csv, live_sample.csv, human_labels.csv) stay as they are: everything goes to
eval/agent_v2/. New agent calls are added to eval/llm_cache/ and new verdicts to
eval/judge_cache.jsonl; the agent-v1 entries are kept, so both versions stay reproducible.

Human labels. The 30 labels in eval/human_labels.csv grade agent-v1 orders. They are NOT reused:
the judge's agreement for agent-v2 is computed only from eval/agent_v2/human_labels.csv, written by
the team with `uv run python eval/label.py --to-label eval/agent_v2/to_label.csv --labels
eval/agent_v2/human_labels.csv` on the new orders.

Safety. Without --i-authorise-gemini-calls no request is sent: the agent runs with LLM_CACHE=readonly
and the judge only reads its cache. A replay writes to eval/agent_v2/replay/ (never over the live
results), stops if an agent call is missing, and reports how many judge verdicts it could not
reproduce from the cache instead of calling the judge.
With it, a hard cap stops the run before the planned maximum is exceeded, and the cases are paced
so the agent never waits for the 12-per-minute limiter (that wait would count as latency and could
hit the 40 s request deadline). Logs go to a temporary folder, never to the online database.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
OUT = EVAL / "agent_v2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVAL))

PACE_PER_MINUTE = 10  # agent requests allowed in any 60 s, below the client's limit of 12
AGENT_CALLS = {"low": 1}  # Gemini calls per order: 1 for low risk, 3 otherwise (docs/WP3_AGENT.md)
MAX_ATTEMPTS = 3  # each call: 1 attempt + at most 2 retries (agent and judge alike)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="run the evaluation (without the next flag: replay only)")
    ap.add_argument("--i-authorise-gemini-calls", action="store_true", help="allow live Gemini calls")
    return ap.parse_args()


def plan(cases: list[dict]) -> dict:
    """Calls the run needs, decided without Gemini: component A's band for each case and the judge cache."""
    import evaluate
    from judge import Judge, build_prompt, cache_key, normalise
    from maintai import component_a, inputs
    from maintai.schemas import OutOfScope

    judge = Judge()
    bands, template_cached, template_total = [], 0, 0
    for case in cases:
        parsed = inputs.parse(case["input"])
        if isinstance(parsed, OutOfScope):
            continue
        bands.append(component_a.assess(parsed).risk_band.value)
        t = evaluate.template_result(case["input"])
        calls = list(t["tool_calls"]) + evaluate.cost_facts_call(case["input"], t["draft"])
        prompt = normalise(build_prompt(case["input"], t["risk"], calls, t["draft"], t["review"]))
        template_total += 1
        template_cached += cache_key(judge.model, prompt) in judge._cache
    agent_calls = sum(AGENT_CALLS.get(b, 3) for b in bands)
    judge_calls = len(bands) + (template_total - template_cached)
    return {"in_scope_orders": len(bands), "by_band": {b: bands.count(b) for b in sorted(set(bands))},
            "agent_model": os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite (default)",
            "agent_calls_expected": agent_calls, "agent_calls_max_with_retries": agent_calls * MAX_ATTEMPTS,
            "judge_model": judge.model, "judge_orders_agent": len(bands),
            "judge_template_cached": template_cached, "judge_template_to_grade": template_total - template_cached,
            "judge_calls_expected": judge_calls, "judge_calls_max_with_retries": judge_calls * MAX_ATTEMPTS}


def main() -> None:
    args = _parse_args()
    live = bool(args.run and args.i_authorise_gemini_calls)
    import env
    env.load_env()
    # Before importing the app code: files in a temporary folder, never the online database.
    os.environ["LOG_DIR"] = tempfile.mkdtemp(prefix="maintai-eval-v2-")
    os.environ["DATABASE_URL"] = ""
    os.environ["LLM_CACHE"] = "readwrite" if live else "readonly"

    import csv

    import pandas as pd

    import evaluate
    import judge as judge_module
    from maintai import agent, llm

    if agent.PROMPT_VERSION != "agent-v2":
        raise SystemExit(f"PROMPT_VERSION is {agent.PROMPT_VERSION!r}, not 'agent-v2'.")
    with evaluate.CASES.open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()]

    budget = plan(cases)
    print("Plan (no Gemini call made):")
    print(json.dumps(budget, indent=2))
    if not args.run:
        print("\nNothing was run. Add --run (replay) or --run --i-authorise-gemini-calls (live).")
        return

    # Count every request sent to Gemini (retries included) and stop before the planned maximum.
    agent_sent: deque[float] = deque()
    caps = {"agent": budget["agent_calls_max_with_retries"], "judge": budget["judge_calls_max_with_retries"]}
    real_call_api = llm._call_api

    def counted_call_api(*a, **k):
        if not live:
            raise RuntimeError("Gemini call attempted without authorisation")
        if len(agent_sent) >= caps["agent"]:
            raise SystemExit(f"Stopped: agent cap of {caps['agent']} Gemini requests reached.")
        agent_sent.append(time.monotonic())
        return real_call_api(*a, **k)

    llm._call_api = counted_call_api

    judge_misses, reordered = [0], [0]
    real_grade = judge_module.Judge.grade

    def same_content_key(self, prompt):
        """Cache key of this prompt with the tools' argument keys in the order the live run saw them.

        eval/llm_cache stores Gemini's function-call arguments with sorted keys, while a live reply keeps
        Gemini's own order (e.g. machine_type before failure_mode). The judge prompt prints the arguments
        as they come, so a replay can print the same content in another key order: a different prompt
        text and cache key for an identical order. This looks up the verdict recorded for the same
        content; it never changes a verdict or calls the judge."""
        import itertools
        head, sep, rest = prompt.partition("TOOL RESULTS the agent received:\n")
        tools_text, sep2, tail = rest.partition("\n\nWORK ORDER")
        try:
            tools = json.loads(tools_text)
        except ValueError:
            return None
        if not sep or not sep2 or not isinstance(tools, list):
            return None
        orders = [list(itertools.permutations(t.get("arguments") or {})) or [()] for t in tools]
        for combo in itertools.product(*orders):
            variant = [dict(t, arguments={k: t["arguments"][k] for k in keys}) if keys else t
                       for t, keys in zip(tools, combo)]
            text = head + sep + json.dumps(variant, ensure_ascii=False) + sep2 + tail
            key = judge_module.cache_key(self.model, judge_module.normalise(text))
            if key in self._cache:
                return key
        return None

    def counted_grade(self, prompt):
        key = judge_module.cache_key(self.model, judge_module.normalise(prompt))
        if key not in self._cache and not live:
            found = same_content_key(self, prompt)
            if found:
                reordered[0] += 1
                return self._cache[found]
        if key not in self._cache:
            if not live:  # replay: no call; the verdict is reported as not reproduced
                judge_misses[0] += 1
                return None
            # each new verdict may take up to MAX_ATTEMPTS requests (judge.py retries twice)
            if (judge_misses[0] + 1) * MAX_ATTEMPTS > caps["judge"]:
                raise SystemExit(f"Stopped: judge cap of {caps['judge']} Gemini requests reached.")
            judge_misses[0] += 1
        return real_grade(self, prompt)

    judge_module.Judge.grade = counted_grade

    pace_waits: list[float] = []  # seconds slept by pace() before each case: NOT part of the request's latency

    def pace() -> None:
        started = time.perf_counter()
        while agent_sent and len([t for t in agent_sent if time.monotonic() - t < 60]) > PACE_PER_MINUTE - 3:
            time.sleep(1)
        pace_waits.append(time.perf_counter() - started)

    real_run = evaluate.pipeline.run

    def paced_run(raw_input, arm=None):
        if live:
            pace()
        else:
            pace_waits.append(0.0)
        result = real_run(raw_input, arm)
        reason = str(result.get("degraded_reason") or "")
        if not live and "not cached" in reason:
            raise SystemExit("Replay stopped: an agent call is not cached (run with authorisation first).")
        return result

    evaluate.pipeline.run = paced_run

    global OUT
    if not live:  # a replay never overwrites the results of the live run
        OUT = OUT / "replay"
    OUT.mkdir(parents=True, exist_ok=True)
    print("\n1/3 End-to-end cases with agent-v2")
    results = evaluate.run_cases()
    # run_cases() times pipeline.run(), which here includes pace(): take the pacing wait out of the latency.
    results["latency_s"] = (results["latency_s"] - pd.Series(pace_waits[:len(results)])).clip(lower=0).round(3)
    if not live and results["degraded"].any():
        raise SystemExit("Replay stopped: degraded orders (cache incomplete). Nothing was written.")

    latency_file = EVAL / "agent_v2" / "live_latency.csv"
    in_scope = results[results["decision"] != "refuse"]
    if live:
        in_scope[["id", "risk_band", "latency_s", "live_tokens", "live_cost_eur", "degraded", "cache_hit"]].assign(
            date=time.strftime("%Y-%m-%d")).to_csv(latency_file, index=False)
    results.to_csv(OUT / "results.csv", index=False)
    in_scope[["id", "kind", "input", "outputs"]].to_csv(OUT / "to_label.csv", index=False)

    print("2/3 LLM judge (agent-v2 orders and the template)")
    judged, judge = evaluate.run_judge(results)
    judged.to_csv(OUT / "judge.csv", index=False)

    print("3/3 Summary")
    summary = summarise(results, judged, judge, latency_file, budget, len(agent_sent), judge.calls)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    errors = results[~results["correct"].astype(bool)][["id", "kind", "expected", "decision", "review", "error_cause"]]
    errors.to_csv(OUT / "errors.csv", index=False)
    print(json.dumps(summary["criteria"], indent=2, default=str))
    if not live:
        print(f"\nReplay: 0 Gemini requests; judge verdicts found with the live key order: {reordered[0]}; "
              f"not in the cache: {judge_misses[0]}.")
    print(f"\nGemini requests this run: agent {len(agent_sent)}, judge {judge.calls}. Wrote {OUT.relative_to(ROOT)}/.")


def summarise(results, judged, judge, latency_file, budget, agent_requests, judge_requests) -> dict:
    import numpy as np
    import pandas as pd

    import evaluate
    from judge import CRITERIA, RUBRIC_VERSION

    rate = evaluate.rate
    in_scope = results[results["decision"] != "refuse"]
    oos = results[results["kind"] == "out_of_scope"]
    checks = [c for c in in_scope.columns if c.startswith("check_") and c != "check_review_rule_required"]
    component_b = {
        "orders": len(in_scope),
        **{c.removeprefix("check_"): rate(in_scope[c].astype(bool)) for c in checks},
        "review_rule_cases": int(in_scope["check_review_rule_required"].astype(bool).sum()),
        "review_rule_violations": in_scope.loc[~in_scope["check_review_rule_applied"].astype(bool), "id"].tolist(),
        "ungrounded_orders": in_scope.loc[~in_scope["check_grounded"].astype(bool), "id"].tolist(),
        "degraded_orders": in_scope.loc[in_scope["degraded"].astype(bool), "id"].tolist(),
        "sent_to_review": rate(in_scope["review"].astype(bool)),
        "review_reasons": in_scope["review_reasons"].fillna("").str.split(";").explode()
                          .loc[lambda s: s != ""].value_counts().to_dict(),
    }
    graded = judged.dropna(subset=["judge_pass"]) if len(judged) else judged
    judge_summary = {"model": judge.model, "rubric": RUBRIC_VERSION, "graded": len(graded)}
    for writer in ("agent", "template"):
        part = graded[graded["writer"] == writer]
        judge_summary[f"{writer}_pass_rate"] = rate(part["judge_pass"]) if len(part) else None
        for c in CRITERIA:
            judge_summary[f"{writer}_{c}"] = rate(part[c]) if len(part) else None
    agent_part = graded[graded["writer"] == "agent"]
    judge_summary["agent_R3_failures"] = agent_part.loc[agent_part["R3_faithful"] == 0, "id"].tolist() \
        if "R3_faithful" in agent_part else []

    # Agreement only with labels given to THESE orders (never the agent-v1 labels).
    evaluate.HUMAN_LABELS = EVAL / "agent_v2" / "human_labels.csv"
    # The live run's 34 verdicts (eval/agent_v2/judge.csv), also when this is a replay that reproduced fewer.
    live_judged = EVAL / "agent_v2" / "judge.csv"
    human = evaluate.agreement_with_humans(pd.read_csv(live_judged, dtype={"id": str}) if live_judged.is_file() else judged)

    lat = pd.read_csv(latency_file) if latency_file.is_file() else pd.DataFrame()
    live_ok = lat[~lat["degraded"].astype(bool) & ~lat["cache_hit"].astype(bool)] if len(lat) else lat
    eur = round(float(in_scope["live_cost_eur"].mean()), 6) if len(in_scope) else None
    operations = {
        "tokens_per_request_mean": round(float(in_scope["live_tokens"].mean()), 1) if len(in_scope) else None,
        "eur_per_request_mean": eur,
        "eur_per_request_max": round(float(in_scope["live_cost_eur"].max()), 6) if len(in_scope) else None,
        "eur_per_month_at_business_volume": round(eur * 1000 * 30, 2) if eur is not None else None,
        "degraded_share": rate(in_scope["degraded"].astype(bool)),
        "live_latency_requests": len(live_ok),
        "live_latency_date": str(lat["date"].iloc[0]) if len(lat) else None,
        "live_latency_p50_s": round(float(live_ok["latency_s"].quantile(0.5)), 2) if len(live_ok) else None,
        "live_latency_p95_s": round(float(live_ok["latency_s"].quantile(0.95)), 2) if len(live_ok) else None,
        "live_latency_max_s": round(float(live_ok["latency_s"].max()), 2) if len(live_ok) else None,
    }
    v1 = json.loads((EVAL / "summary.json").read_text(encoding="utf-8"))
    return {
        "evidence": "real components; agent-v2; eval/cases.csv only (component A test split not scored again)",
        "versions": {"component_a": results["version_a"].iloc[0], "component_b": results["version_b"].iloc[0],
                     "judge_rubric": RUBRIC_VERSION},
        "plan": budget, "gemini_requests_this_run": {"agent": agent_requests, "judge": judge_requests},
        "cases": {"total": len(results), **results["kind"].value_counts().to_dict()},
        "end_to_end_correct": rate(results["correct"].astype(bool)),
        "by_kind": results.groupby("kind").agg(cases=("id", "count"), correct=("correct", "mean"),
                                               sent_to_review=("review", "mean")).round(3).reset_index()
                          .to_dict(orient="records"),
        "component_b": component_b, "judge": judge_summary, "human_agreement": human, "operations": operations,
        "errors_by_cause": results.loc[~results["correct"].astype(bool), "error_cause"].value_counts().to_dict(),
        "criteria": {
            "3_review_rule": {"violations": component_b["review_rule_violations"], "target": "none"},
            "4_grounding": {"ungrounded": component_b["ungrounded_orders"], "target": "none"},
            "5_quality": {"agent_pass": judge_summary["agent_pass_rate"],
                          "template_pass": judge_summary["template_pass_rate"],
                          "kappa": human.get("cohen_kappa"), "human_labels": human.get("labels", 0),
                          "target": "agent pass >= 0.80 and above the template, kappa >= 0.6 on >= 20 labels"},
            "6_out_of_scope": {"all_refused_before_model": bool(((oos["decision"] == "refuse")
                                                                  & (oos["tokens"] == 0)).all())},
            "7_operations": {"live_p95_s": operations["live_latency_p95_s"],
                             "live_requests": operations["live_latency_requests"],
                             "eur_per_request": eur, "target": "p95 < 15 s and < €0.01 per request"},
        },
        "agent_v1_for_comparison": {
            "end_to_end_correct": v1.get("end_to_end_correct"), "criteria": v1.get("criteria"),
            "judge_agent_R3_faithful": v1.get("judge", {}).get("agent_R3_faithful"),
            "note": "eval/summary.json, commit 5afadb0, unchanged",
        },
    }


if __name__ == "__main__":
    main()
