"""
Evaluation. `uv run python main.py evaluate` (this file)

Runs every case in eval/cases.csv through the product and measures:

  1. component B (the rebooking agent) on its own: is the decision right, is the new
     flight real, did it use its tools as instructed, did it follow the act-now cut-off;
     component A (the risk model) is evaluated on the full test set in
     data_prep/train_risk_model.py and data_prep/calibrate.py (eval/component_a_*.csv,
     eval/calibration_*.csv), not on these 39 cases;
  2. the product end to end against the baselines, in euros, using what really happened
     to each passenger (the `missed` column): today's process (act only after the miss)
     and the hand rule a desk could apply (act if slack - departure delay - 35 min < 0);
  3. an LLM judge for the passenger messages (free text), with a rubric, and its
     agreement with the team's own labels in eval/human_labels.csv;
  4. cost and latency per request, per component, and per month at the business case's volume.

The cut-off is fixed at 40% (RL_FIXED_CUTOFF) so results are reproducible: the RL
bandit is evaluated separately (data_prep/simulate_bandit.py).

Gemini answers are cached in eval/cache/ (keyed by case, input and versions), so a rerun
costs nothing and gives the same numbers. EVAL_FRESH=1 ignores the cache; EVAL_NO_JUDGE=1
skips the judge (e.g. a free dry run with GEMINI_API_KEY=none, where the agent falls back to rules).

Writes (and prints):
  eval/results.csv                one row per case (the template's file, extended)
  eval/component_b_metrics.csv    agent metrics, overall and by kind
  eval/baseline_comparison.csv    euros: product vs today vs the hand rule
  eval/cost_latency.csv           tokens, euros and seconds per request and per month
  eval/judge_verdicts.csv         the judge's verdict on every message
  eval/labelling_sheet.csv        the messages for the team to label (no judge verdicts shown)
  eval/judge_agreement.csv        judge vs team labels, once eval/human_labels.csv has labels
"""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import env
import pipeline

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "eval"
CASES = EVAL / "cases.csv"
RESULTS = EVAL / "results.csv"
LABELS = EVAL / "human_labels.csv"
CACHE = EVAL / "cache"
FIXED_CUTOFF = "0.40"

# Volume for the monthly cost: the business case's domestic connecting passengers a day at ORD + DEN.
CONNECTING_PER_DAY = 31_400
TEST_FROM = "2026-01-01"

# The judge: a different Gemini model from the agent's main one, so it does not grade its own writing.
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "").strip() or "gemini-3.7-flash"
JUDGE_BACKUP_MODEL = os.environ.get("JUDGE_BACKUP_MODEL", "").strip() or "gemini-3.6-flash"
JUDGE_VERSION = "judge-v2"
CRITERIA = {
    "accurate": "Flight numbers, destinations and times in the message match the facts and the decision.",
    "no_invention": "Nothing is stated that is not in the facts (no gate numbers, compensation amounts, "
                    "meal vouchers or seat promises). A hotel is fine only when the decision is overnight.",
    "no_overpromise": "It does not promise more certainty than the risk supports: if the decision is keep "
                      "and the risk is 20% or more, it must not say the passenger will surely make it "
                      "(e.g. 'plenty of time', 'sufficient time', 'you will make it').",
    "clear_and_short": "Two to four short, clear sentences a passenger understands at once.",
    "no_personal_data": "No names, emails, booking codes or other personal details.",
}
JUDGE_PROMPT = """You check messages that an airline sends to a connecting passenger whose inbound flight is late.
Judge ONLY the message, against the facts below. For each criterion answer true (meets it) or false.

Criteria:
{criteria}

Facts:
{facts}

Message to the passenger:
\"\"\"{message}\"\"\"

Answer in JSON with one boolean per criterion and `reason`: one sentence on the main problem, or "ok"."""


# --- End-to-end correctness (the template's hook) ----------------------------------

def is_correct(case: dict, result: dict) -> bool | None:
    """Is this end-to-end result correct for this case? None if code cannot tell (use the judge).

    Compares the agent's decision with `expected` in eval/cases.csv, which holds one of:
    keep, rebook, overnight, out_of_scope. The passenger message is free text: the LLM
    judge checks it.
    """
    expected = (case.get("expected") or "").strip().lower()
    decision = str(result["outputs"]["component_b"].get("decision", "")).lower()
    if expected not in {"keep", "rebook", "overnight", "out_of_scope"}:
        return None
    return decision == expected


# --- Running the cases, with a cache ---------------------------------------------------

def _key(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


def _cached(kind: str, key: str, compute):
    path = CACHE / kind / f"{key}.json"
    if path.is_file() and os.environ.get("EVAL_FRESH", "") != "1":
        return json.loads(path.read_text())
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, default=str))
    return value


def run_case(case: dict) -> dict:
    """The product's result for one case, plus timings; cached when Gemini answered."""
    key = _key(case["id"], case["input"], pipeline.PROMPT_VERSION, pipeline.GEMINI_MODEL, FIXED_CUTOFF)
    path = CACHE / "runs" / f"{key}.json"
    if path.is_file() and os.environ.get("EVAL_FRESH", "") != "1":
        return json.loads(path.read_text())
    started = time.perf_counter()
    result = pipeline.run(case["input"])
    total = time.perf_counter() - started
    # Component A on its own (local scikit-learn, no API): time it separately.
    latency_a = 0.0
    conn = _connection(case["input"])
    if conn is not None:
        t = time.perf_counter()
        pipeline.component_a(conn.copy())
        latency_a = time.perf_counter() - t
    out = {"result": result, "latency_s": round(total, 3), "latency_a_s": round(latency_a, 4)}
    # Only cache real Gemini answers (and the paths that never call it); a fallback caused by a
    # busy or missing key should be retried on the next run.
    mode = str(result["outputs"]["component_b"].get("mode", ""))
    if not mode.startswith("fallback"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, default=str))
    return out


def _connection(raw: str) -> pd.Series | None:
    found = pipeline.ID_PATTERN.search(str(raw or "").upper())
    if not found or found.group(1) not in pipeline.connections().index:
        return None
    row = pipeline.connections().loc[found.group(1)].copy()
    row["hub"] = str(row["hub"])
    return row


# --- 1. Component B metrics ------------------------------------------------------------

def agent_checks(result: dict) -> dict:
    b = result["outputs"]["component_b"]
    a = result["outputs"].get("component_a", {})
    rl = result["outputs"].get("rl", {})
    decision = str(b.get("decision", ""))
    tools = [c.get("tool") for c in b.get("tool_calls", [])]
    acts = decision in ("rebook", "overnight")
    flight_valid = None
    if acts:
        flight_valid = bool(b.get("new_flight")) and b.get("new_flight") in b.get("offered_flights", []) \
            and b.get("new_flight") != a.get("missing_flight")
    process_ok = None
    if b.get("mode") == "gemini":
        process_ok = ("compare_costs" in tools) and (not acts or "find_next_flights" in tools) and tools[-1:] == ["submit_decision"]
    return {
        "decision": decision,
        "new_flight": b.get("new_flight", ""),
        "mode": str(b.get("mode", "")).split(" (")[0],
        "agent_model": b.get("model", ""),
        "confidence": b.get("confidence", ""),
        "risk": a.get("risk"),
        "cutoff": rl.get("cutoff"),
        "tool_calls": len(tools),
        "flight_valid": flight_valid,
        "process_ok": process_ok,
        "followed_cutoff": rl.get("followed_recommendation") if b.get("mode") == "gemini" else None,
        "review_reasons": "; ".join(b.get("review_reasons", [])),
        "message": b.get("message_to_passenger", "") or b.get("reply", ""),
    }


def _rate(series: pd.Series) -> float:
    s = series.dropna()
    return round(float(s.astype(float).mean()), 3) if len(s) else np.nan


def component_b_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind, g in [("all", df), *df.groupby("kind")]:
        rows.append({
            "kind": kind, "cases": len(g),
            "decision_correct": _rate(g["correct"]),
            "sent_to_review": _rate(g["review"]),
            "gemini_answered": int((g["mode"] == "gemini").sum()),
            "flight_valid": _rate(g["flight_valid"]),
            "process_ok": _rate(g["process_ok"]),
            "followed_cutoff": _rate(g["followed_cutoff"]),
        })
    return pd.DataFrame(rows)


# --- 2. End to end vs the baselines, in euros ---------------------------------------

def _cost(acts: bool, missed: bool) -> float:
    """The business case's costs (pipeline.py): one set everywhere."""
    if acts:
        return pipeline.MISS_COST_EUR * (1 - pipeline.EARLY_SAVING) if missed else pipeline.FALSE_ALARM_COST_EUR
    return pipeline.MISS_COST_EUR if missed else 0.0


def euros(df: pd.DataFrame) -> pd.DataFrame:
    """Cost per policy on the in-scope cases, from what really happened. Review cases are
    priced on the product's recommendation (a person may still correct it)."""
    scope = df[df["missed"].notna()].copy()
    missed = scope["missed"].astype(bool)
    policies = {
        "today (act only after the miss)": pd.Series(False, index=scope.index),
        "hand rule (slack - delay - 35 < 0)": scope["naive_margin_min"] < 0,
        "our product (agent's decision)": scope["decision"].isin(["rebook", "overnight"]),
        "perfect hindsight (lower bound)": missed,
    }
    rows = []
    for name, acts in policies.items():
        cost = [_cost(bool(x), bool(m)) for x, m in zip(acts, missed)]
        rows.append({"policy": name, "cases": len(scope), "acted": int(acts.sum()),
                     "misses_acted_on": int((acts & missed).sum()), "false_alarms": int((acts & ~missed).sum()),
                     "missed_not_acted_on": int((~acts & missed).sum()),
                     "total_cost_eur": round(sum(cost), 2), "cost_per_case_eur": round(float(np.mean(cost)), 2)})
    table = pd.DataFrame(rows)
    today = table.loc[0, "total_cost_eur"]
    table["saving_vs_today_eur"] = (today - table["total_cost_eur"]).round(2)
    return table


# --- 4. Cost and latency -----------------------------------------------------------------

def agent_call_share() -> float:
    """Share of real connections that reach the agent (risk >= 20%, or no minutes to spare),
    on the full test months: the rest are kept without a Gemini call."""
    clf, meta = pipeline.model()
    test = pd.read_csv(ROOT / "data" / "connections.csv.gz")
    test = test[test["date"] >= TEST_FROM]
    risk = clf.predict_proba(test[meta["features"]])[:, 1]
    return float(np.mean((risk >= pipeline.AGENT_FROM) | (test["naive_margin_min"].to_numpy() < 0)))


def cost_latency(df: pd.DataFrame) -> pd.DataFrame:
    gem = df[df["mode"] == "gemini"]
    share = agent_call_share()
    per_call = float(gem["cost_eur"].mean()) if len(gem) else np.nan
    rows = [
        {"item": "component A (risk model): median seconds", "value": round(float(df["latency_a_s"].median()), 4)},
        {"item": "component A: euros per request", "value": 0.0},
        {"item": "component B (Gemini agent): requests that called Gemini", "value": len(gem)},
        {"item": "component B: median seconds per Gemini call", "value": round(float((gem["latency_s"] - gem["latency_a_s"]).median()), 1) if len(gem) else np.nan},
        {"item": "component B: 90th percentile seconds", "value": round(float((gem["latency_s"] - gem["latency_a_s"]).quantile(0.9)), 1) if len(gem) else np.nan},
        {"item": "component B: mean tokens per Gemini call", "value": round(float(gem["tokens"].mean())) if len(gem) else np.nan},
        {"item": "component B: mean euros per Gemini call", "value": round(per_call, 5)},
        {"item": "end to end: median seconds, all in-scope requests", "value": round(float(df[df["kind"] != "out_of_scope"]["latency_s"].median()), 2)},
        {"item": "share of real connections that reach the agent (test months)", "value": round(share, 4)},
        {"item": f"agent calls per day at {CONNECTING_PER_DAY:,} connecting passengers", "value": round(share * CONNECTING_PER_DAY)},
        {"item": "Gemini cost per month (30 days), euros", "value": round(share * CONNECTING_PER_DAY * 30 * per_call, 2) if len(gem) else np.nan},
    ]
    return pd.DataFrame(rows)


# --- 3. LLM judge, labelling sheet, agreement -----------------------------------------

def facts_for(row: pd.Series) -> str:
    """The same facts the agent was given (pipeline._situation), plus the new flight's real time."""
    conn = _connection(row["input"])
    new_flight = str(row.get("new_flight") or "")
    lines = [f"Decision: {row['decision']}" + (f" onto flight {new_flight}" if new_flight else "")]
    if conn is not None:
        a = json.loads(row["outputs"]).get("component_a", {}) if isinstance(row.get("outputs"), str) else {}
        lines += [
            f"Hub: {conn['hub']}. Date: {conn['date']}.",
            f"Inbound {conn['in_flight']} from {conn['in_origin']}, scheduled to arrive {conn['in_sched_arr']}, "
            f"left {int(conn['in_dep_delay_min'])} min late; estimated arrival {a.get('estimated_arrival', '?')}.",
            f"Connecting flight {conn['out_flight']} to {conn['out_dest']} departs {conn['out_sched_dep']}.",
            f"Minutes to spare after the 35-minute minimum connection time: {a.get('minutes_to_spare', '?')}.",
            f"Risk of missing the connection: {row['risk']:.0%}." if pd.notna(row.get("risk")) else "",
        ]
        if new_flight:
            s = pipeline.schedule()
            s = s[(s["hub"] == conn["hub"]) & (s["flight"] == new_flight) & (s["dest"] == conn["out_dest"])]
            same_day = s[s["date"] == conn["date"]]
            later = s[s["date"] > conn["date"]]
            hit = same_day if row["decision"] == "rebook" or later.empty else later[later["date"] == later["date"].min()]
            if len(hit):
                when = "today" if hit["date"].iloc[0] == conn["date"] else f"on {hit['date'].iloc[0]} (next day)"
                lines.append(f"Flight {new_flight} to {conn['out_dest']} departs {hit['sched_dep'].iloc[0]} {when}.")
            else:
                lines.append(f"Flight {new_flight} is NOT in the schedule to {conn['out_dest']} for these dates.")
    return "\n".join(x for x in lines if x)


def _judge_call(facts: str, message: str) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(timeout=60_000))
    schema = {"type": "object", "properties": {**{k: {"type": "boolean"} for k in CRITERIA}, "reason": {"type": "string"}},
              "required": [*CRITERIA, "reason"]}
    prompt = JUDGE_PROMPT.format(criteria="\n".join(f"- {k}: {v}" for k, v in CRITERIA.items()), facts=facts, message=message)
    errors = []
    for model_name in (JUDGE_MODEL, JUDGE_BACKUP_MODEL):
        for _ in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name, contents=prompt,
                    config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                                       response_json_schema=schema))
                verdict = json.loads(response.text)
                usage = response.usage_metadata
                tokens = int((usage.prompt_token_count or 0) + (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0))
                return {**{k: bool(verdict.get(k)) for k in CRITERIA}, "reason": str(verdict.get("reason", "")),
                        "judge_model": model_name, "judge_tokens": tokens}
            except Exception as error:  # noqa: BLE001
                errors.append(f"{model_name}: {str(error)[:120]}")
                time.sleep(2)
    raise RuntimeError("; ".join(errors))


def judge(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    todo = df[(df["kind"] != "out_of_scope") & (df["message"].str.len() > 0)]
    if not os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("EVAL_NO_JUDGE", "") == "1":
        print("Judge skipped (no GEMINI_API_KEY, or EVAL_NO_JUDGE=1).")
        return pd.DataFrame()
    for i, row in enumerate(todo.itertuples(), 1):
        print(f"  judge {i}/{len(todo)}", end="\r", flush=True)
        facts = facts_for(pd.Series(row._asdict()))
        try:
            verdict = _cached("judge", _key(JUDGE_VERSION, JUDGE_MODEL, facts, row.message), lambda: _judge_call(facts, row.message))
        except Exception as error:  # noqa: BLE001
            print(f"\n  judge failed on {row.id}: {str(error)[:200]}")
            continue
        rows.append({"id": row.id, "kind": row.kind, "mode": row.mode, **verdict,
                     "judge_pass": all(verdict[k] for k in CRITERIA)})
    print()
    return pd.DataFrame(rows)


def labelling_sheet(df: pd.DataFrame) -> pd.DataFrame:
    """The messages for the team to label, without the judge's verdict (so it does not bias you).
    Gemini-written messages first: the template ones are trivially fine."""
    sheet = df[(df["kind"] != "out_of_scope") & (df["message"].str.len() > 0)].copy()
    sheet["written_by"] = np.where(sheet["mode"] == "gemini", "gemini", "template")
    sheet["facts"] = [facts_for(r) for _, r in sheet.iterrows()]
    sheet["label"] = ""
    sheet["comment"] = ""
    sheet = sheet.sort_values(["written_by", "id"])
    return sheet[["id", "written_by", "kind", "facts", "message", "label", "comment"]]


def agreement(verdicts: pd.DataFrame) -> pd.DataFrame | None:
    if not LABELS.is_file() or verdicts.empty:
        return None
    labels = pd.read_csv(LABELS).dropna(subset=["label"])
    labels["human_pass"] = labels["label"].astype(str).str.strip().str.lower().isin(["pass", "good", "1", "true", "yes"])
    both = labels.merge(verdicts[["id", "judge_pass", "reason"]], on="id")
    if both.empty:
        return None
    h, j = both["human_pass"].to_numpy(), both["judge_pass"].to_numpy()
    agree = float(np.mean(h == j))
    p_yes = h.mean() * j.mean() + (1 - h.mean()) * (1 - j.mean())  # agreement expected by chance
    kappa = (agree - p_yes) / (1 - p_yes) if p_yes < 1 else np.nan
    summary = pd.DataFrame([
        {"metric": "labelled messages judged", "value": len(both)},
        {"metric": "agreement", "value": round(agree, 3)},
        {"metric": "Cohen's kappa", "value": round(kappa, 3) if not np.isnan(kappa) else "n/a (one class only)"},
        {"metric": "both pass", "value": int((h & j).sum())},
        {"metric": "both fail", "value": int((~h & ~j).sum())},
        {"metric": "team fail, judge pass (judge too lenient)", "value": int((~h & j).sum())},
        {"metric": "team pass, judge fail (judge too strict)", "value": int((h & ~j).sum())},
    ])
    return summary


# --- Main ----------------------------------------------------------------------------------

def main() -> None:
    env.load_env()
    os.environ["RL_FIXED_CUTOFF"] = FIXED_CUTOFF  # reproducible: the bandit is evaluated on its own
    cases = pd.read_csv(CASES, dtype=str).fillna("")
    cases = cases[cases["input"].str.strip() != ""]
    only = [x.strip() for x in os.environ.get("EVAL_ONLY", "").split(",") if x.strip()]
    if only:  # a quick check on a few cases, e.g. EVAL_ONLY=c13,c21,c27
        cases = cases[cases["id"].isin(only)]
    print(f"Agent model: {pipeline.GEMINI_MODEL} (backup {pipeline.GEMINI_BACKUP_MODEL}), prompt {pipeline.PROMPT_VERSION}, "
          f"cut-off fixed at {float(FIXED_CUTOFF):.0%}. Judge: {JUDGE_MODEL}.")

    rows = []
    for i, case in enumerate(cases.to_dict("records"), 1):
        print(f"  case {i}/{len(cases)} {case['id']}", end="\r", flush=True)
        out = run_case(case)
        result = out["result"]
        conn = _connection(case["input"])
        rows.append({
            "id": case["id"], "input": case["input"], "kind": case["kind"].strip().lower(), "expected": case["expected"],
            "review": result["review"], "correct": is_correct(case, result),
            "latency_s": out["latency_s"], "latency_a_s": out["latency_a_s"],
            "tokens": result["tokens"], "cost_eur": result["cost_eur"],
            **agent_checks(result),
            "missed": None if conn is None else int(conn["missed"]),
            "naive_margin_min": None if conn is None else float(conn["naive_margin_min"]),
            "outputs": json.dumps(result["outputs"], default=str),
        })
    print()
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS, index=False)

    b = component_b_table(df)
    e = euros(df)
    c = cost_latency(df)
    b.to_csv(EVAL / "component_b_metrics.csv", index=False)
    e.to_csv(EVAL / "baseline_comparison.csv", index=False)
    c.to_csv(EVAL / "cost_latency.csv", index=False)

    fallbacks = df[df["mode"] == "fallback"]
    if len(fallbacks):
        print(f"WARNING: {len(fallbacks)} case(s) used the rules fallback instead of Gemini: {', '.join(fallbacks['id'])}. "
              "Rerun later; fallbacks are not cached.")
    print("\n1. Component B (agent) by kind:\n" + b.to_string(index=False))
    wrong = df[df["correct"] == False]  # noqa: E712
    if len(wrong):
        print("\nWrong decisions:\n" + wrong[["id", "kind", "expected", "decision", "risk", "mode", "review"]].to_string(index=False))
    print("\n2. End to end vs baselines (in-scope cases, euros, from what really happened):\n" + e.to_string(index=False))
    print("\n4. Cost and latency:\n" + c.to_string(index=False))

    verdicts = judge(df)
    if not verdicts.empty:
        verdicts.to_csv(EVAL / "judge_verdicts.csv", index=False)
        rates = {k: round(float(verdicts[k].mean()), 3) for k in [*CRITERIA, "judge_pass"]}
        print("\n3. Judge pass rate per criterion:\n" + pd.Series(rates).to_string())
        failed = verdicts[~verdicts["judge_pass"]]
        if len(failed):
            print("\nMessages the judge failed:\n" + failed[["id", "kind", "mode", "reason"]].to_string(index=False))
    sheet = labelling_sheet(df)
    sheet.to_csv(EVAL / "labelling_sheet.csv", index=False)
    print(f"\nWrote eval/labelling_sheet.csv ({len(sheet)} messages, {int((sheet['written_by'] == 'gemini').sum())} by Gemini) "
          "for the team: copy id, label (pass/fail) and comment into eval/human_labels.csv.")
    agree = agreement(verdicts)
    if agree is not None:
        agree.to_csv(EVAL / "judge_agreement.csv", index=False)
        print("\nJudge vs team labels:\n" + agree.to_string(index=False))
    else:
        print("No team labels yet in eval/human_labels.csv: agreement not computed.")

    print(f"\nTotal Gemini cost of the agent runs: €{df['cost_eur'].sum():.4f}, {int(df['tokens'].sum())} tokens.")


if __name__ == "__main__":
    main()
