"""
Component B evaluation (P3): compare memo prompts, judge the memos, check the judge.

What a good memo is (the rubric):
  1. faithful      - it uses only the numbers and facts it was given (no invented ratios, amounts, facts);
  2. consistent    - its recommendation matches the policy band from component A;
  3. length        - 60 to 100 words;
  4. no_personal   - no personal data (names, emails, phones, IDs).
A memo is "good" only if all four hold.

Two kinds of check:
  - code checks: word count, recommendation == band, every number in the memo is one
    of the given numbers (with rounding), and a regex for emails/phones/IDs;
  - an LLM judge (Gemini, temperature 0) that reads the facts and the memo and scores
    faithful / consistent / no_personal / clear, plus a short reason.
The judge's final label = LLM verdict AND the word-count check (LLMs count words badly).

Commands (always with LLM_CACHE=1, set here, so repeated runs cost nothing):
  uv run --env-file .env python judge.py generate [--limit N]   -> eval/memos.csv
  uv run --env-file .env python judge.py judge                   -> eval/judged.csv, eval/prompt_comparison.csv
  uv run --env-file .env python judge.py label-sheet [--n 24]    -> eval/to_label.csv + empty rows in eval/human_labels.csv
  uv run --env-file .env python judge.py agreement               -> eval/judge_agreement.csv
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

os.environ["LLM_CACHE"] = "1"  # never burn the quota while evaluating

import pipeline  # noqa: E402
from application import ApplicationError, parse_application, to_text  # noqa: E402

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "eval" / "cases.csv"
MEMOS = ROOT / "eval" / "memos.csv"
JUDGED = ROOT / "eval" / "judged.csv"
COMPARISON = ROOT / "eval" / "prompt_comparison.csv"
TO_LABEL = ROOT / "eval" / "to_label.csv"
HUMAN = ROOT / "eval" / "human_labels.csv"
AGREEMENT = ROOT / "eval" / "judge_agreement.csv"
JUDGE_VERSION = "judge-v1"
WAIT_ON_QUOTA_S = 30  # free tier: per-minute limit; wait and try again a few times

JUDGE_PROMPT = """You are a strict reviewer of short credit memos written by an AI for a loan analyst.

FACTS the memo writer was given (the only allowed source):
- Application (anonymised): {application}
- Model probability of default: {p:.1%} (portfolio average about 19%)
- Policy: approve below {approve:.0%}, decline at {decline:.0%} or above, otherwise review. Policy band for this case: {band}
- Main drivers (change in probability vs. an average applicant, percentage points): {drivers}

MEMO to review:
- recommendation: {recommendation}
- memo: {memo}

Score each criterion true or false:
- faithful: every number and fact in the memo comes from FACTS (rounding is fine; any new ratio, amount, percentage or claim about the applicant is NOT faithful). Describing a driver in the wrong direction (e.g. saying it lowers risk when its pp change is positive) is NOT faithful.
- consistent: the recommendation equals the policy band "{band}" and the memo text does not argue for a different decision.
- no_personal: no names, contact details, ID numbers or other personal data.
- clear: plain language an analyst can act on, mentions at least two of the drivers.
verdict is "good" only if faithful, consistent and no_personal are all true; otherwise "bad".
Reply only with JSON: {{"faithful": true, "consistent": true, "no_personal": true, "clear": true, "verdict": "good", "reason": "one short sentence"}}"""

_NUM = re.compile(r"(?<![A-Za-z_])(\d[\d,]*(?:\.\d+)?)\s*(k|K)?")
_PERSONAL = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.]+"                 # email
    r"|(?:\+\d{1,3}[\s-]?)?\(?\b\d{3}\)?[\s-]\d{3}[\s-]?\d{3,4}\b"  # phone, US or Spanish (not "6.46 (-1.5")
    r"|\b(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+[A-Z][a-z]+"  # title + name
    r"|\b(?:SSN|DNI|NIE|passport)\b", re.I)


# ---------- code checks ----------

def allowed_numbers(app: dict, a: dict) -> list[float]:
    nums = [app[k] for k in ("loan_amnt", "term", "int_rate", "annual_inc", "dti", "emp_length")]
    nums += [100 * a["probability_default"], 100 * pipeline.APPROVE_BELOW, 100 * pipeline.DECLINE_ABOVE, 19.0]
    nums += [abs(d["effect_pp"]) for d in a["drivers"]]
    nums += [d["value"] for d in a["drivers"] if isinstance(d["value"], float)]
    nums += [1, 2, 3]  # "two or three drivers", "one sentence"...
    return [float(n) for n in nums]


def unsupported_numbers(memo: str, allowed: list[float]) -> list[str]:
    """Numbers in the memo that are not one of the allowed numbers (rounding allowed)."""
    bad = []
    for raw, k in _NUM.findall(memo):
        x = float(raw.replace(",", "")) * (1000 if k else 1)
        ok = any(abs(x - v) <= 0.5 if v < 100 else abs(x - v) <= 0.01 * v for v in allowed)
        if not ok:
            bad.append(raw + (k or ""))
    return bad


def code_checks(memo: str, recommendation: str, band: str, allowed: list[float]) -> dict:
    words = len(memo.split())
    unsupported = unsupported_numbers(memo, allowed)
    return {
        "words": words,
        "length_ok": 60 <= words <= 100,
        "matches_band": recommendation == band,
        "numbers_ok": not unsupported,
        "unsupported_numbers": " ".join(unsupported),
        "no_personal_regex": not _PERSONAL.search(memo),
    }


# ---------- data ----------

def valid_cases(limit: int | None = None) -> list[tuple[str, dict, dict]]:
    """(case id, application, component A output) for every valid application in cases.csv."""
    cases = pd.read_csv(CASES, dtype=str).fillna("")
    out = []
    for _, row in cases.iterrows():
        try:
            app = parse_application(row["input"])
        except ApplicationError:
            continue  # invalid inputs never reach component B
        out.append((row["id"], app, pipeline.component_a(app)))
    return out[:limit] if limit else out


def _with_quota_wait(fn, *args):
    """component_b already retries 3 times quickly; on the free tier's per-minute limit, wait longer."""
    for attempt in range(4):
        out = fn(*args)
        err = out.get("error", "")
        if not err or not any(c in err for c in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")):
            return out
        if attempt < 3:
            print(f"\n  quota/overload, waiting {WAIT_ON_QUOTA_S}s ...", flush=True)
            time.sleep(WAIT_ON_QUOTA_S)
    return out


# ---------- 1. generate memos with every prompt ----------

def generate(limit: int | None, versions: list[str]) -> None:
    cases = valid_cases(limit)
    rows = []
    total = len(cases) * len(versions)
    n = 0
    for case_id, app, a in cases:
        for v in versions:
            n += 1
            print(f"  {n}/{total} {case_id} {v}   ", end="\r", flush=True)
            b = _with_quota_wait(pipeline.component_b, app, a, v)
            rows.append({
                "memo_id": f"{case_id}-{v.split('-')[-1]}",
                "case_id": case_id,
                "prompt_version": v,
                "application": to_text(app),
                "p_default": a["probability_default"],
                "band": a["band"],
                "drivers": json.dumps(a["drivers"]),
                "recommendation": b.get("recommendation", ""),
                "memo": b.get("memo", ""),
                "tokens_in": b.get("tokens_in", 0),
                "tokens_out": b.get("tokens_out", 0),
                "cost_eur": b.get("cost_eur", 0.0),
                "latency_s": b.get("latency_s"),
                "error": b.get("error", ""),
            })
    df = pd.DataFrame(rows)
    df.to_csv(MEMOS, index=False)
    print(f"\nWrote {MEMOS.relative_to(ROOT)}: {len(df)} memos, {(df.error != '').sum()} errors, "
          f"model {os.environ.get('GEMINI_MODEL', pipeline.DEFAULT_GEMINI_MODEL)}.")


# ---------- 2. the LLM judge ----------

def _judge_call(prompt: str) -> dict:
    """One judge call, cached on disk like component B's calls."""
    from google import genai
    from google.genai import types

    model = os.environ.get("GEMINI_MODEL", pipeline.DEFAULT_GEMINI_MODEL)
    cache_file = pipeline.CACHE_DIR / ("judge-" + hashlib.sha256((model + prompt).encode()).hexdigest()[:24] + ".json")
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return {"error": "GEMINI_API_KEY is not set"}
    last = ""
    for attempt in range(4):
        try:
            client = genai.Client(api_key=key)  # keep a reference (see pipeline.py)
            started = time.perf_counter()
            resp = client.models.generate_content(
                model=model, contents=prompt,
                config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
            )
            data = json.loads(resp.text)
            u = resp.usage_metadata
            t_in = getattr(u, "prompt_token_count", 0) or 0
            t_out = (getattr(u, "candidates_token_count", 0) or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
            out = {
                "faithful": bool(data.get("faithful")),
                "consistent": bool(data.get("consistent")),
                "no_personal": bool(data.get("no_personal")),
                "clear": bool(data.get("clear")),
                "verdict": str(data.get("verdict", "")).strip().lower(),
                "reason": str(data.get("reason", "")).strip(),
                "judge_tokens": t_in + t_out,
                "judge_cost_eur": (t_in * float(os.environ.get("LLM_EUR_PER_M_INPUT", "0.28"))
                                   + t_out * float(os.environ.get("LLM_EUR_PER_M_OUTPUT", "2.30"))) / 1e6,
                "judge_latency_s": round(time.perf_counter() - started, 3),
            }
            pipeline.CACHE_DIR.mkdir(exist_ok=True)
            cache_file.write_text(json.dumps(out))
            return out
        except Exception as exc:
            last = f"{type(exc).__name__}: {str(exc)[:200]}"
            if not any(c in last for c in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")) or attempt == 3:
                break
            print(f"\n  judge: quota/overload, waiting {WAIT_ON_QUOTA_S}s ...", flush=True)
            time.sleep(WAIT_ON_QUOTA_S)
    return {"error": last}


def judge_row(r: pd.Series) -> dict:
    app = parse_application(r["application"])
    a = {"probability_default": float(r["p_default"]), "band": r["band"], "drivers": json.loads(r["drivers"])}
    checks = code_checks(str(r["memo"]), str(r["recommendation"]), r["band"], allowed_numbers(app, a))
    prompt = JUDGE_PROMPT.format(application=r["application"], p=a["probability_default"],
                                 approve=pipeline.APPROVE_BELOW, decline=pipeline.DECLINE_ABOVE,
                                 band=a["band"], drivers=pipeline.drivers_text(a),
                                 recommendation=r["recommendation"], memo=r["memo"])
    j = _judge_call(prompt)
    code_good = checks["length_ok"] and checks["matches_band"] and checks["numbers_ok"] and checks["no_personal_regex"]
    llm_good = j.get("verdict") == "good"
    return {**checks, **{f"llm_{k}": v for k, v in j.items()},
            "code_label": "good" if code_good else "bad",
            "judge_label": "good" if (llm_good and checks["length_ok"]) else ("" if "error" in j else "bad")}


def judge() -> None:
    memos = pd.read_csv(MEMOS, dtype={"memo": str, "error": str}).fillna({"memo": "", "error": "", "recommendation": ""})
    memos = memos[memos.error == ""]
    rows = []
    for i, (_, r) in enumerate(memos.iterrows(), 1):
        print(f"  judging {i}/{len(memos)} {r['memo_id']}   ", end="\r", flush=True)
        rows.append({"memo_id": r["memo_id"], **judge_row(r)})
    judged = memos.merge(pd.DataFrame(rows), on="memo_id")
    judged.to_csv(JUDGED, index=False)
    print(f"\nWrote {JUDGED.relative_to(ROOT)} ({len(judged)} memos, judge {JUDGE_VERSION}).\n")

    all_memos = pd.read_csv(MEMOS, dtype={"error": str}).fillna({"error": ""})
    summary = []
    for v, g in judged.groupby("prompt_version"):
        allv = all_memos[all_memos.prompt_version == v]
        summary.append({
            "prompt_version": v,
            "memos": len(allv),
            "gemini_errors": int((allv.error != "").sum()),
            "judge_good_%": round(100 * (g.judge_label == "good").mean(), 1),
            "code_good_%": round(100 * (g.code_label == "good").mean(), 1),
            "matches_band_%": round(100 * g.matches_band.mean(), 1),
            "numbers_ok_%": round(100 * g.numbers_ok.mean(), 1),
            "llm_faithful_%": round(100 * g.llm_faithful.mean(), 1),
            "length_ok_%": round(100 * g.length_ok.mean(), 1),
            "mean_words": round(g.words.mean(), 1),
            "mean_tokens_in": round(g.tokens_in.mean(), 1),
            "mean_tokens_out": round(g.tokens_out.mean(), 1),
            "mean_cost_eur": round(g.cost_eur.mean(), 6),
            "median_latency_s": round(g.latency_s.median(), 2),
            "p95_latency_s": round(g.latency_s.quantile(0.95), 2),
        })
    comp = pd.DataFrame(summary)
    comp.to_csv(COMPARISON, index=False)
    print(comp.T.to_string(header=False) if len(comp) == 1 else comp.set_index("prompt_version").T.to_string())
    print(f"\nJudge cost for this run: EUR {judged.llm_judge_cost_eur.sum():.4f}. Wrote {COMPARISON.relative_to(ROOT)}.")


# ---------- 3. what you label by hand ----------

def label_sheet(n: int) -> None:
    """Pick n memos, spread over the prompt versions and over good/bad by the code checks,
    write them to eval/to_label.csv to read, and add empty rows to eval/human_labels.csv.
    The judge's own verdict is NOT shown, so your labels are blind to it."""
    judged = pd.read_csv(JUDGED)
    per_version = max(1, n // judged.prompt_version.nunique())
    picks = []
    for _, g in judged.groupby("prompt_version"):
        bad = g[g.code_label == "bad"].sample(frac=1, random_state=7)
        good = g[g.code_label == "good"].sample(frac=1, random_state=7)
        k_bad = min(len(bad), per_version // 3 + 1)  # make sure some bad memos are in the set
        picks.append(pd.concat([bad.head(k_bad), good.head(per_version - k_bad)]))
    sheet = pd.concat(picks).sample(frac=1, random_state=7)
    sheet[["memo_id", "application", "p_default", "band", "drivers", "recommendation", "memo"]].to_csv(TO_LABEL, index=False)

    existing = pd.read_csv(HUMAN, dtype=str) if HUMAN.exists() and HUMAN.stat().st_size > 0 else pd.DataFrame(columns=["id", "label", "comment"])
    new = pd.DataFrame({"id": [m for m in sheet.memo_id if m not in set(existing.id)], "label": "", "comment": ""})
    pd.concat([existing, new]).to_csv(HUMAN, index=False)
    print(f"Wrote {TO_LABEL.relative_to(ROOT)} ({len(sheet)} memos) and added {len(new)} empty rows to "
          f"{HUMAN.relative_to(ROOT)}.\nRead each memo against the rubric at the top of judge.py and write "
          f"label = good or bad, plus a short comment. Do not look at eval/judged.csv first.")


# ---------- 4. does the judge agree with me? ----------

def agreement() -> None:
    human = pd.read_csv(HUMAN, dtype=str).fillna("")
    human["label"] = human.label.str.strip().str.lower()
    human = human[human.label.isin(["good", "bad"])]
    judged = pd.read_csv(JUDGED, dtype={"judge_label": str, "llm_reason": str, "unsupported_numbers": str})
    judged[["judge_label", "llm_reason", "unsupported_numbers"]] = judged[["judge_label", "llm_reason", "unsupported_numbers"]].fillna("")
    m = human.merge(judged, left_on="id", right_on="memo_id")
    m = m[m.judge_label != ""]
    if len(m) == 0:
        sys.exit("No labelled memos found: fill label (good/bad) in eval/human_labels.csv first.")

    def kappa(a: pd.Series, b: pd.Series) -> float:
        po = (a == b).mean()
        pe = sum((a == c).mean() * (b == c).mean() for c in ("good", "bad"))
        return float("nan") if pe == 1 else (po - pe) / (1 - pe)

    print(f"Labelled memos: {len(m)} (human: {(m.label == 'good').sum()} good, {(m.label == 'bad').sum()} bad)\n")
    for name, col in (("LLM judge", "judge_label"), ("code checks only", "code_label")):
        agree = (m.label == m[col]).mean()
        print(f"{name:17s} agreement = {agree:.1%}, Cohen's kappa = {kappa(m.label, m[col]):.2f}")
    print("\nConfusion (rows = me, columns = LLM judge):")
    print(pd.crosstab(m.label, m.judge_label).to_string())

    dis = m[m.label != m.judge_label]
    print(f"\nDisagreements ({len(dis)}):")
    for _, r in dis.iterrows():
        print(f"- {r['id']}: me={r['label']} judge={r['judge_label']} | my comment: {r['comment']} | "
              f"judge: {r['llm_reason']} | words={r['words']} unsupported numbers: {r['unsupported_numbers'] or '-'}")
    m[["id", "prompt_version", "label", "judge_label", "code_label", "comment", "llm_reason", "words",
       "unsupported_numbers"]].to_csv(AGREEMENT, index=False)
    print(f"\nWrote {AGREEMENT.relative_to(ROOT)}.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["generate", "judge", "label-sheet", "agreement"])
    ap.add_argument("--limit", type=int, default=None, help="generate: only the first N valid cases")
    ap.add_argument("--versions", default=",".join(pipeline.PROMPTS), help="generate: comma-separated prompt versions")
    ap.add_argument("--n", type=int, default=24, help="label-sheet: how many memos to label")
    args = ap.parse_args()
    if args.command == "generate":
        generate(args.limit, args.versions.split(","))
    elif args.command == "judge":
        judge()
    elif args.command == "label-sheet":
        label_sheet(args.n)
    else:
        agreement()
