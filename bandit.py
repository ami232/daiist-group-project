"""
Reinforcement-learning bonus: an epsilon-greedy bandit that picks the STYLE of the
customer reply (standard, concise, empathetic) and learns from the App tab's 👍/👎.

The loop, as it runs in the app:

  1. choose()      a claim arrives in the App tab; the bandit picks a reply style: the style with
                   the best estimated 👍 rate, or with probability EPSILON a style
                   at random (exploration). The choice and the policy state at that
                   moment are logged with the request (field `rl`).
  2. pipeline.run  Component B decides and drafts its reply as always; then, unless the
                   style is `standard`, reply_styles.restyle() rewrites ONLY the reply
                   text in that style. The decision cannot depend on the style.
  3. 👍 / 👎        the agent rates the reply; logbook.log_feedback saves it.
  4. refresh()     the policy is rebuilt from the logs: simulated prior + every real
                   rating, reward 1 for 👍 and 0 for 👎 (the latest click per request).
  5. back to 1     the next request uses the updated estimates, so a style that
                   collects 👎 stops being the default.

Why rebuild from the logs instead of keeping the policy in memory or on disk: the
free Render service wipes its disk and memory on every sleep and redeploy, but the
Postgres logs survive. Rebuilding is also exact (a changed 👍→👎 is not counted twice)
and it is the proof that the learning comes from real logs.

Which part is simulated and which part is real:

  - SIMULATED: the prior, monitoring/bandit_warmup.json, written by
    `uv run python bandit_sim.py warmup`. It is worth at most PRIOR_WEIGHT ratings
    per style, so a handful of real ratings can overturn it.
  - REAL: everything else: the ratings the deployed app collects.

Commands:

  uv run python bandit.py status                  # the policy as the app sees it now
  uv run python bandit.py evidence [--export]     # real-log evidence -> eval/bandit_evidence.md
  uv run python bandit.py audit [--limit N]       # cases.csv under every style + Manu's judge -> eval/bandit_style_audit.csv
  uv run python bandit.py selftest                # the loop closes (offline: Gemini and Roboflow are stubbed)
"""

import argparse
import csv
import json
import math
import os
import random
import tempfile
import threading
from pathlib import Path

import numpy as np
import pandas as pd

import env
import logbook
import reply_styles

env.load_env()  # so RL_EPSILON in .env is seen; app.py imports this module before it loads .env itself

ROOT = Path(__file__).resolve().parent
WARMUP_FILE = ROOT / "monitoring" / "bandit_warmup.json"
EVIDENCE_FILE = ROOT / "eval" / "bandit_evidence.md"
AUDIT_FILE = ROOT / "eval" / "bandit_style_audit.csv"

POLICY_VERSION = "eps-greedy-v1"
STYLES = list(reply_styles.VARIANTS)
COLORS = dict(zip(STYLES, ["#4C78A8", "#F58518", "#E45756"]))  # fixed per style in the Monitoring charts
LEGEND = " · ".join(f"{c} = {s}" for s, c in zip(STYLES, ["blue", "orange", "red"]))  # Gradio 6 draws no legend here
# Exploration rate, justified in REPORT.md with bandit_sim.py compare. RL_EPSILON overrides it.
EPSILON = float(os.environ.get("RL_EPSILON") or 0.2)
# The simulated prior counts as at most this many ratings per style (see REPORT.md).
PRIOR_WEIGHT = 10


def reward(feedback: int) -> int:
    """👍 (+1) -> 1, 👎 (-1) -> 0. A request nobody rates gives no reward at all, not 0."""
    return 1 if int(feedback) > 0 else 0


# --- The policy ----------------------------------------------------------------

class Policy:
    """Per style: a simulated prior (mean, weight) plus real counts.

    estimate = (weight * prior_mean + real 👍) / (weight + real ratings)

    i.e. the prior behaves like `weight` ratings already seen, and every real rating
    moves the estimate (a Beta-Bernoulli posterior mean, updated by sample averages).
    """

    def __init__(self, prior: dict | None = None):
        prior = prior or {}
        self.prior = {
            s: {"mean": float(prior.get(s, {}).get("mean", 0.5)), "weight": float(prior.get(s, {}).get("weight", 0.0))}
            for s in STYLES
        }
        self.shown = dict.fromkeys(STYLES, 0)   # real requests that got this style
        self.rated = dict.fromkeys(STYLES, 0)   # real ratings of this style
        self.ups = dict.fromkeys(STYLES, 0)     # real 👍 of this style

    def estimate(self, style: str) -> float:
        weight, n = self.prior[style]["weight"], self.rated[style]
        if weight + n == 0:
            return 0.5
        return (weight * self.prior[style]["mean"] + self.ups[style]) / (weight + n)

    def estimates(self) -> dict[str, float]:
        return {s: self.estimate(s) for s in STYLES}

    def greedy(self) -> str:
        """The style with the best estimate; ties go to the first one listed in reply_styles."""
        return max(STYLES, key=lambda s: (round(self.estimate(s), 9), -STYLES.index(s)))

    def choose(self, rng: random.Random, epsilon: float = EPSILON) -> dict:
        """Epsilon-greedy. Returns what is logged with the request in `rl`."""
        greedy = self.greedy()
        explore = rng.random() < epsilon
        style = rng.choice(STYLES) if explore else greedy
        return {
            "policy": POLICY_VERSION,
            "style": style,
            "explore": explore,
            "greedy": greedy,
            "epsilon": epsilon,
            "estimates": {s: round(v, 4) for s, v in self.estimates().items()},
            "real_ratings": dict(self.rated),
            "prior_weight": PRIOR_WEIGHT,
        }

    def update(self, style: str, r: int) -> None:
        self.rated[style] += 1
        self.ups[style] += int(r)


def load_prior(path: Path = WARMUP_FILE) -> dict:
    """The simulated warm-up, capped at PRIOR_WEIGHT ratings per style. Empty if there is none."""
    if not path.is_file():
        return {}
    styles = json.loads(path.read_text(encoding="utf-8")).get("styles", {})
    return {
        s: {"mean": v["mean"], "weight": min(PRIOR_WEIGHT, v.get("sim_ratings", PRIOR_WEIGHT))}
        for s, v in styles.items() if s in STYLES
    }


# --- Rebuilding the policy from the logs ---------------------------------------

def _counts(record: dict) -> bool:
    """Does this logged request count for the bandit? Only styles still in use, at their current prompt version."""
    rl = record.get("rl")
    if not isinstance(rl, dict) or rl.get("style") not in STYLES:
        return False
    return (record.get("versions") or {}).get("reply_style") == reply_styles.version(rl["style"])


def replay(requests: list[dict], feedback: list[dict], prior: dict | None = None) -> dict:
    """Rebuild the policy from logged requests and feedback, in the order the rewards arrived.

    Returns the policy plus what the Monitoring tab and the evidence need: the logged
    requests by id, the rewards in order, and the estimates after each reward.
    """
    policy = Policy(load_prior() if prior is None else prior)
    by_id = {}
    for record in requests:
        if _counts(record):
            by_id.setdefault(record["id"], record)
    for record in by_id.values():
        policy.shown[record["rl"]["style"]] += 1

    latest = {}
    for row in sorted(feedback, key=lambda f: str(f.get("timestamp", ""))):
        if row.get("id") in by_id and row.get("feedback") in (1, -1):
            latest[row["id"]] = row
    events = sorted(latest.values(), key=lambda f: str(f["timestamp"]))

    history = [{"rating": 0, "time": None, "style": s, "estimate": round(v, 4)} for s, v in policy.estimates().items()]
    greedy_path = [policy.greedy()]
    rewards = []
    for i, row in enumerate(events, 1):
        request = by_id[row["id"]]
        style = request["rl"]["style"]
        r = reward(row["feedback"])
        policy.update(style, r)
        greedy_path.append(policy.greedy())
        rewards.append({
            "rating": i, "id": row["id"], "style": style, "reward": r, "explore": bool(request["rl"].get("explore")),
            "requested": request["timestamp"], "rated": row["timestamp"], "greedy_after": greedy_path[-1],
        })
        history += [{"rating": i, "time": row["timestamp"], "style": s, "estimate": round(v, 4)}
                    for s, v in policy.estimates().items()]
    switches = [(a, b) for a, b in zip(greedy_path, greedy_path[1:]) if a != b]
    return {
        "policy": policy, "requests": by_id, "rewards": pd.DataFrame(rewards),
        "history": pd.DataFrame(history), "switches": switches, "start_greedy": greedy_path[0],
    }


def _read_logs(export_only: bool = False) -> tuple[list[dict], list[dict]]:
    """Requests and feedback from wherever logbook reads (or only logs/*-export.jsonl, the online app's logs)."""
    if not export_only:
        return logbook._read("requests"), logbook._read("feedback")
    rows = {}
    for table in ("requests", "feedback"):
        path = logbook.LOG_DIR / f"{table}-export.jsonl"
        if not path.is_file():
            raise SystemExit(f"{path} is missing. Run `uv run python main.py export-logs` first (SETUP.md, \"Logs\").")
        rows[table] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows["requests"], rows["feedback"]


# --- The live policy, used by app.py -------------------------------------------

_lock = threading.Lock()
_rng = random.Random()
_state: dict = {}


def refresh() -> dict:
    """Rebuild the live policy from the logs. If the logs cannot be read, keep the last policy."""
    try:
        state = replay(*_read_logs())
    except Exception as error:  # noqa: BLE001 - a logs hiccup must never stop the app from answering
        print(f"bandit: could not rebuild the policy from the logs ({type(error).__name__}: {error})")
        state = _state or replay([], [])
    with _lock:
        _state.clear()
        _state.update(state)
    return state


def choose(epsilon: float | None = None) -> dict:
    """Pick the style for one live request. Logged by app.serve() in the record's `rl` field."""
    if not _state:
        refresh()
    with _lock:
        choice = _state["policy"].choose(_rng, EPSILON if epsilon is None else epsilon)
        _state["policy"].shown[choice["style"]] += 1
    return choice


def after_feedback(request_id: str, value: int) -> str:
    """Update the policy after a 👍/👎 and say, in one line, what changed (shown in the App tab)."""
    before = _state["policy"].greedy() if _state else None
    state = refresh()
    record = state["requests"].get(request_id)
    if record is None:
        return "Thanks for the feedback. (This request was not handled by the reply-style bandit.)"
    style, policy = record["rl"]["style"], state["policy"]
    line = (f"Reward {reward(value)} for the **{style}** style → its estimated 👍 rate is now "
            f"**{policy.estimate(style):.2f}**. Default style for the next request: **{policy.greedy()}**")
    if before and before != policy.greedy():
        line += f" (changed from {before})"
    return line + "."


def describe(choice: dict) -> str:
    """One line for the App tab: which style the bandit picked and why."""
    style, estimates = choice["style"], choice["estimates"]
    if choice["explore"]:
        why = f"exploring: a random style, which happens on {choice['epsilon']:.0%} of requests"
    else:
        why = f"the current best estimate, {estimates[style]:.2f} 👍 rate"
    ranking = " · ".join(f"{s} {v:.2f}" for s, v in sorted(estimates.items(), key=lambda kv: -kv[1]))
    return f"🎯 Reply style **{style}**, chosen by the bandit ({why}). Estimates: {ranking}."


# --- Monitoring tab ------------------------------------------------------------

def policy_table(state: dict) -> pd.DataFrame:
    policy = state["policy"]
    rows = []
    for s in STYLES:
        rated = policy.rated[s]
        rows.append({
            "style": s,
            "prompt": reply_styles.version(s),
            "prior 👍 rate (sim)": round(policy.prior[s]["mean"], 2),
            "prior weight (sim)": int(policy.prior[s]["weight"]),
            "shown (real)": policy.shown[s],
            "rated (real)": rated,
            "👍 rate (real)": round(policy.ups[s] / rated, 2) if rated else None,
            "estimate now": round(policy.estimate(s), 3),
            "default": "✅" if s == policy.greedy() else "",
        })
    return pd.DataFrame(rows)


def traffic(state: dict, window: int = 10) -> pd.DataFrame:
    """Share of each style over the last `window` requests, by request number: the behaviour that changes."""
    records = sorted(state["requests"].values(), key=lambda r: str(r["timestamp"]))
    if not records:
        # Never send an empty frame: Gradio fixes a plot's axis types and colour series from the
        # first data it gets on page load, so an empty frame would break the chart for good.
        # One empty (NaN) point per style keeps both right and draws nothing.
        return pd.DataFrame({"request": 0, "style": STYLES, "share": float("nan")})
    shown = pd.DataFrame([{s: float(r["rl"]["style"] == s) for s in STYLES} for r in records])
    share = shown.rolling(window, min_periods=1).mean()
    share.index = np.arange(1, len(share) + 1)
    return share.reset_index(names="request").melt("request", var_name="style", value_name="share")


def status(state: dict) -> str:
    policy, rewards = state["policy"], state["rewards"]
    n_requests, n_rated = len(state["requests"]), len(rewards)
    k = len(STYLES)
    lines = [
        f"### 🎯 Reply-style bandit: default style now **{policy.greedy()}** "
        f"(estimated 👍 rate {policy.estimate(policy.greedy()):.2f})",
        f"- Policy `{POLICY_VERSION}`: ε-greedy with ε = {EPSILON}, so about "
        f"{EPSILON * (k - 1) / k:.0%} of requests get a style other than the default.",
        f"- **Real** feedback: {n_rated} ratings on {n_requests} requests "
        f"({(n_rated / n_requests if n_requests else 0):.0%} rated). Reward: 👍 = 1, 👎 = 0.",
        f"- **Simulated** prior (`bandit_sim.py warmup`): worth up to {PRIOR_WEIGHT} ratings per style; "
        f"it alone would pick **{state['start_greedy']}**." if WARMUP_FILE.is_file()
        else "- ⚠️ No simulated prior (monitoring/bandit_warmup.json): every style starts at 0.5.",
    ]
    if state["switches"]:
        moves = ", ".join(f"{a} → {b}" for a, b in state["switches"])
        lines.append(f"- Real feedback changed the default style {len(state['switches'])} time(s): {moves}.")
    else:
        lines.append("- Real feedback has not changed the default style yet.")
    return "\n".join(lines)


def monitoring_views() -> tuple:
    """Everything the Monitoring tab's RL panel shows, rebuilt from the logs."""
    state = refresh()
    history = state["history"].drop(columns="time")
    return status(state), policy_table(state), history, traffic(state)


# --- Evidence for REPORT.md ----------------------------------------------------

def _wilson(ups: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = ups / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def evidence(export_only: bool) -> str:
    requests, feedback = _read_logs(export_only)
    state = replay(requests, feedback)
    sim_only = replay([], [])["policy"]
    policy, rewards, by_id = state["policy"], state["rewards"], state["requests"]
    source = "logs/*-export.jsonl (the online app's Postgres logs)" if export_only else f"{logbook.database_url() and 'the Postgres database' or logbook.LOG_DIR}"

    out = [f"# Reply-style bandit: evidence from the logs\n", f"Source: {source}. Policy `{POLICY_VERSION}`, ε = {EPSILON}, prior weight {PRIOR_WEIGHT}.\n"]
    out.append("## Per style\n")
    out.append("| style | prior 👍 (sim) | shown (real) | rated (real) | 👍 (real) | real 👍 rate [95% CI] | estimate: sim only | estimate: sim + real | rated share |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for s in STYLES:
        n, ups, shown = policy.rated[s], policy.ups[s], policy.shown[s]
        lo, hi = _wilson(ups, n)
        rate = f"{ups / n:.2f} [{lo:.2f}, {hi:.2f}]" if n else "-"
        out.append(f"| {s} | {policy.prior[s]['mean']:.2f} | {shown} | {n} | {ups} | {rate} | "
                   f"{sim_only.estimate(s):.3f} | {policy.estimate(s):.3f} | {(n / shown if shown else 0):.0%} |")

    out.append("\n## What each style costs (real requests)\n")
    out.append("| style | requests | mean tokens | mean cost (€) | median latency (s) | rewrites failed (fell back to standard) |")
    out.append("|---|---|---|---|---|---|")
    records = list(by_id.values())
    for s in STYLES:
        mine = [r for r in records if r["rl"]["style"] == s]
        failed = sum(r["rl"].get("chosen_style") == s for r in records)
        if mine:
            out.append(f"| {s} | {len(mine)} | {np.mean([r.get('tokens', 0) for r in mine]):.0f} | "
                       f"{np.mean([r.get('cost_eur', 0) for r in mine]):.5f} | {np.median([r.get('latency_s', 0) for r in mine]):.1f} | {failed} |")
        else:
            out.append(f"| {s} | 0 | - | - | - | {failed} |")

    out.append("\n## The loop\n")
    out.append(f"- Default style from the simulated prior alone: **{state['start_greedy']}**; after the real feedback: **{policy.greedy()}**.")
    out.append(f"- Changes of the default style caused by real feedback: {len(state['switches'])}"
               + (f" ({', '.join(f'{a} → {b}' for a, b in state['switches'])})." if state["switches"] else "."))
    n_req = len(by_id)
    explored = sum(bool(r["rl"].get("explore")) for r in by_id.values())
    off_default = sum(r["rl"]["style"] != r["rl"]["greedy"] for r in by_id.values())
    out.append(f"- Real requests: {n_req}; exploration steps: {explored} ({explored / n_req if n_req else 0:.0%}); "
               f"served a style other than the default at the time: {off_default} ({off_default / n_req if n_req else 0:.0%}).")
    if not rewards.empty:
        delay = (pd.to_datetime(rewards["rated"], utc=True, format="ISO8601")
                 - pd.to_datetime(rewards["requested"], utc=True, format="ISO8601")).dt.total_seconds()
        out.append(f"- Reward delay (request → click): median {delay.median():.0f} s, 90th percentile {delay.quantile(0.9):.0f} s, "
                   f"max {delay.max():.0f} s. Requests never rated: {n_req - len(rewards)} ({1 - len(rewards) / n_req:.0%}).")
        explore_rate = rewards.loc[rewards["explore"], "reward"].mean() if rewards["explore"].any() else float("nan")
        exploit_rate = rewards.loc[~rewards["explore"], "reward"].mean() if (~rewards["explore"]).any() else float("nan")
        out.append(f"- 👍 rate on exploration requests: {explore_rate:.2f}; on default-style requests: {exploit_rate:.2f} "
                   "(the observed cost of exploring).")
    text = "\n".join(out) + "\n"
    EVIDENCE_FILE.parent.mkdir(exist_ok=True)
    EVIDENCE_FILE.write_text(text, encoding="utf-8")
    if not rewards.empty:
        rewards.to_csv(EVIDENCE_FILE.with_suffix(".csv"), index=False)
    return text


def decision_of(result: dict) -> str:
    """The decision in a pipeline result: Component B's `decision`, else Component A's `label` (placeholder)."""
    for component in ("component_b", "component_a"):
        output = result["outputs"].get(component) or {}
        for key in ("decision", "label"):
            if key in output:
                return str(output[key])
    return ""


def audit(limit: int | None) -> pd.DataFrame:
    """Run eval/cases.csv under every style and grade every reply with Manu's LLM judge (judge.py).

    Checks the two things a style must never do: change the decision (it cannot, by
    construction: compared here anyway) and break the reply rules (contradict the
    decision, invent promises, drop the tone, leak personal data): the judge's criteria.
    Cost: per case, 2 restyle calls + 3 judge calls; B's decision call is cached.
    """
    import judge
    import pipeline

    with (ROOT / "eval" / "cases.csv").open(newline="", encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if (r.get("input") or "").strip()][:limit]
    rows = []
    for i, case in enumerate(cases, 1):
        print(f"  {i}/{len(cases)}", end="\r", flush=True)
        _, claim = pipeline.parse_input(case["input"])
        for s in STYLES:
            result = pipeline.run(case["input"], style=s)
            b = result["outputs"]["component_b"]
            row = {"id": case["id"], "kind": case["kind"], "style": s, "served": b.get("style"),
                   "decision": decision_of(result), "reply": b["reply"],
                   "tokens": result["tokens"], "cost_eur": result["cost_eur"]}
            try:
                grade = judge.grade(result["outputs"]["component_a"], claim, b)
                row |= {c: grade[c] for c in judge.CRITERIA} | {"verdict": grade["verdict"], "comment": grade["comment"]}
            except Exception as error:  # noqa: BLE001 - one failed judge call should not lose the rest
                row |= {"verdict": None, "comment": f"judge failed: {error}"}
            rows.append(row)
    table = pd.DataFrame(rows)
    same = table.groupby("id")["decision"].nunique().eq(1)
    table["same_decision_all_styles"] = table["id"].map(same)
    table.to_csv(AUDIT_FILE, index=False)
    return table


def audit_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per style: share of cases meeting each judge criterion, and the share judged good overall."""
    import judge

    graded = table[table["verdict"].notna()]
    cols = [c for c in judge.CRITERIA if c in graded] + ["verdict"]
    summary = graded.assign(verdict=graded["verdict"].eq("good")).groupby("style", sort=False)[cols].mean().round(2)
    summary.insert(0, "cases", graded.groupby("style", sort=False).size())
    summary["mean cost (€)"] = table.groupby("style", sort=False)["cost_eur"].mean().round(5)
    return summary.reindex(STYLES)


# --- Self-test: the loop closes --------------------------------------------------

def selftest() -> None:
    """Drive the real app.serve() and feedback path on throwaway logs and check that the loop closes."""
    tmp = tempfile.mkdtemp(prefix="bandit-selftest-")
    os.environ["LOG_DIR"] = tmp
    logbook.LOG_DIR = Path(tmp)
    _stub_apis()
    import app
    import pipeline

    def ok(message):
        print(f"PASS  {message}")

    # 1. The style changes the wording, never the decision; no style = B's own reply, no extra call.
    text = "The box arrived crushed and the mug inside is broken."
    results = {s: pipeline.run(text, style=s) for s in STYLES}
    assert len({decision_of(r) for r in results.values()}) == 1, "the decision changed with the style"
    assert len({r["review"] for r in results.values()}) == 1, "the review rule changed with the style"
    replies = {r["outputs"]["component_b"]["reply"] for r in results.values()}
    assert len(replies) == len(STYLES), "two styles gave the same reply"
    plain = pipeline.run(text)
    assert plain["versions"]["reply_style"] == reply_styles.version(reply_styles.DEFAULT)
    assert "reply_standard" not in plain["outputs"]["component_b"] and plain["tokens"] == _STUB_TOKENS
    ok("same decision and review under every style, different wording; no style = B's reply, no extra call")

    # 2. A failed rewrite serves B's reply and the reward goes to `standard`, the style actually shown.
    _STUB["fail_restyle"] = True
    global EPSILON
    saved, EPSILON = EPSILON, 1.0
    try:
        for _ in range(50):
            fallback = app.serve(text, use_bandit=True)
            if fallback["rl"].get("fallback"):
                break
    finally:
        EPSILON, _STUB["fail_restyle"] = saved, False
    assert fallback["rl"]["style"] == "standard" and fallback["rl"]["chosen_style"] != "standard"
    assert fallback["outputs"]["component_b"]["reply"] == _STUB_REPLY
    ok(f"a failed rewrite to '{fallback['rl']['chosen_style']}' serves B's reply and is credited to 'standard'")

    # 3. Every App-tab request logs the choice and the policy state; check.py's path (no bandit) logs none.
    assert "rl" not in app.serve(text)
    record = app.serve(text, use_bandit=True)
    assert not logbook.validate(record) and record["rl"]["style"] in STYLES
    assert record["versions"]["reply_style"] == reply_styles.version(record["rl"]["style"])
    ok(f"app.serve(use_bandit=True) logs `rl` and versions.reply_style ({record['rl']['style']}); check.py's serve() is untouched")

    # 4. 👎 on the default style until real feedback changes it; the app then serves the new style.
    start = refresh()["policy"].greedy()
    clicks = 0
    while refresh()["policy"].greedy() == start:
        record = _serve_style(app, text, start)
        logbook.log_feedback(record["id"], -1)
        print("      " + after_feedback(record["id"], -1).replace("**", ""))
        clicks += 1
        assert clicks <= 3 * PRIOR_WEIGHT, "the policy never moved"
    new = refresh()["policy"].greedy()
    served = _serve_style(app, text, None)
    assert served["rl"]["style"] == new
    ok(f"{clicks} real 👎 on '{start}' changed the default to '{new}', and the next request is served in '{new}'")

    # 5. The latest click wins, as in logbook: changing 👎 to 👍 is not counted twice.
    before = refresh()["policy"]
    rated_before, ups_before = sum(before.rated.values()), sum(before.ups.values())
    logbook.log_feedback(record["id"], +1)
    after = refresh()["policy"]
    assert sum(after.rated.values()) == rated_before and sum(after.ups.values()) == ups_before + 1
    ok("a changed rating replaces the old one instead of adding to it")

    # 6. A restart (empty memory) rebuilds exactly the same policy from the logs.
    _state.clear()
    assert refresh()["policy"].estimates() == after.estimates()
    ok("after a restart the policy is rebuilt from the logs, identical")
    print(f"\nAll bandit self-tests passed (throwaway logs in {tmp}).")


def _serve_style(app, text: str, style: str | None) -> dict:
    """app.serve() with exploration switched off, so the default style is served (style=None) or retried until `style`."""
    global EPSILON
    saved, EPSILON = EPSILON, 0.0
    try:
        for _ in range(50):
            record = app.serve(text, use_bandit=True)
            if style is None or record["rl"]["style"] == style:
                return record
        raise AssertionError(f"could not serve style {style}")
    finally:
        EPSILON = saved


_STUB = {"fail_restyle": False}
_STUB_REPLY = "Your claim has been approved and a replacement or refund will follow. Thank you for letting us know."
_STUB_TOKENS = 300


def _stub_apis() -> None:
    """Self-test only: replace the Gemini call with a deterministic fake, so it runs without keys or quota.

    Text-only inputs never reach Roboflow (no photo), so component A needs no stub.
    """
    import gemini

    def fake(models, system, prompt, schema, **kwargs):
        props = schema["properties"]
        if "verdict" in props:  # Manu's judge (used by `audit`)
            answer = {k: True for k in props if k not in ("verdict", "comment")} | {"verdict": "good", "comment": "ok"}
            tokens = 400
        elif "decision" in props:  # component B
            answer = {"in_scope": True, "decision": "escalate", "reason": "No photo.", "reply": _STUB_REPLY}
            tokens = _STUB_TOKENS
        else:  # the restyle call
            if _STUB["fail_restyle"]:
                raise gemini.GeminiError("stubbed failure")
            style = prompt.split("Style: ", 1)[1].split(":", 1)[0]
            answer, tokens = {"reply": f"[{style}] {_STUB_REPLY}"}, 120
        return {"answer": answer, "model": "stub", "input_tokens": tokens, "output_tokens": 0,
                "tokens": tokens, "cost_eur": 0.0001, "latency_s": 0.0, "cached": False}

    gemini.generate_json = fake


def _cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["status", "evidence", "audit", "selftest"])
    parser.add_argument("--export", action="store_true", help="evidence: read only logs/*-export.jsonl (the online app's logs)")
    parser.add_argument("--limit", type=int, help="audit: only the first N cases")
    args = parser.parse_args()
    if args.command == "status":
        state = refresh()
        print(status(state).replace("**", ""))
        print(policy_table(state).to_string(index=False))
    elif args.command == "evidence":
        print(evidence(args.export))
        print(f"Wrote {EVIDENCE_FILE.relative_to(ROOT)}.")
    elif args.command == "audit":
        table = audit(args.limit)
        same = table.groupby("id")["same_decision_all_styles"].first()
        print(f"Same decision under all {len(STYLES)} styles: {int(same.sum())}/{len(same)} cases.")
        print(audit_summary(table).to_string())
        print(f"Wrote {AUDIT_FILE.relative_to(ROOT)}.")
    else:
        selftest()


if __name__ == "__main__":
    # Run the CLI on the importable `bandit` module, the same one app.py uses (not a second copy as __main__).
    import bandit as _bandit

    _bandit._cli()
