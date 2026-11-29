"""
Reinforcement-learning bonus: an epsilon-greedy bandit over reply styles.

What it learns. Each time the App tab drafts a customer reply, the bandit picks
one of three reply styles (decision.STYLES: formal, concise, empathetic) and
component B writes the reply in that style. The agent's 👍/👎 on the request is
the reward. The bandit only ever picks the *style*; the decision (approve /
deny / escalate) and the review rule are untouched, so a style that people
"like" can never buy itself more approvals.

The loop:
    feedback in the app (logbook.log_feedback)
      -> reward (👍 = 1, 👎 = 0, arrives when the agent clicks; unrated = no reward)
      -> policy update (the arm estimates are rebuilt from the logs, at most every
         REFRESH_SECONDS, so it works on Render where the disk is wiped: the logs
         live in Postgres)
      -> behaviour (the arm with the best estimate is chosen 1 - EPSILON of the time).

Warm-up. Real traffic is tiny, so the estimates start from a simulated warm-up
(`uv run python bandit.py simulate`, written to monitoring/bandit_warmup.json and
committed). The warm-up is down-weighted to at most WARMUP_WEIGHT pseudo-requests
per arm, so a few dozen real ratings can overturn it. The Monitoring tab and the
log of every request show which part is simulated (`n_sim`) and which is real
(`n_real`).

PROPOSED values (EPSILON, WARMUP_WEIGHT, the simulator's like-rates): the team
decides and justifies them in REPORT.md, "Bonus: reinforcement learning".

Commands:
    uv run python bandit.py simulate [steps]   # (default 1000) simulated warm-up -> monitoring/bandit_warmup.json
    uv run python bandit.py status             # current policy from warm-up + real logs
"""

import json
import os
import random
import sys
import threading
import time
from pathlib import Path

import pandas as pd

import decision

ROOT = Path(__file__).resolve().parent
WARMUP_FILE = ROOT / "monitoring" / "bandit_warmup.json"

ARMS = list(decision.STYLES)
EPSILON = 0.2          # PROPOSED: share of requests that explore a random style
WARMUP_WEIGHT = 10     # PROPOSED: the simulated warm-up counts as at most this many requests per arm
REFRESH_SECONDS = 30   # how often the policy is rebuilt from the logs

# The simulator's assumed share of 👍 per style. An ASSUMPTION, not data: it only
# decides where the policy starts; real feedback then moves it.
SIMULATED_LIKE_RATE = {"formal": 0.55, "concise": 0.60, "empathetic": 0.70}

_lock = threading.Lock()
_cache: dict = {"at": 0.0, "policy": None}


def enabled() -> bool:
    """On unless BANDIT_ENABLED=0. The evaluation and the drift demo never use it."""
    return os.environ.get("BANDIT_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}


# --- The policy ----------------------------------------------------------------

def load_warmup() -> dict[str, dict]:
    """{arm: {"n": pseudo-requests, "likes": pseudo-likes}} from the committed warm-up, down-weighted."""
    if not WARMUP_FILE.is_file():
        return {arm: {"n": 0.0, "likes": 0.0} for arm in ARMS}
    raw = json.loads(WARMUP_FILE.read_text(encoding="utf-8"))["arms"]
    out = {}
    for arm in ARMS:
        n, likes = float(raw.get(arm, {}).get("n", 0)), float(raw.get(arm, {}).get("likes", 0))
        scale = min(1.0, WARMUP_WEIGHT / n) if n else 0.0
        out[arm] = {"n": n * scale, "likes": likes * scale}
    return out


def real_feedback(logs: pd.DataFrame) -> pd.DataFrame:
    """One row per rated request that the bandit chose a style for: columns arm, reward, timestamp."""
    if logs is None or logs.empty or "bandit" not in logs.columns:
        return pd.DataFrame(columns=["arm", "reward", "timestamp"])
    arms = logs["bandit"].map(lambda b: b.get("arm") if isinstance(b, dict) else None)
    rated = logs.assign(arm=arms).dropna(subset=["arm", "feedback"])
    rated = rated[rated["arm"].isin(ARMS)]
    return pd.DataFrame({
        "arm": rated["arm"],
        "reward": (rated["feedback"].astype(float) > 0).astype(float),
        "timestamp": rated["timestamp"],
    })


def build_policy(logs: pd.DataFrame | None) -> dict[str, dict]:
    """Arm estimates = (simulated likes + real likes) / (simulated n + real n)."""
    warm = load_warmup()
    real = real_feedback(logs)
    policy = {}
    for arm in ARMS:
        r = real[real["arm"] == arm]["reward"]
        n_sim, n_real = warm[arm]["n"], float(len(r))
        likes = warm[arm]["likes"] + float(r.sum())
        n = n_sim + n_real
        policy[arm] = {
            "n_sim": round(n_sim, 1),
            "n_real": int(n_real),
            "real_like_rate": round(float(r.mean()), 3) if len(r) else None,
            "estimate": round(likes / n, 3) if n else 0.5,
        }
    return policy


def current_policy(load_logs=None) -> dict[str, dict]:
    """The policy, rebuilt from the logs at most every REFRESH_SECONDS."""
    with _lock:
        if _cache["policy"] is None or time.time() - _cache["at"] > REFRESH_SECONDS:
            logs = None
            if load_logs is not None:
                try:
                    logs = load_logs()
                except Exception:  # noqa: BLE001 - no logs means warm-up only, never a failed request
                    logs = None
            _cache.update(at=time.time(), policy=build_policy(logs))
        return _cache["policy"]


def invalidate() -> None:
    """Force a rebuild at the next request (called after every 👍/👎, so the loop closes at once)."""
    with _lock:
        _cache["at"] = 0.0


def choose(policy: dict[str, dict], rng: random.Random | None = None) -> dict:
    """Epsilon-greedy. Returns what is logged with the request: arm, explored, the estimates used."""
    rng = rng or random
    explored = rng.random() < EPSILON
    if explored:
        arm = rng.choice(ARMS)
    else:
        best = max(p["estimate"] for p in policy.values())
        arm = rng.choice([a for a, p in policy.items() if p["estimate"] == best])  # ties: random
    return {
        "arm": arm,
        "explored": explored,
        "epsilon": EPSILON,
        "estimates": {a: p["estimate"] for a, p in policy.items()},
    }


def table(logs: pd.DataFrame, recent: int = 50) -> pd.DataFrame:
    """For the Monitoring tab: per style, simulated vs real counts, estimates, and how often it was chosen lately."""
    policy = build_policy(logs)
    chosen = pd.Series(dtype=object)
    if logs is not None and not logs.empty and "bandit" in logs.columns:
        chosen = logs["bandit"].tail(recent).map(lambda b: b.get("arm") if isinstance(b, dict) else None).dropna()
    best = max(policy, key=lambda a: policy[a]["estimate"])
    rows = []
    for arm, p in policy.items():
        rows.append({
            "style": arm + (" (greedy choice)" if arm == best else ""),
            "estimate (👍 rate)": p["estimate"],
            "simulated n": p["n_sim"],
            "real ratings": p["n_real"],
            "real 👍 rate": "-" if p["real_like_rate"] is None else p["real_like_rate"],
            f"share of last {len(chosen)} requests": f"{(chosen == arm).mean():.0%}" if len(chosen) else "-",
        })
    return pd.DataFrame(rows)


# --- Simulated warm-up ---------------------------------------------------------

def simulate(steps: int = 1000, seed: int = 11) -> dict:
    """Run the same epsilon-greedy policy against simulated users; return counts and the regret curve."""
    rng = random.Random(seed)
    counts = {arm: {"n": 0, "likes": 0} for arm in ARMS}
    best_rate = max(SIMULATED_LIKE_RATE.values())
    regret, curve = 0.0, []
    for t in range(1, steps + 1):
        policy = {a: {"estimate": (c["likes"] / c["n"]) if c["n"] else 0.5} for a, c in counts.items()}
        arm = choose(policy, rng)["arm"]
        like = rng.random() < SIMULATED_LIKE_RATE[arm]
        counts[arm]["n"] += 1
        counts[arm]["likes"] += int(like)
        regret += best_rate - SIMULATED_LIKE_RATE[arm]
        if t % 25 == 0:
            curve.append({"step": t, "cumulative_regret": round(regret, 2),
                          "share_best_arm": round(counts[max(SIMULATED_LIKE_RATE, key=SIMULATED_LIKE_RATE.get)]["n"] / t, 3)})
    return {
        "simulated": True,
        "steps": steps,
        "seed": seed,
        "epsilon": EPSILON,
        "assumed_like_rate": SIMULATED_LIKE_RATE,
        "arms": counts,
        "curve": curve,
    }


def main() -> int:
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    if command == "simulate":
        steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
        result = simulate(steps)
        WARMUP_FILE.parent.mkdir(exist_ok=True)
        WARMUP_FILE.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"Simulated {steps} requests (epsilon {EPSILON}, seed {result['seed']}).")
        for arm, c in result["arms"].items():
            print(f"  {arm:<11} chosen {c['n']:>4}  likes {c['likes']:>4}  ({c['likes'] / max(c['n'], 1):.0%})")
        print(f"  cumulative regret {result['curve'][-1]['cumulative_regret']} "
              f"(expected likes lost to exploring and to early mistakes)")
        print(f"Wrote {WARMUP_FILE.relative_to(ROOT)}. Commit it; the app counts it as at most "
              f"{WARMUP_WEIGHT} requests per style.")
        return 0
    if command == "status":
        import env
        import logbook

        env.load_env()
        logbook.start()
        print(table(logbook.load()).to_string(index=False))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
