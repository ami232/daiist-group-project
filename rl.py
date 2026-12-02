"""RL layer: a Thompson-sampling bandit that picks how related works are ranked.

Arms (tabular.related(style=...)):
  style        by link probability only ("same hand / workshop")
  iconography  link probability + shared motifs
  serendipity  link probability + bonus for other schools / centuries

Reward: the curator's 👍 (1) or 👎 (0) on that request, joined from the app's own
logs (logbook). Unrated requests give no reward (they are not counted as 0).

Policy: Beta(1 + successes, 1 + failures) per arm, where the counts are the real
rated requests in the logs plus a small simulated warm-up prior
(assets/bandit_prior.json, from build/simulate_bandit.py, down-weighted so a
handful of real ratings can overturn it). The posterior is rebuilt from the
logs at most every REFRESH_S seconds, so the loop closes without a restart:
feedback -> logs -> posterior -> next request's arm.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ["style", "iconography", "serendipity"]
VERSION = "thompson-v1"
PRIOR_FILE = Path(__file__).resolve().parent / "assets" / "bandit_prior.json"
REFRESH_S = 30

_lock = threading.Lock()
_state = {"t": 0.0, "real": None}
_rng = np.random.default_rng()


def prior() -> dict:
    try:
        return json.loads(PRIOR_FILE.read_text())["pseudo_counts"]
    except (OSError, ValueError, KeyError):
        return {a: {"s": 0.0, "f": 0.0} for a in ARMS}


def real_counts(logs: pd.DataFrame) -> dict:
    counts = {a: {"s": 0, "f": 0, "shown": 0} for a in ARMS}
    if logs is None or logs.empty or "outputs" not in logs:
        return counts
    arms = logs["outputs"].map(lambda o: (o or {}).get("component_b", {}).get("style"))
    for arm, fb in zip(arms, logs["feedback"]):
        if arm not in counts:
            continue
        counts[arm]["shown"] += 1
        if pd.notna(fb):
            counts[arm]["s" if float(fb) > 0 else "f"] += 1
    return counts


def _posterior(real: dict) -> dict:
    p = prior()
    return {a: (1 + p[a]["s"] + real[a]["s"], 1 + p[a]["f"] + real[a]["f"]) for a in ARMS}


def _refresh() -> dict:
    now = time.time()
    with _lock:
        if _state["real"] is None or now - _state["t"] > REFRESH_S:
            try:
                import logbook
                _state["real"] = real_counts(logbook.load())
            except Exception:
                _state["real"] = _state["real"] or {a: {"s": 0, "f": 0, "shown": 0} for a in ARMS}
            _state["t"] = now
        return _state["real"]


def choose() -> str:
    post = _posterior(_refresh())
    draws = {a: _rng.beta(*post[a]) for a in ARMS}
    return max(draws, key=draws.get)


def policy_table(logs: pd.DataFrame) -> pd.DataFrame:
    real = real_counts(logs)
    with _lock:
        _state["real"], _state["t"] = {a: dict(v) for a, v in real.items()}, time.time()
    p, post = prior(), _posterior(real)
    rows = []
    for a in ARMS:
        al, be = post[a]
        rows.append({"style": a, "shown (real)": real[a]["shown"], "👍 real": real[a]["s"],
                     "👎 real": real[a]["f"], "simulated prior 👍/👎": f"{p[a]['s']:.1f}/{p[a]['f']:.1f}",
                     "posterior mean P(👍)": round(al / (al + be), 3),
                     "P(best) now": None})
    draws = np.stack([_rng.beta(*post[a], size=4000) for a in ARMS])
    best = np.bincount(draws.argmax(0), minlength=len(ARMS)) / draws.shape[1]
    for r, b in zip(rows, best):
        r["P(best) now"] = round(float(b), 3)
    return pd.DataFrame(rows)
