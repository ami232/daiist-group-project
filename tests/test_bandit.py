"""
The bonus bandit: it chooses the prompt of the requests the app serves, real thumbs move it,
and the evaluation never goes through it.

    uv run python tests/test_bandit.py          (or: uv run --with pytest pytest tests)
"""

import json
import os
import random
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("LOG_DIR", tempfile.mkdtemp(prefix="bidsense-test-logs-"))   # never the real logs or the database

import config  # noqa: E402
import pipeline  # noqa: E402
from bidsense import agent, bandit  # noqa: E402

A, B = bandit.ARMS            # extract-v3 (the default prompt) and extract-v4
NO_LOGS = pd.DataFrame()


def rated(arm: str, thumbs: list) -> pd.DataFrame:
    """Logged requests of one prompt, as logbook.load() returns them; pd.NA = not rated."""
    return pd.DataFrame({"id": [f"{arm}-{i}" for i in range(len(thumbs))], "versions": [{"prompt_version": arm}] * len(thumbs),
                         "feedback": pd.Series(thumbs, dtype=object)})


def with_warmup(arms: dict):
    """Point the bandit at a warm-up file of its own for one test."""
    path = Path(tempfile.mkdtemp(prefix="bidsense-test-bandit-")) / "bandit_warmup.json"
    path.write_text(json.dumps({"simulated": True, "arms": arms}), encoding="utf-8")
    bandit.WARMUP_FILE = path


def test_off_means_default_prompt():
    saved_flag, saved_file = config.BANDIT_ENABLED, bandit.WARMUP_FILE
    try:
        config.BANDIT_ENABLED = False
        with_warmup({A: {"n": 5, "reward": 0.0}, B: {"n": 5, "reward": 5.0}})
        assert all(bandit.choose(NO_LOGS, random.Random(seed)) == config.PROMPT_VERSION for seed in range(50))
    finally:
        config.BANDIT_ENABLED, bandit.WARMUP_FILE = saved_flag, saved_file


def test_policy_is_epsilon_greedy():
    saved_flag, saved_eps, saved_file = config.BANDIT_ENABLED, config.BANDIT_EPSILON, bandit.WARMUP_FILE
    try:
        config.BANDIT_ENABLED, config.BANDIT_EPSILON = True, 0.1
        with_warmup({A: {"n": 0, "reward": 0.0}, B: {"n": 4, "reward": 4.0}})
        assert bandit.choose(NO_LOGS, random.Random(1)) == A                      # a prompt never tried goes first
        with_warmup({A: {"n": 10, "reward": 8.0}, B: {"n": 10, "reward": 5.0}})
        rng = random.Random(0)
        picks = [bandit.choose(NO_LOGS, rng) for _ in range(2000)]
        assert 0.93 < picks.count(A) / len(picks) < 0.97                          # 90% greedy + half of the 10% that explore
    finally:
        config.BANDIT_ENABLED, config.BANDIT_EPSILON, bandit.WARMUP_FILE = saved_flag, saved_eps, saved_file


def test_real_thumbs_move_the_policy():
    """Simulated and real counts are kept apart in the table, and real thumbs change the greedy choice."""
    saved_flag, saved_eps, saved_file = config.BANDIT_ENABLED, config.BANDIT_EPSILON, bandit.WARMUP_FILE
    try:
        config.BANDIT_ENABLED, config.BANDIT_EPSILON = True, 0.0
        with_warmup({A: {"n": 10, "reward": 7.0}, B: {"n": 10, "reward": 6.0}})
        assert bandit.choose(NO_LOGS) == A
        logs = pd.concat([rated(A, [-1, -1, -1, pd.NA]), rated(B, [1, 1, None])], ignore_index=True)
        table = bandit.state(logs)
        assert table[A] == {"simulated_n": 10, "real_n": 3, "real_thumbs_up": 0.0, "mean_reward": round(7 / 13, 3)}
        assert table[B] == {"simulated_n": 10, "real_n": 2, "real_thumbs_up": 2.0, "mean_reward": round(8 / 12, 3)}
        assert bandit.choose(logs) == B                                           # unrated requests count for nothing
    finally:
        config.BANDIT_ENABLED, config.BANDIT_EPSILON, bandit.WARMUP_FILE = saved_flag, saved_eps, saved_file


def test_committed_warmup_leaves_room_for_real_feedback():
    """The warm-up in the repo is small and simulated, and the table starts with it."""
    warmup = json.loads((config.ROOT / "monitoring" / "bandit_warmup.json").read_text(encoding="utf-8"))
    assert warmup["simulated"] is True and warmup["rounds"] <= 20 and warmup["epsilon"] == config.BANDIT_EPSILON
    assert sum(row["n"] for row in warmup["arms"].values()) == warmup["rounds"]
    table = bandit.state(NO_LOGS)
    assert all(table[arm]["simulated_n"] == warmup["arms"][arm]["n"] and table[arm]["real_n"] == 0 for arm in bandit.ARMS)


def _spy_on_agent(seen: list):
    def extract(text, prompt_version=None, client=None, default_model_only=False):
        seen.append(prompt_version)
        raise agent.AgentError("stand-in for Gemini: this test makes no call")
    return extract


def test_evaluation_never_goes_through_the_bandit():
    """pipeline.run() without a prompt (what evaluate.py and main.py call) reads with the default prompt, bandit on or off."""
    saved_flag, saved_choose, saved_extract, seen = config.BANDIT_ENABLED, bandit.choose, agent.extract, []
    try:
        config.BANDIT_ENABLED = True
        bandit.choose = lambda *a, **k: B
        agent.extract = _spy_on_agent(seen)
        result = pipeline.run("Anuncio de licitación. Suministro de cable. Valor estimado sin IVA: 855 000,00 EUR.")
        assert seen == [config.PROMPT_VERSION] and result["versions"]["prompt_version"] == config.PROMPT_VERSION
    finally:
        config.BANDIT_ENABLED, bandit.choose, agent.extract = saved_flag, saved_choose, saved_extract


def test_served_requests_use_the_bandits_choice():
    """app.serve() asks the bandit, and the prompt it chose is in the logged record (that is what the bandit learns from)."""
    import app
    import logbook

    saved_choose, saved_extract, seen = bandit.choose, agent.extract, []
    try:
        bandit.choose = lambda *a, **k: B
        agent.extract = _spy_on_agent(seen)
        record = app.serve("Anuncio de licitación. Suministro de cable. Valor estimado sin IVA: 855 000,00 EUR.")
        assert seen == [B] and record["versions"]["prompt_version"] == B
        logs = logbook.load()
        assert logs[logs["id"] == record["id"]]["versions"].iloc[0]["prompt_version"] == B
    finally:
        bandit.choose, agent.extract = saved_choose, saved_extract


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed.")
