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


def test_committed_warmup_is_the_expected_counts():
    """The warm-up in the repo: 10 simulated ratings per prompt, thumbs up = 10 x the prompt's measured share of
    notices with all key fields right. No random draw, and small enough for one real rating to change the choice."""
    warmup = json.loads((config.ROOT / "monitoring" / "bandit_warmup.json").read_text(encoding="utf-8"))
    measured = {row["prompt_version"]: row["all_key_fields_right"]
                for row in json.loads((config.ROOT / "eval" / "prompt_comparison.json").read_text(encoding="utf-8"))["prompts"]}
    assert warmup["simulated"] is True and warmup["ratings_per_prompt"] == 10 and "seed" not in warmup
    for arm in bandit.ARMS:
        assert warmup["arms"][arm]["n"] == 10 and abs(warmup["arms"][arm]["reward"] - 10 * measured[arm]) < 1e-9
    table = bandit.state(NO_LOGS)
    assert table[A] == {"simulated_n": 10, "real_n": 0, "real_thumbs_up": 0.0, "mean_reward": 0.75}
    assert table[B] == {"simulated_n": 10, "real_n": 0, "real_thumbs_up": 0.0, "mean_reward": 0.7}

    saved_flag, saved_eps = config.BANDIT_ENABLED, config.BANDIT_EPSILON
    try:
        config.BANDIT_ENABLED, config.BANDIT_EPSILON = True, 0.0
        assert bandit.choose(NO_LOGS) == A
        assert bandit.choose(rated(A, [-1])) == B                 # one real thumbs down on the leader is enough
        assert bandit.choose(rated(B, [1, 1])) == A and bandit.choose(rated(B, [1, 1, 1])) == B
        live = rated(A, [1, -1])                                  # the two ratings the live logs had on 30 Nov 2026
        assert bandit.state(live)[A]["mean_reward"] == 0.708 and bandit.choose(live) == A
        assert bandit.choose(pd.concat([live, rated(B, [1])], ignore_index=True)) == B
        assert bandit.choose(pd.concat([live, rated(A, [-1])], ignore_index=True)) == B
    finally:
        config.BANDIT_ENABLED, config.BANDIT_EPSILON = saved_flag, saved_eps


def test_snapshot_matches_the_warmup():
    """monitoring/bandit_table_at_start.json is the table the committed warm-up gives, and the seed-0 run is only a record."""
    snapshot = json.loads((config.ROOT / "monitoring" / "bandit_table_at_start.json").read_text(encoding="utf-8"))
    assert snapshot["table_from_the_warmup_only"] == bandit.state(NO_LOGS)
    assert snapshot["table_in_the_live_app"] == bandit.state(rated(A, [1, -1]))
    record = json.loads((config.ROOT / "monitoring" / "bandit_warmup_random_seed0.json").read_text(encoding="utf-8"))
    assert record["seed"] == 0 and record["arms"][B] == {"n": 3, "reward": 0.0}
    assert bandit.WARMUP_FILE.name == "bandit_warmup.json"        # the app reads the expected counts, not the record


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
