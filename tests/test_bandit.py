"""The prompt-variant bandit (task 7.1, REQ-12): reward, prior, posteriors from the logs, Thompson choice."""

import json

import numpy as np
import pandas as pd
import pytest

from receipts import bandit


def logs(rows):
    """Rated requests as logbook.load() returns them: (variant, decision, feedback[, bandit_state])."""
    return pd.DataFrame([
        {"timestamp": pd.Timestamp("2026-11-30T10:00Z") + pd.Timedelta(minutes=i), "variant": r[0], "decision": r[1],
         "feedback": r[2], "bandit_state": r[3] if len(r) > 3 else "thompson"}
        for i, r in enumerate(rows)
    ])


FLAT = {arm: {"alpha": 1.0, "beta": 1.0, "source": "sim", "weight": 0.2} for arm in bandit.ARMS}


@pytest.mark.parametrize("decision, feedback, r", [
    ("to_pay", 1, 1.0), ("rejected", 1, 1.0), ("pending_review", 1, 0.5),
    ("to_pay", -1, 0.0), ("pending_review", -1, 0.0), ("to_pay", None, None), ("to_pay", float("nan"), None),
])
def test_reward(decision, feedback, r):
    assert bandit.reward(decision, feedback) == r


def test_the_prior_is_the_evaluation_scaled_by_0_2():
    results = pd.DataFrame({"variant": ["strict"] * 4 + ["balanced"] * 4 + ["lenient"] * 4,
                            "reward": [1, 1, 0.5, 0] * 3})
    prior = bandit.build_prior(results)
    assert prior["strict"]["alpha"] == pytest.approx(1 + 0.2 * 2.5)
    assert prior["strict"]["beta"] == pytest.approx(1 + 0.2 * 1.5)
    assert prior["lenient"]["source"] == "sim" and prior["lenient"]["weight"] == 0.2


def test_the_committed_prior_matches_the_agent_evaluation():
    committed = json.loads(bandit.PRIOR_FILE.read_text(encoding="utf-8"))
    assert committed == bandit.build_prior(pd.read_csv(bandit.AGENT_RESULTS))


def test_posteriors_add_the_real_rewards_to_the_prior():
    post = bandit.posteriors(logs([("lenient", "to_pay", 1), ("lenient", "pending_review", 1),
                                   ("lenient", "to_pay", -1), ("strict", "to_pay", None)]), FLAT)
    assert post["lenient"]["alpha"] == pytest.approx(1 + 1.5) and post["lenient"]["beta"] == pytest.approx(1 + 1.5)
    assert post["lenient"]["n_real"] == 3 and post["strict"]["n_real"] == 0  # unrated requests don't count
    assert post["balanced"]["mean"] == 0.5
    assert post["lenient"]["low"] < post["lenient"]["mean"] < post["lenient"]["high"]


def test_fixed_variant_runs_do_not_count():
    post = bandit.posteriors(logs([("balanced", "to_pay", -1, "fixed")]), FLAT)
    assert post["balanced"]["n_real"] == 0


def test_empty_or_old_logs_give_the_prior():
    assert bandit.posteriors(pd.DataFrame(), FLAT)["strict"]["mean"] == 0.5
    assert bandit.posteriors(pd.DataFrame({"id": ["a"]}), FLAT)["strict"]["n_real"] == 0


def test_thompson_picks_the_arm_reviewers_agree_with():
    # 30 👍 for strict, 30 👎 for the others: strict should win almost every draw
    rows = [("strict", "to_pay", 1)] * 30 + [("balanced", "to_pay", -1)] * 30 + [("lenient", "to_pay", -1)] * 30
    history = logs(rows)
    rng = np.random.default_rng(1)
    picks = [bandit.choose(rng, history)[0] for _ in range(200)]
    assert picks.count("strict") > 190


def test_with_a_flat_history_every_arm_gets_explored():
    rng = np.random.default_rng(2)
    picks = [bandit.choose(rng, pd.DataFrame())[0] for _ in range(300)]
    assert set(picks) == set(bandit.ARMS)


def test_choose_records_its_draws():
    variant, state, snapshot = bandit.choose(np.random.default_rng(0), pd.DataFrame())
    assert state == "thompson" and snapshot["version"] == bandit.VERSION
    assert variant == max(snapshot["draws"], key=snapshot["draws"].get)


def test_unreadable_logs_fall_back_to_the_prior(monkeypatch):
    import logbook

    def broken():
        raise ConnectionError("database asleep")
    monkeypatch.setattr(logbook, "load", broken)
    variant, state, _ = bandit.choose(np.random.default_rng(0))
    assert state == "prior_only" and variant in bandit.ARMS


def test_monitoring_views():
    history = logs([("strict", "to_pay", 1), ("lenient", "to_pay", None), ("lenient", "to_pay", 1)])
    table = bandit.posterior_table(history)
    assert list(table["arm"]) == list(bandit.ARMS)
    assert table.set_index("arm").loc["strict", "n_real (rated live)"] == 1
    share = bandit.selection_share(history)
    assert share.groupby("time")["share"].sum().round(6).eq(1).all()
    assert bandit.selection_share(pd.DataFrame()).empty
