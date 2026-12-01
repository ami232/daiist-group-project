"""
Bonus RL: a Thompson-sampling bandit that picks component B's answer style.

Arms   : the 3 warning styles in pipeline.STYLES (blunt / detailed / checklist).
Reward : 👍 = 1, 👎 = 0, from the app's own logs (no rating = no reward).
Policy : each style has a Beta(successes + 1, failures + 1) belief about its 👍 rate.
         For every request we draw one sample per style and use the style with the highest draw
         (Thompson sampling: styles we are unsure about still get tried sometimes).
Update : the counts are recomputed from the logs on every request, so each new 👍/👎 changes
         the next choice (the loop closes).
Warm-up: a SIMULATOR gives a few fake ratings first (clearly separated from the real ones),
         because a new app has almost no feedback.
"""

import numpy as np
import pandas as pd

import logbook
import pipeline

STYLES = list(pipeline.STYLES)

# --- SIMULATED warm-up (not real users) --------------------------------------------
# Guessed 👍 rates per style, 20 simulated ratings each, weighted at half a real rating.
SIM_TRUE_RATES = {"blunt": 0.55, "detailed": 0.65, "checklist": 0.60}
SIM_RATINGS_PER_STYLE = 20
SIM_WEIGHT = 0.5


def simulated_counts(seed: int = 0) -> pd.DataFrame:
    """Fake 👍/👎 from the simulator (fixed seed, so it is the same every time)."""
    rng = np.random.default_rng(seed)
    rows = []
    for style in STYLES:
        likes = rng.binomial(SIM_RATINGS_PER_STYLE, SIM_TRUE_RATES[style])
        rows.append({"style": style, "sim_up": likes * SIM_WEIGHT, "sim_down": (SIM_RATINGS_PER_STYLE - likes) * SIM_WEIGHT})
    return pd.DataFrame(rows)


def real_counts(logs: pd.DataFrame) -> pd.DataFrame:
    """Real 👍/👎 per style from the logs (requests that have a rating)."""
    counts = pd.DataFrame({"style": STYLES, "real_up": 0, "real_down": 0, "times_chosen": 0})
    if logs.empty or "versions" not in logs:
        return counts
    style = logs["versions"].map(lambda v: v.get("prompt_style") if isinstance(v, dict) else None)
    for i, s in enumerate(STYLES):
        mine = logs[style == s]
        counts.loc[i, "times_chosen"] = len(mine)
        rated = mine["feedback"].dropna().astype(float)
        counts.loc[i, "real_up"] = int((rated > 0).sum())
        counts.loc[i, "real_down"] = int((rated < 0).sum())
    return counts


def state(logs: pd.DataFrame | None = None) -> pd.DataFrame:
    """The policy's current belief per style (shown in the Monitoring tab)."""
    logs = logbook.load() if logs is None else logs
    table = simulated_counts().merge(real_counts(logs), on="style")
    table["alpha"] = 1 + table["sim_up"] + table["real_up"]      # Beta prior (1, 1) + 👍
    table["beta"] = 1 + table["sim_down"] + table["real_down"]   # + 👎
    table["mean_thumbs_up_rate"] = (table["alpha"] / (table["alpha"] + table["beta"])).round(3)
    return table


def choose(logs: pd.DataFrame | None = None, rng=None) -> str:
    """Thompson sampling: one random draw per style from its Beta belief, take the best."""
    rng = rng or np.random.default_rng()
    table = state(logs)
    draws = rng.beta(table["alpha"], table["beta"])
    return str(table["style"].iloc[int(np.argmax(draws))])


def share_chosen(logs: pd.DataFrame | None = None, n: int = 1000) -> pd.DataFrame:
    """How often each style WOULD be chosen right now (1,000 simulated draws of the policy)."""
    rng = np.random.default_rng(1)
    table = state(logs)
    picks = [STYLES[int(np.argmax(rng.beta(table["alpha"], table["beta"])))] for _ in range(n)]
    return pd.Series(picks).value_counts(normalize=True).reindex(STYLES, fill_value=0).round(3).rename_axis("style").reset_index(name="share")


if __name__ == "__main__":
    print(state().to_string(index=False))
    print(share_chosen().to_string(index=False))
