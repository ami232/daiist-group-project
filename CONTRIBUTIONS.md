# Contributions

*Fill this in as you go, not on the last day. It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| | | |
| | | |
| | | |
| | | |
| | | |

## Log

*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

| Date | Who | What |
|---|---|---|
| 2026-11-30 | Moritz | RL bonus: contextual Thompson-sampling bandit for the act-now cut-off, one learner per hub and context (same-day rebook vs overnight) (`bandit.py`), reward model with per-action costs from the schedule |
| 2026-11-30 | Moritz | Offline replay simulator of Jan–Mar 2026 and warm start with the comparison against a fixed 40% cut-off, a rule set in advance and cost scenarios (`data_prep/simulate_bandit.py`, `eval/bandit_value.csv`, `eval/bandit_learners.csv`, `eval/bandit_sim.csv`, `eval/bandit_unreviewed.csv`, `eval/bandit_sim.png`, `monitoring/bandit_prior.json`) |
| 2026-11-30 | Moritz | Wiring: learned cut-off into `compare_costs`, `flagged` and the fallback (`pipeline.py`); `rewards` log table (`logbook.py`); reviewer approve/override, "Show what happened" and the RL Monitoring views (`app.py`) |
| 2026-11-30 | Moritz | REPORT.md: draft of the reinforcement-learning bonus section |
