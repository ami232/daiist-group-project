# Contributions

*Fill this in as you go, not on the last day. It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| Matias | marevalo22 | Data pipeline; risk model; calibration; evaluation and LLM judge |
| Pilar | pilarguerreromorales | Data pipeline; rebooking agent; app and web design; presentation slides |
| Moritz | moritzgoebbels | Data pipeline; risk model; evaluation; reinforcement-learning bonus |
| Tomas | tomaslock27 | Data pipeline; rebooking agent; app setup and web design; drift and monitoring; presentation slides |
| Carlota | CarlotaNavarroC | Data pipeline; report and business case; test cases; drift and monitoring |
| Allan | Allanstalker | Data pipeline; risk model; calibration; reinforcement-learning bonus |

## Log

*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

| Date | Who | What |
|---|---|---|
| 2026-11-26 | All | Chose the project (Connection Rescue for United) from the shortlisted ideas, and split the work |
| 2026-11-26 | All | Data pipeline and first risk-model test (`data_prep/`); app service on Render with the Gemini key (a33bcaf, 9d59ec0) |
| 2026-11-27 | Matias, Moritz, Allan | Hubs and test design: Newark and Dulles first, then Chicago and Denver, the main United connecting hubs; full 2025 training, test on Jan–Mar 2026, LAX drift set (3c872cd, 09cf798) |
| 2026-11-27 | Pilar, Tomas, Carlota | Gemini rebooking agent (3.8 main, 3.6 backup), 40% flag threshold and 30–50% review band (a186d49) |
| 2026-11-29 | Pilar, Tomas, Carlota | `PROCESS.md`: summary of the process and the choices so far, corrected on 30 Nov (52861d6, 987c37c) |
| 2026-11-30 | Matias, Moritz, Allan | Calibration check of the risk model, per hub (`data_prep/calibrate.py`; c07595f, merged in pull request #1) |
| 2026-11-30 | Pilar, Tomas, Carlota | Test cases (`eval/cases.csv`, 39 cases), reference and shifted sets (19099c2) |
| 2026-11-30 | Pilar, Tomas | Website redesign: United-style Ops desk, network replay and Monitoring views (`app.py`, `ui/`; b90cbde) |
| 2026-11-30 | Pilar, Tomas, Carlota | Drift and monitoring: no Gemini call at untrained hubs, drift alert settings chosen with data, mean risk in monitoring, 👎 alert at 30%, live requests rated on the website (1016c54, b98f689) |
| 2026-11-30 | Matias, Moritz, Allan | Reinforcement-learning bonus: contextual Thompson-sampling bandit for the act-now cut-off (`bandit.py`, `data_prep/simulate_bandit.py`; dc9e242, merged in 98400a5 and 5a1d6e0) |
| 2026-11-30 | Matias, Moritz, Allan | Evaluation: agent metrics, euros against the baselines, LLM judge, cost and latency (`evaluate.py`; 5770d2a) |
| 2026-11-30 | Matias, Moritz, Allan | RL section of the report: shortened, then the real outcomes from the live app (5ebe021, c026d90) |
| 2026-11-30 | All | Team labels for the LLM judge: 34 of 35 agree, kappa 0.87 (`eval/human_labels.csv`; ba43a69) |
| 2026-11-30 | Pilar, Tomas, Carlota | Report: the team's draft moved into `REPORT.md`, then the Operations section and the reference check (14af2ed, d62c94f) |
| 2026-11-30 | Matias, Moritz, Allan | Fixed overnight rebooking on once-a-day routes, found in the evaluation (case c30; b08ac32) |
| 2026-11-30 | Pilar, Tomas, Carlota | Presentation slides |
