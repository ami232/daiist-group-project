# Contributions

*Fill this in as you go, not on the last day. It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| Santiago | Santill10 | Project lead (P1): business case, REPORT.md, Render deployment, merges, final submission |
| Juan | jmunozqieu2022-ai | Component A: credit-risk model, application parser |
| Andrés | andresramirezzz | Component B: Gemini memo prompt, LLM judge, human labels |
| Ángel | Angelbenito1 | Integration and deploy: app, Render, check.py |
| Yago | ymoreno2022 | Evaluation: eval cases, evaluate.py, cost |
| Francisco | frocaieu | Logging and monitoring: drift alert, reference set |

## Log

*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

- 2026-11-24, Santiago: chose the product (Loan Screening Copilot) and the business case, and split the work across the six roles in a shared team prompt.
- 2026-11-24, Santiago: set up the fork, the local environment and the first working chain of the two components in `pipeline.py` (credit model and Gemini memo), with a refusal path for invalid inputs.
- 2026-11-24, Santiago: built the evaluation files (`eval/cases.csv`, `reference.csv`, `shifted.csv`) and tuned the drift alert on real data (`tune_alert.py`, `monitor.py`).
- 2026-11-24, Santiago: deployed the app on Render with its Postgres database and ran `check.py` against the live URL.
- 2026-11-25, Francisco: monitoring (P6). Added the monitoring fields to `logbook.py` (p_default, band, recommendation, review reasons), the PD, p95-latency and review-reason signals to `monitor.py`, fixed `tune_alert.py` (MIN_WINDOW now follows the window, fallback without `test_split.csv`, partial-shift and thumbs-down tables), set `THUMBS_DOWN_ALERT` to 0.3 and wrote the Operations section of `REPORT.md`.
- 2026-11-27, Juan: Component A (P2). Compared 11 models and settings (logistic regression, random forest, gradient boosting; depth, learning rate, regularisation, class weights) on a new validation split, chose and calibrated the final model, added PR-AUC, Brier, log loss, calibration curves (`models/calibration.png`) and a cost-of-errors analysis with the thresholds it implies (15% / 29%), and replaced the median-value drivers with an average over 100 background applicants.
- 2026-11-28, Andrés: Component B (P3). Wrote two new memo prompts (`memo-v2`, `memo-v3`) next to `memo-v1` in `pipeline.py` and compared them on 30 cases (90 memos) for quality, tokens, cost and latency; chose `memo-v2`. Built the LLM judge and code checks in `judge.py`, labelled 24 memos by hand in `eval/human_labels.csv` (judge agreement 95.8%, kappa 0.83), checked the Gemini price, and wrote the Component B part of the Evaluation section in `REPORT.md`.
- 2026-11-28, Ángel: integration (P4). Fixed `.env.example` so optional variables are marked on their own line (only `GEMINI_API_KEY` is required now, which removes the missing-variables banner on Render), added the app URL to `REPORT.md`, redesigned the App tab in `app.py` (decision banner, risk card with policy band and top drivers, memo card), and ran `check.py --url` on `main` after the Component A merge (all checks passed).
- 2026-11-29, Yago: evaluation (P5). Checked the 71 starter cases in `eval/cases.csv` and added 8 of my own (formatting, prompt injection, grey zone, invalid inputs); rewrote `evaluate.py` to run all 79 cases end to end and compare with the cutoff rule and the analyst baseline, with errors by kind, cost of errors, memo checks with P3's judge, cost and latency, and a threshold sweep; set the thresholds to 15% / 29% with Santiago; wrote the End to end, Cost and latency and Failures sections of `REPORT.md`.
- 2026-11-26 to 2026-11-30, Santiago: reviewed and merged the team's pull requests (monitoring, Component B, Component A, deploy, evaluation) and checked `main` with `check.py` after the merges.
- 2026-11-30, Santiago: wrote the Business case, Architecture, Data, Decision, How to run it and AI use sections of `REPORT.md`, assembled the final report and trimmed it to the word limit; re-ran `tune_alert.py` with `data/test_split.csv` and updated the Operations section with the final model.
- 2026-11-30, Santiago: final checks before submitting: `check.py --url` against the live app, manual tests of the four example inputs and the Monitoring tab, and a clean clone with only `GEMINI_API_KEY` set to confirm the app runs with someone else's key.