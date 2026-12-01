## Members

| First name | GitHub username | Main areas |
|---|---|---|
| Sergio | sergiogarsa | All the code of the prototype: the three components, pipeline, evaluation, monitoring; first draft of REPORT |
| Eloy | eloysz | Branch with the prototype; review cases withhold the estimated grade and the swap |
| Mariano | mdelpreeieu | Fork and collaborators; deploy on Render; agent guardrail for dietary claims and two-layer judge; logging fix; submission |
| Paul | Pkh2023 | Review of the agent's outputs against our labels |
| Miguel | gordon16 | Live test of the app with real snacks |
| Aitana | Aiitanadh | Product idea; coordination; merge into main; label review; verification run; REPORT and contributions |

## Log

| Date | Who | What |
|---|---|---|
| 2026-11-27 | Aitana | Proposed the product idea: snack photo → Nutri-Score → better swap |
| 2026-11-28 | Sergio | Business case, baseline and value estimate |
| 2026-11-28 | Sergio | Open Food Facts extract for Spain, data preparation and product groups (`training/01–02`) |
| 2026-11-28 | Sergio | Nutri-Score model and comparison with the formula and the baseline (`training/03_train.py`, `nutriscore.py`) |
| 2026-11-28 | Sergio | Label reader with Gemini (`vision.py`, `llm.py`) |
| 2026-11-28 | Sergio | Swap agent, catalogue and guardrail (`agent.py`, `training/04_catalog.py`) |
| 2026-11-28 | Sergio | Pipeline, review and out-of-scope rules (`pipeline.py`); App tab (`app.py`) |
| 2026-11-28 | Sergio | Evaluation sets, evaluation, LLM judge, latency (`eval/`, `evaluate.py`, `judge.py`, `latency.py`) |
| 2026-11-28 | Sergio | Monitoring: features, drift rule calibration, alerts, drift demo (`monitor.py`) |
| 2026-11-28 | Sergio | First draft of REPORT.md |
| 2026-11-28 | Eloy | Created `branch/antojo` and pushed Sergio's prototype to the fork |
| 2026-11-30 | Eloy | Updated `app.py` and `pipeline.py` so that a scan sent to human review withholds the model's estimated grade and skips the recommendation; tested both paths with the yogurt and cashew photos; updated evaluation results and REPORT |
| 2026-11-30 | Eloy, Mariano | Ran the drift demo (quiet on normal inputs, fires on shifted ones) and `check.py` (all five checks passed) |
| 2026-11-30 | Mariano | Added the team as collaborators; opened the merge pull request; deploy on Render |
| 2026-11-30 | Aitana | Kept the Render service name and merged the prototype into `main` |
| 2026-11-30 | Aitana | REPORT header and AI use |
| 2026-12-01 | Mariano | Agent guardrail: a suggestion must keep the original's dietary claims (gluten-free, lactose-free, vegan); two-layer judge with rule checks before the LLM (`agent.py`, `judge.py`, `evaluate.py`); re-ran the evaluation and updated REPORT |
| 2026-12-01 | Mariano | Fixed logging of review and out-of-scope scans, which logged empty `confidence` and `predicted_grade` and made the app error (`pipeline.py`) |
| 2026-12-01 | Aitana | Reviewed the agent's labels: changed `c05` to fail (the agent suggested the same crisps, same barcode) |
| 2026-12-01 | Aitana | Removed the "Reuse" TODO in REPORT; planned the demo for the presentation |
| 2026-12-01 | Aitana | Re-ran the evaluation and `check.py` locally with my own key: same numbers as REPORT, all five checks passed |
| 2026-12-01 | Paul | Read the 35 agent outputs against our labels in `eval/human_labels.csv` and agreed with them
| 2026-12-01 | Miguel | Tested the online app with 5 snacks from home and rated each result
