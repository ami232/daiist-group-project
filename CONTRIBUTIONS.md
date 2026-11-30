# Contributions

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| Sergio | sergiogarsa | All the code of the prototype: the three components, pipeline, evaluation, monitoring; first draft of REPORT |
| Eloy | eloysz | Branch with the prototype; review behaviour fix; independent labels of the agent's outputs |
| Mariano | mdelpreeieu | Fork and collaborators; deploy on Render; final checks and submission |
| Paul | [pending] | Independent labels of the agent's outputs; agreement between labellers |
| Miguel | gordon16 | Test with our own phone photos; demo cases; backup video |
| Aitana | Aiitanadh | Product idea; coordination; merge into main; REPORT and contributions; presentation |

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
| 2026-11-30 | Eloy | Review cases: the app withholds the estimated grade and the swap; updated evaluation results and REPORT |
| 2026-11-30 | Mariano | Added the team as collaborators; opened the merge pull request; deploy on Render |
| 2026-11-30 | Aitana | Kept the Render service name and merged the prototype into `main` |
| 2026-11-30 | Aitana | REPORT header and AI use |
