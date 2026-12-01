# Contributions

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| Sergio | sergiogarsa | All the code of the prototype: the three components, pipeline, evaluation, monitoring; first draft of REPORT 
| Eloy | eloysz | Branch with the prototype; review behaviour fix; independent labels of the agent's outputs 
| Mariano | mdelpreeieu | Fork and collaborators; deploy on Render; tailored the LLM judge and the agent's guardrail; final checks and submission
| Paul | Pkh2023 | Independent labels of the agent's outputs; agreement between labellers 
| Miguel | gordon16 | Test with our own phone photos; demo cases;
| Aitana | Aiitanadh | Product idea; coordination; merge into main; REPORT and contributions; presentation 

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
| 2026-11-30 | Eloy | Updated `app.py` and `pipeline.py` so that a scan sent to human review withholds the model’s estimated grade and skips the recommendation. Tested both paths with the yogurt and cashew photos. |
| 2026-11-30 | Mariano | Ran the drift demo and confirmed that the alert stayed quiet on normal inputs and fired on shifted inputs. Ran `check.py` locally and passed all five checks. Also tested a new salmon label and compared the extracted nutrients with the values printed per 100 g. |
| 2026-11-30 | Mariano | Added the team as collaborators; opened the merge pull request; deploy on Render |
| 2026-11-30 | Aitana | Kept the Render service name and merged the prototype into `main` |
| 2026-11-30 | Aitana | REPORT header and AI use |
| 2026-12-01 | Mariano | Tailored the LLM judge and the agent's guardrail to intercept bad swaps better (`agent.py`, `judge.py`, `evaluate.py`). Guardrail: a suggestion must keep the original's dietary claims (gluten-free, lactose-free, vegan; the search tool also filters on them), no duplicates, and the message is checked for grades that match the suggestions, no diet/medical claims or shaming, opening and length; anything intercepted is dropped and the message rewritten from a template, with the reasons logged in `guardrail_issues`. The guardrail also re-checks cached answers. Judge: a rule layer runs before the LLM, using the catalogue facts the LLM cannot be trusted with, and fails the case without an LLM call if a rule fires. Re-ran the evaluation: the rules now catch `ref04` (gluten-free biscuits swapped for ordinary ones, which the LLM judge had passed) and `ref25`; judge precision on pass went from 97% to 100%. Implemented now, not in an earlier dedicated commit. |
| 2026-12-01 | Mariano | Fixed logging of scans without a prediction (`pipeline.py`): review (`needs_table`) and out-of-scope scans logged `confidence` and `predicted_grade` as empty values, which the log validator rejected, so the app errored and the scan was never logged. Served all 36 test cases through the app: 36/36 logged, Monitoring tab reads them, drift quiet on normal traffic. Updated README and REPORT with the new agent and judge results; `check.py` passes 5/5. |
| 2026-12-01 | Aitana | Reviewed the agent's labels: changed c05 to fail (the agent suggested the same crisps, same barcode) |
| 2026-12-01 | Aitana | Removed the "Reuse" TODO in REPORT; planned the demo for the presentation |
| 2026-12-01 | Aitana | Re-ran the evaluation and check.py locally with my own key: same numbers as REPORT, all five checks passed |
