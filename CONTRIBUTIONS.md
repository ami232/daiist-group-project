# Contributions

*Fill this in as you go, not on the last day. It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
|Ainhoa |Ainhoa-Olaechea | Business case and decision |
| Jaime | user28273828292388 | Image dataset, Component A (Gemini vision classifier), review rule, evaluation cases |
| Marcela | mthieu2022-sys | Integration and deployment (app, Render, keys, check.py) |
| | | |
| | | |
| | | |

## Log

*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

| Date | Who | What |
|---|---|---|
| 2026-12-01 | Ainhoa | Described the business process and users|
| 2026-12-01 | Ainhoa | Defined the baseline |
| 2026-12-01 | Ainhoa | Defined the success metric |
| 2026-12-01 | Ainhoa | Estimated the value in euros|
| 2026-12-01 | Ainhoa | Wrote the rule for which cases go to a person and estimated how many cases per day that means |
| 2026-12-01 | Ainhoa | Wrote the go / no-go decision with its conditions and the evidence behind them |
| 2026-12-01 | Jaime | Chose the solar panel dataset (Roboflow, CC BY 4.0), counted classes and split it by original photo to avoid leakage |
| 2026-12-01 | Jaime | Built eval/ files: 70-photo test set for Component A, 35 cases, 35 reference and 12 shifted inputs |
| 2026-12-01 | Jaime | Built Component A (component_a.py, Gemini vision) and its evaluation (eval_component_a.py): accuracy 0.771 on 70 photos |
| 2026-12-01 | Jaime | Compared review rules (review_rules.py) and chose "review unless Clean or Dusty", because Gemini's confidence is not informative |
| 2026-12-01 | Jaime | Connected Component A to pipeline.py and set the image input in app.py |
| 2026-12-01 | Jaime | Assigned case kinds (normal, hard, review, out_of_scope), added 3 out-of-scope photos and created the drift reference file |
| 2026-12-01 | Jaime | Wrote the Data, Component A evaluation and review-rule sections of REPORT.md, and reviewed all 152 images for personal data |
| 2026-12-01 | Marcela | Set up the project locally, tested the full A → B chain in the app (App and Monitoring tabs, 👍/👎 logging) |
| 2026-12-01 | Marcela | Named the product and the Render service (app.py title and description, render.yaml) |
| 2026-12-01 | Marcela, Jaime | Deployed the app on Render from the fork (Blueprint with web service + Postgres logs database), Gemini key only in Render's environment variables |
| 2026-12-01 | Marcela | Ran check.py and found that the Gemini free tier breaks the drift demo (429 quota per minute, timeouts, disconnects) |
| 2026-12-01 | Marcela | Added a cache and automatic retry around Component A in pipeline.py: each photo goes to Gemini once (cache/component_a.json), retries on 429/5xx/network errors; check.py now passes (drift alert quiet on normal, fires on shifted) |
| | | |
