# Contributions

*Fill this in as you go, not on the last day. It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
|Ainhoa | Ainhoa-Olaechea | Business case and decision |
| Jaime | user28273828292388 | Image dataset, Component A (Gemini vision classifier), review rule, evaluation cases |
| Marcela | mthieu2022-sys | Integration and deployment (app, Render, keys, check.py) |
| Maria | mariaroman04 | Component B (agentic LLM), synthetic policy, LLM judge and human labels |
| Javier | JavierComin | Monitoring: drift check, alert thresholds, quality signal |
| Ignacio | ignaciofierrob | End-to-end evaluation: correctness measure, baseline comparison, failures |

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
| 2026-12-01 | Maria | Developed Component B (component_b.py) with AI assistance: Gemini function calling with get_policy and get_service_price over synthetic data, prompt b1, token and cost counting, safety-net check and fallback |
| 2026-12-01 | Maria | Wrote the synthetic policy and service catalogue (knowledge/service_policy.json) |
| 2026-12-01 | Maria | Connected B to pipeline.py; confidence below 0.6 sends the case to a person (agreed with Jaime and Ainhoa) |
| 2026-12-01 | Maria | Built the LLM judge and the judge-vs-human agreement computation (judge.py) |
| 2026-12-01 | Maria | Tested B with the real Gemini API on a Dusty, an Electrical-damage and a low-confidence case |
| 2026-12-01 | Maria | Ran the end-to-end evaluation with the real Component B (eval/results.csv); the Component A and B caches (cache/) were filled in that run |
| 2026-12-01 | Maria | Labelled the 38 replies by hand (eval/human_labels.csv: 35 pass, 3 fail) and measured the agreement with the LLM judge: raw agreement 0.92, kappa 0.00 |
| 2026-12-01 | Maria | Fixed the judge after the free tier's quota stopped it: other model than B, one call per distinct prompt, verdicts saved as they arrive |
| 2026-12-01 | Maria | Wrote the Architecture, Component B, End to end (LLM judge and our labels), Cost and latency and AI use parts of REPORT.md, with Claude's help |
| 2026-12-01 | Javier | Ran the drift demo on Windows; with Claude's help traced a Component B cache miss there to the line endings of the policy file (component_b.py) |
| 2026-12-01 | Javier | Added false-alarm and detection simulations to monitor.py and main.py drift-demo, with Claude's help |
| 2026-12-01 | Javier | Chose the drift alert (PSI above 0.25 and 3 times the chance PSI, over 100 requests, at least 50) and the 👎 alert (40% of at least 20 rated) from those simulations |
| 2026-12-01 | Javier | Wrote the Operations part of REPORT.md and condition 5 of the Decision, with Claude's help |
| 2026-12-01 | Nacho | Defined what a correct end-to-end outcome is and wrote 'is_correct', the baseline comparison and the failure causes in 'evaluate.py', with Claude's help |
| 2026-12-01 | Nacho | Ran 'main.py evaluate' on the 38 cases (eval/results.csv, eval/baseline_comparison.csv): 33 of 38 correct against the baseline, 5 failures grouped by cause |
| 2026-12-01 | Nacho | Wrote the cases, baseline-comparison and Failures parts of REPORT.md |
| 2026-12-01 | Nacho | Checked that 'main.py evaluate' reproduces the committed results on a clean copy of the repo from the cache, with no API key |
| | | |
