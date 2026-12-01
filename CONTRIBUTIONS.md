# Contributions

*Fill this in as you go, not on the last day. It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| Yasmin | yastandon | Vision component, pipeline, app wiring, evaluation harness, datasets, RL bandit, code review |
| Manu | Manucallej | LLM component (decision + reply), LLM judge, review rule, cost tracking |
| Eva | eviigarrudo | Business case, REPORT.md, quality charts and failure analysis, presentation, evaluation code |
| Lucas | hslucasA | RL bandit, drift features, eval tooling, monitoring views, report sections |
| Phillip | | App code |
| Jean | jeancarlosie | RL layer, REPORT.md, dataset exploration, early pair programming |
| Juan Felipe | juanfe1206 | RL layer, REPORT.md, early pair programming |

## Log

*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

| Date | Who | What |
|---|---|---|
| 2026-11-23 | Manu | Took over the LLM component and judge from Lucas (agreed with the team). |
| 2026-11-23 | Manu | Component B: Gemini decision (approve / deny / escalate) and customer reply, prompt `decision_v1`, with token and € cost per request (`decision.py`, `gemini.py`, `prompts/decision_v1.txt`). |
| 2026-11-23 | Manu | LLM judge with a 5-criteria rubric and agreement with human labels (`judge.py`, `prompts/judge_v1.txt`). |
| 2026-11-23 | Manu | Wired component B and the proposed review rule into `pipeline.py`; switched from gemini-2.5 (closed to new keys) to gemini-3.5-flash-lite with gemini-3.8-flash as backup. |
| 2026-11-21 | Yasmin / Jean / Juan Felipe | Project plan and work division; business case draft in REPORT.md; chose and quality-checked the Roboflow datasets (damaged-box, CSC649 Damage Parcel); `compare_vision.py`; keys in `.env.example`. Jean and Juan Felipe pair-programmed this first code. Jean did the dataset exploration. |
| 2026-11-28 | Yasmin / Jean / Juan Felipe | Component A: Roboflow hosted damage classifier with cache and image drift features (`vision.py`); integrated both components in `pipeline.py` with the one-string input convention (photo \| claim). Pair programming on this first vision and pipeline code. |
| 2026-11-28 | Yasmin / Phillip | App tab (photo upload, claim, order value, decision + reply view) keeping `/run` compatible with check.py; `render.yaml` service name; `make_shifted.py` and `sample_reference.py` for the eval files. Phillip worked on the app code. |
| 2026-11-29 | Yasmin / Eva | `evaluate.py`: component A accuracy, end-to-end correctness by kind, judge wiring and agreement with human labels, baseline cost comparison. Eva helped with the evaluation code. |
| 2026-11-30 | Yasmin | Gemini Vision fallback when Roboflow is unavailable; eval photos, `cases.csv` (32), `reference.csv` (35), `shifted.csv` (40), `human_labels.csv` (22); ran reference, evaluate and drift-demo (`check.py` passes); filled REPORT evaluation, failures and decision. |
| 2026-11-29 | Lucas | Drift features, eval tooling, monitoring views and the reply-style bandit (`bandit.py`, scale-invariant drift features, per-component cost and latency, review-rate alert); thresholds and REPORT sections on architecture, data, operations, the RL bonus and how to run. |
| 2026-11-30 | Yasmin / Lucas | Reply-style ε-greedy bandit (`bandit.py`, style prompts), Monitoring views for policy estimates, warm-up from simulator with real 👍/👎 updates. |
| 2026-11-29 | Jean / Juan Felipe | Worked a bit on the RL layer and on REPORT.md. Jean also changed input parsing so a claim can come before the photo path and still pass `check.py`. |
| 2026-12-01 | Yasmin | Code review of the repo and the final comments. |
| 2026-11-30 | Eva | Business case in REPORT.md: baseline (4–6 min/claim, €1.70–2.50), success metrics, value in euros |
| 2026-11-30 | Eva | Reviewed monitor.py quality-signal charts (review rate, 👎 share, LLM escalations over time) |
| 2026-11-30 | Eva | Reviewed failures.py and the Failures section of REPORT.md (causes and what to fix first) |
| 2026-11-30 | Eva | Presentation script and backup video |
| 2026-11-30 | Yasmin / Manu | Tightened reply instructions vs judge `no_invented_promises`; relabelled human labels with both `good` and `bad` classes. |
