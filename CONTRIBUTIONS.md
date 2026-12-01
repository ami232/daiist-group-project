# Contributions

*Fill this in as you go, not on the last day. It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| Yasmin | yastandon | Vision component, pipeline, app wiring, evaluation harness, datasets, RL bandit (integration), integrating and pushing the team's code to the repo |
| Manu | Manucallej | LLM component (decision + reply), LLM judge, review rule, cost tracking |
| Eva | eviigarrudo | Business case, REPORT.md, quality charts and failure analysis, presentation, evaluation code |
| Lucas | hslucasA | RL bandit (own version), drift features, eval tooling, monitoring views, report sections, initial version of the presentation slides |
| Jean | jeancarlosie | RL layer (own bandit version), REPORT.md, dataset exploration, early pair programming |
| Phillip | juanfe1206 | Plan and architecture for developing the app, Render deployment, app code, RL layer, REPORT.md, early pair programming |

## Who wrote which code

**Note on commit authorship.** The repo is Yasmin's fork, and most of the team's code was integrated and pushed from her account, so many commits under her name contain work written by other members, often in pair programming. The commit author is therefore not always the person who wrote the code. This table and the Log below are the record of who did each piece; "Pushed by" is only who committed it.

| Code | Written by | Pushed by |
|---|---|---|
| `compare_vision.py` (vision options comparison) | Yasmin, Jean, Phillip (pair programming) | Yasmin |
| `vision.py` (component A: Roboflow classifier, Gemini Vision fallback, image drift features) | Yasmin, Jean, Phillip (pair programming); Lucas (scale-invariant drift features) | Yasmin, Lucas |
| `decision.py`, `gemini.py`, `prompts/decision_v1.txt`, `try_decision.py` (component B: decision, reply, tokens and cost) | Manu; Yasmin (vision fallback in `gemini.py`); Yasmin and Manu (tightened reply instructions) | Manu, Yasmin, Lucas |
| `judge.py`, `prompts/judge_v1.txt` (LLM judge) | Manu; Yasmin and Manu (rubric update) | Manu, Yasmin |
| `pipeline.py` (both components chained, review rule) | Yasmin, Jean, Phillip (pair programming on the first version); Manu (component B and review rule); Lucas (per-component cost and latency, bandit wiring); Jean (claim-first input parsing) | Yasmin, Manu, Lucas, Jean |
| `app.py` (App and Monitoring tabs) | Phillip and Yasmin (App tab); Lucas (Monitoring views); Yasmin (final rework and styling) | Yasmin, Lucas |
| `render.yaml` and the Render deployment | Phillip | Yasmin |
| `evaluate.py` (component and end-to-end metrics, judge agreement, baseline) | Yasmin, with Eva's help; Lucas (eval tooling); Jean (input parsing) | Yasmin, Lucas, Jean |
| `monitor.py` (quality signals, drift check, alerts) | Lucas, Yasmin; Eva reviewed the quality-signal charts | Yasmin, Lucas |
| `failures.py` (failure analysis) | Lucas; Eva reviewed it with the Failures section | Lucas |
| `bandit.py`, `prompts/style_*.txt` (RL bonus) | Lucas; Jean built a separate version (PR #2), which Yasmin merged and integrated with Lucas's | Lucas, Yasmin (merge) |
| `make_shifted.py`, `sample_reference.py`, the files in `eval/` | Yasmin; Lucas (updates to `make_shifted.py`, `sample_reference.py`) | Yasmin, Lucas |
| REPORT.md | Eva (business case, failures), Lucas (architecture, data, operations, RL bonus, how to run), Yasmin (evaluation, decision), Jean and Phillip (RL layer), Jean (final pass: header, numbers, RL evidence) | Yasmin, Lucas, Jean |

## Log

*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

| Date | Who | What |
|---|---|---|
| 2026-11-21 | Yasmin / Jean / Phillip | Project plan and work division; business case draft in REPORT.md; chose and quality-checked the Roboflow datasets (damaged-box, CSC649 Damage Parcel); `compare_vision.py`; keys in `.env.example`. Jean and Phillip pair-programmed this first code. Jean did the dataset exploration. |
| 2026-11-21 | Phillip | Plan and architecture for developing the app (how the app, deployment and logging fit together). |
| 2026-11-21 | Phillip | Render deployment of the app, including the `render.yaml` service name. |
| 2026-11-23 | Manu | Took over the LLM component and judge from Lucas (agreed with the team). |
| 2026-11-23 | Manu | Component B: Gemini decision (approve / deny / escalate) and customer reply, prompt `decision_v1`, with token and € cost per request (`decision.py`, `gemini.py`, `prompts/decision_v1.txt`). |
| 2026-11-23 | Manu | LLM judge with a 5-criteria rubric and agreement with human labels (`judge.py`, `prompts/judge_v1.txt`). |
| 2026-11-23 | Manu | Wired component B and the proposed review rule into `pipeline.py`; switched from gemini-2.5 (closed to new keys) to gemini-3.5-flash-lite with gemini-3.8-flash as backup. |
| 2026-11-28 | Yasmin / Jean / Phillip | Component A: Roboflow hosted damage classifier with cache and image drift features (`vision.py`); integrated both components in `pipeline.py` with the one-string input convention (photo \| claim). Pair programming on this first vision and pipeline code. |
| 2026-11-28 | Yasmin / Phillip | App tab (photo upload, claim, order value, decision + reply view) keeping `/run` compatible with check.py; `make_shifted.py` and `sample_reference.py` for the eval files. Phillip worked on the app code. |
| 2026-11-29 | Yasmin / Eva | `evaluate.py`: component A accuracy, end-to-end correctness by kind, judge wiring and agreement with human labels, baseline cost comparison. Eva helped with the evaluation code. |
| 2026-11-29 | Lucas | Drift features, eval tooling, monitoring views and his own version of the reply-style bandit (`bandit.py`, scale-invariant drift features, per-component cost and latency, review-rate alert); thresholds and REPORT sections on architecture, data, operations, the RL bonus and how to run. |
| 2026-11-29 | Jean / Phillip | Worked on the RL layer and on REPORT.md. Jean built his own version of the reply-style bandit, independently of Lucas. Jean also changed input parsing so a claim can come before the photo path and still pass `check.py`. |
| 2026-11-30 | Yasmin / Lucas | Reply-style ε-greedy bandit (`bandit.py`, style prompts), Monitoring views for policy estimates, warm-up from simulator with real 👍/👎 updates. Yasmin merged and integrated the two versions (Jean's PRs #2 and #3 merged into `main`). |
| 2026-11-30 | Yasmin | Gemini Vision fallback when Roboflow is unavailable; eval photos, `cases.csv` (32), `reference.csv` (35), `shifted.csv` (40), `human_labels.csv` (32); ran reference, evaluate and drift-demo (`check.py` passes); filled REPORT evaluation, failures and decision. |
| 2026-11-30 | Yasmin / Manu | Tightened reply instructions vs judge `no_invented_promises`; relabelled human labels with both `good` and `bad` classes. |
| 2026-11-30 | Yasmin | REPORT.md team header and the `final` tag. |
| 2026-11-30 | Lucas | Initial version of the presentation slides, later reworked by the team. |
| 2026-11-30 | Eva | Business case in REPORT.md: baseline (4–6 min/claim, €1.70–2.50), success metrics, value in euros; updated it with the measured results, a success-metric table and the AI-use note. |
| 2026-11-30 | Eva | Reviewed monitor.py quality-signal charts (review rate, 👎 share, LLM escalations over time) |
| 2026-11-30 | Eva | Reviewed failures.py and the Failures section of REPORT.md (causes and what to fix first) |
| 2026-11-30 | Eva | Presentation script and backup video |
| 2026-11-30 | Yasmin | App tab rework and styling (`app.py`); vision and pipeline updates (`vision.py`, `pipeline.py`). |
| 2026-12-01 | Yasmin | Larger evaluation set for the demo and the Monitoring tab: `cases.csv` (69), `shifted.csv` (114), sample images and re-evaluation (`monitor.py`, `main.py`, `sample_reference.py`). |
| 2026-12-01 | Jean | Final REPORT.md pass: team header, section and app URL; fixed the component B cost row; re-ran the drift demo on the final code; RL evidence from the deployed app's real logs; added the shared-call and shared-signal RL risks; moved the `final` tag. |
| 2026-12-01 | Yasmin | Final pass over the repo and pushed the final comments. The code itself was written by the whole team (see the lines above); Yasmin integrated it and pushed it. |
