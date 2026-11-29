# Contributions

*Fill this in as you go, not on the last day. It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| Yasmin | yastandon | Vision component, pipeline, app wiring, evaluation harness, datasets |
| Manu | Manucallej | LLM component (decision + reply), LLM judge, review rule, cost tracking |
| Jean | jeancarlosie | Reinforcement-learning bonus: reply-style bandit, simulator, RL monitoring, report section |
| | | |
| | | |

## Log

*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

| Date | Who | What |
|---|---|---|
| 2026-11-23 | Manu | Took over the LLM component and judge from Lucas (agreed with the team). |
| 2026-11-23 | Manu | Component B: Gemini decision (approve / deny / escalate) and customer reply, prompt `decision_v1`, with token and € cost per request (`decision.py`, `gemini.py`, `prompts/decision_v1.txt`). |
| 2026-11-23 | Manu | LLM judge with a 5-criteria rubric and agreement with human labels (`judge.py`, `prompts/judge_v1.txt`). |
| 2026-11-23 | Manu | Wired component B and the proposed review rule into `pipeline.py`; switched from gemini-2.5 (closed to new keys) to gemini-3.5-flash-lite with gemini-3.8-flash as backup. |
| 2026-11-21 | Yasmin | Project plan and work division; business case draft in REPORT.md; chose and quality-checked the Roboflow datasets (damaged-box, CSC649 Damage Parcel); `compare_vision.py`; keys in `.env.example`. |
| 2026-11-28 | Yasmin | Component A: Roboflow hosted damage classifier with cache and image drift features (`vision.py`); integrated both components in `pipeline.py` with the one-string input convention (photo \| claim). |
| 2026-11-28 | Yasmin | App tab (photo upload, claim, order value, decision + reply view) keeping `/run` compatible with check.py; `render.yaml` service name; `make_shifted.py` and `sample_reference.py` for the eval files. |
| 2026-11-29 | Yasmin | `evaluate.py`: component A accuracy, end-to-end correctness by kind, judge wiring and agreement with human labels, baseline cost comparison. |
| 2026-11-25 | Jean | RL bonus: epsilon-greedy reply-style bandit rebuilt from the logs (`bandit.py`), simulator warm-up and exploration-strategy comparison (`bandit_sim.py`, `monitoring/bandit_warmup.json`, `eval/bandit_simulation.csv`). |
| 2026-11-28 | Jean | RL bonus: ported onto the Gemini pipeline: reply styles as a rewrite step after component B, so the decision cannot change (`reply_styles.py`, `prompts/restyle_v1.txt`, `pipeline.py`); bandit on App-tab requests only, feedback → policy update, RL panel in Monitoring (`app.py`). |
| 2026-11-28 | Jean | RL bonus: offline self-test, style audit with the LLM judge, evidence from the real logs, REPORT.md bonus section. |
