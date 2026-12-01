# Contributions

*Fill this in as you go, not on the last day. It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| Paula | pauevangelista | **ML (component A):** `features.py` (14 text features), `train.py` (4 models compared, cost-based threshold, review band). Report: Evaluation → Components (A), Data |
| Bernarda | 22andradeb | **Product & deploy:** `pipeline.py` → `component_a()` red flags, `needs_review()`, `run()`; `app.py` (App + Monitoring tabs, design); `scrub()` / no personal data; Render deploy. Report: Architecture, Decision; lead on Business case |
| Nour | nour-farhat | **Gemini (component B):** `pipeline.py` → `component_b()`, `check_scam_checklist()` tool, prompts b-v1 → b-v2, cost and cache; LLM judge in `evaluate.py`. Report: Component B, Cost and latency, LLM judge paragraph, How to run it |
| Clementine | clemmathieu | **Evaluation:** `evaluate.py` (product vs baseline, judge agreement), `eval/cases.csv`, `eval/human_labels.csv`. Report: header, End to end, Failures, AI use |
| Rakan | rakanhourani | **Monitoring & RL:** `monitor.py` (quality signals, PSI drift with smoothing, alerts), drift demo + `eval/shifted.csv`, `bandit.py` (Thompson sampling). Report: Operations, Bonus RL |

Shared by everyone: the Business case and the go/no-go decision, rating ~10 answers 👍/👎 on the live app (bandit feedback), and preparing every part of the project for the Q&A.

**Report sections**

| Section of REPORT.md | Owner |
|---|---|
| Header (team, section, App URL, final tag) | Clementine |
| Business case | everyone, Bernarda leads |
| Architecture | Bernarda |
| Data | Paula |
| Evaluation → Components (A) | Paula |
| Evaluation → Components (B) | Nour |
| Evaluation → End to end | Clementine (LLM judge paragraph: Nour) |
| Evaluation → Cost and latency | Nour |
| Operations | Rakan |
| Failures | Clementine |
| Decision | Bernarda (review rule), everyone (go/no-go) |
| Bonus: reinforcement learning | Rakan |
| How to run it | Nour |
| AI use | Clementine |

## Log
*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

| Date | Who | What |
|---|---|---|
| 2026-11-29 to 2026-12-01 | Clementine, Paula, Bernarda, Rakan, Nour  | Built the first version of the project together as a team, in sessions on Clementine's computer, so most of these commits are under her name. Then each person then took a main area (see Members above)|
