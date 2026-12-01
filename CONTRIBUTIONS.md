# Contributions

*Fill this in as you go, not on the last day. It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| Tomás | tomasroschge | Component A (dropout model), A→B contract, drift reference/shifted sets, business case |
| Julián | julianconsuegraa | Component B (Gemini agent), cost per request, RL bonus |
| Antonio | ameneses08 | App and Monitoring tabs, alert rule, drift demo, deployment checks, submission |
| Juan Pablo | jmiroquesada22 | Evaluation cases, human labels, LLM judge, end-to-end evaluation, decision, report |

## Log

*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

| Date | Who | What |
|---|---|---|
| 2026-11-30 | Tomás | Fork, Render service name, A→B contract in `pipeline.py`, placeholder agent |
| 2026-11-30 | Tomás | Component A: assignment 1 model ported to sklearn-only, record validation and refusals, risk factors; gender/nationality/marital status removed (fairness) |
| 2026-11-30 | Tomás | Review band 0.12–0.22 chosen on validation under a 15% capacity cap; component A test metrics |
| 2026-11-30 | Tomás | `eval/reference.csv` (200), `eval/shifted.csv` (15), reference features, sampling and false-alarm scripts |
| 2026-11-30 | Tomás | REPORT: Business case, Architecture, Data and Components (A); TASKS.md |
| 2026-11-30 | Tomás | Render deployment (https://retention-copilot.onrender.com), collaborators added |
| 2026-11-30 | Tomás | Validation fixes after review (unknown categories, empty fields, grade ranges); REPORT turned into fact sheets for the team's own prose; AI use declaration |
| 2026-11-30 | Julián | Component B: Gemini agent (`components/agent.py`) with function calling (eligibility and capacity), structured JSON output, code guardrails (catalogue ids, only A's factors, eligibility, unusual records → review), rule-based fallback when the key is missing or Gemini fails, cache, tokens and €/request |
| 2026-11-30 | Julián | Prompt iterations v1 → v2 → v3 (`prompts/`): briefs for the tutor, plain rationale, unusual records to review, from 4–6 to 2 Gemini calls per student (≈7,500 → ≈3,600 tokens, ≈€0.0013 per student) |
| 2026-11-30 | Tomás | REPORT: wrote Business case, Architecture (request walk-through, choice of model, reuse and the removal of gender/nationality/marital status), Data and Components (A) |
| 2026-11-30 | Juan Pablo | eval/cases.csv: 30 cases (12 normal, 7 hard, 6 review with the sampling script, 5 out_of_scope written by hand) and my own expected labels |
| 2026-12-01 | Juan Pablo | evaluate.py: end-to-end correctness (exact match on the decision/intervention, review and refusals), product vs baseline, real-outcome metrics and Gemini-failure flag; results in eval/results.csv and eval/product_vs_baseline.csv |
| 2026-12-01 | Juan Pablo | eval/human_labels.csv: 24 labels written by me (16 briefs from cases.csv, 8 extra briefs generated with a script, in eval/extra_briefs.csv) |
| 2026-12-01 | Juan Pablo | judge.py: LLM judge (Gemini) for rationale and brief, agreement with my labels (accuracy 0.88, Cohen's kappa 0.00: the judge is too lenient) in eval/judge_results.csv |
| 2026-12-01 | Antonio | #10: removed leftover merge-conflict markers from the CONTRIBUTIONS.md log, keeping every row in date order |
| 2026-12-01 | Antonio | #11: drift alert rule in `monitor.py`: smoothed PSI (+0.5 per bin), alert only when ≥ 2 features exceed, `input_valid` out of PSI with its own refused-input alert (> 20%); false alarms on normal windows from 83% to 1% (window 12) and 71% to 8% (window 20); `drift-demo` passes |
| 2026-12-01 | Antonio | #12: App tab: student form built from `RECORD_FIELDS`, raw JSON box with `/run` kept as one string, readable outputs with the review banner, 4 example students from the test cohorts, 👍/👎 unlocked after a run; found that `check.py --url` crashes on long JSON inputs |
| 2026-12-01 | Antonio | #13: short review-banner line when the agent falls back to rules because Gemini failed; the full error stays in Raw outputs and the logs |
| 2026-12-01 | Antonio | #14: Monitoring tab: four quality signals over time, summary with refusals, intervention mix, tokens and p95 latency, the drift rule in plain words with live vs reference charts, alerts with next steps, `scripts/replay.py`; drift window set to 50 requests |
| 2026-12-01 | Antonio | #18: 👎 alert at 30% over 20+ rated requests (binomial check); REPORT Operations section (facts checked against the code) |
| 2026-12-01 | Antonio | #22: trimmed the Operations section into tables (739 → 307 words without tables), restored the false-alarm rates and added the privacy sentence |
| 2026-11-30 | Julián | REPORT: component B in Architecture (how the agent works, model choice, the tool and eligibility rules, failures and fallback) |
| 2026-12-01 | Julián | Agent time limits for the live app (10 s per Gemini call, no retries, 22 s total, then rules + review), after Antonio's request |
| 2026-12-01 | Julián | `scripts/evaluate_agent.py`: component B on the 30 cases → `eval/agent_eval.csv`, `eval/agent_metrics.json` (28/30 vs 11/30 for the baseline; 16/16 rationales cite only A's factors) |
| 2026-12-01 | Julián | REPORT: component B in Data and Evaluation → Components; AI use declaration |
| 2026-12-01 | Juan Pablo | REPORT.md: my sections (Evaluation: End to end and Cost and latency, Failures, Decision, How to run, AI use), written from my own runs of evaluate.py and judge.py |
