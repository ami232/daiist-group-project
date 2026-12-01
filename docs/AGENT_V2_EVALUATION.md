# Agent-v2 evaluation (28 Nov 2026)

Re-evaluation of the work-order agent (component B) and of the 41 end-to-end cases after agent-v2 was merged (PR #22, commit `2061162`), the version deployed on Render since 28 Nov, 20:49 (Madrid). Agreed choice ("option A"): re-score the agent and the end-to-end cases, **without scoring component A on the test split again**. The agent-v1 results (`eval/summary.json`, `results.csv`, `judge.csv`, `human_labels.csv`, `live_sample.csv`) were not touched and stay reproducible at commit `5afadb0`.

## How it was run

- Script: `eval/evaluate_agent_v2.py`. It reuses the checks of `evaluate.py` unchanged (`is_correct`, `component_b_checks`, the judge prompt and `agreement_with_humans`) and writes only to `eval/agent_v2/`.
- Inputs: the 41 cases of `eval/cases.csv` (component A runs on those 41 inputs as in any request; its 2,000-row test-split scoring is not run).
- Gemini use, authorised by Manuela: a plan computed without Gemini (60 agent requests expected, 180 at most with retries; 52 judge requests, 156 at most), a hard cap in code, cases paced at 10 agent requests a minute, logs in a temporary folder. Actual: **60 agent and 52 judge requests**, 0 retries reported, 0 degraded orders. Then 13 more agent requests: the 6 latency re-measurements below and one new reading with `LLM_CACHE=off` (the professor's path: 3 calls, not degraded, agent-v2, 3.5 s).
- The writing style of each case is fixed by `bandit.offline_arm`, as in agent-v1: 9 low-risk orders used the `cost` style, so this run is also the check of the agent-v2 fix for invented cost figures.

## Results

| | agent-v1 | agent-v2 |
|---|---|---|
| End to end correct | 39 / 41 | 39 / 41 (same two component A errors, `c17`, `c18`) |
| Valid, grounded, consistent orders | 34 / 34 | 34 / 34 |
| Pre-registered review rule: required / sent | 17 / 17 | 17 / 17 |
| Out of scope refused before any model call | 7 / 7 | 7 / 7 |
| Degraded orders | 0 | 0 |
| Judge pass (agent) | 67.6% | 79.4% (27 / 34) |
| Judge R3 faithful (agent) | 70.6% | 85.3% |
| Judge pass (template) | 61.8% | 61.8% |
| Tokens per request, mean / max | 2,598 / 5,078 | 2,984 / 6,043 |
| € per request, mean / max | 0.0012 / 0.0025 | 0.0013 / 0.0032 |
| Live latency p50 / p95 / max | 1.0 / 3.1 / 3.2 s (8 requests) | 0.9 / 3.7 / 3.9 s (34 requests) |

Criteria: 3, 4, 6 and 7 are met with agent-v2; **criterion 5 is still not met** (79.4% < 80%; kappa 0.20 on 34 human labels, below 0.6). Source: `eval/agent_v2/summary.json`.

**Cost style.** None of the 9 low-risk `cost` notes cites a cost ratio or downtime (agent-v1: 8 orders invented them). The remaining R3 failures are, in 4 orders, a probability rounded to two decimals (0.17% for 0.166%) that the judge rejects.

**Judge failures read by us (not counted differently).** `c19` is a P2 order with a window, so no rule requires review and the text is right; in `c30` strain is tool wear × torque by definition (12,600 = 280 × 45). Both are judge errors. `c02` writes a diagnostic step before the required review, which is probably a real fault. The 79.4% includes all seven as failures. The human labels (below) pass `c02`, `c08`, `c09`, `c13` and `c19`, and fail `c28` and `c30` for other reasons.

## Latency correction

The first run timed `pipeline.run()` including the pause the script adds to stay under 10 requests a minute. Six cases (`c04`, `c07`, `c15`, `c21`, `c27`, `c31`) came out at 53–57 s although their calls took about a second. They were measured again live, without the pause inside the timer: 0.7–3.1 s. `eval/agent_v2/live_latency.csv` keeps both values (`first_run_latency_s`, `measurement`). The script now subtracts the pause.

## Reproducing it without quota

`uv run python eval/evaluate_agent_v2.py --run` replays everything from the caches (0 Gemini requests) and writes to `eval/agent_v2/replay/`, never over the live results.

- All 41 decisions and all 34 order texts are reproduced exactly (steps and justifications identical to `judge.csv`), and so are criteria 3, 4 and 6.
- **All 68 judge verdicts are reproduced** (34 agent, 34 template): the replay's `judge.csv` has the same pass/fail and the same reason as the live run, so the agent's 79.4% is reproduced with no quota.
- **Why 11 verdicts first looked missing (solved offline, 28 Nov).** The judge prompt prints each tool call's arguments as they come. `eval/llm_cache` stores Gemini's function-call arguments with sorted keys, while the live reply kept Gemini's own order (for example `machine_type` before `failure_mode`). For 11 orders that used tools (`c01`, `c02`, `c05`, `c06`, `c19`, `c20`, `c21`, `c29`, `c30`, `c32`, `c33`) the replay therefore printed the same content in another key order: a different prompt text and cache key for an identical order. Trying the key orders of those arguments finds the verdict recorded in the live run for every one of the 11, and only for the matching case. The replay now does this lookup; it never changes a verdict or calls the judge. `evaluate.py` and `judge.py` (WP4) were not changed.
- `eval/agent_v2/results.csv` holds the replay's decisions and texts (identical to the live run) with the live latencies; the live run's own `results.csv` was overwritten by an earlier version of the replay, which is why the replay now writes to its own folder.

## Human labels (29 Nov)

The 30 labels in `eval/human_labels.csv` grade agent-v1 orders and are **not** used for agent-v2. Ana labelled all 34 agent-v2 orders blind in the two workbooks of `eval/agent_v2/labels/` (shuffled, without case id, style or the judge's verdict). `eval/import_labels_v2.py` checked that every code belongs to its workbook and that no order column was edited, then wrote `eval/agent_v2/human_labels.csv` and `eval/agent_v2/human_agreement.json` (no Gemini call; the judge verdicts are the live run's, `eval/agent_v2/judge.csv`).

| | Result |
|---|---|
| Human labels | 34 (29 pass, 85.3%) |
| Judge pass on the same orders | 79.4% |
| Agreement | 26 of 34 (76.5%) |
| Cohen's kappa | **0.20** (target 0.6) |
| Judge fail, human pass | 5: `c02`, `c08`, `c09`, `c13`, `c19` |
| Judge pass, human fail | 3: `c31`, `c32`, `c33` |

The judge is too strict on probabilities rounded to two decimals and too lenient on review orders whose text ignores the main failure mode or leaves the review out of the steps. Criterion 5 stays not met, and its pre-registered conditions apply: quality judged on our own labels, the judge not used in monitoring.
