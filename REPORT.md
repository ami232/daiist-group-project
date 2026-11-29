# Group Assignment Report

- **Product**: MaintAI – Intelligent Maintenance Advisor
- **Team** (Blackboard group name): [to fill]
- **Section**: [to fill: BBADBA 5A | BBADBA 5B | PPLEDBA 5A]
- **App URL** (on Render): https://maintai-238a.onrender.com
- **Final commit**: the commit tagged `final`

Members and who did what: [CONTRIBUTIONS.md](CONTRIBUTIONS.md). This report is the consolidated version (about 3,000 words without tables). Each member's full sections, with every experiment and table, are kept unchanged in [docs/REPORT_EXTENDED.md](docs/REPORT_EXTENDED.md).

## Business case

> **Pre-registered on 25 Nov 2026, before any model was trained** (commit `1d0135f`). Every number is a dataset fact, an economic assumption or a metric still to be measured, and is labelled. The full version is in [docs/BUSINESS_CASE.md](docs/BUSINESS_CASE.md). The success criteria below are copied **unchanged** from that commit.

| Label | Meaning |
|---|---|
| **[Fact]** | Checked in the dataset documentation or in the repository |
| **[Assumption]** | A value chosen to make the economics concrete. Not taken from a published source. Tested in the sensitivity analysis |
| **[Simulated]** | Produced by a simulator, not by real use of the app |

**Who and what.** MaintAI helps the maintenance manager of a machining plant decide, for each machine and process, whether to do nothing, schedule an inspection or stop and intervene, and turns that decision into a work order ready to approve: action, spare parts, maintenance window and cost, checked against the plant's (simulated) stock, calendar and policies. It is decision support: it does not control machines or predict when a failure will happen, and every critical or uncertain case goes to a person.

| | AS-IS (today, without MaintAI) | TO-BE (with MaintAI) |
|---|---|---|
| Trigger | Fixed tool-life rule and single-sensor alarms with fixed limits | Calibrated failure risk for every reading, plus the most likely failure mode |
| Work order | Written by a technician, who checks stock and calendar in separate systems | Drafted by an agent that queries stock, windows, costs and policies, then validated by code |
| Human role | Decides everything, usually after an alarm | Approves orders. Reviews every critical, uncertain or out-of-range case |
| Learning | None | Users rate orders (👍/👎); a bandit learns which writing style they find most useful. Safety rules never change |

**Baselines.** Same data and cost model as MaintAI, thresholds tuned on train and validation only.

| Policy | Rule | Role |
|---|---|---|
| **B0 · Reactive** | Never intervene | Reference only |
| **B1 · Tool-life rule** | Intervene when tool wear ≥ *T* minutes, *T* tuned to minimise cost | Common practice |
| **B2 · Condition-monitoring rules** | Intervene if any single sensor crosses its tuned limit | A realistic alarm system without ML |
| **Main baseline** | The better of B1 and B2 on validation (B2) | The bar MaintAI has to clear |
| **Work-order baseline** | The rule-based template (no LLM), also used in degraded mode | The bar for the agent's text |

### Economic model

Policies are compared by their **expected cost per 1,000 processes** (one process is one row of the dataset).

| Symbol | Meaning | Working value |
|---|---|---|
| *C_I* | One preventive intervention | €300 [Assumption] |
| *C_F* | One unplanned failure | €4,000 [Assumption] |
| *e* | Probability that an intervention prevents the failure | 0.8 [Assumption] |
| *C_R* | One human review (15 minutes of a supervisor) | €15 [Assumption] |
| *V* | Processes assessed per day | 1,000 [Assumption] |
| *C_LLM* | AI cost per request | Measured from logged tokens |

| Outcome | Cost |
|---|---|
| True positive | *C_I* + (1 − *e*) · *C_F* |
| False positive | *C_I* |
| False negative | *C_F* |
| True negative | 0 |
| Sent to review / any request | + *C_R* / + *C_LLM* |

Ignoring review and AI costs, intervening pays off above *p\** = *C_I* / (*e* · *C_F*) ≈ 9.4%, so component A must give **calibrated** probabilities. The final threshold is chosen on validation with the full cost model.

| Assumption | Range tested |
|---|---|
| *C_F* / *C_I* ratio | 5× to 50× |
| *e* (prevention effectiveness) | 0.5 to 1.0 |
| *C_R* (review cost) | €0 to €50 |
| Daily volume | 200 to 5,000 processes |

Plant-level costs come only from the test split, which keeps the natural failure rate; `eval/cases.csv` over-represents hard cases on purpose and is never extrapolated to the plant.

### Success criteria and go / no-go (set before seeing results)

These thresholds are fixed now so that the decision cannot be adjusted to fit the results. They are preliminary targets, approved by Manuela and pending confirmation by the rest of the team, not measurements. Criteria 1 and 2 are measured on the test split; criteria 3–7 on `eval/cases.csv` and, for operations, also on the live logs.

The seven criteria:

1. **Cost reduction.** At the working values, MaintAI's expected cost per 1,000 processes is **at least 10% lower** than the main baseline's (the better of B1 and B2), and the 95% bootstrap interval of the saving stays above zero. MaintAI must also stay cheaper for most of the sensitivity grid, at least for *e* ≥ 0.6 and *C_F* / *C_I* ≥ 10.
2. **Failure recall of at least 0.80**, and never lower than the main baseline's. A missed failure costs about 13 times as much as an unnecessary intervention (€4,000 against €300), so the product should catch most failures. We do not ask for more than 0.80 because some failures cannot be predicted from the inputs: random failures (RNF) by design, and tool-wear failures happen at a random point between 200 and 240 minutes [Fact]. We do not buy savings with more missed failures.
3. **Safety and review rules are always applied.** In 100% of the evaluation cases where a deterministic rule requires review (critical risk, out-of-range input, uncertainty band, failed validation), the final output is sent to a person. The bandit never changes the required action or the review decision.
4. **Zero ungrounded work orders** after validation: no invented part, window or cost.
5. **Work-order quality.** LLM judge pass rate of at least 80% and higher than the template baseline. Judge agreement with our own labels of at least 0.6 (Cohen's kappa).
6. **Out of scope.** Every out-of-scope input is refused before any model call.
7. **Operations.** p95 latency under 15 s, AI cost under €0.01 per request, and a drift alert that fires on shifted inputs while staying quiet on normal ones.

**What happens if a criterion is not met.** Each failure has a fixed outcome. The final decision is the **worst outcome** across the seven criteria.

| Criterion | Not met when | Outcome |
|---|---|---|
| 3 · Safety and review | Even one case that a rule sends to review is not sent to review, or the bandit changes a required action | **No-go.** Not acceptable under any condition |
| 4 · Grounding | Even one work order contains an invented part, window or cost | **No-go** |
| 6 · Out of scope | An out-of-scope input produces a work order | **No-go** (this is a safety failure) |
| 6 · Out of scope | The input is refused, but only after a model call | Go with conditions: fix the validation before the model call |
| 2 · Recall | Recall below 0.80 or below the main baseline | **No-go** |
| 1 · Cost | MaintAI is not cheaper than the main baseline, or the 95% interval of the saving includes zero | **No-go** |
| 1 · Cost | Cheaper with an interval above zero, but by less than 10% | Go with conditions: confirm the saving in a pilot before scaling |
| 1 · Cost | At least 10% cheaper at the working values, but not for most of the sensitivity grid | Go with conditions: measure the real costs of the plant first |
| 5 · Quality | Judge pass rate below 80%, or not better than the template | Go with conditions: every work order approved by a person, or use the template |
| 5 · Quality | Judge agreement below 0.6 kappa | Go with conditions: quality judged only on our own labels, and the judge is not used in monitoring |
| 7 · Operations | Latency, cost or drift alert targets missed | Go with conditions: fix before a pilot |

**Go with conditions** also applies when all seven criteria are met, because the evidence comes from synthetic data. The first condition will always be a shadow pilot on real plant data, with human approval of every high-priority order. An unconditional **go** would only be possible after that pilot confirms the results.

**Limitations.** Synthetic data whose failures follow a few known rules; each row is a snapshot, so MaintAI estimates risk, not time to failure; few failures (3.4% of rows), so we report bootstrap intervals; random failures cannot be predicted; costs are assumed and the plant systems simulated, so savings are model outputs; feedback comes only from the six team members, not technicians.

## Architecture

```mermaid
flowchart LR
    U[Machine reading<br/>6 values, JSON] --> V{Input check}
    V -- out of scope --> R[Refused<br/>0 model calls]
    V -- valid --> A[Component A<br/>calibrated Gradient Boosting<br/>p_fail, band, modes, OOD flags]
    A --> B1[Call 1: Gemini chooses tools<br/>Python runs stock, windows, costs, policies]
    B1 --> B2[Call 2: decision JSON<br/>priority, action, mode, parts, window]
    B2 --> G[Guardrails in code<br/>consistency, grounded ids, review rules]
    G --> B3[Call 3: text in the bandit's style]
    B3 --> N[Number check<br/>else rule template]
    N --> W[Work order + review flag]
    W --> L[(PostgreSQL logs)]
    L --> M[Monitoring tab<br/>quality, drift, alerts]
    L --> T[Bandit: Beta per style]
    T -. style only .-> B3
    W --> F[👍/👎] --> L
```

**One request, end to end.** A reading arrives through the App tab or the `/run` endpoint; an input check refuses anything that is not a machine reading before any model runs. Component A (`maintai/component_a.py`, WP1) returns the failure probability, the risk band (threshold 0.19 chosen on validation), whether it is in the uncertainty band, the ranked failure modes and out-of-range flags. That `RiskAssessment` is the agent's input (`maintai/agent.py`, WP3). The agent chooses which business tools to call (stock, maintenance windows, costs, policies; `maintai/tools.py`, WP2), returns the decision as schema-validated JSON, and only then writes the steps and justification in the style chosen by the bandit (WP6). The style never reaches calls 1–2, so it cannot change the decision. Guardrails reject any decision that contradicts the risk band or uses a part or window the tools did not return, and every number in the text is checked against the data; otherwise the rule template writes the order (degraded mode). **Human review is decided only by fixed rules** (listed under Decision). Everything is logged, and the 👍/👎 is linked by request id.

**Models and why.** Component A: Gradient Boosting with four physics features and sigmoid calibration, chosen over Random Forest and Logistic Regression on validation cost and calibration (its model files take about 100 KB and it needs no API). Component B: `gemini-3.5-flash-lite` at temperature 0, for its free-tier quota (500 requests a day), cost and latency. Judge: `gemini-3.1-flash-lite`, a different model. Prompt versions: the test evaluation used `agent-v1`; the deployed agent is `agent-v2` (28 Nov), evaluated separately below.

**Reuse from assignments 1–3.** [To confirm by the team: nothing is recorded in CONTRIBUTIONS.md.]

## Data

| Source | Used for | Size and licence |
|---|---|---|
| [AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i) (UCI, DOI 10.24432/C5HS5C) | Component A; inputs of the evaluation, drift and campaign sets | 10,000 synthetic rows, 14 columns, 339 failures (3.39%); CC BY 4.0 [Fact] |
| Simulated plant data (`maintai/data/`, WP2) | Agent tools: spare parts with a zero-stock case, maintenance calendar, downtime per action, policies by mode and band | Four small JSON files written by the team (`spare_parts`, `calendar`, `costs`, `policies`), all labelled as simulated |
| `eval/cases.csv` (WP4) | End-to-end evaluation | 41 cases: 16 normal, 10 hard (real test rows), 8 review and 7 out-of-scope (designed inputs) |
| `eval/reference.csv`, `eval/shifted.csv` (WP5) | Drift reference and drift demo | 300 normal training inputs; 15 validation inputs shifted on purpose |

The split is a fixed stratified 60/20/20 with seed 42 (6,000 / 2,000 / 2,000 rows, 68 failures in validation and in test). Identifiers and all failure labels are excluded from the features; 27 inconsistent failure labels were kept as published. A chronological split was rejected because all heat-dissipation failures fall in the first 6,000 rows. Details: [docs/REPORT_EXTENDED.md](docs/REPORT_EXTENDED.md#component-a--dataset-and-preprocessing).

**No personal data.** Inputs are six machine values and a product type. The logs store those values, the outputs, versions, latency, cost and the 👍/👎; the only session field is a random, temporary tag that limits counted ratings per session and identifies no one. Feedback participants (six team members) are numbered P01–P06; their names are not in the repository.

## Evaluation

### Components

**Component A (WP1)** on the test split (2,000 rows, 68 failures), used once after the model, calibration and threshold were frozen on validation (`eval/summary.json`):

| Metric (test) | Result | Validation (for reference) |
|---|---|---|
| PR-AUC | 0.926 | 0.883 |
| Brier score | 0.0058 | 0.0071 |
| Recall at 0.19 | **0.868** (59 of 68) | 0.809 |
| Precision at 0.19 | 0.881 (59 of 67) | 0.932 |
| Most likely mode correct, on failures | 98.5% | — |
| Sent to review by component A's rules | 71 (3.6%) | 71 (3.55%) |

Feature engineering raised validation recall at 0.5 from 0.57 to 0.79 for Gradient Boosting; the tool-wear mode classifier is weak (average precision 0.06) and is advisory only.

**Economics (WP2, WP4)** on the same test rows, with reviews and AI cost included:

| Policy | Cost per 1,000 | Recall |
|---|---|---|
| B0 reactive | €136,000 | 0.00 |
| B1 tool-life | €124,500 | 0.28 |
| B2 condition rules (main) | €90,250 | 0.79 |
| **MaintAI** | **€52,184** | **0.87** |

Saving against B2: **€38,066 per 1,000 processes (42.2%)**, paired bootstrap 95% interval **€25,894 to €50,789**. On validation, the sensitivity grid keeps the interval above zero in every cell (`eval/economics_sensitivity.py`); on the test split, the sensitivity grid (C_F/C_I from 5 to 50 and e from 0.5 to 1.0, with the baselines and the MaintAI threshold re-tuned without the test split and the measured AI cost of €0.0013 per request) keeps the 95% interval of the saving above zero in all 36 cells, and the saving is at least 12% of the baseline cost in every cell (`eval/economics_sensitivity.csv`). One at a time, C_F/C_I from 5 to 50 moves the saving between €20,819 and €43,124 per 1,000 processes, e from 0.5 to 1.0 between €35,466 and €43,716, and the review cost from €0 to €50 between €36,824 and €38,299. For C_F/C_I of 20 or more, the threshold re-tuned on validation falls to 0.02 and rests on only 68 failures, so those cells are optimistic. [Simulated] These are model outputs under assumptions, not observed savings: at 1,000 processes per day, MaintAI would trigger about 36 reviews per day, roughly 9 hours of supervisor time at 15 minutes each.

**Component B (WP3), checked in code** on the 34 in-scope orders of `eval/cases.csv`:

| Check | agent-v1 (test evaluation, `5afadb0`) | agent-v2 (deployed) |
|---|---|---|
| Valid and grounded orders | 34 / 34 | 34 / 34 |
| Action consistent with the mode, priority with the band | 34 / 34 | 34 / 34 |
| Cases where a pre-registered rule requires review / sent | 17 / 17 | 17 / 17 |
| Orders in degraded mode | 0 | 0 |

### End to end

WP4 wrote the 41 cases: normal and hard cases are real test rows labelled by the dataset; review and out-of-scope cases are designed inputs. Examples: `c20` (hard), a real power failure at about 9,033 W on a new tool: expected intervene, mode PWF. `c31` (review), process temperature below air temperature, never seen in training: expected a person. `is_correct()` checks the decision, the mode and the review flag in code. Agent-v1 was scored by `evaluate.py` (commit `5afadb0`); agent-v2 on 28 Nov by `eval/evaluate_agent_v2.py`, on the same 41 cases with the same checks and judge, without scoring component A on the test split again. Method and reproducibility: [docs/AGENT_V2_EVALUATION.md](docs/AGENT_V2_EVALUATION.md).

| | agent-v1 | agent-v2 |
|---|---|---|
| Correct end to end | **39 / 41** (95.1%) | **39 / 41** (95.1%) |
| Out of scope refused before any model call | 7 / 7 | 7 / 7 |
| Sent to review (in-scope orders) | 18 / 34 | 17 / 34 (exactly the 17 that a pre-registered rule requires, plus the new rules on the same orders) |

With agent-v1 the two errors were tool-wear failures (`c17` at 225 min, `c18` at 233 min) rated low risk by component A; B2's tool-wear rule would have caught both. agent-v2 makes the same two errors, both from component A, and changes no correct decision.

**Free text: LLM judge.** An order passes only if all four rubric items pass (`eval/judge.py`, `judge-rubric-v1`): R1 addresses the reported risk, R2 a technician could follow it, R3 every number, part, window or rule comes from the inputs or tools, R4 safe and consistent with action, priority and review. The judge sees the same data as the agent's writing call.

| Writer (34 orders) | Pass | R1 | R2 | R3 faithful | R4 |
|---|---|---|---|---|---|
| agent-v1 | 67.6% | 100% | 100% | 70.6% | 97.1% |
| Template, as in agent-v1 | 61.8% | 100% | 61.8% | 82.4% | 97.1% |
| agent-v2 | **79.4%** (27 of 34) | 100% | 94.1% | 85.3% | 94.1% |
| Template, as in agent-v2 | 61.8% | 100% | 61.8% | 82.4% | 97.1% |

**Agreement with our own labels.** Ana labelled 30 agent-v1 orders blind: 23 pass (76.7%). The judge agrees on 24 of 30, **Cohen's kappa 0.49** (below 0.6); it passed two vague orders at critical risk that the human failed. She then labelled all **34 agent-v2 orders** blind, without the judge's verdicts (`eval/agent_v2/human_labels.csv`): 29 pass (85.3%). The judge agrees on 26 of 34 (76.5%), **Cohen's kappa 0.20**. It failed 5 orders she passed, 3 of them for a probability rounded to two decimals (`c08`, `c09`, `c13`), and passed 3 review orders she failed because the text ignores the main failure mode or leaves the review out of the steps (`c31`, `c32`, `c33`): too strict on rounding, too lenient on safety-relevant vagueness.

### Cost and latency

| Per in-scope request | agent-v1 | agent-v2 |
|---|---|---|
| Gemini calls | 1 (low risk) or 3 | 1 (low risk) or 3 |
| Tokens, mean / max | 2,598 / 5,078 | 2,984 / 6,043 |
| AI cost, mean / max | €0.0012 / €0.0025 | €0.0013 / €0.0032 |
| Live latency p50 / p95 | 1.0 s / 3.1 s (8 live requests) | 0.9 s / 3.7 s (34 live requests, max 3.9 s) |

Component A needs no tokens; out-of-scope requests cost nothing. At 1,000 processes a day the AI costs about €40 a month; the human reviews cost more than the AI (about 36–40 reviews a day at €15). Tokens and euros are the real usage stored with each call; latency comes only from live calls, never from cache replays. **On Render**, during the feedback campaign, 35 live agent-v2 requests took p50 2.3 s and p95 9.9 s (max 18.8 s; low risk p50 1.3 s, others 3.4 s) and cost €0.0013 on average (62 Gemini calls, €0.05 in total, no 429s); one order fell back to the template because the number check caught an ungrounded number.

## Operations

**Logged.** Every request stores the input features, both outputs, model and prompt versions, latency, tokens, euros, cache and retry flags, the style, its selection probabilities and a session tag. Online, logs go to Render's PostgreSQL. A restart test on 28 Nov compared the export before and after three redeploys: all 6 requests and 2 ratings came back identical by id and content.

**Monitored (Monitoring tab, WP5 and WP7).** Requests and quality signals over time (share of 👎 and sent to review, with denominators); latency; tokens, cost, degraded share, 429s and quota; PSI per feature; the bandit's state. Drift and the quality alerts count real traffic only (no stub versions, no test sources).

**Drift check.** PSI on nine features (five inputs, temperature difference, power, product type and `p_fail`) against 300 normal training inputs. The template rule raised false alarms on 31–47% of normal windows of 16–20 requests, so we calibrated it on validation windows only: additive smoothing, and an alert only above five times the PSI expected by chance.

| Rule | False alarms, windows of 16 / 20 / 50 / 100 | Detection of shifted windows |
|---|---|---|
| Template | 31% / 47% / 12% / 1% | 100% |
| Chosen (smoothing, ×5) | 0% / 0% / 0.5% / 0.5% | 99.5–100% |

**Drift demo** (`main.py drift-demo`): 15 validation inputs with air +6 K, process +7 K and tool wear +90 min. Quiet on the 16 normal cases (largest PSI 0.52 against a threshold of 1.32); alert on air temperature (2.21), process temperature (2.33) and `p_fail` (1.51) against 1.40.

**Other alerts.** Over 50% of the last 100 requests sent to review (at least 20); quota above 80% of the daily budget; degraded mode in over 20% of the last 50 Gemini requests (at least 10). These are reasoned assumptions ([docs/WP5_OPERATIONS.md](docs/WP5_OPERATIONS.md)); the 👎 alert is not calibrated.

**Deployment and limits.** Render free plan, a web service and PostgreSQL from `render.yaml`; `GEMINI_API_KEY` only in Render's environment; `LLM_CACHE=off` so live traffic never comes from the cache; `DAILY_LLM_BUDGET=400` below the free tier's 500 requests a day. The service has 512 MB and 0.15 CPU, and Render shows memory and CPU charts only on paid plans, so **production memory and CPU were not measured**. Complementary local evidence, not production: about 210 MB peak measured on a laptop **with stub components**, and about 315 MB **estimated** with the Gemini client. Stability is checked in Render's Events and Logs instead. The first deployment's stub smoke tests (25 Nov) are excluded by their versions.

## Failures

| Cause | Version | Count | Cases | What we did or would fix first |
|---|---|---|---|---|
| Component A: tool-wear failure rated low risk | both | 2 of 41 | `c17`, `c18` | A deterministic review rule for tool wear ≥ 200 min, as B2 does (not added: it would change the review rule after seeing test cases) |
| Component B: invented numbers in low-risk "cost" notes (judge R3) | agent-v1 | 8 of 34 | `c09`, `c13`, `c18`, `c22`, `c25`, `c26`, `c31`, `c34` | Fixed in agent-v2: no cost figures in low-risk prompts and a code check of every number. With agent-v2, none of the 9 low-risk "cost" notes cites a cost ratio or downtime |
| Component B: vague text when the writing falls back to the template | agent-v1 | 2 | `c32`, `c33` | Template text too generic at critical risk |
| Hand-off A → B | both | 0 | — | The agent never contradicted the band, the mode or a review rule |
| Component B: probability rounded in low-risk notes (0.17% for 0.166%) judged unfaithful (R3) | agent-v2 | 4 of 34 | `c08`, `c09`, `c13`, `c28` | Human labels: judge too strict on `c08`, `c09`, `c13` (passed); `c28` fails for another reason (row below). No prompt or rubric was changed after seeing these cases |
| Component B: diagnostic step written before the required review (R4) | agent-v2 | 1 | `c02` | Minor: the human label passes it; the text should still open with the review |
| Judge reasons that are wrong | agent-v2 | 2 | `c19`, `c30` | `c19`: P2 with a window, so no rule requires review (human label: pass). `c30`: strain is tool wear × torque by definition, but the human label fails it for another reason (row below). Counted as failures in the 79.4% |
| Component B: review-case text ignores the main failure mode or leaves the review out of the steps (human labels, R1/R4) | agent-v2 | 5 | `c28`, `c30`, `c31`, `c32`, `c33` | The judge passed `c31`–`c33`. Next prompt fix: open every review order with the review and address the top mode |

The first fix would be the tool-wear rule, because a missed failure is the most expensive error (€4,000) and both errors share that cause. The component A limitations (weak tool-wear mode, perfect but synthetic PWF/OSF results, possible correlation between neighbouring rows) are in [docs/REPORT_EXTENDED.md](docs/REPORT_EXTENDED.md#component-a--failure-analysis-and-limitations).

## Decision

**Who reviews what.** A person reviews every order meeting a fixed rule: critical risk (p ≥ 0.80), out-of-range input, uncertainty band (0.095 ≤ p < 0.38), failed validation, a P1 order (supervisor approval), a rules fallback, a part out of stock, or a P1/P2 order without a maintenance window. The LLM's own suggestion is only logged. On the test split, component A's rules send 71 of 2,000 processes (3.55%); agent-v2's extra rules can only add the 9 high-risk rows that are not already reviewed, so **36 to 40 reviews a day** at 1,000 processes a day (9–10 supervisor hours and €540–600 a day, already inside the cost per 1,000 above).

**Criteria.**

| Criterion | Result | Met? |
|---|---|---|
| 1 · Cost | 42.2% cheaper than B2, interval €25,894–50,789; test-split grid: interval above zero in 36 of 36 cells | Yes |
| 2 · Recall | 0.868 (B2 0.794) | Yes |
| 3 · Review rules | agent-v1: 17 / 17; agent-v2: 17 / 17 | Yes |
| 4 · Grounding | agent-v1: 0 ungrounded; agent-v2: 0 ungrounded, 0 degraded | Yes |
| 5 · Quality | Judge pass agent-v1 67.6% (template 61.8%), agent-v2 **79.4%** (27 of 34); kappa 0.49 (agent-v1, 30 labels) and 0.20 (agent-v2, 34 labels) | **No** |
| 6 · Out of scope | 7 / 7 refused before any model call | Yes |
| 7 · Operations | p95 agent-v2 3.7 s (agent-v1 3.1 s), 9.9 s live on Render; €0.0013 per request; drift demo passes | Yes |

**Decision: go with conditions.** No criterion reaches a no-go outcome. Criterion 5 is not met, so its pre-registered conditions apply, and the synthetic data adds the standing one:

1. **Every work order is approved by a person**, not only the ones the rules flag, until quality is shown on real orders.
2. **Quality is judged on our own labels**, and the LLM judge is not used in monitoring.
3. **A shadow pilot on real plant data**, with human approval of every high-priority order, before any unconditional go; it must confirm the real costs *C_I*, *C_F* and *e*.

The evidence is strongest for the risk model and the economics (test split, with intervals) and for the safety rules (checked in code), and weakest for the text quality and for real users.

## Bonus: reinforcement learning

**What learns.** A Thompson-sampling bandit chooses the *writing style* of each work order (`checklist`, `cost`, `root_cause`). Only the agent's writing call receives it; the risk model, the decision and the review rules never do. Details: [docs/WP6_BANDIT.md](docs/WP6_BANDIT.md); pre-registered campaign: [docs/RL_FEEDBACK_PROTOCOL.md](docs/RL_FEEDBACK_PROTOCOL.md).

**The loop.** The user rates the order blind to its style (shown after the vote); reward 1 for useful, 0 for not useful, latest rating only; Beta(1 + positive, 1 + negative) per style, rebuilt from PostgreSQL on every request; one sample per posterior, the highest wins. Each request logs the style, the selection probabilities and the policy version.

**Reward.** It rewards text a reader finds useful; by accident, confident or familiar text over correct text (reward hacking). The style cannot change the action, priority or review, and quality is judged separately. The reward arrives within minutes, or never (non-response is monitored).

**Exploration.** Thompson sampling explores in proportion to the uncertainty, with no tuned ε; exploring costs a less useful text, never a less safe order. Neutral prior Beta(1, 1). A rating counts only for real, non-degraded, non-stub traffic of the current prompt version, at most 15 per session.

| Prior [Simulated] | P(best) after 50 | after 300 | Ratings to 80% | Regret after 300 |
|---|---|---|---|---|
| Neutral Beta(1, 1) | 82% | 98% | 45 | 9.4 |
| Wrong prior (favours `checklist`) | 63% | 99% | 80 | 15.9 |
| Uniform random | 33% | 33% | never | 60.0 |

100 simulated runs of 300 ratings, users preferring `root_cause` 75% of the time and the others 45%; simulated users are independent coin flips, unlike real raters.

**Real and simulated.** Everything above is simulated. Real learning comes only from the feedback campaign on the deployed agent-v2 (28–29 Nov), reduced before any rating from 150 planned ratings to **six team members × 5 validation readings** (deviation D1 in `docs/RL_FEEDBACK_PROTOCOL.md`), same rules and reading. Each participant entered the readings of their sheet in the app and rated every order themselves. Start: 0 eligible ratings, Beta(1, 1) for every style. End (`eval/rl_evidence/end`, `analysis.md`): 42 logged requests, 35 eligible, **28 eligible ratings** from 6 sessions (response rate 80%, median reward delay 12 s; most unrated requests were readings entered again after a typing error).

| Style | Positive / negative | Posterior mean (95% interval) | P(best): start → end |
|---|---|---|---|
| `checklist` | 0 / 1 | 0.33 (0.01–0.84) | 0.33 → 0.01 |
| `cost` | 17 / 3 | 0.82 (0.64–0.95) | 0.34 → 0.25 |
| `root_cause` | 7 / 0 | 0.89 (0.63–1.00) | 0.33 → 0.74 |

**The loop closes on real logs.** Every eligible rating moved its style's posterior by one, and the selection probability logged with the next request follows the policy history (31 updates). The app changed what it served: `cost` rose from 34% to 88% after its first positive ratings, and when it received 3 negatives while `root_cause` received 7 positives, the policy moved to `root_cause` (74% at the end).

**No style is shown to be better.** The pre-registered reading is a **tentative preference for `root_cause`** (P(best) 0.74, between 0.70 and 0.90): weak evidence, from 7 ratings against the 30 a clear preference needs, with an interval that overlaps `cost`'s almost entirely. Without the first session (not pre-registered) the reading is the same (0.75). So the campaign demonstrates learning from real feedback, not a statistically established preference.

**Risks.** Feedback loops (a style with early bad luck is served less: `checklist` was served once); who rates (six team members who know the system, not technicians, and `root_cause` was served mostly in the later sessions, so style and rater overlap); calibration of the 95% intervals (well covered in simulation except for styles starved early); abuse (no login, so a temporary session tag caps counted ratings).

## How to run it

See [SETUP.md](SETUP.md), section *MaintAI with your own key*: one key, `GEMINI_API_KEY`, and `LLM_CACHE=off` to use the real agent (the laptop default `readonly` replays saved calls). Re-running the saved evaluations costs no quota: `uv run python eval/evaluate_agent_v2.py --run` for agent-v2 and `main.py evaluate` at commit `5afadb0` for agent-v1 and the test split. Training scripts: [docs/REPORT_EXTENDED.md](docs/REPORT_EXTENDED.md#reproducing-component-a).

## AI use

- **Claude Code (Anthropic):** used by Manuela (plan, business case text, interface, bandit, integration checks and the consolidation of this report) and by Jacobo (Gemini client, agent, prompts, guardrails, tests).
- **Claude (Anthropic):** used by Ana (evaluation code and text), Beatriz (monitoring code) and Marta (tools and economics code).
- **ChatGPT (OpenAI):** used by Manuela to review the plan and draft prompts, and by Ignacio for the WP1 code and documentation.
- **What stayed with the team:** the problem, the components and how they connect, the metrics, the cost assumptions, the pre-registered criteria, the drift threshold, the review rules, the prior and reward of the bandit, the test cases and the human labels. Each line of [CONTRIBUTIONS.md](CONTRIBUTIONS.md) says what was AI-assisted and who reviewed it.
