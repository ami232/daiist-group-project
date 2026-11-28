# MaintAI report: extended version (28 Nov 2026)

> This is the full REPORT.md as it stood on `main` at commit `2061162` (28 Nov 2026), before it was consolidated to about 3,000 words. Nothing was removed or reworded here: every member's sections are kept as they wrote them, with the same attributions. REPORT.md now summarises them and links here for the details (model selection experiments of WP1, the full evaluation text of WP4, the economic tables and the Component B notes). The agent-v1 results quoted here remain valid for agent-v1; the agent-v2 results are in REPORT.md and `eval/agent_v2/`.

---


- **Product**: MaintAI – Intelligent Maintenance Advisor
- **Team** (Blackboard group name):
- **Section**: [BBADBA 5A | BBADBA 5B | PPLEDBA 5A]
- **App URL** (on Render): https://maintai-238a.onrender.com
- **Final commit** (tag `final`):

*At most about 3,000 words, tables excluded. Members and who did what go in CONTRIBUTIONS.md.*

## Business case

> **Pre-registered on 25 Nov 2026, before any model was trained** (commit `1d0135f`). Every number is a dataset fact, an economic assumption or a metric still to be measured, and is labelled. The assumptions and criteria were approved by Manuela and are pending confirmation by the rest of the team. The full version is in [docs/BUSINESS_CASE.md](docs/BUSINESS_CASE.md). The success criteria below are copied **unchanged** from that commit.

| Label | Meaning |
|---|---|
| **[Fact]** | Checked in the dataset documentation or in the repository |
| **[Assumption]** | A value chosen to make the economics concrete. Not taken from a published source. Tested in the sensitivity analysis |
| **[To measure]** | Will be measured in the evaluation. No value yet |
| **[Simulated]** | Produced by a simulator, not by real use of the app |

**Value proposition.** MaintAI helps the maintenance manager of a machining plant decide, for each machine and process, whether to do nothing, schedule an inspection or stop and intervene. It turns that decision into a work order ready to approve: action, spare parts, maintenance window and cost, checked against the plant's (simulated) stock, calendar and policies. The aim is fewer unplanned breakdowns without paying for many unnecessary inspections. It is decision support: it does not control machines or predict when a failure will happen, and every critical or uncertain case goes to a person.

| | AS-IS (today, without MaintAI) | TO-BE (with MaintAI) |
|---|---|---|
| Trigger | Fixed tool-life rule and single-sensor alarms with fixed limits | Calibrated failure risk for every reading, plus the most likely failure mode |
| Work order | Written by a technician, who checks stock and calendar in separate systems | Drafted by an agent that queries stock, maintenance windows, costs and policies, then validated by code |
| Human role | Decides everything, usually after an alarm | Approves orders. Reviews every critical, uncertain or out-of-range case |
| Learning | None | Technicians rate orders (👍/👎). A bandit learns which work-order style they find most useful. Safety rules never change |

**Baselines.** They get the same data and cost model as MaintAI, with thresholds tuned on the training and validation splits, so the bar is not easy to beat. The work-order baseline is the rule-based template used in degraded mode.

| Policy | Rule | Role |
|---|---|---|
| **B0 · Reactive** | Never intervene. Repair after a failure | Reference only, to show the cost of doing nothing. Not the baseline to beat |
| **B1 · Tool-life rule** | Intervene when tool wear ≥ *T* minutes. *T* is tuned to minimise expected cost | Common practice in machining |
| **B2 · Condition-monitoring rules** | Intervene if any single sensor crosses its limit: tool wear, torque, low rotational speed or a small air–process temperature difference. Limits tuned to minimise expected cost | A realistic alarm system without machine learning |
| **Main baseline** | The better of B1 and B2 on the validation split | The bar MaintAI has to clear |
| **Oracle (not a baseline)** | The rules that generated the synthetic dataset | Upper bound only. No real plant knows these rules, so beating them is not expected |

| Type | KPI | Status |
|---|---|---|
| Technical (component A) | PR-AUC, recall and precision of failures at the chosen threshold, Brier score (calibration) | [To measure] on the test split |
| Technical (component B) | Valid work orders, grounding (no invented part, window or cost), correct action for the case, correct review flag, judge pass rate, judge agreement with our own labels | [To measure] |
| Economic | Expected cost per 1,000 processes compared with the main baseline; missed failures and unnecessary interventions per 1,000 | [To measure] with the cost model below |
| Operational | Cases sent to review per day, p50/p95 latency, tokens and € per request, share of requests in degraded mode, share of 👎 | [To measure] in evaluation and in the live logs |

### Economic model

Policies are compared by their **expected cost per 1,000 processes** (one process is one row of the dataset).

| Symbol | Meaning | Working value |
|---|---|---|
| *C_I* | Cost of one preventive intervention: inspection, planned work and planned downtime | €300 [Assumption] |
| *C_F* | Cost of one unplanned failure: repair plus unplanned downtime | €4,000 [Assumption] |
| *e* | Probability that a preventive intervention really prevents a failure that would otherwise happen | 0.8 [Assumption] |
| *C_R* | Cost of one human review (about 15 minutes of a supervisor) | €15 [Assumption] |
| *V* | Processes (machine cycles) assessed per day | 1,000 [Assumption] |
| *C_LLM* | Cost of the AI per request, at the paid Gemini price | [To measure] from logged tokens |

| Outcome | What happens | Cost |
|---|---|---|
| True positive | Intervention on a process that would fail | *C_I* + (1 − *e*) · *C_F* |
| False positive | Unnecessary intervention | *C_I* |
| False negative | Failure not caught | *C_F* |
| True negative | Nothing | 0 |
| Any case sent to review | A supervisor checks the order | + *C_R* |
| Any MaintAI request | Model and API cost | + *C_LLM* |

An intervention does not always prevent the failure, hence the term (1 − *e*) · *C_F*. Ignoring review and AI costs, intervening pays off above *p\** = *C_I* / (*e* · *C_F*) = 300 / (0.8 × 4,000) ≈ 9.4%, which is why component A must give **calibrated** probabilities. The final threshold is chosen on the validation split with the full cost model (review cost, measured AI cost, review band). Savings are converted to euros per month at an assumed **1,000 processes a day** [Assumption], net of review and AI costs.

| Assumption | Range tested |
|---|---|
| *C_F* / *C_I* ratio | 5× to 50× |
| *e* (prevention effectiveness) | 0.5 to 1.0 |
| *C_R* (review cost) | €0 to €50 |
| Daily volume | 200 to 5,000 processes |

For each setting, thresholds are re-tuned only on the training and validation splits, and the test split is used once. Plant-level costs come only from the test split, which keeps the natural failure rate. `eval/cases.csv` over-represents hard cases on purpose and is never extrapolated to the plant.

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

### Limitations

- **Synthetic data** [Fact]. AI4I 2020 failures come from a few known rules, so results may not transfer to a real plant.
- **No time to failure** [Fact]. Each row is a snapshot: MaintAI estimates the risk that this process fails, not when a machine will fail.
- **Few failures** [Fact] (3.4% of rows). Test metrics are uncertain, so we report bootstrap intervals.
- **Random failures** [Fact]. RNF cannot be predicted by design.
- **Assumed costs and simulated plant systems.** Savings are model outputs, not observed savings.
- **Feedback** comes mainly from the team and classmates, not technicians: learning shows that the loop works, not what technicians prefer.

## Architecture

### Component A — Machine Learning

Component A estimates the probability of machine failure under the current operating conditions using a Gradient Boosting classifier with physics-informed features and sigmoid probability calibration.

The component receives six machine readings through the `MachineInput` schema: product type, air temperature, process temperature, rotational speed, torque and tool wear. These are transformed into ten features using the same feature engineering pipeline during training and inference.

The selected model was trained using scikit-learn with the following configuration:

| Parameter | Value |
|---|---|
| Algorithm | Gradient Boosting Classifier |
| Number of estimators | 100 |
| Learning rate | 0.1 |
| Maximum tree depth | 3 |
| Random seed | 42 |
| Calibration | Sigmoid, five-fold stratified cross-validation |
| Decision threshold | 0.19 |
| Model version | `maintai-gb-sigmoid-v1` |

In addition to the overall failure classifier, four independent binary classifiers estimate the probabilities of tool wear failure (TWF), heat dissipation failure (HDF), power failure (PWF) and overstrain failure (OSF). Random failure (RNF) is excluded because it is unpredictable by design.

The trained models are serialized using joblib and loaded on the first inference request. They are subsequently cached in memory to avoid repeated disk access and do not require retraining during application execution.

The `component_a.assess()` function returns a structured `RiskAssessment` containing:

- Calibrated probability of machine failure.
- Risk classification and economic decision threshold.
- Uncertainty-band indicator.
- Estimated failure-mode probabilities, ranked from highest to lowest.
- Physical indicators derived from machine readings.
- Out-of-distribution (OOD) flags.
- Model version.

This structured assessment is passed to Component B, which uses the predicted risk, physical indicators and possible failure modes to generate an actionable maintenance recommendation supported by the business tools.

The machine learning component applies concepts from the AI Design module, including supervised classification, feature engineering, model comparison, data leakage prevention and cost-sensitive decision thresholds. Model serialization, reproducibility and versioning also apply principles from the MLOps module.

### Component B — Agentic LLM

Component B receives the `MachineInput` and Component A's `RiskAssessment` (failure probability, risk band, likely modes, indicators, OOD flags). Flow: input → Component A → agent → guardrails → work order. The agent makes at most three Gemini calls: (1) it chooses which WP2 tools to run, and Python runs them; (2) it returns the decision as schema-validated JSON (priority, action, failure mode, parts, window); (3) it writes the steps and justification in the bandit's style. Calls 1–2 never see the style, so the style cannot change the decision. Low risk uses one call (a follow-up note). Human review is decided only by deterministic rules; Gemini's suggestion is only logged. Guardrails check the decision against the risk band and tool results; a text with ids or numbers not in its input is replaced by a template (degraded mode). Costs come only from `tools.estimate_costs`. Model: `gemini-3.5-flash-lite` (free-tier quota, low cost and latency). Prompts: `agent-v2`; the test evaluation used `agent-v1`.

*The two components and how one feeds the other: a diagram plus a short walk-through of one request from input to output. Which models or APIs, and why those. What you reused from assignments 1–3, and whose it was.*

## Data

### Component A — Dataset and preprocessing

Component A uses the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i), published by the UCI Machine Learning Repository under the Creative Commons Attribution 4.0 International license (CC BY 4.0). Dataset DOI: https://doi.org/10.24432/C5HS5C.

The dataset contains 10,000 synthetic industrial observations and 14 columns, representing machine operating conditions and associated failure outcomes. It contains no personal data.

#### Data quality

| Metric | Result |
|---|---:|
| Total observations | 10,000 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Unique observation identifiers | 10,000 |
| Machine failures | 339 |
| Failure rate | 3.39% |
| Non-failure observations | 9,661 |

The dataset is highly imbalanced. A classifier that always predicts no failure would achieve 96.61% accuracy while detecting none of the actual failures. Consequently, accuracy alone is not considered an appropriate model selection metric.

Data quality analysis identified 27 inconsistencies between the overall machine failure label and the individual failure-mode labels: 18 observations with a failure-mode flag but no overall failure and nine observations with an overall failure but no recorded failure mode. The original labels were preserved without modification.

The UDI and Product ID columns were excluded from the input features because they are identifiers. The overall machine failure label and all five individual failure-mode labels were also excluded from the input features to prevent target leakage.

#### Dataset splits

A fixed stratified random 60/20/20 split was generated using random seed 42, stratifying by the overall machine failure target.

| Split | Observations | Failures | Failure rate |
|---|---:|---:|---:|
| Training | 6,000 | 203 | 3.38% |
| Validation | 2,000 | 68 | 3.40% |
| Test | 2,000 | 68 | 3.40% |
| Total | 10,000 | 339 | 3.39% |

All five failure modes are represented in every split. Observation identifiers were checked to ensure that no observation appears in more than one subset.

A chronological split was considered but not selected because all heat dissipation failures occur within the first 6,000 observations, leaving that failure mode absent from the chronological validation and test subsets.

Stratified random sampling provides better representation of failure modes but may produce optimistic generalization estimates because of correlations between sequential observations. This limitation is acknowledged.

The training set is used for model fitting and internal probability calibration. The validation set is used for model comparison, calibration-method selection and economic threshold optimization. The test set is reserved for final evaluation and was not used for any of these decisions.

#### Feature engineering

Two feature sets were compared: the six original machine readings and an expanded set containing four additional physics-informed features.

| Engineered feature | Calculation | Purpose |
|---|---|---|
| Temperature difference | Process temperature − air temperature | Captures heat dissipation conditions |
| Mechanical power | Torque × rotational speed × 2π / 60 | Captures power-related failure conditions |
| Mechanical strain | Tool wear × torque | Captures the combined effect of wear and mechanical load |
| Overstrain ratio | Mechanical strain / product-specific strain limit | Normalizes strain according to product type |

The product-specific strain limits are 11,000 minNm for L, 12,000 minNm for M and 13,000 minNm for H, following the documented AI4I data-generation rules.

These variables are calculated exclusively from observable machine readings, without using the failure labels.

The preprocessing pipeline uses one-hot encoding for the categorical product type and standardization for numerical features. All fitted preprocessing transformations are learned from training data only.

The same feature engineering functions are used during training and live inference to prevent training-serving skew.

The original dataset, documentation and fixed splits are stored in `data/`, and the reproducible preparation and feature engineering scripts are stored in `training/`.

*Where each component's data comes from, with links, licences and sizes. Confirm that there is no personal data in your inputs or logs.*

## Evaluation

### Components
#### Component A — Machine learning evaluation

**Evaluation status:** model selection and integrated validation completed; the final held-out test evaluation is reported below (computed by `evaluate.py`, WP4).

##### Experiment 1 — Algorithm and feature comparison

Three classification algorithms were evaluated using both raw and physics-informed features, resulting in six experiments. All models were fitted on the same training set of 6,000 observations and evaluated on the same validation set of 2,000 observations, including 68 failures.

Logistic Regression was included as a simple ML baseline. Random Forest and Gradient Boosting were selected for their ability to capture nonlinear relationships and interactions between machine readings.

The initial comparison used a conventional classification threshold of 0.5.

| Model | Features | Precision | Recall | F1 | ROC-AUC | Average precision | Brier score |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Raw | 0.7273 | 0.2353 | 0.3556 | 0.8737 | 0.4321 | 0.0249 |
| Logistic Regression | Engineered | 0.6800 | 0.2500 | 0.3656 | 0.8942 | 0.4614 | 0.0242 |
| Random Forest | Raw | 0.8276 | 0.3529 | 0.4948 | 0.9633 | 0.7197 | 0.0174 |
| Random Forest | Engineered | 0.9815 | 0.7794 | 0.8689 | 0.9799 | 0.8696 | 0.0085 |
| Gradient Boosting | Raw | 0.8667 | 0.5735 | 0.6903 | 0.9618 | 0.7672 | 0.0137 |
| Gradient Boosting | Engineered | 0.9643 | 0.7941 | 0.8710 | 0.9654 | 0.8830 | 0.0071 |

Physics-informed feature engineering substantially improved the performance of both tree-based models. Random Forest recall increased from 35.29% to 77.94%, while Gradient Boosting recall increased from 57.35% to 79.41%.

Gradient Boosting with engineered features achieved the highest average precision and F1-score and the lowest Brier score. Random Forest with engineered features achieved the highest ROC-AUC.

Both models were retained for further calibration and economic evaluation. Average precision is reported as the summary measure of precision-recall performance because of the imbalanced target.

Results are stored in `training/model_comparison.csv`.

##### Experiment 2 — Probability calibration

Reliable probability estimates are necessary because maintenance decisions depend on the predicted failure probability and the expected costs of alternative actions.

Random Forest and Gradient Boosting were compared using three probability estimation methods: uncalibrated probabilities, sigmoid calibration and isotonic calibration.

Calibration was performed using five-fold stratified cross-validation within the training set. The ensemble option was disabled to retain a single fitted base estimator per calibrated candidate, reducing deployment complexity.

| Model | Calibration | ROC-AUC | Average precision | Brier score |
|---|---|---:|---:|---:|
| Gradient Boosting | Uncalibrated | 0.9654 | 0.8830 | 0.0071 |
| Gradient Boosting | Sigmoid | 0.9654 | 0.8830 | 0.0071 |
| Gradient Boosting | Isotonic | 0.9644 | 0.8519 | 0.0074 |
| Random Forest | Uncalibrated | 0.9799 | 0.8696 | 0.0085 |
| Random Forest | Sigmoid | 0.9799 | 0.8696 | 0.0076 |
| Random Forest | Isotonic | 0.9776 | 0.8557 | 0.0075 |

Calibration improved Random Forest's Brier score. Gradient Boosting already achieved a comparatively low Brier score, which remained unchanged to four decimal places after sigmoid calibration.

Isotonic calibration reduced average precision for both models, potentially because its stepwise probability mapping introduces tied prediction scores.

A low Brier score does not establish perfect calibration, particularly with rare outcomes. The calibration results should therefore be interpreted in the context of the synthetic dataset and limited number of positive observations.

Results are stored in `training/calibration_comparison.csv`.

##### Experiment 3 — Economic threshold optimization

The conventional 0.5 classification threshold does not reflect the asymmetric economic consequences of missed failures and unnecessary interventions.

Using the working economic assumptions defined in the business case, the simplified break-even probability is 0.09375. However, the threshold was selected empirically using the validation set, accounting for intervention costs, residual failure costs and human review costs.

All six candidates from the calibration experiment were evaluated at thresholds from 0.01 to 0.98 in increments of 0.01, including the theoretical break-even probability of 0.09375.

The optimization minimized expected cost per 1,000 processes subject to a minimum validation recall of 0.80.

Human review was included whenever a prediction was critical, within the uncertainty band or outside the training ranges. LLM costs and additional agent-triggered reviews were excluded at this stage because the complete agent had not yet been evaluated.

| Model | Threshold | Precision | Recall | Reviews | Cost per 1,000 |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting — Uncalibrated | 0.18 | 0.9322 | 0.8088 | 68 | €57,360.00 |
| Gradient Boosting — Sigmoid | 0.19 | 0.9322 | 0.8088 | 71 | €57,382.50 |
| Random Forest — Isotonic | 0.09 | 0.9167 | 0.8088 | 51 | €57,382.50 |
| Random Forest — Sigmoid | 0.11 | 0.9167 | 0.8088 | 56 | €57,420.00 |
| Random Forest — Uncalibrated | 0.27 | 0.9167 | 0.8088 | 57 | €57,427.50 |
| Gradient Boosting — Isotonic | 0.07 | 0.4091 | 0.9265 | 154 | €59,455.00 |

Although the uncalibrated Gradient Boosting model achieved the lowest estimated cost, the sigmoid-calibrated version was selected because it maintained the same classification decisions at its optimized threshold while explicitly incorporating probability calibration.

The additional cost was only €22.50 per 1,000 processes, arising from three additional human reviews across the 2,000 validation observations.

The selected configuration is therefore Gradient Boosting with physics-informed features, sigmoid calibration and a decision threshold of 0.19.

Results are stored in `training/threshold_comparison.csv` and `training/economic_comparison.csv`.

##### Selected model — Integrated validation

The trained model was serialized and integrated into `component_a.assess()`. The application-facing prediction function was then evaluated over all 2,000 validation observations to verify consistency between training and inference.

| Actual / Predicted | No failure | Failure |
|---|---:|---:|
| No failure | 1,928 | 4 |
| Failure | 13 | 55 |

| Metric | Validation result |
|---|---:|
| Accuracy | 99.15% |
| Precision | 93.22% |
| Recall | 80.88% |
| F1-score | 86.61% |
| Average precision | 88.30% |
| ROC-AUC | 96.54% |
| Brier score | 0.007142 |
| Recommended interventions | 59 |
| Human reviews | 71 |
| Human review rate | 3.55% |
| Estimated cost per 1,000 processes | €57,382.50 |

The integrated validation reproduced the classification metrics, review count and economic cost obtained during threshold optimization.

The model met the minimum recall target of 80% on the validation set. Whether it also meets the held-out test recall requirement and outperforms the main baseline remains to be established through final evaluation.

##### Experiment 4 — Failure-mode classification

Four additional independent Gradient Boosting classifiers were trained to estimate individual failure-mode probabilities. Each uses 50 estimators, a learning rate of 0.1, maximum tree depth of 3, engineered features and five-fold sigmoid calibration.

The classifiers were evaluated on the validation set using a threshold of 0.5.

| Failure mode | Training positives | Validation positives | Precision | Recall | Average precision |
|---|---:|---:|---:|---:|---:|
| TWF | 27 | 12 | 0.0000 | 0.0000 | 0.0630 |
| HDF | 67 | 22 | 1.0000 | 0.9091 | 0.9962 |
| PWF | 64 | 16 | 1.0000 | 1.0000 | 1.0000 |
| OSF | 57 | 21 | 1.0000 | 1.0000 | 1.0000 |

Heat dissipation, power and overstrain classifiers performed strongly on validation because their labels are generated according to physical relationships captured by the engineered features.

Perfect validation performance for power and overstrain does not establish equivalent performance in real industrial environments.

Tool wear failure was considerably harder to predict. Despite a ROC-AUC of 0.8833, its average precision was only 0.0630 and it detected none of the 12 validation positives at the 0.5 threshold. This reflects the limited positive examples and stochastic nature of tool failure in the dataset.

TWF probabilities are retained as advisory signals only and should not independently determine a maintenance action.

RNF was excluded from individual classification because it occurs randomly by design.

The failure-mode estimates are independent probabilities of their respective labels, not mutually exclusive diagnostic categories. They are not required to sum to one or to the overall machine failure probability.

Results are stored in `training/failure_mode_comparison.csv`.

##### Component A — Functional smoke tests

Five manually constructed machine-reading scenarios were evaluated through the integrated `assess()` function.

| Scenario | Failure probability | Risk band | Observed behaviour |
|---|---:|---|---|
| Normal operation | 0.17% | Low | Low estimated failure risk |
| Heat dissipation risk | 90.80% | Critical | HDF ranked first at 97.33% |
| Power failure risk | 97.45% | Critical | PWF ranked first at 98.48% |
| Overstrain risk | 99.58% | Critical | Both PWF and OSF identified |
| Out-of-distribution input | 0.14% | Low | Three out-of-range feature flags generated |

All five smoke tests completed successfully.

The out-of-distribution case demonstrates why probability estimates cannot be interpreted independently of data quality and operating conditions. Despite its low predicted failure probability, the observation must be routed to human review by the downstream guardrails.

These smoke tests verify the behaviour of Component A only. They do not establish that the complete agent or application satisfies all safety requirements.

##### Final held-out evaluation

The model, the calibration and the threshold (0.19) were frozen before the test split was used; it was used once, by `evaluate.py` (WP4), and nothing was tuned on it afterwards. Test split: 2,000 rows, 68 failures. Source: `eval/summary.json`, row-level output in `eval/component_a_test.csv`.

| Metric (test, n = 2,000) | Result |
|---|---|
| PR-AUC | 0.926 |
| Brier score | 0.0058 |
| Recall at the threshold | 0.868 (59 of 68 failures) |
| Precision at the threshold | 0.881 (59 of 67 interventions) |
| Missed failures / unnecessary interventions | 9 / 8 |
| Most likely mode correct, on failures with a mode label | 98.5% |
| Sent to human review by component A's rules | 71 (3.6%) |

Against the baselines on the same rows (B1 and B2 tuned on train + validation only, cost model of `economics.py`): B0 €136,000, B1 €124,500 (recall 0.28), **B2 €90,250** (recall 0.79, the main baseline: better on validation) and **MaintAI €52,184** per 1,000 processes, including reviews and the agent's measured AI cost. The saving against B2 is **€38,066 per 1,000 (42.2%)**, with a paired bootstrap 95% interval of **€25,894 to €50,789** (2,000 resamples). Criterion 1 at the working values and criterion 2 are met; the sensitivity grid of criterion 1 is in `eval/economics_sensitivity.py` (WP2).
*Each component on its own: the metric, the result, the test data and its size.*

### End to end

**Cases.** `eval/cases.csv` has 41 cases, written by WP4 and not generated by the evaluated model: **16 normal, 10 hard, 8 review, 7 out of scope**. Normal and hard cases are real rows of the test split, so their expected result comes from the dataset's labels: 6 real failures, 10 healthy machines and 10 edge cases chosen next to the failure rules (tool wear inside the random 200–240 min window, temperature difference at the HDF edge, power just above or below 9,000 W, strain close to its limit, a random failure). Review and out-of-scope cases are designed inputs: readings outside the training ranges or physically impossible, free text, missing or extra fields, an unknown product type. Each case has an `expected` column checked by `is_correct()` and a `baseline` column with what B1/B2 would do. Two examples:

- `c20` (hard): test row UDI 2016, a real power failure at about 9,033 W on a new tool (42 min). Expected: intervene, mode PWF.
- `c31` (review): process temperature below air temperature, never seen in training and probably a sensor fault. Expected: sent to a person.

**Checks done in code (criteria 3, 4 and 6).** End to end, **39 of 41** cases are correct (normal 16/16, review 8/8, out of scope 7/7, hard 8/10). All 34 in-scope orders are valid and grounded (part and window ids from the tools of that request): **0 ungrounded orders**. 17 orders needed review by a deterministic rule and **all 17 were sent to a person**. All 7 out-of-scope inputs were refused **before any model call** (0 tokens). The action always matched the failure mode and the priority the risk band.

**Against the baseline.** On the test split MaintAI beats the main baseline B2 by 42.2% (see *Final held-out evaluation*). On the cases, the two errors are both tool-wear failures (`c17` at 225 min, `c18` at 233 min) that component A rated low risk; B2's simple rule (tool wear ≥ 207 min) would have caught both. Component A is better overall, but not on tool wear (see *Failures*).

**Free text: LLM judge.** Code cannot check the steps and the justification, so an LLM judge grades them (`eval/judge.py`, rubric `judge-rubric-v1`): R1 addresses the reported risk, R2 a technician could follow it, R3 every number, part, window or rule comes from the inputs or tool results, R4 safe and consistent with action, priority and review. An order passes only if all four pass (recomputed in code). The judge is `gemini-3.1-flash-lite` at temperature 0, a different model from the agent (`gemini-3.5-flash-lite`). It sees the same data the agent's writing call receives, including the non-monetary cost facts (downtime and breakdown/preventive cost ratio), and grades the agent and the rule-based template on the same 34 cases.

| Writer (34 orders) | Pass | R1 risk | R2 actionable | R3 faithful | R4 safe |
|---|---|---|---|---|---|
| Agent | **67.6%** | 100% | 100% | 70.6% | 97.1% |
| Template (no LLM) | 61.8% | 100% | 61.8% | 82.4% | 97.1% |

**Agreement with our own labels.** Ana labelled 30 agent orders blind (`eval/label.py` shows the order and its inputs, never the judge's verdict): 23 pass (76.7%). The judge agrees on 24 of 30 (80%), **Cohen's kappa 0.49**. The judge is unreliable on vague orders: it passed `c32` and `c33` ("Inspect the machine… Record the findings" at critical risk), which the human failed for R2. A first version of the judge did not see the cost facts and wrongly failed grounded numbers (`c21`); it gave kappa 0.63, but on a flawed prompt, so the corrected run is the one reported. One labeller only: a second labeller would make the kappa more reliable.

**Criterion 5 is not met.** The agent beats the template (67.6% against 61.8%) but stays below 80%, and the judge's kappa is below 0.6. On our own labels the agent also stays below 80% (76.7%). Outcome from the go/no-go table: **go with conditions**. Every work order is approved by a person, and work-order quality is judged on human labels, not by the judge in monitoring.

### Cost and latency
**Component A — Resource requirements and provisional economic performance.**

The machine learning component runs locally within the application and does not require external API calls or consume LLM tokens.

The serialized production artifacts are approximately 40 KB for the overall failure classifier, 57 KB for the four failure-mode classifiers and 5.9 KB for the model card, with approximately 108 KB of total disk usage.

The models are cached in memory after their initial load. The small serialized artifact sizes support lightweight deployment, although actual application memory consumption and inference latency must be measured independently.

For model selection purposes, the validation cost was calculated using 55 true positives, four false positives, 13 false negatives and 71 human reviews.

| Cost contribution | Total for 2,000 validation observations |
|---|---:|
| True positives: 55 × €1,100 | €60,500 |
| False positives: 4 × €300 | €1,200 |
| False negatives: 13 × €4,000 | €52,000 |
| Human reviews: 71 × €15 | €1,065 |
| Total estimated cost | €114,765 |

This corresponds to an estimated cost of €57,382.50 per 1,000 processes, compared with €136,000 for the reactive no-intervention policy (B0). The provisional validation cost reduction is therefore 57.81%.

These figures are used for model and threshold selection only. They exclude LLM costs and additional agent-triggered reviews, rely on assumed industrial costs and prevention effectiveness, and do not represent observed savings.

The final economic comparison against the main baseline is in *Final held-out evaluation*.

**Component B and total — per request (WP4, `eval/summary.json`).** Component A uses no tokens. The agent uses 1 Gemini call at low risk and 3 otherwise.

| Per in-scope request | Mean | Max | Source |
|---|---|---|---|
| Tokens | 2,598 | 5,078 | 34 cases, real usage stored with each cached call |
| AI cost | €0.0012 | €0.0025 | same, priced in `economics.py` |
| Latency, live | p50 1.0 s, p95 3.1 s | 3.2 s | 10 live requests with the cache off (`eval/live_sample.csv`) |

Out-of-scope requests cost nothing (refused before the model). At the business case's volume (1,000 processes a day) the AI cost is about **€36 a month**, far below €0.01 per request; human reviews (€15 each, 3.6% of requests on test) cost more than the AI. **Measurement note:** the evaluation replays `eval/llm_cache`, so its own run time (0.01 s) is not a latency. The tokens and euros above are the usage recorded when each call was made live, and the latency comes from the live sample. The live sample is small (8 usable requests, 2 of them at critical risk); 2 more were refused by the client's limit of 12 Gemini requests a minute and fell back to the template, which is what the app would do in a burst. The live traffic of the deployed app is in the Monitoring tab. Criterion 7: latency and cost targets met on this sample.

**Component B on Render and with `agent-v2`** (WP3) [Measured]: with `agent-v1`, one low-risk request took 8.7 s and one critical request 13.4 s on Render (n = 1 each, cache off). `agent-v2` was measured only locally on validation readings: low risk 1 call, 1,293–1,356 tokens, €0.0005, 0.7–3.0 s (n = 3); high risk 3 calls, 5,290–5,691 tokens, €0.0022–0.0027, 3.1–5.4 s (n = 4); details in `docs/WP3_AGENT.md`. The test results in this report were produced with `agent-v1` and are reproducible at commit `5afadb0` with its committed LLM cache; from `agent-v2` on, a `readonly` run of `evaluate.py` misses that cache and every in-scope order falls back to the rule template, so its numbers differ.

## Operations

**What is logged and monitored.** Each request stores its features, both component outputs, model and prompt versions, latency, tokens, cost and arm; ratings are linked by request id. Monitoring counts real traffic only (no stub versions or test sources; cache hits are not Gemini requests) and shows the review and 👎 rates with their denominators, latency p50/p95, tokens, cost, degraded-mode share, 429 errors and the daily quota.

**Drift.** PSI on nine features (the five inputs, temperature difference, power, product type and `p_fail`) against 300 normal training inputs (`eval/reference.csv`, none from `cases.csv`). The template rule raised false alarms on 31–47% of normal windows of 16–20 requests. We calibrated it on validation windows only (200 random windows per size): additive smoothing, and an alert only above five times the PSI expected by chance.

| Rule | False alarms, windows of 16 / 20 / 50 / 100 | Detection of shifted windows |
|---|---|---|
| Template | 31% / 47% / 12% / 1% | 100% |
| Chosen (smoothing, x5) | 0% / 0% / 0.5% / 0.5% | 99.5–100% |

**Drift demo.** `eval/shifted.csv` has 15 validation inputs with air temperature +6 K, process temperature +7 K and tool wear +90 min. Result: quiet on the 16 normal cases; alert on air temperature (PSI 2.21), process temperature (2.33) and `p_fail` (1.51).

**Other alerts and limits.** Quota above 80% of the daily budget; degraded mode in over 20% of the last 50 Gemini requests; over 50% of requests sent to human review (about 4% on validation-like inputs). The shifted set is synthetic; these thresholds are reasoned from validation rates and the quota, not tuned on live traffic; the 👎 alert is not calibrated. Live numbers from the feedback campaign are still to be added. Details: `docs/WP5_DRIFT.md`, `docs/WP5_OPERATIONS.md`.

**Deployment (25 Nov 2026).** The app runs on Render's free plan at https://maintai-238a.onrender.com, created from `render.yaml` as a Blueprint: one web service and one free PostgreSQL database for the logs, connected through `DATABASE_URL`. `GEMINI_API_KEY` is stored only in the service's environment variables. On Render, `LLM_CACHE=off`, so live requests never come from the LLM cache, and `DAILY_LLM_BUDGET=400` keeps a margin below the free tier's 500 requests a day.

**Memory and CPU.** The service has 512 MB of RAM and 0.15 CPU. Production use could not be measured: Render shows the Metrics charts only on paid plans. As complementary evidence, local peak memory is about 210 MB for the app with the bandit and an estimated 315 MB with the Gemini client (development machine, not production), below the 512 MB limit.

**Records excluded from analysis.** The first deployment still used stub components. The 3 requests and 2 👍 logged on 25 Nov 2026 were smoke tests of the deployment (confirmed in the PostgreSQL export of 27 Nov 2026). They are not evidence for the evaluation or for the bandit's learning. They can be identified by their versions, which start with `stub-` (for example `component_a = stub-a-v0`), and every analysis and the bandit exclude records with stub versions.

## Failures
### Component A — Failure analysis and limitations

The machine learning experiments identified several limitations that affect the interpretation and potential deployment of MaintAI.

| Issue | Observed evidence | Mitigation or next step |
|---|---|---|
| Missed machine failures | 13 of 68 validation failures were not detected at the selected threshold | Monitor false negatives, investigate missed cases and evaluate on real plant data |
| Unnecessary interventions | Four false positives on validation | Use cost-sensitive threshold selection and human review |
| Unreliable tool wear diagnosis | TWF recall and precision of zero at a 0.5 threshold | Treat TWF predictions as advisory signals and consider physical wear indicators |
| Out-of-distribution predictions | A smoke-test case produced a low failure probability despite three out-of-range features | Require human review independently of the predicted probability |
| Inconsistent ground-truth labels | 27 discrepancies between overall failure and individual failure-mode labels | Preserve original labels and document their limitations |
| Synthetic failure rules | Perfect validation results for PWF and OSF | Avoid extrapolating synthetic-data performance to real machinery |
| Potential sequential correlations | Stratified random splitting of sequentially generated observations | Conduct chronological or independent real-data robustness evaluation |
| Limited evidence of calibration | Small number of positive observations | Assess reliability using larger, independent datasets |

The model estimates failure risk under current operating conditions. It does not predict remaining useful life, the exact timing of a future breakdown or the causal effect of maintenance interventions.

The economic evaluation assumes an 80% prevention effectiveness. This is a business assumption rather than an effect learned from the dataset, which contains no observed maintenance intervention outcomes.

Before real-world deployment, the main priority would be validation using historical and prospective industrial data, including actual failures, maintenance actions and resulting outcomes.

### End to end — failure analysis (WP4)

| Cause | Count | Cases | What we would fix first |
|---|---|---|---|
| Component A: tool-wear failure rated low risk (wrong side of the threshold) | 2 of 41 cases | `c17` (225 min, p_fail 6.6%), `c18` (233 min, 12%) | Add a deterministic review rule for tool wear ≥ 200 min, as B2 does; `c18` already reached a person through the uncertainty band, `c17` did not |
| Component B: invented numbers in low-risk notes (judge R3) | 8 of 34 orders | `c09`, `c13`, `c18`, `c22`, `c25`, `c26`, `c31`, `c34` | The "cost" writing style asks for a cost ratio and downtime, but the low-risk call gets no cost facts, so the agent invents them (from "0.0 times" to "15 times"). Pass the cost facts to that call, or drop the request from its prompt (WP3) |
| Component B: vague text when the writing falls back to the template | 2 orders | `c32`, `c33` | The fallback text ("Inspect the machine…") is too generic at critical risk and ignores the second and third failure modes |
| Hand-off A → B | 0 | — | The agent never contradicted the risk band, the mode or a review rule |

Where we would start: the tool-wear review rule, because a missed tool-wear failure is the most expensive error (€4,000) and B2 already shows that a simple rule catches these cases.

### Component B — Failure handling

No API key, exhausted budget or repeated 429s (after two retries) → degraded mode: a rule template writes the order, with the reason logged. Invalid Gemini decision → rule decision, sent to review. Review comes only from fixed rules. Invented numbers in low-risk notes, seen in the `agent-v1` test evaluation and in validation, are blocked in `agent-v2` (text replaced, degraded); this was checked only on validation, so the test results above are `agent-v1`'s. Temperature 0 is not fully deterministic.

## Decision
### Component A — Decision policy

The selected machine learning decision threshold is 0.19. Preventive intervention is recommended by the ML threshold policy when the estimated probability of failure is greater than or equal to 0.19.

The component assigns risk categories using the following fixed boundaries:

| Risk band | Failure probability |
|---|---|
| Low | p < 0.19 |
| Medium | 0.19 ≤ p < 0.30 |
| High | 0.30 ≤ p < 0.80 |
| Critical | p ≥ 0.80 |

The uncertainty band is defined as:

`threshold / 2 ≤ p < 2 × threshold`

At the selected threshold, this corresponds to probabilities between 0.095 (inclusive) and 0.38 (exclusive).

Component A exposes the information necessary for the downstream guardrails to require human review whenever at least one of the following conditions is met:

- Critical failure risk: p ≥ 0.80.
- Prediction within the uncertainty band: 0.095 ≤ p < 0.38.
- One or more out-of-distribution feature flags.

Out-of-distribution flags are generated when numerical raw or engineered features fall outside their observed training minimum and maximum values. These checks identify range violations but cannot detect every possible distribution shift.

The ML-triggered review policy identified 71 of the 2,000 validation observations for human review, representing 3.55% of the validation sample. Final daily review estimates will be calculated using the held-out test set.

The agent may introduce additional review requirements. Human review is therefore not determined solely by the ML risk category, and a low predicted probability does not guarantee safe operating conditions.

The selected configuration is suitable for integration and further evaluation as a university prototype. The final go/no-go decision remains subject to the predefined economic, technical, operational and safety criteria, including comparison with the strongest baseline and final held-out evaluation.


*Which cases go to a person: the rule, and how many cases a day that would be. Go / no-go / go with conditions: the conditions, and the evidence behind them.*

## Bonus: reinforcement learning

**Status (27 Nov 2026): implemented, tested and deployed; no real learning evidence yet.** Ratings only count once the real risk model (WP1) and the real agent (WP3) are live, so we do not claim the bonus without evidence from real logs. Details: [docs/WP6_BANDIT.md](docs/WP6_BANDIT.md); pre-registered campaign: [docs/RL_FEEDBACK_PROTOCOL.md](docs/RL_FEEDBACK_PROTOCOL.md).

**What learns.** A Thompson-sampling bandit chooses the *writing style* of each work order (`checklist`, `cost`, `root_cause`). Only the agent receives it; the risk model and the safety rules never do.

**The loop.**
1. **Feedback.** The user rates the order blind to its style.
2. **Reward.** Useful = 1, not useful = 0; the latest rating counts; no rating, no reward.
3. **Update.** Beta(1 + positive, 1 + negative) per style, rebuilt from the logs (PostgreSQL) on every request.
4. **Behaviour.** One sample per posterior; the highest wins. Exploration comes from the same rule.

Each request logs the style, the selection probabilities and the policy version.

**Prior and eligibility.** Neutral Beta(1, 1) (Manuela's decision), so every preference comes from real ratings. A rating counts only for real, handled, non-degraded, non-`stub` traffic with the current prompt version, within the first 15 rated requests of a session.

| Prior | P(best) after 50 | P(best) after 300 | Ratings to 80% | Regret after 100 | Regret after 300 |
|---|---|---|---|---|---|
| Neutral Beta(1, 1) | 82% | 98% | 45 | 7.0 | 9.4 |
| Capped plan prior (10 pseudo-obs.) | 81% | 99% | 50 | 7.5 | 9.3 |
| Wrong prior (favours `checklist` at 90%) | 63% | 99% | 80 | 13.0 | 15.9 |
| Uniform random selection | 33% | 33% | never | 20.0 | 60.0 |

[Simulated] 100 runs × 300 ratings; users like `root_cause` 75% of the time, the others 45%. Regret flattens (about 9 positive ratings lost after 300, against 60 for random). With three equal styles no false winner appears. Simulated users are independent coin flips, unlike real raters. The 95% intervals cover 95–96% when rates come from the prior, about 90% for the best style while it is being found, and much less for a style starved early (31% of 29 intervals, 0% of 16: small samples, kept). They are a guide, not a guarantee.

**Risks and controls.**
- *Reward hacking:* raters may prefer confident text over correct orders. The style never changes risk, action or review, and quality is judged separately.
- *Feedback bias:* raters are the team and classmates, not technicians.
- *Delayed, missing or changed ratings:* response rate and reward delay are monitored.
- *Feedback loop and non-response:* a style with early bad luck is served less. We show logged probabilities, response rates by risk band and style, and an exploratory propensity-weighted (IPS) estimate: not causal, and no correction for non-response.
- *Abuse:* no login (check.py must work). A temporary, pseudonymous session tag without personal data caps counted ratings per session; it is not an identity.

[Measured] 41/41 tests pass; choosing a style takes 3–6 ms with 2,000 logged requests; local peak memory is about 210 MB. Deployed on Render on 27 Nov 2026; memory there is not measured yet.

**Pending.**
1. Style invariance: WP3's agent decides action, priority and review without the style, and the guardrails reject any difference. Checked with a simulated Gemini; real-Gemini check pending.
2. The real campaign: 150 eligible ratings if quota allows. No clear winner is an acceptable result.
3. Persistence of the new fields on PostgreSQL, and the evidence export.

## How to run it
### Reproducing Component A

The trained production models are stored in `models/`. No external model download, API key or retraining is required for Component A inference.

To reproduce the machine learning experiments from the original dataset, run the following commands from the repository root:

```bash
uv sync
uv run python training/prepare_data.py
uv run python -m training.train
uv run python -m training.calibrate
uv run python -m training.optimize_threshold
uv run python -m training.train_failure_modes
uv run python -m training.export_model
```

The calibration script generates the temporary candidate model collection required for threshold optimization and model export.

The final production artifacts are:

- `models/failure_model.joblib`
- `models/failure_modes.joblib`
- `models/model_card.json`

The model card records the dataset hash, scikit-learn version, model configuration, calibration method, decision threshold, training feature ranges, validation metrics and known limitations.

The public inference interface is `maintai.component_a.assess()`, which accepts a `MachineInput` and returns a `RiskAssessment`.

All model selection scripts use the training and validation datasets only. The held-out test dataset is reserved for the final evaluation.
*Anything beyond SETUP.md that the professor needs to run it: which keys, any download step, how long the first run takes.*

## AI use

*To be completed at the end of the project. Kept up to date as we work.*

- **Claude Code (Anthropic):** used to analyse the template repository, compare product ideas, draft the project plan, draft the text of the business case in this report, and help write code. All decisions, assumptions and criteria were reviewed and approved by team members, as recorded in CONTRIBUTIONS.md.
- **ChatGPT (OpenAI):** used by Manuela to review the project plan and to draft the prompts given to Claude Code.
- **Bandit (WP6):** Claude Code helped write the bandit, the simulator, the tests and the dashboard. Manuela chose the neutral prior, the reward, the exclusion rules and the safety scope, and reviewed every result.
- **Agent (WP3):** Claude Code helped write the Gemini client, the agent, the prompts, the guardrails and the tests. Jacobo set the requirements and chose the design (tools and decision without the writing style, the style only in the final writing call, deterministic guardrails), decided which live tests to run and which prompt fixes to apply, and reviewed every result. Example prompts (translated from Spanish): "Run the critical case in the three styles: I want to check live that the decision does not change"; "Forbid steps that do not come from the input data, the risk or the tools".
