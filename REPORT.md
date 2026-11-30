# Group Assignment Report

- **Team** (Blackboard group name):
- **Section**: [BBADBA 5A | BBADBA 5B | PPLEDBA 5A]
- **App URL** (on Render):
- **Final commit** (tag `final`):

*At most about 3,000 words, tables excluded. Members and who did what go in CONTRIBUTIONS.md.*

## Business case

*Owner: Tomás.*

**Who uses it.** The student success office of a Portuguese public polytechnic: the coordinator and a small team of tutors. About 400 new students enter each year (362–571 per cohort in the data).

**Decision it supports.** At the end of each student's 1st semester the office decides, student by student, whether to intervene, **with which intervention** (academic tutoring, financial support and scholarship advice, career and programme guidance, mentoring for mature and working students, or nothing), with what priority, and which cases a tutor should look at before acting. Tutor time and intervention places are limited (`components/interventions.json`), so the office cannot offer everything to everyone.

**What happens today (the baseline).** The office reads the 1st-semester grade sheet and offers academic tutoring to every student who **failed two or more units**. Nobody else is contacted, and everyone flagged gets the same intervention, whatever the cause of their difficulty. This is the rule the product has to beat: it is simple and cheap, but it is blind to students who pass their units and still leave (money, wrong programme, work and family), and it gives academic tutoring to students whose problem is not academic.

**Success metric.** Expected cost per student of the whole decision, in euros, against the baseline on the same students. Behind it: share of dropouts reached (recall), share of interventions wasted on students who would have graduated, share of cases sent to review (must fit tutor capacity: at most 15% of a cohort), and, for the agent, the share of cases where the proposed intervention matches the cause (end-to-end evaluation).

**Assumptions behind the euros.**

| Item | Value | Basis |
|---|---|---|
| Missed dropout (FN) | €3,000 | Remaining tuition and per-student funding lost when a student leaves after the 1st year (assignment 1) |
| Intervention offered to a student who would have graduated (FP) | €300 | One semester of tutoring time; catalogue costs range €150–400 |
| A tutor reviewing one case | €10 | 20 minutes at €30/h fully loaded |
| Intervention effectiveness | 100% in the headline, 50% and 33% as sensitivity | The headline assumes an intervention reached in time keeps the student; the real rate is unknown, so the FN cost is scaled down |
| Tutor decision on a reviewed case | Always right | Optimistic: the review band's saving (€120,600 → €96,410) assumes the tutor intervenes exactly with the reviewed students who would drop out. The end-to-end evaluation should check how much of that holds |

**Rough value.** On the two untouched test cohorts (2016–2017, 638 students with a known outcome, 34% dropouts), cost of each policy:

| Policy | Students contacted | Dropouts reached | Cost (€) | €/student |
|---|---|---|---|---|
| Today: tutoring if ≥ 2 failed units | 27% | 69% | 210,300 | 330 |
| Intervene with everyone | 100% | 100% | 125,700 | 197 |
| Component A alone (threshold 0.12) | 54% | 89% | 120,600 | 189 |
| **Component A + review band 0.12–0.22** | 41% (38% directly, 3% after a tutor's review; 16% of all students reviewed) | 89% | **96,410** | **151** |

Against today's rule, the product saves about **€114,000 on these two cohorts, roughly €57,000 a year** for one cohort of ~400 students. The value holds when interventions work less often than assumed: with 50% effectiveness the product costs €58,540 against €108,300 for today's rule, and with 33% it costs €42,800 against €74,300 (thresholds re-chosen on validation for each case). "Intervene with everyone" looks close to the model on cost, but it needs places for every student, and the catalogue has places for about two thirds of a cohort.

This table only values *who* is contacted (component A plus the review band). The agent's job is to choose *what* to offer: a student at risk because of money who is offered academic tutoring is, in practice, close to a missed dropout. The data has no record of interventions, so that part of the value is not in the table and is measured on the end-to-end cases instead (Evaluation).

**Volume.** One decision per new student per year, concentrated in the week after 1st-semester grades: about 80 records a day for five days, of which about 12 a day go to a tutor for review (Decision).

## Architecture

*Owner: Tomás (contract and component A); Julián completes component B.*

```
student record (anonymous JSON, end of 1st semester)
   │
   ▼
A. Dropout model ─ components/tabular.py ─ scikit-learn logistic regression
   │  dropout probability, risk band (low / borderline / medium / high),
   │  top risk factors and protective factors (contribution to the log-odds)
   ▼
B. Agent ─ components/agent.py ─ Gemini with tools (intervention catalogue, capacity)
   │  decision, intervention, priority, rationale, brief for the tutor, own review flag
   ▼
review? = A's borderline band (0.12 ≤ p < 0.22) OR the agent's own reason
```

**One request.** The App tab sends one student record (`pipeline.py` documents the fields). `tabular.parse_record` validates it and **refuses** anything that is not a usable 1st-semester record: free text, missing fields, impossible values, or a record carrying personal or sensitive data (name, email, ID, gender, nationality…). Component A turns the record into 22 features (assignment 1's, minus the three removed below) and returns the dropout probability and the three factors that push it up and down the most, each as a sentence a tutor can read ("failed 3 of 6 1st-semester units"). That output is the agent's input: it chooses the intervention whose purpose matches the factors, checks the catalogue, and writes the brief. Every request is logged with both outputs, the versions, latency, tokens and cost.

**Reused.** Component A is Tomás Roschge's assignment 1 (github.com/tomasroschge/daiist-assignment-1, branch `assignment-1`): same data, leakage rules, cohort split, model (C = 0.03) and cost-chosen threshold. Only the scikit-learn version is kept (PyTorch does not fit in Render's 512 MB), and the model now reads a product record instead of a UCI row. Component B reuses the harness design of Julián Consuegra's assignment 3 (github.com/julianconsuegraa/daiist-assignment-3): see below.

**Changed from assignment 1, on purpose.** Gender, nationality and marital status are no longer inputs: the product proposes interventions, and those should not depend on them. Leaving them out costs 0.004 AUC on test (0.895 → 0.891) and €6,000 on the two test cohorts.

*B (Julián): the model, the tools, the prompt, and why.*

## Data

*Component A (Tomás).* **Predict Students' Dropout and Academic Success**, UCI Machine Learning Repository #697 (Realinho et al., 2022), CC BY 4.0, committed as `data/students.csv`: 4,424 students of a Portuguese polytechnic, enrolled 2008–2017, 37 columns. The three macro-economic columns identify the enrollment cohort, which gives the split: train 2008–2013, validation 2014–2015 (C and thresholds), test 2016–2017 (untouched). "Enrolled" students have no known outcome and are excluded from training and metrics, but they are valid product inputs. The records are anonymous; the product keeps 18 fields and drops gender, nationality, marital status, parents' occupations and every 2nd-semester column (not known at decision time).

- `eval/reference.csv`: 200 random students of the validation cohorts (2014–2015), the "normal" inputs for the drift check.
- `eval/shifted.csv`: 15 mature (23+) evening students from the training cohorts (2008–2013), a segment that is rare in normal traffic (7% of the reference set attends in the evening, 26% is 23 or older).
- `eval/cases.csv` uses the test cohorts (2016–2017), so the three sets never share a student. `scripts/sample_students.py` draws them.

*Component B (Julián): the intervention catalogue and any other source.*

**Personal data.** None. Inputs are anonymous academic records, the product refuses records with identifying or sensitive fields, and the log keeps only a short summary (programme, age, attendance, scholarship, units approved, grade).

## Evaluation

### Components

**A. Dropout model (Tomás).** Test cohorts 2016–2017, 638 students, 34.3% dropouts (`uv run python -m components.tabular evaluate` → `eval/component_a_metrics.json`).

| Metric | Value |
|---|---|
| ROC AUC | 0.891 |
| PR AUC | 0.875 |
| Log loss | 0.352 |
| Threshold (chosen on validation by cost) | 0.12 |
| Recall / precision at the threshold | 0.886 / 0.561 |
| Recall / precision of today's rule (≥ 2 failed units) | 0.689 / 0.878 |

The model reaches 43 more dropouts than today's rule (194 vs 151 of 219) at the price of 131 more unneeded interventions, a good trade at a 10:1 cost ratio. The threshold is low because a missed dropout costs ten times an unneeded intervention. As in assignment 1, the cost curve near the optimum is jagged (one student moves it between 0.11 and 0.13), so the threshold should be re-checked on each new cohort.

*B. Agent (Julián).*

### End to end

*How you wrote `eval/cases.csv` (counts by kind, two examples). Results against the baseline. Where the output is free text: the judge's rubric and your agreement with it on your own labels.*

### Cost and latency

*Per request: tokens, euros and seconds, for each component and in total. What it would cost per month at the volume in your business case.*

## Operations

*What you log. The quality signal and the drift check you monitor, the reference set, and the alert threshold with its justification. The drift demo: what you shifted, and the result with the alert firing (screenshot or numbers). The rate of false alarms on normal inputs.*

## Failures

*Failed end-to-end cases grouped by cause (which component, or the hand-off between them), with counts, and what you would fix first.*

## Decision

*Which cases go to a person: the rule, and how many cases a day that would be. Go / no-go / go with conditions: the conditions, and the evidence behind them.*

## Bonus: reinforcement learning

*Delete this section if you did not do it. The loop (feedback → reward → update → behaviour), the reward and what it could reward by accident, the exploration strategy and its cost, the evidence from real logs (and which part was simulated), the risks.*

## How to run it

*Anything beyond SETUP.md that the professor needs to run it: which keys, any download step, how long the first run takes.*

## AI use

*What you used and how, or "none".*
