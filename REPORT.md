# Group Assignment Report

- **Team** (Blackboard group name):
- **Section**: [BBADBA 5A | BBADBA 5B | PPLEDBA 5A]
- **App URL** (on Render): https://retention-copilot.onrender.com
- **Final commit** (tag `final`):

*At most about 3,000 words, tables excluded. Members and who did what go in CONTRIBUTIONS.md.*

> **How to use the fact sheets below.** Each section owned by Tomás is a fact sheet, not text for the report: the numbers, where each one comes from, and the decisions the team still has to confirm. The course requires that "the report's analysis must be the team's", so the prose (the explanation, the reasoning, the interpretation) is written by the section owner in their own words. Delete the fact sheet once the prose replaces it. Every number can be reproduced with the command next to it.

## Business case

*Owner: Tomás.* *Who uses it, which decision or task it supports, what happens today without it (the baseline), the success metric, and a rough value in euros with the assumptions behind it.*

**Fact sheet**

- **Setting.** Student success office of a Portuguese public polytechnic (the institution in the UCI data). New students per year: 362–571 per cohort, 442 on average (`data/students.csv`).
- **Decision moment.** End of each student's 1st semester. Options: academic tutoring, financial support and scholarship advice, career and programme guidance, mentoring for mature and working students, or nothing (`components/interventions.json`).
- **Baseline (today).** Academic tutoring for every student who failed 2 or more 1st-semester units, nothing for the rest, and the same intervention for everyone flagged.
- **Volume.** About 88 records a day during the week after 1st-semester grades (442 students ÷ 5 days). About 14 a day would go to review (16% of 88).
- **Intervention capacity.** 270 places per cohort in the catalogue (120 + 50 + 60 + 40), about 60% of an average cohort.

**Cost assumptions**

| Item | Value | Source |
|---|---|---|
| Missed dropout (FN) | €3,000 | Tomás's assignment 1 |
| Intervention offered to a student who would have graduated (FP) | €300 | Tomás's assignment 1 |
| A tutor reviewing one case | €10 (20 min at €30/h) | Proposed by Claude, to confirm |
| Intervention costs (€150–400) and places per cohort | see `components/interventions.json` | Proposed by Claude, to confirm |
| Intervention effectiveness | 100% headline; 50% and 33% as sensitivity | Sensitivity analysis |
| Tutor's decision on a reviewed case | Always right | Optimistic assumption behind the review band's saving |

**Cost of each policy.** Test cohorts 2016–2017, 638 students with a known outcome, 34.3% dropouts (`uv run python -m components.tabular evaluate`; review band from the validation search).

| Policy | Students contacted | Dropouts reached | Cost (€) | €/student |
|---|---|---|---|---|
| Today: tutoring if ≥ 2 failed units | 27% | 69% | 210,300 | 330 |
| Rule: ≥ 1 failed unit | 40% | 79% | 165,000 | 259 |
| Intervene with everyone | 100% | 100% | 125,700 | 197 |
| Intervene with nobody | 0% | 0% | 657,000 | 1,030 |
| Component A alone (threshold 0.12) | 54% | 89% | 120,600 | 189 |
| Component A + review band 0.12–0.22 | 41% (38% directly + 3% after review); 16% reviewed | 89% | 96,410 | 151 |

- **Saving against today's rule.** €113,890 on the two test cohorts, about €57,000 a year (one cohort).
- **Sensitivity (FN cost scaled by effectiveness, thresholds re-chosen on validation).**

  | Effectiveness | Today's rule | Product (A + review band) |
  |---|---|---|
  | 100% (FN €3,000) | €210,300 | €96,410 |
  | 50% (FN €1,500) | €108,300 | €58,540 |
  | 33% (FN €1,000) | €74,300 | €42,800 |

- **Not in these numbers.** The value of the agent choosing the *right* intervention. The data has no record of interventions, so that part is measured on the end-to-end cases (Evaluation).

**Decisions the team must confirm** (and be able to defend in the Q&A):
1. The baseline rule (≥ 2 failed units).
2. The success metric: expected cost per student, plus recall, review share ≤ 15% and intervention match.
3. The review-cost and catalogue assumptions above.
4. Removing gender, nationality and marital status from the model (see Architecture).
5. The 15% review capacity cap behind the review band (see Decision).

## Architecture

*Owner: Tomás (contract and component A); Julián completes component B.* *The two components and how one feeds the other: a diagram plus a short walk-through of one request from input to output. Which models or APIs, and why those. What you reused from assignments 1–3, and whose it was.*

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

**Fact sheet**

- **Input.** One anonymous student record, 18 fields (`components.tabular.RECORD_FIELDS`). The contract is in `pipeline.py`.
- **Validation** (`tabular.parse_record`). Refuses free text, missing required fields, unknown programme or category, impossible values (grades outside 95–200, more units approved than enrolled, negative counts), and records with personal or sensitive keys (name, email, ID, gender, nationality…). All 4,424 dataset records pass.
- **Component A.** 22 features: assignment 1's 25, minus gender, nationality and marital status. L2 logistic regression, C = 0.03. Each factor's contribution is `coef × (value − train mean)` in log-odds, grouped by original feature and turned into a sentence ("failed 3 of 6 1st-semester units").
- **A → B hand-off.** Probability, threshold, risk band, `in_review_band`, the top 3 risk and top 3 protective factors.

**Component B (the agent).** Component B builds upon what Component A was able to construct and identify from raw student data. It is an AI agent that receives the student's data, Component A's results (dropout probability, risk level, top 3 reasons for risk, top 3 reasons against it), and the list of the 5 interventions that were originally established. After receiving the input, the agent checks the student's dropout probability against the minimum threshold of 12%. If a student's dropout probability is below the threshold, Gemini is not called at all and no action is required. If the threshold is met or surpassed, the agent sends the instructions to Gemini, along with the student's data, Component A's results and the list of interventions. With the full picture available, Gemini formulates a final answer mentioning what intervention should be applied, the reason why based on context, the level of priority it should be given, whether the case should be reviewed by a person, and a direct note to the tutor on what to offer and what to talk about with the student.

Based on the needs and capabilities of our product, we chose Gemini 3.1 Flash-Lite. It is the cheapest current Gemini model, it can successfully use the tool we created, `check_interventions`, and it worked in our test. Also, considering that the agent produces relatively simple and structured outputs, there is no need to use a more expensive or demanding model. Per 1M tokens, the cost of reading is $0.25 and the cost of writing is $1.50 under this model. In our scenario, the input and output process for a single student takes about 3,600 tokens, meaning that the cost per student is approximately €0.0013. If our primary model fails, Gemini 3.5 Flash is the backup model, which is more expensive ($0.75 per 1M reads and $4.50 per 1M writes), but it is the other current Gemini model that supports tools and was available with our key.

One of the key interactions throughout the process of producing output is how the model checks with the tool created to ensure an accurate and feasible response. Once Gemini generates the first two intervention alternatives to propose, it has to check with the tool if the student is eligible for that intervention and how many spots are left this year. The eligibility is based on the rules established by our team in which it is specified that interventions such as financial support cannot be given to students who already hold a scholarship and mentoring is only available to students aged 23+ or attending in the evening. For example, for a Nursing student with a scholarship, if Gemini uses the tool for an inquiry about tutoring and financial support, a response would be: "eligible, 120 left" and "not eligible, 50 left". With this response and the context of the student in mind, the agent produces the final answer recommending tutoring based on the check given by the tool.

We tried to build the agent based on cautious decisions to reduce the risk of inaccurate results or sudden failures. First of all, Gemini is very limited since the beginning and it is meant to answer in a fixed format, using interventions provided in the list, and only citing reasons that component A gave. This ensures more of a controlled environment in which Gemini cannot invent interventions or reasons that do not exist. Additionally, the code guardrails we created are another security layer in which Python double checks answers given by Gemini to catch unusual outputs. For example, the case goes to a person if the student isn't eligible or there are no places left for the chosen intervention, if the record of the student is strange or if Gemini directly expresses it isn't confident with the decision. From our test, when the model dealt with a student with a strange background (0 units enrolled or 0 exams taken), both Gemini and the Python check successfully directed the case to a person. On the other hand, if Gemini is down or the model is not functioning properly due to a missing key for example, there are backup rules that make a simple plan and direct the case to a person during the outage to prevent the app from crashing. These measures reduce the risk of wrong or failed answers, and the evaluation on the 30+ cases will show how well they work.


- **Logged per request.** Input summary, both outputs, versions, latency, tokens, cost, 👍/👎.
- **Reused.**
  - Component A comes from Tomás Roschge's assignment 1 (github.com/tomasroschge/daiist-assignment-1, branch `assignment-1`): data, leakage rules, cohort split, model and cost-chosen threshold. Only the scikit-learn version is kept, since PyTorch does not fit in Render's 512 MB. The app needs 246 MB at peak.
  - Component B reuses the harness design of Julián Consuegra's assignment 3 (github.com/julianconsuegraa/daiist-assignment-3).
- **Change from assignment 1 (decision to confirm).** Gender, nationality and marital status removed. Cost of the change on test: AUC 0.895 → 0.891, €114,600 → €120,600.

## Data

*Where each component's data comes from, with links, licences and sizes. Confirm that there is no personal data in your inputs or logs.*

**Fact sheet (component A, Tomás)**

- **Dataset.** "Predict Students' Dropout and Academic Success", UCI Machine Learning Repository #697 (Realinho et al., 2022), https://archive.ics.uci.edu/dataset/697, CC BY 4.0. Committed as `data/students.csv`: 4,424 students, 37 columns, enrolled 2008–2017. Outcomes: Graduate 2,209, Dropout 1,421, Enrolled 794.
- **Cohort.** The three macro-economic columns take 10 values, one per enrollment year (assignment 1).
- **Split.** Train 2008–2013 (2,311 labelled), validation 2014–2015 (681), test 2016–2017 (638). "Enrolled" students are excluded from training and metrics (outcome unknown) but are valid product inputs.
- **Fields dropped.** Every 2nd-semester column (not known at decision time), tuition and debtor flags (likely recorded after dropout, assignment 1), parents' occupations, and gender, nationality and marital status.
- **`eval/reference.csv`.** 200 random students from 2014–2015. 7% evening, 26% aged 23+.
- **`eval/shifted.csv`.** 15 mature (23+) evening students from 2008–2013.
- **`eval/cases.csv`.** Drawn from 2016–2017, so the three sets share no student. `scripts/sample_students.py` draws all three.
- **Personal data.** Inputs are anonymous. Records with identifying or sensitive keys are refused. The log keeps only programme, age, attendance, scholarship, units approved and grade.

**Fact sheet (component B, Julián)**

- **Intervention catalogue** (`components/interventions.json`): 5 options, the team's assumptions for a cohort of about 450 new students. No external data.

  | id | For | Cost (€) | Places per cohort |
  |---|---|---|---|
  | academic_tutoring | failing or skipping units | 300 | 120 |
  | financial_support | no scholarship, risk driven by money or living away | 400 | 50 |
  | career_guidance | programme not first choice, or the programme itself carries the risk | 150 | 60 |
  | working_student_mentoring | mature (23+) or evening students | 250 | 40 |
  | none | below the risk threshold | 0 | — |

- **What is sent to Gemini.** Only the anonymous record (no names, emails or IDs; those are refused by A's validation) and A's output. Free-tier Gemini may use inputs to improve Google's products (ai.google.dev pricing page), another reason to keep the records anonymous.
- **Prompts.** `prompts/agent_v1.md`, `agent_v2.md`, `agent_v3.md` (all kept, the version is logged with every request).

## Evaluation

### Components

*Each component on its own: the metric, the result, the test data and its size.*

**Fact sheet (A. Dropout model, Tomás).** Test cohorts 2016–2017, 638 students, 34.3% dropouts (`uv run python -m components.tabular evaluate` → `eval/component_a_metrics.json`).

| Metric | Value |
|---|---|
| ROC AUC | 0.891 |
| PR AUC | 0.875 |
| Log loss | 0.352 |
| Threshold (chosen on validation by cost) | 0.12 |
| Recall / precision at the threshold | 0.886 / 0.561 |
| Recall / precision of today's rule (≥ 2 failed units) | 0.689 / 0.878 |
| Dropouts reached: model vs today's rule | 194 vs 151 of 219 |
| Unneeded interventions: model vs today's rule | 152 vs 21 |

- The cost-minimising threshold is unstable near the optimum: in assignment 1, one validation student moved it between 0.11 and 0.13.
- Review band search on validation (capacity cap → band → test cost / share reviewed):
  - 10% → 0.12–0.17 → €103,560 / 10%
  - **15% → 0.12–0.22 → €96,410 / 16%**
  - 20% → 0.10–0.20 → €80,550 / 21%

**Fact sheet (B. Agent, Julián).** Final metric still to run on `eval/cases.csv` (intervention exact match with `expected`, and rationale supported by A's factors via Juampi's judge). Prompt iterations, 3 at-risk students from the 2016–2017 test cohorts (`.cache/agent_try.py`, not committed):

| Prompt | What changed | Gemini calls per student | Tokens | €/student | Seconds | Problems seen |
|---|---|---|---|---|---|---|
| v1 | first version, 3 tools | 4–5 | 6,900–8,400 | ≈0.0020 | 19–33 | one brief addressed to the student; feature names in the rationale; 0-unit record not sent to review |
| v2 | briefs for the tutor, plain rationale, unusual records to review, tools in one turn | 2–6 | 3,600–11,900 | 0.0015–0.0035 | 6–32 | the model still checked interventions one by one (up to 9 tool calls) |
| v3 | catalogue in the prompt, one tool for several interventions | 2 | ≈3,600 | ≈0.0013 | 4.5–7 (one 54 s outlier) | none on these 3 |

- In all three versions the agent chose academic tutoring for these 3 students, whose top factors were academic. The 0-unit student goes to review from v2 on.
- The app on `main` (fresh clone, no key): low-risk → no_action without Gemini; at-risk → rule-based plan sent to review; free text → refused.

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

*What you used and how, or "none".* Each member adds a line for their own part.

- **Tomás.** Claude Code (Anthropic, Claude Opus 5.5) was used as a coding assistant.
  - **Code it wrote:** the port of component A (`components/tabular.py`), the pipeline and contract (`pipeline.py`), the placeholder agent, and the scripts in `scripts/`.
  - **Analyses it ran:** the review-band search, the effectiveness sensitivity and the drift false-alarm simulation. The numbers in this report come from those runs.
  - **Planning and drafts:** it proposed the task split (`TASKS.md`) and drafted the fact sheets with the numbers.
  - **Decisions it proposed** that the team reviewed and adopted: removing gender, nationality and marital status from the model, the 15% review capacity cap, and the intervention catalogue's costs and places.
  - **The team's own work:** the problem and the business framing (from Tomás's assignment 1), the choice of components, the cost assumptions, the test cases, the human labels, and the analysis and text of this report.
