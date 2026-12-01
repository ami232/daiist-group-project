# Group Assignment Report

- **Team** Group 8
- **Section**: BBADBA 5A 
- **App URL** (on Render): https://retention-copilot.onrender.com
- **Final commit** (tag `final`):

*At most about 3,000 words, tables excluded. Members and who did what go in CONTRIBUTIONS.md.*

## Business case

This project consists on creating an AI copilot for the 'Student Success' office at a Portuguese university. The goal is to reduce dropout: to find, early enough to act, the students who are likely to drop out, and to offer each of them the support that addresses why they are at risk, rather than the same tutoring for everyone. At the end of the 1st semester, the copilot analyzes each student case individually and determines whether the office has to intervene, which type of intervention must take place, and whether the case needs human review.

The end user is the Student Success Office, which manages between 362-571 new students per cohort (depending on which; 442 on average) and tutors with limited hours. For each student, the office has to choose an intervention (it can be academic tutoring, financial support, career guidance, mentoring for mature and working students, or none), and the level of priority. The final decision is made at the end of the 1st semester because at the time of enrollment there is not enough/relevant information to predict behavior, and by the end of the 2nd semester many students will have already dropped out.  

The baseline against which we will measure and compare the product has 1 rule over the grading sheet: if the student failed 2 or more units, there is a need for academic tutoring. If not, nothing. Same intervention for everyone who was flagged, without looking at the cause. On the test cohort, the rule reaches 69% of students who end up dropping out, with an 88% precision. This means it is cheap and rarely wrong when it flags someone, but it tends to miss students who pass their units and still leave, and it offers tutoring to students whose problems are not academic.

**How do we measure success?** As the expected cost per student of the whole decision, in €, compared with the baseline of those same students. The reason we don't use accuracy and we focus on cost is due to the fact that the two errors are not equally expensive: if the university misses a student who drops out, it costs about €3,000 (as it is a lost tuition). On the other hand, offering an intervention to a student who would have graduated anyway costs about €300. Accuracy treats both errors equally, so the model could look good while missing the most important case, and the ones that cost the university the most money.
There are three secondary measures that keep the product honest: the share of dropouts it reaches (recall), the share of cases it sends to review (which must stay below 15% because tutors' time is limited), and how often the agent proposes the intervention that matches the student's situation, which we check on the end-to-end cases. The table below lists the assumptions behind the monetary costs:

| Item | Value | Source |
|---|---|---|
| Missed dropout (FN) | €3,000 | Tomás's assignment 1 |
| Intervention offered to a student who would have graduated (FP) | €300 | Tomás's assignment 1 |
| A tutor reviewing one case | €10 (20 min at €30/h) | Team assumption |
| Intervention costs (€150–400) and places per cohort | see `components/interventions.json` | Team assumption |
| Intervention effectiveness | 100% headline; 50% and 33% as sensitivity | Sensitivity analysis |
| Tutor's decision on a reviewed case | Always right | Optimistic assumption behind the review band's saving |

We estimated the value of the two test cohorts (2016–2017, 638 students whose outcome is known, 34% of whom dropped out), which the model never saw during training. Today's rule costs €210,300; the product costs €96,410, a saving of about €114,000, or roughly €57,000 a year for one cohort. The case of intervening for everyone looks close in cost (€125,700) but as the office has about 270 intervention places per cohort, around 60% of an average cohort, and while the product contacts 41% of students, it is just not feasible. The results hold when the interventions work less often than we assume; if only half of those keep the student, the overall product costs €58,540 against €108,300 for today's rule, and if only a third do, €42,800 against €74,300. This means about 88 student records a day during the week after 1st semester grades, of which about 14 go to a tutor for review.

| Policy | Students contacted | Dropouts reached | Cost (€) | €/student |
|---|---|---|---|---|
| Today: tutoring if ≥ 2 failed units | 27% | 69% | 210,300 | 330 |
| Rule: ≥ 1 failed unit | 40% | 79% | 165,000 | 259 |
| Intervene with everyone | 100% | 100% | 125,700 | 197 |
| Intervene with nobody | 0% | 0% | 657,000 | 1,030 |
| Component A alone (threshold 0.12) | 54% | 89% | 120,600 | 189 |
| Component A + review band 0.12–0.22 | 41% (38% directly + 3% after review); 16% reviewed | 89% | 96,410 | 151 |

These numbers have two main limits. The first one refers to what they value: only who is contacted, not what they are offered. The data records whether each student graduated or dropped out, but not which support they received, so the benefit of the right choosing of intervention by the agent is not in the table: we measure it just on the end-to-end cases (Evaluation). The second one is about how the saving of the review band assumes that a tutor always makes the right call when the agent sends the case for human review. Without the band the product costs €120,600, with it €96,410. That difference depends mainly on this optimistic assumption, which we recognize to be the weakest one out of the whole business case. The other assumptions, however, matter less: in case we would want to double the cost of a review, the total would change by only about €1,000, and the effectiveness of interventions is covered by the sensitivity analysis.

## Architecture

```
student record (anonymous JSON, end of 1st semester)
   │
   ▼
A. Dropout model ─ components/tabular.py ─ scikit-learn logistic regression
   │  dropout probability, risk band (low / borderline / medium / high),
   │  top risk factors and protective factors (contribution to the log-odds)
   ▼
B. Agent ─ components/agent.py ─ Gemini 3.1 Flash-Lite with a tool (eligibility, places left)
   │  decision, intervention, priority, rationale, brief for the tutor, own review flag
   ▼
review? = A's borderline band (0.12 ≤ p < 0.22) OR the agent's own reason
```

**How one request works**. The tutor enters the student's record (anonymous to protect privacy and avoid biased due to tutor-student relationships) at the end of the 1st semester: programme, age, attendance, scholarship, admission grade and the 1st-semester units enrolled, evaluated and approved. The product first validates it and refuses anything it has not been built to use: free text, missing fields, fields it does not use (such as 2nd-year data), unknown programme, impossible values, or a record containing personal data such as a name or a gender (which were excluded from the data to prevent bias). Then, Component A's job is to estimate the probability that the student drops out and explains it with the three factors that move it up and the three that move it down, each written as a sentence a tutor can read. For example, a student who passed 3 of 6 units with an average grade of 11.2 gets a probability of 0.64, explained by "failed 3 of 6 1st-semester units". This output transforms into the input of component B, the agent, which is in charge of choosing the intervention that addresses those factors specifically and writes a brief for the tutor. The case goes to a person if A's probability falls in the borderline band (0.12–0.22, chosen on the validation cohorts as the cheapest band that sends at most 15% of students to review) or if the agent has its own reason to doubt. Every request is logged with both outputs, the model versions, the latency and the cost.

**Which models, and why those?** For component A we kept a logistic regression rather than a more complex model for three reasons.

1. It is interpretable: each factor's contribution to the risk can be computed exactly, which is what lets the agent reason about the cause of the risk and not only its size (this helps component B to determine the type of help suited for each case). 
2. It performs well on students it never saw (ROC AUC 0.891 on the 2016–2017 cohorts). 
3. It is small: the whole app uses about 246 MB at its peak, within the 512 MB of Render's free plan, where PyTorch would not fit.

**What we reused, and whose it was.** Component A reuses Tomás Roschge's assignment 1: the same dataset, leakage rules, cohort split, model and cost-based threshold. Only the scikit-learn version of the model was kept. We made one big change to make it more realistic and avoid a possible real-life problem application: gender, nationality and marital status are no longer inputs. The product decides who is offered support, and that decision should not depend on those attributes as all students have the same rights to receive it. Removing them cost little, with AUC going from 0.895 to 0.891 and the test cost from €114,600 to €120,600. The counterpart to this is that removing the gender variable by itself does not make a model fair, because the programme is strongly linked to gender (Basic Education has no men in test cohorts, Informatics Engineering only men, Nursing mostly women). However, the error rates by gender on the test cohorts stay close: recall is 87% for women and 91% for men. Component B reuses the agent design of Julián Consuegra's assignment 3.

**Component B: how the agent works.** Component B builds upon what Component A was able to construct and identify from raw student data. It is an AI agent that receives the student's data, Component A's results (dropout probability, risk level, top 3 reasons for risk, top 3 reasons against it), and the list of the 5 interventions that were originally established. After receiving the input, the agent checks the student's dropout probability against the minimum threshold of 12%. If a student's dropout probability is below the threshold, Gemini is not called at all and no action is required. If the threshold is met or surpassed, the agent sends the instructions to Gemini, along with the student's data, Component A's results and the list of interventions. With the full picture available, Gemini formulates a final answer mentioning what intervention should be applied, the reason why based on context, the level of priority it should be given, whether the case should be reviewed by a person, and a direct note to the tutor on what to offer and what to talk about with the student.

**Why Gemini 3.1 Flash-Lite?** Based on the needs and capabilities of our product, we chose Gemini 3.1 Flash-Lite. It is the cheapest current Gemini model, it can successfully use the tool we created, `check_interventions`, and it worked in our test. Also, considering that the agent produces relatively simple and structured outputs, there is no need to use a more expensive or demanding model. Per 1M tokens, the cost of reading is $0.25 and the cost of writing is $1.50 under this model. In our scenario, the input and output process for a single student takes about 3,600 tokens, meaning that the cost per student is approximately €0.0013. If our primary model fails, Gemini 3.5 Flash is the backup model, which is more expensive ($0.75 per 1M reads and $4.50 per 1M writes), but it is the other current Gemini model that supports tools and was available with our key.

**The tool and the eligibility rules.** One of the key interactions throughout the process of producing output is how the model checks with the tool created to ensure an accurate and feasible response. Once Gemini generates the first two intervention alternatives to propose, it has to check with the tool if the student is eligible for that intervention and how many spots are left this year. The eligibility is based on the rules established by our team in which it is specified that interventions such as financial support cannot be given to students who already hold a scholarship and mentoring is only available to students aged 23+ or attending in the evening. For example, for a Nursing student with a scholarship, if Gemini uses the tool for an inquiry about tutoring and financial support, a response would be: "eligible, 120 left" and "not eligible, 50 left". With this response and the context of the student in mind, the agent produces the final answer recommending tutoring based on the check given by the tool.

**When Gemini is wrong or fails.** We tried to build the agent based on cautious decisions to reduce the risk of inaccurate results or sudden failures. First of all, Gemini is very limited since the beginning and it is meant to answer in a fixed format, using interventions provided in the list, and only citing reasons that component A gave. This ensures more of a controlled environment in which Gemini cannot invent interventions or reasons that do not exist. Additionally, the code guardrails we created are another security layer in which Python double checks answers given by Gemini to catch unusual outputs. For example, the case goes to a person if the student isn't eligible or there are no places left for the chosen intervention, if the record of the student is strange or if Gemini directly expresses it isn't confident with the decision. From our test, when the model dealt with a student with a strange background (0 units enrolled or 0 exams taken), both Gemini and the Python check successfully directed the case to a person. On the other hand, if Gemini is down or the model is not functioning properly due to a missing key for example, there are backup rules that make a simple plan and direct the case to a person during the outage to prevent the app from crashing. These measures reduce the risk of wrong or failed answers, and the evaluation on the 30+ cases will show how well they work.

## Data

**Component A.** We use the "Predict Students' Dropout and Academic Success" dataset from the UCI Machine Learning Repository (#697, Realinho et al., 2022, https://archive.ics.uci.edu/dataset/697, licence CC BY 4.0), committed as data/students.csv. It holds 4,424 anonymous students of a Portuguese polytechnic who enrolled between 2008 and 2017: 2,209 graduated, 1,421 dropped out and 794 were still enrolled.

We split the data by enrollment year rather than at random, because the product will be used on future cohorts, and by doing a random split we would be mixing students of the same year in training and test. The year comes from the three macro-economic columns, which take one value per year.

- Training: 2008–2013 (2,311 students with a known outcome)
- Validation: 2014–2015 (681), used to choose the threshold and the review band
- Test: 2016–2017 (638), used only for the final results

Students who are still enrolled are left out of training and metrics because their outcome is yet unknown. We drop every 2nd-semester column, since it does not exist yet when the decision is made, as well as the tuition and debtor flags, which are likely recorded after a student leaves. The drift check and the evaluation use three sets with no student in common: eval/reference.csv (200 random students from 2014–2015), eval/shifted.csv (15 mature evening students from 2008–2013) and eval/cases.csv (2016–2017).

There is no personal data. The inputs are anonymous academic records, the product actively refuses any record that contains a name, an ID, an email, a gender or a nationality, and the log keeps only a short summary (programme, age, attendance, scholarship, units approved and grade).

**Component B.** As mentioned above, the data used by Component B is mainly the anonymous student record, the output of Component A, and specific rules or options we defined as a group.

First, we have the intervention catalogue, which is a list of 5 different interventions that could be given to students depending on a particular reason. Each intervention has a unique ID, the reason for which it should be applied, the cost of implementation, and the number of places available per cohort for each intervention. The list does not come from an external dataset: we defined it ourselves and stored it in `components/interventions.json`, and the costs and places are our own assumptions, based on an initial assumption of a cohort of about 450 students.

| id | For | Cost (€) | Places per cohort |
|---|---|---|---|
| academic_tutoring | failing or skipping units | 300 | 120 |
| financial_support | no scholarship, risk driven by money or living away | 400 | 50 |
| career_guidance | programme not first choice, or the programme itself carries the risk | 150 | 60 |
| working_student_mentoring | mature (23+) or evening students | 250 | 40 |
| none | below the risk threshold | 0 | — |

Second, Gemini only receives anonymised records alongside A's output. No information that personally identifies students will be fed to Gemini and in fact, records with personal data are refused before the agent runs. Additionally, Google may use what we send on the free tier to improve its products, which is one more reason to keep the records anonymous.

## Evaluation

### Components

**Component A.** Dropout model. We evaluate component A on the test cohorts (2016–2017, 638 students, 34.3% of whom dropped out), which were used neither to train the model nor to choose its settings (uv run python -m components.tabular evaluate).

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

A ROC AUC of 0.891 means that if we pick one student at random who dropped out and one who graduated, the model gives the higher risk to the one who dropped out 89% of the time. Compared with today's rule (baseline), the model is able to reach 43 more students who drop out (194 against 151 of 219), at the price of 131 more interventions for students who would have graduated anyway, intervention or not (152 against 21). With a cost ratio of 10 to 1, that trade is worth it, and it is also why the threshold is so low (0.12): because flagging a student costs much less than missing one. The threshold should be checked again for each new cohort, because near the optimum level a single student can move it (between 0.11 and 0.13 in assignment 1).

The review band was chosen on the validation cohorts with the same cost logic, for three limits on how many students tutors can review:

| Review cap | Band | Test cost | Share reviewed |
|---|---|---|---|
| 10% | 0.12–0.17 | €103,560 | 10% |
| **15%** | **0.12–0.22** | **€96,410** | **16%** |
| 20% | 0.10–0.20 | €80,550 | 21% |

We chose 15%, about 66 students or 22 hours of tutor time per cohort, as the most the office can absorb in the week after grades.

**Component B.** In order to test the agent and analyze results, we wrote 30 test cases with labels of what we believed was the correct decision for each student. Four different types of cases were included to test different scenarios: 12 normal (ordinary students picked at random), 7 hard (tricky ones, for example students who pass their exams but still drop out), 6 review (unclear cases that should go to a person) and 5 out of scope (cases that should be refused). Each student was run through the app, and its decision counted as correct only if it was exactly the same as our label. However, it is important to mention that not every case reaches Gemini. There are 16 at risk students (12% dropout probability or more) that reach Gemini, 9 low-risk students (less than 12% dropout probability) that get no action without calling Gemini, and 5 invalid inputs which are refused by component A before the agent runs.

| | Product (A + agent) | Today's rule (baseline) |
|---|---|---|
| All 30 cases | **28/30 (93%)** | 11/30 (37%) |
| normal | 10/12 | 7/12 |
| hard | 7/7 | 4/7 |
| review | 6/6 | 0/6 |
| out of scope | 5/5 | 0/5 |

The results from our app were positive: the app's decision matched our label in 28 out of the 30 cases (93%). This is substantially better than the baseline, which only offers tutoring to anyone that fails 2 or more units, and which makes the right call in only 37% of the cases (11 of 30) when compared to our labels. Also, since today's rule never sends any case to review with a person and never refuses bad input, a big gap is seen here when compared to our product. For cases that need to go to review, 6/6 were correctly sent to a person by our product (mainly through component A's borderline band, with the agent also flagging 2 cases by itself) compared to 0/6 with the baseline. On the other hand, 5/5 out of scope cases were refused by component A compared to 0/5. Additionally, when an intervention was proposed for a certain case, it was always backed up with the real reasons of component A (16 of 16, checked by our code). In the human evaluation where we read the agent's rationales and briefs, 21 of 24 were correct, while in the judge's evaluation all 24 were marked correct. This means the judge missed all 3 mistakes we found, so the AI judge cannot be trusted to catch errors on its own and a person still needs to check the agent's explanations.

The only case where the agent chose a different intervention without sending it to review was with case 'normal_11'. The agent chose career guidance instead of tutoring because it followed component A's order of reasons, where the programme came first, which points to career guidance, but we focused on the low grade of the student (11.83/20), leading us to believe tutoring was best. In another case, we expected mentoring for a working student (27 years old and attends class in the evening), but our own safety rule sent it to review because they took 0 exams and the record seemed unusual. When going through the agent's explanations, three of them say more than what the data supports. In one case, the agent made up a detail that is not in the student's data ("balancing other responsibilities"). In another, it said the student "failed all units", when in fact the student never took the exams. In the third, it called one of component A's reasons the main one, when A had ranked it third. To prevent this, an easy fix is to include a prompt rule saying that the agent should never state facts about the student that are not in the record.

When performing the tests, Google's free Gemini was overloaded and it failed in many calls. We ran it about 4 times and it went from 7 of the 16 at-risk students not getting an answer in the first attempt, to 6 in the second, 3 in the third and none in the fourth. However, in each of the cases where the model failed, the agent fell back to the simple rules and sent the case to a person. Due to this, there was no crash in the system and nothing reached a tutor unchecked. In regards to cost, each student that reached Gemini used about 4,600 tokens, costing about €0.0018 per student with a median latency of 15 seconds. Because the free Gemini model can be overloaded at times, we added a time limit so the app never freezes. If Gemini does not answer within 10 seconds, the agent tries the backup model. If there is still no answer after 22 seconds in total, it uses the simple rules and sends the case to a person.

Prompt versions we tested (3 test students, 30 Nov; v3 is the one in use):

| Prompt | What changed | Gemini calls per student | Tokens | €/student | Seconds | Problems seen |
|---|---|---|---|---|---|---|
| v1 | first version, 3 tools | 4–5 | 6,900–8,400 | ≈0.0020 | 19–33 | one brief addressed to the student; feature names in the rationale; 0-unit record not sent to review |
| v2 | briefs for the tutor, plain rationale, unusual records to review, tools in one turn | 2–6 | 3,600–11,900 | 0.0015–0.0035 | 6–32 | the model still checked interventions one by one (up to 9 tool calls) |
| v3 | catalogue in the prompt, one tool for several interventions | 2 | ≈3,600 | ≈0.0013 | 4.5–7 (one 54 s outlier) | none on these 3 |



### End to end

*How you wrote `eval/cases.csv` (counts by kind, two examples). Results against the baseline. Where the output is free text: the judge's rubric and your agreement with it on your own labels.*

### Cost and latency

*Per request: tokens, euros and seconds, for each component and in total. What it would cost per month at the volume in your business case.*

## Operations

**Logged Records:** Every request is logged with its id, timestamp, an anonymous input summary (programme, age, day/evening, scholarship, S1 units approved/enrolled, grade), the drift features, both components' outputs, the model and prompt versions, whether it was sent to review, its latency, and its cost in Gemini tokens and euros. Each 👍/👎 is logged as a separate record linked to its request by the request id, so a rating can always be traced back to the result and prompt version it judged.

**Location of Records:** When online, records are stored in a Postgres database, created by Render. There are two tables, requests (one row per request) and feedback (one row per 👍/👎). On the other hand, local runs are logged to plain text files in the logs/ folder (gitignored).


**Quality Signals:** The Monitoring tab shows four quality signals over time: share sent to review, share 👎, mean dropout
probability, and share refused.

| Signal | What a change reveals |
|---|---|
| Share sent to a person | Office workload: more borderline students, or the agent asking for review (also when Gemini is down) |
| Share 👎 (of rated) | Tutors disagreeing with the plans or briefs |
| Mean dropout probability | The risk level of incoming students, or A's scores shifting |
| Share of refused inputs | Problems with the form or the data export |


**Drift Features & Check**: For each student, the following **eight** features were recorded: age_at_enrollment, evening, scholarship, s1_units_enrolled, s1_approval_rate, s1_grade_average, admission_grade, dropout_probability. Seven of these features describe who the students are, and one describes how the model sees them. Features were compared with the reference set (`eval/reference.csv`) of 200 random students from the 2014–2015 cohorts. 



**Alert Thresholds:**

A feature drifts when its PSI exceeds the higher of 0.25 and twice the level expected by chance for that sample size. The alert fires when at least 2 features drift among the last 50 requests (minimum 20).

- PSI_BINS 5: Few bins, because the windows are small.
- PSI_SMOOTHING 0.5: With small windows, an empty bin made PSI explode. Smoothing alone cut false alarms from 83% to 16% (window 12). The 2-feature rule brought them to 1%.
- PSI_ALERT 0.25: Usual rule of thumb for a large shift.
- NOISE_MULTIPLE 2: A multiple of 3 would be even quieter on normal traffic (0–0.5% false alarms instead of 1–8%), but only 3 features would fire on the shifted set instead of 5, leaving less margin before a real shift is missed. We accepted a few more false alarms for that margin.
- MIN_DRIFTING_FEATURES 2: With 8 features tested at once, one often crosses by chance alone. Two rarely do, while a real shift moves several together.
- WINDOW 50: About half a day of traffic in the busy week after grades (≈ 88 records/day). 1% false alarms against 0% at 100, but older traffic stops diluting a shift sooner.
- MIN_WINDOW 20: Below 20 requests, the comparison is too noisy, so the check stays silent.
- REFUSED_ALERT 0.20: A tutor using the form almost never gets refused, so 1 in 5 means the form or data export is broken.
- THUMBS_DOWN_ALERT 0.30: Fires when over 30% of the last 50 rated requests are 👎 (minimum 20). It almost never fires by chance when tutors are mostly satisfied, but with 20 ratings it catches a real problem 75% of the time, against 40% for the template's threshold (table below).

| True share of 👎 | Alert at > 25% | **Alert at > 30% (chosen)** | Alert at > 40% (template) |
|---|---|---|---|
| 10% | 1.1% | 0.2% | 0.0% |
| 15% | 6.7% | 2.2% | 0.1% |
| 20% | 19.6% | 8.7% | 1.0% |
| 30% | 58.4% | 39.2% | 11.3% |
| 40% | 87.4% | 75.0% | 40.4% |
| 50% | 97.9% | 94.2% | 74.8% |


**Drift Demo Results:**

Shifted set is comprised of 15 mature (23+) evening students from the 2008–2013 cohorts, correctly considered a realistic shift if the university opens evening or adult-learner programmes.

| Feature | Normal cases: PSI | Shifted set: PSI | Drifts on shifted? |
|---|---|---|---|
| age_at_enrollment | 0.274 | **2.489** | yes |
| evening | 0.134 | **5.369** | yes |
| scholarship | 0.000 | 0.018 | no |
| s1_units_enrolled | 0.122 | 0.490 | no |
| s1_approval_rate | 0.311 | **0.725** | yes |
| s1_grade_average | 0.408 | **0.840** | yes |
| admission_grade | 0.192 | 0.199 | no |
| dropout_probability | 0.128 | **1.010** | yes |
| **Threshold** | 0.707 (12 inputs) | 0.573 (15 inputs) | |
| **Alert** | **quiet** (0 features exceed) | **fires** (5 features exceed) | |

The bar is higher for the normal cases (0.707) than for the shifted set (0.573) because there are fewer of them (12 vs 15). With fewer inputs, PSI is larger by chance alone. The normal cases stay below their bar, while the shifted set exceeds it on age, evening, approval rate, grade, and dropout risk.


**False Alarm Table and Limits:** 

False alarms on normal traffic came from 200 random windows of the 2016–2017 cohorts:

| Alert rule | Window 12 | Window 20 | Window 50 | Window 100 | Shifted set fires |
|---|---|---|---|---|---|
| Template: PSI clipped at 1e-4, noise × 2, any 1 feature | 83% | 71% | 33% | 5% | yes (5 of 9 features) |
| Smoothed PSI (+0.5 per bin), noise × 2, any 1 feature | 16% | 35% | 22% | 4% | yes (5 of 9) |
| **Chosen: smoothed PSI, noise × 2, ≥ 2 features, without `input_valid`** | **1%** | **8%** | **1%** | **0%** | **yes (5 of 8)** |

With the chosen rule, the live app (window of 50) raises a false alarm in 1% of normal windows. The worst case is 8%, in a window of 20, which only happens while the app has just reached the 20-request minimum. The template rule was so noisy that even the drift demo failed. The normal cases raised a false alarm on s1_approval_rate (PSI 1.53).

**Limits:** 

- Blind spot: A shift in one feature alone doesn't fire.
- Detection depends on volume: A new segment has to be a large share of recent requests before the alert fires. In our replays it fired with as few as 20% shifted students in the window, but not reliably: 15 shifted students after 45 normal ones (30%) never fired it, and with only 5 normal requests first it needed all 15 (75%).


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
- **Antonio.** Claude Code (Anthropic) was used as a coding assistant. **Code it wrote:** the App tab form and readable outputs, the Monitoring tab, the drift and alert rules in `monitor.py`, and `scripts/replay.py`. **Analyses it ran:** the false-alarm simulations, the drift window comparison and the binomial check of the 👎 threshold; the numbers in Operations come from those runs. **Decisions it proposed that I reviewed and adopted:** smoothed PSI, the 2-feature rule, the 50-request window and the 30% 👎 threshold. **My own work:** choosing the alert rules and thresholds, the example students, and the analysis and text of the Operations section.
- **Julián.** Claude (Anthropic, Claude Opus 5.5, in the Claude app) was used as a coding assistant.
  - **Code it wrote:** the agent (`components/agent.py`), the three prompt versions (`prompts/`), the agent's time limits, and the evaluation script `scripts/evaluate_agent.py`.
  - **Analyses it ran:** the Gemini model check and the prompt-version tests; I ran the evaluation on the 30 cases with my own key. The numbers in my sections come from those runs (`eval/agent_eval.csv`, `eval/agent_metrics.json`).
  - **Planning and drafts:** it explained the code and the results to me, prepared fact sheets with the numbers for my sections, and corrected the wording and typos of my paragraphs.
  - **Decisions it proposed** that I reviewed and adopted: Gemini 3.1 Flash-Lite as the model, no Gemini call for low-risk students, the eligibility rules (no financial support with a scholarship; mentoring only for students aged 23+ or attending in the evening), priority following A's risk band, unusual records going to review, and the time limits (after Antonio's request).
  - **My own work:** testing each agent version and reviewing its outputs, choosing what to keep, and the text of my report sections (Architecture, Data and Evaluation of component B).
