# Group Assignment Report: Too Good To Be True, a fake job posting detector

- **Team** (Blackboard group name): Group 3
- **Section**: BBADBA 5A
- **App URL** (on Render): https://too-good-to-be-true.onrender.com
- **Final commit** (tag `final`): [add once the team tags the final commit]

## Business case

**Who uses it.** The product has two groups of users. The first is students looking for internships and first jobs, who often apply to many postings at once and cannot verify each company. The second is the university careers office, which checks job postings before sharing them with students.

**Decision supported.** For each job ad, the product helps the user decide whether to apply, to be careful and verify the posting first, or not to apply at all. When a case is unclear, it is passed on to the careers office so that a person can take a closer look.

**Baseline today.** At the moment, students judge postings by eye, based on their own experience. The careers office checks postings by hand before sharing them, which takes about 15 minutes per posting: searching for the company, checking the contact details and reading the ad carefully. Fake postings are a real problem. They cost victims money through fake training fees, starter kits and cheque fraud, they expose students to identity theft when ID or bank details are requested "for onboarding", and they waste students' time.

**Success metrics.** Our main metric is the share of scams where the student is protected, meaning that the product either warns them or sends the case to a person. This share has to be higher than what students achieve by eye today. As a guard rail, we also track how often real postings are wrongly flagged, since this should not be worse than the current situation. On the operational side, we follow the number of cases sent to the careers office each day and the cost of each request.

**Value in euros.** To estimate the value of the product, we made the following assumptions.

| Assumption | Value |
|---|---|
| Requests per day from students and the careers office | 200 |
| Cost of a missed scam (fee paid, identity risk, time lost) | €300 |
| Cost of a false alarm (about 15 minutes of manual re-checking) | €10 |
| Careers office staff cost | €25 per hour, 220 working days per year |
| Postings checked by hand today | 20 per day at 15 minutes each, so 5 hours per day |
| Share of ads that are scams | 5%, as in the dataset, so about 10 scams per day out of 200 |
| Share of missed scams that actually lead to a victim | 5%, since most students still notice something before paying |

The €300 cost of a missed scam is also the figure we used to set the point at which the model labels an ad as a scam.

| Source of value | Calculation | Euros per year |
|---|---|---|
| Scams avoided | 10 scams per day, 38 percentage points more protected than by eye (88% vs 50%), 5% of them becoming victims, €300 each, over 365 days | about €20,800 |
| Careers office time saved | Today the office spends 5 hours per day on manual checks. With the product, about 14 cases per day are flagged for review at 15 minutes each, or 3.5 hours. The 1.5 hours saved per day at €25 per hour over 220 days | about €8,250 |
| Running cost | Gemini at about €5.40 per month for 12 months; hosting on the free Render plan | minus €65 |
| Net value | | about €29,000 per year |

The biggest uncertainty in this estimate is the share of missed scams that actually lead to a victim. If it were 1% instead of 5%, the value from avoided scams would fall to about €4,200 per year. Even then, the product would still be clearly worth it, as it only costs around €65 a year to run. On top of this, the product gives students about 180 checks a day that nobody performs today. We did not put a price on this benefit, but it is likely the most important one for students.

## Architecture

The product has two components that work one after the other, and the second one uses what the first one found.

    Pasted job ad
         ↓
    Cleaning step: remove emails, phone numbers and links
         ↓
    Component A: machine learning model (scam probability + top 3 red flags)
         ↓
    Component B: Gemini assistant (reads the ad and A's result, runs a scam checklist, gives a verdict)
         ↓
    Review rule: does the careers office need to check it?
         ↓
    Answer in the app + saved in the logs → Monitoring tab

**Cleaning step.** Before anything reads the ad, we remove emails, phone numbers and links, so no contact details reach the model, Gemini or the logs. For emails we keep only the domain, because a Gmail or Yahoo address on a job offer is already a warning sign. Salary amounts like "50.000 – 60.000" stay in the text.

**Component A.** This is a logistic regression model trained on 17,880 job postings labelled as real or fake. It looks at the words in the ad and at 14 simple signals, like asking for money, mentioning WhatsApp, pushing you to act fast or using lots of capital letters. It gives a scam probability, and from 25% up it labels the ad as a scam. It also gives the three things that pushed the score up the most, which we show as red flags, but only when the model thinks the ad is a scam. On real ads they were small things like the word "requirements" and they just confused people.

**Component B.** This is an assistant built on Gemini 3.5 Flash Lite. It gets the ad and the result from component A. First it checks if the text is a job ad at all, and if not, it politely says so. If it is, it runs a checklist of eight common scam patterns, like asking the candidate to pay, contact only through chat apps, or asking for ID or bank details before an interview. Then it combines the checklist, A's score and its own reading, and gives a verdict: apply, be careful, or don't apply. It also gives two to four reasons taken from the ad, advice on what to check, and whether it is confident.

**Review rule.** A case goes to the careers office if A is unsure (between 11% and 69%), if A and B disagree, or if B is not confident or failed. The user sees the answer in the app and can say if it was useful, and everything is saved in a database on Render for the Monitoring tab.

**One request, step by step.** We used one of our example ads: "WORK FROM HOME!!! Data entry assistant, earn up to $900 per week … you must buy the training kit ($85 fee) … contact our HR manager on WhatsApp". First the contact details were removed. Then component A found that the ad asks for money, pushes you to hurry and has three exclamation marks, and gave a scam probability of 99%. After that, component B ran the checklist, which matched asking for payment, chat app contact and urgency. It answered "don't apply" and mentioned the $85 fee and the WhatsApp contact. Since A and B agreed and B was confident, the case did not go to review.

**Why we chose these components.** Component A is fast (about 0.05 seconds), free to run, and we can explain each score. The problem is that it only knows the patterns from its training data, so we added component B because it understands the meaning of the ad. For example, it can catch a cheque scam written very politely with none of the usual warning words. It also explains the answer in normal language and refuses things that aren't job ads. We used Flash Lite because it is the cheapest Flash model, and it was the only one that answered reliably, since the bigger ones kept giving "high demand" errors on 30 November. Both components also fit in the 512 MB of memory of Render's free plan, and the app uses about 250 MB at most.

**What we reused from assignments 1 to 3.** We didn't reuse any code, everything was written for this project with help from AI. We reused the methods: logistic regression and choosing a threshold from costs from the tabular machine learning assignment, and tool calling and an LLM judge from the agentic LLM assignment.

## Data
Component A uses the EMSCAD job-posting dataset from [Hugging Face](https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction) (CC0 1.0). It has 17,880 postings, 866 of them fraudulent (4.84%), published between 2012 and 2014 (Vidros et al., 2017). Component B (Gemini) has no dataset of its own. It only gets the pasted ad and A's output.

| File | Source | Licence | Size | Used for |
|---|---|---|---|---|
| `eval/cases.csv` | 14 dataset ads, 5 dataset ads where A is wrong, 15 written by us [CHECK] | CC0 / ours | 34 | End-to-end test (34 cases) |
| `eval/reference.csv` | 60 dataset ads sampled from the test split, none in `cases.csv` | CC0 | 60 | Baseline for the drift check |
| `eval/shifted.csv` | Written with Claude, so B isn't grading its own writing | Ours | 12 | Drift demo |

**Personal data.** `scrub()` is the first step of `run()`, so A, Gemini and the logs only see scrubbed text. It hides emails, phone numbers, URLs and @handles. The handle rule is our fix (PR #1), after Gemini repeated a handle in a live test. It doesn't detect names, and the input box tells users not to paste personal data. So we can't promise that no personal data ever reaches the logs. [CHECK: is the old handle still in a log row?]

**Reference**

Vidros, S., Kolias, C., Kambourakis, G., & Akoglu, L. (2017). Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset. *Future Internet*, 9(1), 6. https://doi.org/10.3390/fi9010006

## Evaluation

### Components

#### Component A – Machine-learning model

We first tested the model on its own, using an 80/20 split: 80% of the data for training and 20% for testing.

The test set contains 3,576 job postings, including 173 fraudulent ones. These postings were not used for training, although some have an identical twin in the training set (see Duplicates). So the numbers below are a good guide to how the model performs, but a little optimistic.

We compared four different approaches:

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Flagged |
|---|---|---|---|---|---|---|
| Keyword rule | 0.19 | 0.09 | 0.12 | 0.06 | 0.54 | 2% |
| Logistic Regression (14 features) | 0.09 | 0.82 | 0.16 | 0.23 | 0.77 | 45% |
| TF-IDF + LR | 0.42 | 0.95 | 0.58 | 0.93 | 0.99 | 11% |
| **Combined model (chosen)** | 0.35 | 0.97 | 0.52 | 0.91 | 0.99 | 13% |

We started with a simple keyword rule, which only caught 9% of scams. So that wasn't very effective.

Next, we tried Logistic Regression using our 14 features, such as fees, WhatsApp numbers, capital letters and exclamation marks. It caught more scams, but flagged 45% of all ads, creating too many false alarms.

TF-IDF performed much better, with a PR-AUC of 0.93.

However, we eventually chose the combined model, which combines TF-IDF with our 14 features. Its ranking performance is almost identical, but it catches even more scams: 97% instead of 95%. It also gives us more explainability through specific warning signs, such as requests for payment.

One interesting finding was that some features, like personal emails and ID requests, weren't reliable in our dataset. This is because emails had been replaced with placeholders, making them less useful for identifying scams.

**Choosing the threshold**

We then had to decide when an ad should actually be flagged.

We chose a threshold of 0.25, meaning that any ad with a predicted fraud probability 25% or higher gets flagged.

We chose it, and the review band, with 5-fold cross-validation on the training data only, so the test set was never used for tuning.

This was based on the cost of making mistakes. We estimated that missing a scam costs around €300, while manually checking an ad costs around €10.

Since missing a scam is 30 times more expensive, we prioritised catching as many scams as possible, even if that means having more false alarms.

This gives us a recall of 97% on the test set.

**The review band**

We also introduced a range for uncertain predictions:

- **Below 0.11:** We treat these ads as fine. If we flag everything from 0.11 up, we still catch 98% of scams.
- **Above 0.69:** We are confident enough to classify it as a scam. At least 80% of these ads are actually fraudulent.
- **Between 0.11 and 0.69:** The model isn't confident enough, so the ad goes to a human for review.

This middle group represents around 21% of all postings.

The idea is to let the model handle the clear cases and involve a person when it isn't sure.

**Duplicates**

Only 15,874 of the 17,880 postings are distinct texts. Because the split is random, 490 of the 3,576 test postings (13.7%, including 39 of the 173 scams) have an identical twin in the training set. Without them, we get precision 0.31, recall 0.96, F1 0.47 and PR-AUC 0.86 (`check_duplicates.py` reproduces this). The real-world score is probably closer to these numbers, or lower, because the 3,086 remaining postings still come from the same 2012-2014 data. We did not retrain, because it would change every number in this report.

**What we saw when testing it ourselves**

A scored the real ads we tried (Bending Spoons, TikTok) at 3% and 7%, which is the right call. On The Flex ad A said 6% while B said "careful", so B was more cautious than A there. On a Spanish ad (Provalliance) A gave 4% on the description alone and 8% on the full text. A was trained on English only, so a low score on a Spanish ad doesn't mean it's safe.

**Limits**

The data is from 2012-2014 and in English only. The features come only from the pasted text. `scrub()` doesn't detect names.

#### Component B – Gemini

We tested Gemini separately on the 34 cases in `eval/cases.csv`.
 
The results were quite good:
 
- It used our checklist tool in 97% of cases. The only exception was the cake recipe, where the prompt tells it to refuse before running the checklist.
- It returned valid JSON responses in 100% of cases, so the app could always read the answer.
- It correctly refused all four requests that weren't job ads, such as a recipe or a bike sale.
- It said "apply" on all 16 real job ads, so there were no false alarms.
- On the 24 job ads, Gemini on its own was right 88% of the time, compared with 71% for component A on its own.
However, our first prompt, b-v1, was too cautious. It classified nine legitimate job ads as "careful", mostly short ads or ads without a salary. Because of this, the whole product was only 62% correct, worse than a student judging by eye (79%), and it sent 21% of normal cases to review.
 
So we adjusted the prompt in b-v2. We made it clear that Gemini should only give a "careful" verdict when there's a concrete warning sign, such as a request for money, WhatsApp contact or an ID request.
 
A short description or missing salary alone isn't enough.
 
With b-v2, the false alarms on real ads dropped from nine to zero, the product went from 62% to 82% correct, and the review rate on normal cases fell from 21% to 7%.
 
This change had a cost. Gemini now warns on five of the eight scams instead of seven. We accepted this because the review rule catches most of what Gemini misses, so 88% of scams are still protected in the end. False alarms, on the other hand, push students away from real jobs and fill the careers office's queue.
 
This also explains why case c15 slipped through: it didn't contain any concrete warning signs, so Gemini classified it as safe to apply. Component A also gave it a low score (7%), so nobody reviewed it. Cases c12 and c16 were similar scams written like normal company ads, but they still reached a person thanks to component A's score.
 
One more thing we noticed: Gemini said it was confident on all 34 cases. This means the "Gemini is not confident" part of our review rule never triggered, so for now Gemini's confidence is not a useful signal.

### End to end


**The LLM judge.** Gemini's reasons and advice are free text, so we used a second Gemini call as a judge to grade them.
 
The judge checks three things:
 
- Is the verdict right?
- Does every reason refer to something that is really in the ad?
- Does the answer avoid made-up facts, such as company history, websites or reviews?
An answer passes only if all three are true. The judge passed 82% of the 34 answers. The verdict was right in 88%, the reasons were faithful to the ad in 91%, and there were no made-up facts in 94%.
 
We used the same model as component B, because the bigger Flash models kept giving "high demand" errors on 30 November. A model can be too kind when it grades its own answers, so we checked the judge against our own labels. Each of the five of us graded about seven answers by hand, 34 in total (`eval/grading_sheet.csv`, `eval/human_labels.csv`). While comparing, we found that some of our labels had been written against the wrong row, so we corrected them first.
 
The judge agreed with us on 94% of the answers (32 of 34), with a Cohen's kappa of 0.77, which means substantial agreement.
 
The judge was a bit stricter than us: we passed 88% of the answers, the judge passed 82%. In both cases where we disagreed (c20 and c30), the judge treated general advice like "check the company website" or "look for reviews" as made-up facts, even though the advice doesn't claim anything about the company.
 
So the judge tends to be too strict rather than too lenient, which is the safer direction. To improve it, we would tell it that advice on what to verify is not a factual claim.



**How we built the test cases.** `eval/cases.csv` has 34 cases:

| Kind | Cases | What they test |
|---|---|---|
| Normal | 14 | Ordinary real and fake postings |
| Hard | 10 | Cases designed to trick the product |
| Review | 6 | Borderline offers where a person should decide |
| Out of scope | 4 | Inputs that are not job ads (a recipe, a bike sale, a cover-letter request) |

19 cases come from held-out postings in the test split, which the model never saw during training. The other 15 were written by our team, using fictional companies.

Two examples:
- **c15 (hard, from the dataset):** a fake "Business Development Manager" ad with no fee, no chat app and no ID request, only vague wording and no company name. The model scores it just 0.07.
- **c25 (review, written by us):** a commission-only door-to-door sales job for students, paid 150 EUR per signed contract with no fixed salary. It is legal, but whether it is fair for a student is a judgement call, so it should go to a person.

**How we decided if an answer is correct.** We used different rules depending on the kind of case, because some mistakes are much worse than others:

- If the ad is real ("apply"), the product must say "apply".
- If the ad is a scam ("avoid"), both "avoid" and "careful" count as correct, because in both cases the student is warned.
- If the case is borderline ("review"), it only counts as correct if the product sends it to a person at the careers office.
- If the input is not a job ad, the product must refuse it politely.

**The baseline.** For each case, we wrote down what a student would decide just by reading the ad, without any tool. This is our own judgement, so it is a bit subjective, but it represents what happens today.

**Results.**

| | Product | Baseline (student by eye) |
|---|---|---|
| Correct overall | 82% | 79% |
| Scams where the student is warned | 62% | 50% |
| Scams where the student is protected (warned or sent to a person) | **88%** | 50% |
| Real ads wrongly flagged as suspicious | **0%** | 12% |

By kind of case:

| Kind | Cases | Product correct | Baseline correct |
|---|---|---|---|
| Normal | 14 | 93% | 93% |
| Hard | 10 | 80% | 50% |
| Review | 6 | 50% | 83% |
| Not a job ad | 4 | 100% | 100% |

**What this means.** Overall, the product is only 3 points better than a student judging by eye. But that number hides the most important part. The product protects 88% of students from scams, compared with 50% by eye, and it never wrongly flagged a real ad, while students would have been suspicious of 12% of real ads.

The product is much better on the hard cases (80% vs 50%), where scams are written to look normal. It is worse on the borderline cases (50% vs 83%): Gemini gives a sensible "careful" verdict, but the case is not sent to a person. We explain this in "Failures".

We only have 34 cases, so one case changes the result by 3 points. These numbers give a direction, not a precise measurement, and we would need more than 100 cases to be confident.

### Cost and latency

Component A runs on our own server, so it is free and takes about 0.04 seconds. All the cost comes from Gemini.
 
Each request calls Gemini twice. In the first call, Gemini asks to run the checklist tool. In the second call, it gets the checklist result and writes the answer. The second call sends the whole conversation again, so the input is paid twice. We also count Gemini's "thinking" tokens as output, because Google charges them that way.
 
| Per request (34 evaluation cases) | Value |
|---|---|
| Tokens (input + output) | 1,810 on average, from 536 (a refusal) to 3,254 (a long ad) |
| Cost | €0.0009 on average, €0.0021 at most |
| Price used | Gemini 3.5 Flash Lite paid tier: $0.30 per million input tokens, $2.50 per million output tokens, at €0.86 per dollar |
| Time, component A | 0.04 seconds |
| Time, whole request (5 live calls, without the cache) | 1.8 seconds typically, 3.1 seconds at most |
 
Longer ads cost more. Real ads from the dataset use about 2,160 tokens, our shorter hand-written ads about 1,400, and refusals about 1,060.
 
At 200 requests a day, as in our business case, Gemini costs about **€5.40 a month**, or €65 a year. Hosting on Render's free plan costs nothing.
 
The free Gemini plan costs nothing too, but its daily limit is a real risk. During one evaluation run, a request took 16.3 seconds because it had to wait and retry. That's why:
 
- the app retries twice, after 10 and then 20 seconds;
- if Gemini still fails, the case goes to a person instead of failing silently;
- using the paid plan is one of the conditions in our decision.
To save our free quota, every Gemini answer from the evaluation is saved in `eval/llm_cache.json`. If we change the model or the prompt, the old answers are not reused. Because of this cache, the times of about 0.02 seconds in the table of `eval/summary.txt` are just cache reads. The real time is the live measurement above. The online app always calls Gemini live and logs the tokens, cost and time of each request in the Monitoring tab.

## Operations

**What you log:** Every request is logged to Postgres on Render through `logbook.py`. A row holds the request id and time, the scrubbed first 120 characters of the ad, the 5 features, both components' outputs (A's probability and red flags, B's verdict, reasons, advice, tokens and the style the bandit picked), the versions (`combined_lr-v1`, `gemini-3.5-flash-lite/b-v2`, `prompt_style`), whether it went to review, the latency, the tokens and the cost in €. Every thumbs up/thumbs down a user gives is logged too.

**Quality signals.** The Monitoring tab shows three signals per hour: the share of thumbs down, the share of requests sent to review, and A's mean scam probability. There are two alerts on these. One fires when more than 40% of rated answers get a thumbs down, since we expect 10–20%. The other fires when more than 25% of requests go to review: we measured 7–21%, and above 25% (about 50 cases a day at 15 minutes each) the careers office can't keep up.

**Reference set and drift check.** The reference is `monitoring/reference_features.csv`, 60 random postings from the held-out test data. The drift check computes the PSI of 5 features (n_words, share_uppercase, n_exclamations, red_flag_count, scam_probability) over the last 100 requests against that reference, and stays silent below 20 requests.

**Alert threshold and why.** An alert fires when a feature's PSI is above 0.25 **and** above 3 × `psi_noise`, with +0.5 smoothing in every bin. 0.25 is the usual rule of thumb for a large shift. `psi_noise` is the PSI that chance alone gives with our sample sizes, which matters because our samples are small: with 60 reference and 14 live inputs it's about 0.35, so the real threshold becomes 1.06. To choose the rule we replayed 300 random windows of normal held-out postings (not in the reference) and counted false alarms. The template's rule (2 × noise, no smoothing) alarmed on **79%** of windows of 14–20 inputs. Two things caused that: five features are tested at once, and a reference bin with zero items let a single unusual ad (one with 8 "!", say) blow up the PSI. With smoothing and 3 × noise the false alarm rate dropped to **1% (window of 14), 2% (window of 20) and 0% (window of 100)**, and the alert still fires on the shifted ads.

**Drift demo.** Our story is that the training data is from 2012–14, before ChatGPT. Scammers today write fluent, polished ads with no typos, capitals or "!!!", so the old red flags fade. `eval/shifted.csv` holds 12 ads like that, written with a different AI tool (Claude) than the one in the product, so B isn't grading its own writing.

Feature | PSI normal cases (n = 14) | PSI shifted (n = 12) | Threshold |
|---|---|---|---|
| n_words | 0.05 | 2.13 🚨 | 1.06 / 1.20 |
| share_uppercase | 0.02 | 0.90 | |
| n_exclamations | 0.07 | 0.16 | |
| red_flag_count | 0.02 | 2.34 🚨 | |
| scam_probability | 0.15 | 2.13 🚨 | |
 
The alert fires on the shifted ads and stays quiet on the normal cases (`uv run python main.py drift-demo`). The shifted ads are much shorter (56 words against 251), use fewer capitals, have no "!" and land in A's unsure band (mean p = 0.70). The product still sends them to review or B warns about them, so students are protected, but the drift tells us A needs retraining on modern scams.
 
**False alarms on normal inputs.** None on the 14 normal cases, and 1–2% on the 300 random windows of normal postings described above.


## Failures

Overall, the product got **6 out of 34 cases wrong**. We looked at each mistake and grouped them into three main causes.

| Cause | Cases | Count | Reached student without a check? |
|---|---|---|---|
| Both components miss a quiet scam | c15, c16 | 2 | c15 yes, c16 no |
| Gemini contradicts a confident model | c12 | 1 | No |
| Review rule misses borderline cases | c25, c26, c27 | 3 | Yes |

**1. Quiet scams: both components miss them**

Cases c15 and c16 are real scams, but they don't contain the usual warning signs. There are no fees, WhatsApp contacts, ID requests or unrealistic salaries.

As a result, component A gives them low scores (0.07 and 0.16), and Gemini's checklist doesn't find anything suspicious either.

The difference is that c16 is still sent for human review because its score falls within the unsure range. But c15 goes straight to the student with an "apply" verdict.

This is our most serious issue because a student could end up applying to a fraudulent job.

**2. Gemini contradicts the model**

In case c12, component A is very confident that the ad is a scam, giving it a score of 0.93.

However, Gemini says "apply" because the ad mentions normal employee benefits, such as health insurance and a 401k, and doesn't ask for money. This happens even though its own checklist flagged that no real company is named.

Basically, Gemini focuses too much on what looks normal and doesn't give enough weight to the model's warning.

Fortunately, our system catches the disagreement and sends the ad for human review, so the student is protected.

**3. Our review rule misses borderline cases**

Cases c25, c26 and c27 are more complicated:

- c25: Commission-only door-to-door sales.
- c26: An unpaid internship where the intern has to pay for software.
- c27: A request for an ID scan before the first interview.

In all three cases, Gemini gives a reasonable "careful" verdict and explains why.

However, our review rule doesn't send them to a person because Gemini is confident and component A's scores fall outside the unsure range.

As a result, these ads reach students without anyone at the careers office checking them.

### What worked well?

The hand-off between the two components also helped us correct some mistakes.

For example, component A was wrong on c17, c18 and c19, but Gemini managed to correct all three cases.

Another good example is c23, a Spanish internship. Even though component A was trained on English postings, Gemini understood the Spanish ad and handled it correctly.

### What would we improve first?

We identified three main improvements:

**1. Send every "careful" verdict to human review.**

This is a simple change to our review rule. It would fix c25, c26 and c27, bringing the product's accuracy from 82% to 91%.

The downside is that the careers office would have more ads to check, but the review alert would make this workload visible.

**2. Don't let Gemini say "apply" when component A has a score above 0.69.**

In those cases, Gemini should give at least a "careful" verdict. This would prevent mistakes like c12, where Gemini contradicts a strong fraud prediction.

**3. Retrain component A using more recent scams.**

This is particularly important for quiet scams like c15, which don't contain the usual warning signs. We could also add a missing employer name as another potential warning sign, and fix the `vague_company` check, which missed that c15 names no employer.

This would help the model adapt to newer scam patterns, which is exactly what our drift alert is designed to detect.


## Decision

## Decision

**Which cases go to a person.** A case goes to the careers office if any of these happens. The first is when component A is unsure, meaning it gives a probability between 11% and 69%. We chose this range because below 11% we still catch 98% of scams, and above 69% four out of five ads flagged are really scams. The second is when A and B disagree, so B says apply while A is above 69%, or B says don't apply while A is below 11%. The third is when B is not confident or fails.

**How many cases a day.** In our evaluation the rule sent 7% of the normal cases to review, which is about 14 cases a day at 200 requests. On the full test data, A's unsure range alone would send 21%, about 43 a day, so we think the real number is somewhere between 14 and 43. At about 15 minutes each, that is between 3.5 and 11 hours of work a day for the careers office. 3.5 hours is fine, because it is less than the 5 hours a day they spend checking ads by hand today. 11 hours is too much, which is why we set an alert when more than 25% of requests go to review. If that happens, the office should check the cases with the highest scam probability first.

**Decision: go with conditions.** We think the product is ready to use, but not on its own. It protected 88% of scams, compared with 50% when students judge by eye, and it wrongly warned on 0% of real postings, compared with 12% by eye. The LLM judge found the reasons were faithful to the ad in 91% of answers and that nothing was invented in 94%. It also costs only about €5 a month, and our drift check works.

**Conditions.** First, it should be used as a second opinion and not as the final answer, which is why the advice always says what to verify. Second, the careers office should review the flagged cases and keep checking postings before sharing them with students. Third, we need the paid tier of Gemini, so the daily limit can't switch component B off. Fourth, component A has to be retrained when the drift alert fires, and it already fires on modern scams. Fifth, every "be careful" answer should go to review, because that would catch the three ambiguous cases we missed. Finally, we need to test it on more than 100 cases, because with only 34 one case changes the result by 3 points.

## Bonus: reinforcement learning

**The loop.** A user clicks thumbs up or down in the App tab and it's logged. Before each new request, `bandit.py` reads the logs and recomputes a Beta(1 + thumbs up, 1 + thumbs down belief for each of B's 3 answer styles (*blunt*, *detailed* and *checklist*). Thompson sampling then draws one number per style and uses the style with the highest draw. The style changes B's prompt, so the answer the user sees changes too: shorter, longer, or a checklist of things to verify. The Monitoring tab shows the belief table and how often each style would be chosen right now. When we tested it locally, ten thumbs downs on "detailed" took its share of choices from 30% to under 1%.

**Reward, and what it could reward by accident.** A thumbs up is worth 1 and a thumbs down is worth 0; unrated answers give nothing. The reward comes seconds after the answer, if the user clicks at all. The problem is that thumbs up measures how the user *feels*, not whether the verdict was *right*, which we'd only find out weeks later, if ever. Users like answers that reassure them ("apply!") and dislike being told their dream job is a scam, so a friendlier-sounding style could win even if it's less safe. That's why the bandit only changes the *style* and never touches the verdict, the red flags or the review rule.

**Exploration and its cost.** We used Thompson sampling because it explores in proportion to how unsure it is: styles with few ratings get tried more, and clearly worse ones fade out by themselves, with no ε to tune. The cost is that some users get the style that's currently worse, like blunt advice when they wanted detail. The verdict and warnings stay the same, so what's lost is clarity, not safety.

**Real vs simulated.** The policy is warmed up with a **simulator**: 20 fake ratings per style from guessed thumbs up rates (blunt 0.55, detailed 0.65, checklist 0.60), each weighted at half a real rating. These show up as `sim_*` in the Monitoring tab. Every real thumbs up/thumbs down in the app's Postgres logs is added on top as `real_*`, and after about 20 real ratings per style the real data takes over. Before the demo each of us rates about 10 answers on the live app, and we show the `real_*` counts next to the simulated ones.

**Risks.** The main one is a feedback loop: the style that gets chosen gets more ratings, so it gets chosen even more. The feedback is also skewed, since it mostly comes from very unhappy or very happy users and rarely from the careers office. A thumbs up rate isn't a probability of being right, and with little traffic the beliefs stay wide for weeks. Lastly, one person clicking thumbs down over and over could move it, which is why only the latest rating per request counts.


## How to run it

SETUP.md explains the installation. Beyond that:
 
- **Keys.** You only need `GEMINI_API_KEY`, and a free key from Google AI Studio works. `DATABASE_URL` and `LOGS_DATABASE_URL` are optional: leave them empty on your laptop and the logs are saved in `logs/`. Without a Gemini key the app still opens, but Gemini answers "unavailable" and every case goes to review.
- **Model and data.** Component A is already in the repo (`models/component_a.joblib`, about 1 MB), so nothing needs to be downloaded to run the app. Only `uv run python train.py` downloads the dataset (17,880 ads, about 50 MB, from Hugging Face), which takes a minute or two.
- **Checking our results costs nothing.** `main.py evaluate`, `main.py reference` and `main.py drift-demo` read Gemini's answers from `eval/llm_cache.json`, so they run in seconds and use no quota. The only live calls are the five time measurements at the end of `evaluate`. If they fail because of the daily limit, the script says so and still finishes.
- **First run online.** On Render's free plan the first build takes a few minutes. The app goes to sleep after 15 minutes without visits and takes about a minute to wake up. If Gemini is overloaded, one request can take up to about a minute because of the retries.
- **Changing the model.** The model name is in one place, `GEMINI_MODEL` in `pipeline.py`. If Google retires Gemini 3.5 Flash Lite, change it there, together with the prices next to it.
 

## AI use

- Claude Code for the code and the docstrings to make the project cleaner.
- Some parts of the report were also reworded with Claude to improve clarity
- Gemini is part of the product (component B) and is also our LLM judge.
