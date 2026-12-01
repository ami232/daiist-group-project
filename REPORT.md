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

*Where each component's data comes from, with links, licences and sizes. Confirm that there is no personal data in your inputs or logs.*

## Evaluation

### Components

*Each component on its own: the metric, the result, the test data and its size.*

### End to end

*How you wrote `eval/cases.csv` (counts by kind, two examples). Results against the baseline. Where the output is free text: the judge's rubric and your agreement with it on your own labels.*

### Cost and latency

*Per request: tokens, euros and seconds, for each component and in total. What it would cost per month at the volume in your business case.*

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

*Failed end-to-end cases grouped by cause (which component, or the hand-off between them), with counts, and what you would fix first.*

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

*Anything beyond SETUP.md that the professor needs to run it: which keys, any download step, how long the first run takes.*

## AI use

*What you used and how, or "none".*
