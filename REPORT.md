# Suitability Copilot – Report

- **Team (Blackboard group name):** Group 9
- **Section:** BBADBA 5A
- **App URL:** https://suitability-copilot.onrender.com
- **Final commit:** tag `final`, added at the very end
- Members and who did what go in [CONTRIBUTIONS.md](CONTRIBUTIONS.md), not here

## 1. Business case

Suitability Copilot is built for private-banking advisors recommending a portfolio to a client. Under MiFID II the advisor must check that the portfolio fits the client's risk profile and write a suitability statement explaining why. Today a points grid turns the client's questionnaire into a risk profile from 1 to 5, and the advisor checks each fund's risk score (SRI) by hand before writing the statement.

The grid adds up points and ignores red flags such as needing the money within 2 years. On 30 clients our model never saw during training, the grid put 15 (50%) in a riskier profile than we assigned when labeling them, compared with 4 (13%) for our model. The sample is small; however, too risky is the mistake that leads to complaints.

Our product predicts the profile, checks the portfolio with fixed rules, and drafts the statement, which the advisor reviews and signs. Our main metric is the share of clients rated too risky, followed by end-to-end accuracy against the grid. The euro value rests on our own assumptions, mainly that reviewing a draft takes 5 minutes instead of 20 to write it by hand. Fewer complaints would add to it, but we could not put a number on that.

| Assumption | Value | Where it comes from |
| --- | --- | --- |
| Time saved per statement | 15 min | 20 min by hand vs 5 min to review a draft (our assumption) |
| Advisor cost | 60 €/hour | Salary + overhead (our assumption) |
| Statements per advisor per year | 200 | About one per working day (our assumption) |
| Advisors | 100 | Example bank size |
| Value per statement | about 15 € | 15 min x 60 €/h |
| Value per advisor per year | about 3,000 € | 15 € x 200 |
| Value for 100 advisors | about 300,000 €/year | |
| Running cost per request | 0.0008 € | Our measured Gemini cost |

## 2. Architecture

![Architecture diagram](Architecture_diagram.png)

Component A, a scikit-learn model, predicts the risk class with a confidence level and shows the grid's class for comparison. Component B, a Gemini 3.5 Flash-Lite agent, takes that class, looks up each fund with `lookup_fund`, runs `check_suitability`, and writes the statement. Invalid requests are refused before reaching A.

The rules decide whether a portfolio is suitable, never Gemini, so a hallucination can make the wording wrong but cannot change the verdict. We set the limits ourselves, so a bank would have to set its own:

| Risk class | Profile | Max SRI of one fund (if 5% or more of the portfolio) | Max weighted SRI of the portfolio |
| --- | --- | --- | --- |
| 1 | Conservative | 2 | 2.0 |
| 2 | Cautious | 3 | 2.5 |
| 3 | Balanced | 4 | 3.5 |
| 4 | Dynamic | 5 | 4.5 |
| 5 | Aggressive | 7 | 6.0 |

Funds under 5% of the portfolio are excluded from the single-fund limit.

Scikit-learn suited A because the data is a small table; it fits in Render's 512 MB free tier and gives the probabilities our confidence rule needs. Of the 3 models compared with 5-fold cross-validation, gradient boosting scored best (macro F1 0.62 against 0.55). With tools, the agent works from our fund data instead of memory. We switched from Gemini 2.5 Flash to 3.5 Flash-Lite after running out of free quota and the model being retired for new users.

We did not reuse code from assignments 1-3. We reused the approach from assignment 3 of checking an LLM judge against our own labels with Cohen's kappa, but wrote new code for it. The course template provided logging, monitoring and deployment.

## 3. Data

All clients in this project are invented, and the fund data is public. No real client data was used, and there is no personal data in our inputs or logs. The fund data comes from each fund's public KID on the issuer's website (iShares, Carmignac, Amundi and others); the clients are synthetic and made by our own script, so no licence applies.

| Data | Size | Source | Used for |
| --- | --- | --- | --- |
| Training clients (`data/clients_to_label.csv`) | 150 clients | Invented by `data/generate.py`; labels made with Claude | Training and testing component A |
| Funds (`data/funds.csv`) | 17 funds | Real UCITS funds and ETPs; SRI and fees from each fund's KID | The agent's `lookup_fund` tool and the check |
| Test cases (`eval/cases.csv`) | 34 cases | Written with Claude, reviewed by the team | End-to-end evaluation |
| Reference inputs (`eval/reference.csv`) | 40 requests | Invented, same population as training | Drift check (normal traffic) |
| Shifted inputs (`eval/shifted.csv`) | 15 requests | Invented retirees aged 68-88 | Drift demo |
| Judge labels (`eval/human_labels.csv`) | 30 statements | Labelled by Cloe | Checking the LLM judge |

The script creates each client from a hidden risk tolerance and adds random noise to the answers. Some clients therefore give answers that do not fit together, such as wanting aggressive growth but needing the money within two years. These are the cases where the points grid tends to fail.

Claude gave each client a risk class from 1 to 5, which the professor allowed for this step. It looked at all the answers together, the way an advisor would. For example, a short horizon limits the class, and a low tolerance for losses counts more than the stated objective. The team reviewed the labels. Our labels match the script's own rule for only 52% of clients, so the model learns this advisor-style judgement and not the script's formula. Only 14 clients are in class 5, so the model has few examples of very aggressive investors.

The risk score (SRI) and yearly costs of each fund come from its KID. Long euro government bonds have an SRI of 4, so a portfolio that looks safe can still fail the check for a cautious client.

One limit is that the training labels and the expected answers in the test cases were made the same way. Our results show how well the product matches our own judgement, not how it compares with real advisors.

## 4. Evaluation

### Component A: risk model vs points grid

We compared three models (logistic regression, random forest and gradient boosting) with 5-fold cross-validation. Gradient boosting scored best (macro-F1 0.62 against 0.55), so we used it. The table shows its results on 30 clients it never saw in training.

| Metric (30 held-out clients) | Risk model | Points grid |
| --- | --- | --- |
| Right class | 70% | 47% |
| Macro-F1 | 0.65 | 0.46 |
| Off by at most one class | 97% | 80% |
| Rated too risky | 13% | 50% |
| Calibration error (ECE, 0 = perfect) | 0.18 | n/a |

The model beats the grid on every measure. The most important line is "rated too risky", because these clients could be sold products that do not suit them. The grid makes this mistake for half of the clients, the model for 13%.

The model's weak point is its confidence. A calibration error of 0.18 means its confidence is on average 18 points away from how often it is actually right, and usually too high. This matters because only cases below 60% confidence go to an advisor. The three clients the model rated too risky all had a confidence of 80% or more, so none of them were reviewed (see Failures).

### Component B: the statements

An LLM judge (Gemini, `JUDGE_PROMPT` in `evaluate.py`) checks each statement against six rules:

1. The verdict is the same as the check's
2. Every issue is named
3. The fund data is correct
4. No returns are promised
5. Any liquidity need is mentioned
6. It ends with "Draft for advisor review and signature."

The judge passed 24 of 30 statements (80%). The agent ran the suitability check in all 30 cases. Since the verdict always comes from this check, Gemini only writes the text and cannot change whether a portfolio is suitable.

### Can we trust the judge?

Cloe labelled the same 30 statements against the same rules. The two agreed on 26 of 30 (87%). Cohen's kappa, which removes the agreement that could happen by chance, is 0.44 (moderate). It is lower than 87% because almost all statements pass.

| | Judge PASS | Judge FAIL |
| --- | --- | --- |
| **Cloe PASS** | 24 | 4 |
| **Cloe FAIL** | 0 | 2 |

The judge caught both statements Cloe failed. In all four disagreements, the judge failed a statement Cloe had passed, mostly because it thought the full fund names were invented. The judge only receives fund codes, not the fund table, so it cannot check the names. The real pass rate is therefore probably above 80%.

### End to end

We wrote 34 test cases with the help of Claude: 18 normal, 6 hard (clients whose answers contradict each other), 6 that should go to review and 4 that the product should refuse. Two examples:

- **h05 (hard):** a 29-year-old expert who wants aggressive growth but would sell everything after a 20% fall. The right class is 2. Both the grid and the model said 5, the model with 99% confidence.
- **r02 (review):** a cautious client (class 2) with 60% in long government bonds. These bonds have an SRI of 4, above the class 2 limit of 3, so the portfolio is not suitable. The product gets the class and the verdict right, although the statement itself did not name the issue (see Failures).

A case is correct when both the risk class and the verdict are right, or when an out-of-scope request is refused. The grid is checked with the same rules.

| Result (95% bootstrap interval) | Product | Today's process (grid) |
| --- | --- | --- |
| Right class and right verdict (34 cases) | 76% (62-88%) | 59% (41-74%) |
| Right risk class only (30 cases) | 73% (57-87%) | 53% (37-70%) |

| Kind of case | Cases | Product right | Grid right | Sent to review |
| --- | --- | --- | --- | --- |
| Normal | 18 | 83% | 67% | 50% |
| Hard | 6 | 33% | 0% | 33% |
| Review | 6 | 83% | 67% | 100% |
| Out of scope | 4 | 100% | 100% | 0% (refused) |

The product does better than the grid in every kind of case. Because the test set is small, we also bootstrapped the difference between the two on the same cases. The product is 17.6 points better, with a 95% interval of 0 to 35 points. It is likely better, but 34 cases are not enough to prove it.

All six review cases were sent to review. Half of the normal cases were also sent to review, which adds work for the advisor (see Decision).

### Cost and latency

| Per request | Risk model (A) | Agent (B) | Total |
| --- | --- | --- | --- |
| Median time | 0.005 s | about 2.6 s | about 2.6 s |
| Tokens | 0 | about 1,540 | about 1,540 |
| Cost | €0 | about €0.0008 | about €0.0008 |

Gemini 3.5 Flash-Lite costs $0.30 per million input tokens and $2.50 per million output tokens (ai.google.dev, November 2026). At 20,000 statements a year (100 advisors × 200), the product costs about €16 a year, or about €1.30 a month. Gemini's time (about 2.6 s) was measured on the first, uncached run; the saved results reuse cached answers, so they show almost no time for the agent.

## 5. Operations

### Logging and monitoring

Every request is logged in Render's PostgreSQL database (or in local files during testing): a summary of the client input, the outputs of both components, the model and prompt versions, the time taken, the tokens, the cost and the advisor's feedback. All clients are synthetic, so the logs hold no personal data.

The Monitoring tab tracks five quality signals over time:

- Percentage of cases sent to additional advisor review.
- Percentage of negative user feedback among rated requests.
- Average model confidence.
- Percentage of unsuitable portfolios.
- Percentage of out-of-scope requests.

### Drift detection

We use the Population Stability Index (PSI) to check whether clients change. We compare up to the last 100 requests with a reference set of 40 normal requests.

An alert fires when the PSI is above 0.25 (the usual level for a real change) and also above twice the PSI expected by chance. With small samples the PSI moves a lot by chance alone, so the second condition avoids false alarms.

At first, empty bins gave very high PSI values even for normal clients. We fixed this by adding half a count to each bin.

There are two alert rules in our live monitoring system:

- **Drift alert:** needs at least 20 requests, so that a handful of unusual clients does not trigger it.
- **Feedback alert:** fires when more than 40% of rated requests get 👎, with at least 20 ratings. Our real ratings were 27% 👎 (4 of 15), so 40% is clearly above the normal level, and the minimum of 20 stops 2 or 3 unhappy clicks from setting it off. With only 15 ratings so far, this alert could not fire yet.

### Drift demo: normal clients vs retirees

To test whether our monitoring system works, we compared 18 normal clients and 15 retirees against our reference dataset.

| Feature | PSI on 18 normal cases | PSI on 15 retirees | Alert on retirees? |
| --- | --- | --- | --- |
| Age | 0.25 | 2.36 | Yes |
| Horizon (years) | 0.09 | 2.37 | Yes |
| Predicted risk class | 0.09 | 1.40 | Yes |
| Model confidence | 0.45 | 0.68 | No |
| Experience | 0.20 | 0.45 | No |
| Number of funds | 0.00 | 0.19 | No |
| Wealth (log) | 0.01 | 0.14 | No |

The thresholds were about 0.64 for normal clients and 0.73 for retirees. False alarms on normal inputs: 0 of 7 features. On retirees, 3 features alerted.

The alert catches changes both in the inputs (age, horizon) and in the model's predictions (risk class).

However, detecting drift does not necessarily mean that the model is performing worse. If we received this alert in a real scenario, we would first check how well the model performs on this new group of clients, collect more labelled data and retrain it if necessary.

## 6. Failures

### Risk model errors

Eight of the 34 end-to-end cases were wrong, and all eight came from Component A. None came from the hand-off or the rules: they worked correctly, but with the wrong risk class.

| Case | What the client looks like | Right class | Model said | Confidence | Error | Sent to review? |
| --- | --- | --- | --- | --- | --- | --- |
| h05 | Young expert, but would sell everything after a fall | 2 | 5 | 99% | Too risky | No |
| h06 | No experience, €50k of wealth, aggressive answers | 3 | 5 | 80% | Too risky | No |
| h02 | Age 70, long horizon (estate planning) | 3 | 4 | 99% | Too risky | No |
| c04 | Classic balanced profile | 3 | 2 | 59% | Too cautious | Yes |
| c06 | Experienced, wealthy, growth | 4 | 3 | 87% | Too cautious | Yes |
| c13 | Aggressive, experienced | 5 | 4 | 99% | Too cautious | Yes |
| h03 | Growth objective but accepts only an 8% loss | 2 | 1 | 77% | Too cautious | Yes |
| r04 | Growth client with an unknown fund | 4 | 3 | 51% | Too cautious | Yes |

Five clients were rated too cautious and three too risky. The second kind matters more: these clients could lose money on unsuitable products, which leads to complaints and regulatory problems.

None of the three too-risky cases was flagged for review. In h05, a client who would sell everything after a 20% fall was rated Aggressive with 99% confidence. Their confidence was above 60% and their portfolios passed the check for the wrong class, so the review rule did not fire. The model gives too little weight to red flags and can be very confident when it is wrong.

### Agent errors

Cloe found two incorrect statements among the 30 (both also failed by the judge):

- **h04:** The agent incorrectly reported that an SRI-6 fund complied with a Balanced profile and did not include an explanation regarding how the allocation below 5% was handled as an exception to the individual fund rule.
- **r02:** The agent did not report that a fund had an SRI rating of 4, which exceeded the client's maximum allowed of 3.

Several other statements also overstated how much loss a client could bear, or claimed full regulatory compliance, which goes beyond what the product checks.

### Suggested improvements

What we would fix first:

1. **Red-flag rules** that cap the risk class: at most 2 for clients who would sell everything after a fall or need the money within 2 years, at most 3 for clients with no experience.
2. **Calibrate the model** before relying on the 60% confidence threshold.
3. **More training data**, especially aggressive investors and clients with contradictory answers.
4. **A stricter prompt and rubric**, so that statements match the client's answers.

The product beats today's process, but these errors show why the advisor must stay in the loop.

## 7. Decision

**Go with conditions.** On 34 test cases the product got the class and the verdict right 76% of the time, against 59% for today's grid, and it rated 13% of held-out clients too risky, against 50%.

The sample is small: the 95% interval for the difference is 0 to 35 points, so the gain still has to be confirmed on real clients.

### How cases should be reviewed

Every statement remains a draft for an adviser to read and sign. The adviser, rather than the AI, remains responsible for the final recommendation under MiFID II.

We also send a case for closer review when the model's confidence is below 60%, the portfolio is not suitable, or Gemini is unavailable.

50% of normal cases are flagged. At 200 statements per advisor per year (about one per working day), that is about one flagged case every two days per advisor, or about 40 to 50 flagged cases a day for a bank with 100 advisors. We consider this manageable in return for the extra safety.

### Conditions to be implemented before going live

1. **Add red-flag rules.** A client who would sell everything after a fall, has no investment experience, or needs money within two years should have their risk class capped by fixed rules.
2. **Calibrate the model's confidence.** The model's confidence was unreliable, with an error of 18 percentage points. We need to improve this before trusting the 60% review threshold.
3. **Keep adviser signature and review.** Every draft should show the suitability issues next to the statement, and the adviser should sign every final suitability statement.
4. **Monitor the live system.** We should continue to monitor drift, adviser feedback and the number of unsuitable portfolios. We should retrain or relabel the model if a new client group, such as retirees, appears.

**What would make it a no-go:** if the too-risky errors cannot be brought down (they are the regulatory and complaint risk), or if advisors stop reading the drafts.

## 8. Bonus: reinforcement learning

We added a reinforcement-learning bandit that learns which of three statement styles advisers prefer: standard, concise or regulatory. The bandit only changes the wording. The risk class, suitability verdict and issues remain fixed by the model and suitability rules, so it cannot make an unsuitable portfolio appear suitable.

When an adviser clicks thumbs up or thumbs down, thumbs up gives a score of 1 and thumbs down gives a score of 0. The bandit updates its estimate after the feedback and uses Thompson sampling to choose the next style. This explores styles with uncertain results and favours styles that appear to perform better.

| Condition | What we did |
| --- | --- |
| 1. The loop closes | Advisor clicks thumbs up / down → logged → posterior recomputed from the logs (right after each click, at most every 30 s otherwise) → the next request's style changes; the Monitoring tab shows each style's "chance of being picked now" |
| 2. Reward justified | Thumbs up = 1, thumbs down = 0; no click = no reward; refusals and template statements get none. Arrives when the advisor clicks (seconds to minutes) |
| 3. Exploration | Thompson sampling: explores in proportion to uncertainty, no ε to tune, suits very few clicks |
| 4. Real vs simulated | Warm-up: 60 simulated requests at half weight (`monitoring/bandit_prior.json`); real part: 15 statements rated on the Render app (11 up, 4 down), each checked against the 6 rules with Claude's help before rating |
| 5. Risks | Feedback loops, who clicks and who doesn't, calibration (below) |

We warmed the bandit with 60 simulated requests. The simulation assumed approval rates of 60% for standard, 70% for concise and 50% for regulatory. We also collected real feedback from 15 statements in the app. Concise then overtook regulatory and increased from a 30% to a 54% chance of being selected. This was useful evidence that the system could learn from real feedback.

| Style | Before: chance picked | Real up / down | Shown (real) | Estimated approval rate after | After: chance picked |
| --- | --- | --- | --- | --- | --- |
| Standard | 7% | 1 / 1 | 2 | 44% | 4% |
| Concise | 30% | 3 / 0 | 4 | 71% | 54% |
| Regulatory | 63% | 7 / 3 | 10 | 70% | 42% |

This approach has limitations. An adviser may prefer a short, smooth statement even when it misses an issue, and unhappy advisers may leave feedback more often than satisfied ones. Basically if they are too busy, they may approve the shortest one. We therefore should only count a thumbs up as reliable if the statement also passes the independent judge. There's also a risk with the feedback loop: the style shown most collects the most feedback; Thompson sampling keeps trying the others while they are uncertain.

## 9. How to run it

1. `uv sync` (about 1 minute the first time), then copy `.env.example` to `.env` and set `GEMINI_API_KEY`. `GEMINI_MODEL` is optional; the code already uses `gemini-3.5-flash-lite`.
2. `uv run python app.py`: the model, reference features and Gemini cache are committed, so it starts in a few seconds
3. To rebuild everything: `uv run python data/generate.py` (keeps the labels), `uv run python train.py`, `uv run python main.py reference`, `uv run python main.py evaluate`
4. `uv run python check.py` passes all 5 checks; `uv run python bandit.py status` shows what the bandit has learned
5. Without a Gemini key the app still gives the class and the verdict, with a template statement, and sends every case to review

## 10. AI Disclosure
The research ideas, the code design and the case study are entirely our own work. All labels, including the reinforcement labels, were assigned manually by humans. The synthetic data was generated by Claude (Anthropic) from prompts and specifications we wrote, and it is marked as synthetic throughout. We reviewed all outputs and take full responsibility for the content. 

