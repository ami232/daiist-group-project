# Group Assignment Report

- **Team** (Blackboard group name): Group 6
- **Section**: BBA DBA A
- **App URL** (on Render): https://bidsense-ira5.onrender.com
- **Final commit** (tag `final`): [Tagged submission commit](https://github.com/hugo042618-netizen/daiist-group-project/commit/final)

## Business case

Public bodies in Spain publish tenders every week, and a company that sells to the public sector cannot answer all of them. Preparing a bid takes a lot of time and money, and that cost is lost if the company does not win. BidSense is built for the bid manager of a Spanish SME, who must decide for each tender whether to bid. It reads the pasted tender text and answers **BID**, **DON'T BID** or **SEND TO REVIEW** (a person decides), and it always gives its reasons.

Today the manager decides from experience, with no estimate of how many competitors will bid. We compare BidSense with two stand-ins for this:

- **Bid on every tender.**
- **A rule of thumb** that assumes the usual number of bidders for the tender's CPV division and uses the same decision rule.

BidSense predicts how many companies will bid, which gives the chance of winning (1 ÷ expected bidders). It then asks whether the likely profit is larger than the cost of preparing the bid:

**expected value = win chance × contract value × margin − bid cost**

With our defaults, a bid cost of €11,400 and a margin of 6%, a bid pays off when the contract value divided by the expected number of bidders is above about €190,000. Each company can type its own bid cost and margin in the app.

We measure success by (1) the share of decisions that match the correct one, meaning the same rule applied to the real number of bidders, compared with the two baselines, and (2) the number of wrong-direction mistakes, a BID when DON'T BID was right or the opposite, because these cost money.

The value in euros rests on two assumptions: a company prepares **30 bids a year**, and **18% to 30%** of them are hopeless (expected value below zero). The range comes from 77 TED notices, not used for testing, whose real number of bidders is known: at €11,400 per bid the rule says DON'T BID for 14 of them (18%), and for 30% of the 47 with a clear answer. That gives 5 to 9 hopeless bids a year. Of the 7 hopeless tenders in our test cases, BidSense stops 3 (43%), or 5 (71%) if the reviewer also stops the two it sent to review. The savings are about **€26,000 to €73,000 a year**.

These figures depend heavily on the bid cost. The €11,400 is an EU average from a European Commission study (2025). An earlier study (2011) gave about €3,000 per bid for a firm in Spain. The 6% margin is the industrial profit that Article 131 of Real Decreto 1098/2001 sets for works contracts, and applying it to other contracts is our assumption. Both are settings that each company should adjust.

## Architecture

BidSense chains two components. The output of the first is the input of the second.

**Component 1, the agent (Gemini `gemini-3.5-flash-lite`):** The agent reads the tender and fills in 13 fields, such as sector, value, duration and buyer type, each with a confidence and a quote from the text as evidence. It has three small tools: a lookup of the sector code (CPV) in the official list, an amount reader and market statistics.

**Component 2, the model (scikit-learn):** Four `HistGradientBoostingRegressor` models (6 MB in total) predict how many companies will bid. They were trained on 96,480 real Spanish tender results from TED. We used a trained model instead of asking Gemini to guess, because it learned from real notices. It is free to run and fits Render's 512 MB limit.

**The connection.** The model only sees what the agent extracted, never the tender text, and the code checks the agent's work first: a CPV code must exist in the official list.

**One request.** Tender text → personal data removed → agent (13 fields with confidence) → model (expected number of bidders) → decision rule → BID, DON'T BID or SEND TO REVIEW.

We did not reuse any code from assignments 1 to 3.

## Data

BidSense's data comes from Tenders Electronic Daily (TED), the official EU platform for public tenders:

- **Training data:** [TED CSV open data](https://data.europa.eu/data/datasets/ted-csv), 2018 to 2023. We retrieved 122,301 Spanish contract award notices, of which 96,480 were eligible (licence CC BY 4.0).
- **Test notices:** newer notices published in 2026, from the [TED Search API](https://docs.ted.europa.eu/api/latest/search.html) (CC BY 4.0).
- **Sector codes:** the CPV 2008 list from the EU Publications Office, 9,454 codes (EU open data).

The model relies on the contract value, CPV code, contract type, region, duration, buyer type and award criteria. It was trained on the 2018 to 2022 data and tested on the 2023 data, so we test it on data it was not trained on. Because the data stops in 2023, the model must be monitored and retrained.

**Personal data.** BidSense removes names, phone numbers, email addresses and similar identifiers before it sends the tender text to Gemini. The monitoring system does not store the full tender text, only summary data such as the contract category, value range, language, decision and processing time. We checked the test inputs and found no emails or phone numbers.

## Evaluation

### Components

The *bidders* model was tested on the 19,786 notices of 2023. On average its guess is off by 2.24 bidders, against 2.42 for a simple baseline, the median for the tender's CPV division. It picks the right group (1 to 2, 3 to 5, or 6 or more bidders) 52% of the time, against 49% for the baseline. The gain is only about 7%.

The *agent* was tested on 40 notices published in 2026, comparing its answers with TED's official data. It matches TED on contract type, value, duration, procedure, number of lots, weight of price, framework agreement and region. It is weaker on the CPV code (75% for the broad sector, 57% for the narrower category) and on the type of buyer (62%). Tenders rarely state these, so the agent infers them, and they change the model's prediction only a little.

### End to end

**Test set.** We wrote 31 test cases from real tender notices published in 2026 on TED: 17 normal, 5 hard, 5 review and 4 out-of-scope cases. Hard examples include a tender in Catalan and a tender with two amounts, where the app must use the one without VAT. For each case we know how many companies really bid, and we applied the decision rule to that number to get the correct answer. The test shows how often mistakes lead to a wrong decision, not how much money a company would make.

**Results.** We tested the whole product (agent, model and decision rule) on the 31 cases and compared it with the two baselines.

| | BidSense | Bid on every tender | Rule of thumb |
|---|---|---|---|
| **Correct decisions** | 22 of 31 (71%) | 16 (52%) | 20 (65%) |
| **Wrong-direction mistakes** | 3 | 7 | 4 |

On the 17 normal cases all three methods got 59% right, so BidSense gained nothing there. It did better on the hard cases (4 right, against 2 for bidding on everything and 1 for the rule of thumb) and on the review cases (4 right, against 0 for bidding on everything, which can never ask for a review). The rule of thumb finishes only two decisions behind, which could be chance. The clearer difference is in expensive mistakes: 3, against 4 and 7.

**AI judge vs our labels.** An AI model graded the app's results and explanations with a rubric (`bidsense/judge.py`), and we graded the 31 cases ourselves without seeing its conclusions. The judge accepted 26 cases (84%) and we accepted 19. We agreed on 18 cases (58%), and Cohen's kappa is 0.01, so the agreement is no better than random guessing. The judge was more lenient: of the 12 cases we rejected, it accepted 10. We flagged facts the tender did not support, such as a guessed duration (5 cases) or an invented 50% price weight (5), and the judge confused the expected profit with the contract value.

We rewrote the rubric. The new version agrees with us on 26 of 31 cases (kappa 0.65), but we tuned it on the same labels, so this is too optimistic. The judge cannot be trusted without human labels.

### Cost and latency

**Per request** (one pasted tender), measured on the 31 test cases with Gemini's paid-tier rates (`config.py`, 0.92 euros per dollar): 9,584 input tokens and 502 output tokens, €0.0038 and 3.4 seconds. A tender needs about 3.5 Gemini calls, all included. The scikit-learn model is free.

**Per month.** At the volume in our business case (about 2 tenders a day, or 42 a month on 21 working days), Gemini costs about €0.16 a month, tiny next to the estimated saving of €2,200 to €6,100 a month. At 10 tenders a day it would be about €0.80. The real cost is hosting: Render's always-on service costs from $7 a month, plus a database from $6, about €12 in total.

## Operations

For every request we log the input summary, the drift features, the agent's output (fields, confidence, evidence), the prediction, the decision and its reasons, model and prompt versions, latency, tokens, estimated cost and the user's thumbs up or thumbs down. The Monitoring tab shows the share of requests sent to review, the share of thumbs down and the mean confidence over the last 10 requests. The drift check compares the last 100 requests with a reference set of 45 typical tenders (`eval/reference.csv`), using four features: whether the language is in scope, CPV division, the logarithm of the contract value and text length. It needs at least 20 requests. Spanish, Catalan, Galician and Basque are in scope.

We set three alert thresholds in `config.py`:

- A Population Stability Index (PSI) above 0.2 and above twice the level that chance alone gives, to ignore random variation.
- An out-of-scope language share above 30%.
- A thumbs-down rate above 40%.

These are initial settings, not validated optimal values.

For the drift demo we compared 17 normal inputs with 20 shifted inputs (10 Portuguese and 10 French notices, `eval/shifted.csv`). No feature triggered an alert on the normal inputs, a false-alarm rate of 0% in this replay. On the shifted inputs, the language PSI rose to 7.94 and the out-of-scope language share reached 100%, so the alert fired. The other features stayed stable. This shows that BidSense detects this language shift, not every kind of drift. On an alert, the bid manager reviews the affected recommendations and decides whether the agent or model needs updating.

## Failures

BidSense made nine incorrect decisions across the 31 cases (29%): seven in normal cases, one in a hard case and one in a review case. Grouped by their main observed cause (`eval/results.csv`):

- **Agent extraction and confidence (2 cases):** normal_01 and normal_02 were sent to review because of low CPV confidence (0.5, below the 0.6 threshold).
- **Prediction-related disagreements (5 cases):** normal_09, normal_11, normal_14, review_02 and hard_05 differed from the expected decision. Three also contained unsupported extracted information, so the model cannot be named as the only cause without further testing.
- **Hand-off and review thresholds (2 cases):** normal_16 and normal_17 were sent to review because their expected values (−€775 and −€683) were within the €2,000 uncertainty band.

The most concerning failures are the three wrong-direction mistakes (normal_09, normal_11 and normal_14) and the two cases (review_02 and hard_05) where BidSense said BID although a person should have decided.

We would first rerun the affected cases with TED's official fields, to separate extraction errors from model errors. We would then improve key-field extraction, update the model with more recent data and reassess the review thresholds. BidSense should stay a decision-support tool.

## Decision

BidSense does not try to answer every tender. It sends a tender to a person when a wrong answer would be costly or the evidence is weak. The rule is in `config.py`, and any one of these four triggers is enough:

1. A key field is missing (CPV code, contract type or estimated value), because the expected value cannot be calculated.
2. The agent's confidence on the key fields is below 0.6.
3. The contract value is above €5 million. A bid this large is a major commitment, so a person should always review it.
4. The expected value is within €2,000 of zero, so a small error in the predicted number of bidders would flip the answer.

A text that is not a tender gets OUT OF SCOPE and is not sent to review.

**How many cases a day.** We ran the 45 typical tenders of `eval/reference.csv` through the whole pipeline: 8 (18%) went to review, 6 as close calls and 2 for low confidence. None went for size, because that set only holds tenders between €100,000 and €2 million. We have not measured how many real tenders are above €5 million; if 1 in 10 were, the share would rise to about 26%. At 2 tenders a day and 18% to 26%, a person looks at 2 to 3 tenders a week, instead of reading all of them.

**Go, no-go or go with conditions.** Our decision is **go with conditions**. BidSense gives the missing competitor estimate, and it is correct 71% of the time, against 65% and 52% for the baselines, with fewer wrong-direction mistakes (3, against 4 and 7). But the gain is modest: the model is only 7% better than its baseline and the agent is weak on CPV and buyer type. A request costs €0.0038, against €11,400 for one bid. The conditions follow from these limits:

1. A person always makes the final call. BidSense never bids by itself, because the gain is small.
2. Each company sets its own bid cost and margin first. At €3,000 per bid the rule never says DON'T BID (0 of 77 tenders), and at €11,400 it says so for 14.
3. The review rule stays on, so about 1 tender in 5 goes to a person.
4. A pilot comes first: on the first 30 tenders the company compares BidSense and its manager with the real number of bidders once award notices appear. If BidSense makes more wrong-direction mistakes, the answer becomes no-go.
5. The model is kept up to date: the company retrains it on newer data and watches the Monitoring alerts.

## Bonus: learning from feedback

For each live tender, an epsilon-greedy bandit chooses between the original Gemini extraction prompt (`extract-v3`) and a variant with step-by-step instructions (`extract-v4`). A thumbs up adds a reward of 1 to the prompt that produced the answer, and a thumbs down adds 0. Unrated requests are excluded. The next request recalculates each prompt's average from the warm-up and the app's recorded ratings. The app shows which prompt it used, and Monitoring separates simulated and real counts. The fixed-prompt evaluation above always uses `extract-v3`.

We set ε to 0.10. The app uses the highest-scoring prompt 90% of the time and chooses uniformly between the two during exploration. With a clear leader, the other prompt therefore serves about 5% of requests. Exploring gives both prompts a chance to collect feedback, at the cost of occasional weaker extractions. On the same 40 notices, the original and step-by-step prompts got all key fields right on 75% and 70% respectively. The step-by-step prompt had lower bidder MAE (1.66 vs 1.72) and cost €0.00408 per notice (vs €0.00393). These offline results compare the prompts on separate quality measures ([comparison data](eval/prompt_comparison.json)).

The simulated warm-up assigned 10 ratings per prompt and used the offline accuracy rates to seed expected rewards of 7.5 and 7.0. In the live Monitoring snapshot on 30 November, the original prompt had two real ratings from before the bandit was enabled, one positive and one negative. They moved its score from 0.750 to 0.708. The step-by-step prompt had zero real ratings and remained at 0.700. The original prompt still led. This snapshot shows that real feedback changes the score. It does not establish a change in the preferred prompt or an improvement from live adaptation ([starting snapshot](monitoring/bandit_table_at_start.json)).

Thumbs measure immediate usefulness because award outcomes arrive much later. Users could reward a confident answer that agrees with them, even when the facts are wrong, or penalise a justified referral to review. Ratings are optional, so frequent raters and repeatedly used examples can steer the policy. The average reward is a preference signal rather than a calibrated probability of correctness. We would check extraction accuracy on fresh labelled notices and compare ratings by prompt and case type before treating a higher score as an improvement. Both variants use the same review rules and leave the final bid decision to a person.

## How to run it

The app is online at https://bidsense-ira5.onrender.com. Paste the text of a tender, change the bid cost and margin if needed, and click *Analyse Tender*. It shows the recommendation, the expected number of bidders, the chance of winning and the value of bidding. The user can give thumbs up or thumbs down and open the Monitoring tab. On Render's free plan the app can take about a minute to wake after inactivity.

To run it locally, clone the repository and run `uv sync`, then `cp .env.example .env` (and put your `GEMINI_API_KEY` in `.env`), then `uv run python app.py`. No download or training step is needed, because the models and data are in the repository. To check the system, run the evaluation and see the drift demo, use `uv run python check.py`, `uv run python main.py evaluate` and `uv run python main.py drift-demo`.

## AI use

We used Claude Code to help implement and debug BidSense. We made the project decisions, checked the evaluation cases and assigned the human labels. We used AI to edit the report and help describe the bandit's implementation and the figures shown in Monitoring.
