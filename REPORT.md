# Group Assignment Report: ExpenseFlow

- **Team** (Blackboard group name): Group 5
- **Section**: BBADBA 5B
- **App URL** (on Render): <https://expenseflow-vkvb.onrender.com>
- **Final commit** (tag `final`): see the `final` tag in the repository

*Every number comes from a file in `eval/`, named next to it. Plan and work log: [docs/tasks.md](docs/tasks.md).*

## Business case

**Who uses it.** The finance team of a mid-to-large Spanish company that reimburses business-trip expenses. Today employees send receipt photos over WhatsApp, and a dedicated employee checks each one against the trip and the policy by hand.

**The decision it supports.** For each receipt, put it into a queue: pay it (and how much), reject it, or flag for review.

**The numbers we assume.**

| Item | Value | Where it comes from |
|---|---|---|
| Trips per month | 1,000 | Team assumption |
| Receipts per trip | about 6 | Team assumption |
| Receipts per month | about 6,000, or 300 per working day | Derived |
| Time to check one receipt by hand | ~ 3 minutes | Team assumption (High variance) |
| Cost of a finance employee | about €25/hour, so €1.25 per receipt | Team assumption |
| Cost of checking today | about €7,500/month (about 2 full-time employees) | Derived |

**Baseline.** "Approve everything at face value". Every receipt is paid in full as sent, which is what an overloaded employee basically does.

**How we measure success.** *Safe automation* (the share of receipts the app decides on its own and gets right), *money leaked* (paid although the policy forbids it), *wrong automatic payments*, and cost and time per receipt.

**Rough value.** On our test set, 64 % of receipts are decided automatically and correctly. That would free 64 % × €7,500, which is €4,800 of employee time per month, plus the money the baseline leaks, for about €15 per month of Gemini calls. The main uncertainty is how many receipts still need a person.

## Architecture

```mermaid
flowchart LR
    A[Receipt photo<br/>+ trip] --> B[1. Photo check<br/>plain code]
    B --> C[2. Vision<br/>Gemini reads the receipt]
    C --> D[3. Policy agent<br/>Gemini + 3 tools]
    D --> E[4. Hard rules<br/>plain code]
    E --> F{to pay / pending review / rejected}
    G[Bandit] -- picks the agent's prompt style --> D
    F -- reviewer's 👍/👎 --> G
```

**The two components and how they connect.** The vision component turns the photo into structured fields (merchant, city, date, time, total, currency, category, number of diners, whether it is a real invoice), each with a confidence value. Those fields are the input of the policy agent, which checks them against the trip and the policy and recommends a decision.

**One request, start to finish.** An employee uploads the photocopy of a €59.50 lunch for two (receipt `r05a`) and picks trip T-103, a day trip to Madrid.
1. *Photo check* (plain code, no AI): is the photo bright, sharp and large enough to trust? It passes.
2. *Vision* (Gemini): reads "Madrid, meals, 5 Nov, €59.50, 2 diners, invoice".
3. *Policy agent* (Gemini): calls three tools, which look up the trip, the meal rules and the list of receipts already paid. It finds that the receipt matches the trip and is not a duplicate, and recommends paying.
4. *Hard rules* (plain code): a meal on a day trip is paid up to €26.67, so the app pays **€26.67** and shows the reason "over the cap; only the cap is paid".

**Why this split.** The AI judges what is fuzzy (is this a group meal? is this a real invoice?), and plain code enforces what is fixed (caps, dates, duplicates). The AI can neverapprove for payment more than the cap: if it wants to approve a higher value, the receipt goes to a person. This keeps the cost of any AI mistake small. The AI never pays on its own, it sends to a 'to pay' queue.

**Models and why.** Both AI steps use Gemini 3.5 Flash-Lite (Google): it reads photos, can call our tools, is cheap (about €0.001 per call) and fast, and has a free tier. We also tested with a Roboflow receipt detector, `receipt-rlnml`, but it only draws boxes without reading them and was trained on foreign receipts. We therefore discard it after testing it (see *Evaluation*).

**Reused work.** None: everything was built from scratch for this assignment.

## Data

| Data | Size | Source and licence | Used for |
|---|---|---|---|
| Receipt photos (`eval/inputs/`) | 31 receipts in 49 photos (13 are old low-resolution photocopies), plus 2 photos of a parking fine | The team's own receipts | Vision evaluation, test cases, reference set |
| Our labels (`eval/vision_labels.csv`) | 51 photos × 13 fields | Typed by Javier Arce | Vision evaluation |
| Trip register (`data/trips.csv`) | 16 trips | Invented by the team around the receipts | Agent and rules |
| Expense policy (`data/policy.csv`) | 9 categories | Written by the team (see below) | Agent and rules |
| Paid-receipts list (`data/paid_receipts.csv`) | 6 receipts | Invented by the team | Duplicate check |
| Foreign receipts (`eval/inputs/foreign/`) | 5 photos (names covered) | *Receipt Dataset* by savan, Roboflow Universe, version 1 (2024), <https://universe.roboflow.com/savan-x6w9q/receipt-rlnml>, **CC BY 4.0** | Detector comparison, drift demo |
| Altered photos (`eval/make_shifted.py`, `eval/make_variants.py`) | 10 for the drift demo, 30 lightly edited copies | Made by our scripts from our photos | Drift demo, reference set |

**The policy.** Meals are paid up to the daily meal amounts that Spanish income tax (IRPF) does not count as salary: €53.34 per receipt on a trip with an overnight stay, €26.67 on a day trip. Fuel, parking and tolls on a trip not made by company car go to a person. Anything over €150 always goes to a person. Personal purchases are never paid. Hotels, trains and flights are booked centrally, so a receipt for them is rejected.

**Tips are not reimbursed.** In Spain a tip is small and optional, unlike in the UK or the US, where it is expected and large, so the policy pays the total before the tip. Receipt c14 shows both a total with tip and without tip. The tip line on that lunch is ignored.

**Personal data.** We covered names, personal tax IDs and card digits on every photo; none carries location (GPS) or camera data. Employees appear only as made-up IDs, which the app never shows. The logs keep the image size, trip, fields read and decision, but never the photo.

## Evaluation

### Components

**Photo check.** Its limits were set just below the worst photo in our reference set (brightness 60, contrast 20, sharpness 150, short side 200 pixels). We took this decision because with this photo Gemini still extracted all data well. We don't want to push boundaries lower down because it is easier to ask the employee for another photo of the ticket that risking unnecessary errors. No real photo fails it, but 8 of the 10 deliberately dark or blurred photos do, which was our check. The two that pass are a sideways and a tilted photo, which Gemini still reads correctly.

**Vision (Gemini), on the 51 labelled photos** (49 receipt photos + the fine; `eval/vision_results.csv`):

| Field | Right |
|---|---|
| Total | 100 % |
| Category | 100 % |
| Currency | 100 % |
| Invoice or pre-bill | 100 % |
| Is it a receipt at all? | 100 % (both photos of the parking fine caught) |
| Number of diners | 98 % |
| Date | 96 % |
| City | 92 % |
| Time | 92 % |
| Merchant name | 93 % of characters right |

Every error in a field that affects the decision is on a photocopy, which are edge cases for us. On phone photos, total and date are 100 % right. The only dangerous error we identified is r10a, whose date is cut off. Gemini made up a date and said it was 95 % sure, so its confidence does not reveal these errors. A receipt goes to a person when a key field is read with less than 90 % confidence (`eval/vision_calibration.csv`). Catching both wrong photocopy dates would need a 96 % bar, which sends 33 of 43 receipts to a person, so we kept 90 % and document photocopies as the known risk.

**Vision comparison**, on the 49 photos of Spanish receipts (`eval/vision_comparison.csv`):

We tried Tesseract as a recommendation from the professor. He mentioned it had been a standard for a long time and could provide good results. 

| Method | Total read right |
|---|---|
| Roboflow detector finds a "total" box | 63 % of photos |
| Detector + Tesseract (free text-reading software) on the box | 45 % |
| Detector + Gemini on the box | 61 % |
| **Gemini on the whole photo** | **100 %** |

Finding the box fails first. No total on 37 % of our photos, so the two methods built on it can never pass 63 %. Reading it fails second. Tesseract loses another fifth (empty or garbled digits, e.g. "7112_0" for 71,20) while we start seeing evidente that Gemini fails almost nothing. On 5 foreign receipts like those it was trained on, the detector always finds the box. Gemini on the whole photo costs more (€0.00125 against €0.00027) but is the only option that works on Spanish receipts, which confirms our choice.

**Policy agent**, given the *correct* (hand-labelled) fields, so vision errors don't count (`eval/agent_results.csv`):

| Prompt style | Final decision right | Sent to a person |
|---|---|---|
| strict | 97 % (32/33) | 39 % |
| balanced | 100 % | 36 % |
| lenient | 100 % | 36 % |

No style ever paid money it should not. Strict's one mistake is case c14. It sent the lunch above to a person only for being over the cap, although the policy says to pay the cap. On the 6 receipts that must be rejected (wrong dates, a duplicate, the fine), the agent asked for a review instead, and the hard rules rejected them, as designed.

We acknowledge the results have to be taken with a grain of salt, because the sample size is quite limited. However, getting quality tickets to build our test sample has proven to be more difficult than expected.

### End to end

**The test cases** (`eval/cases.csv`, written by the team): 33 cases built from our photos and the trip register. 13 *normal* (should be paid or rejected and are easy), 6 *hard* (photocopies, caps, a near-duplicate), 11 *review* (should go to a person) and 3 *out of scope* (a restaurant in Paris, a shop in the Netherlands, a parking fine). Two examples:
- **c01**: a €18.54 bakery receipt in Madrid on a 3-day car trip to Madrid → *to pay €18.54*.
- **c19**: a €136 lunch for 4 on a one-day trip → *pending review*: possibly a client or group meal, which a person must approve.

**Results against the baseline** (`eval/summary.md`, `eval/results.csv`):

![ExpenseFlow against approving everything](docs/product_vs_baseline.png)

| | ExpenseFlow | Approve everything |
|---|---|---|
| Right decision | **97 %** (32/33) | 12 % |
| Money leaked | **€0** | €6,193 |
| Wrong automatic payments | **0** | 29 |
| Safe automation | **64 %** | 12 % |
| Sent to a person | 33 % | 0 % |

ExpenseFlow is right on every normal, hard and out-of-scope case, and on 10 of the 11 review cases. Three receipts for glasses account for €5,035 of the baseline's €6,193 leaked. This value may seem slightly inflated, but it reflects a reality of businesses, especially in Spain in the context of the classic 'Picaresca Española'. Without them it is €1,158.

**The explanations:** For every receipt, the agent writes a short note telling the reviewer why it decided what it did. We wanted to know whether these notes are any good, and whether Gemini could check them for us. First, we read all 33 notes ourselves and marked each one good or bad (eval/human_labels.csv). Then we gave Gemini a checklist of what makes a good note (prompts/judge_v2.txt) and asked it to do the same. Gemini agreed with us on 26 of the 33 notes (79 %). That sounds good, but it isn't. We marked 32 of the 33 notes as good, so a checker that called every note good without reading any would have agreed with us even more often. Once you correct for lucky agreement, the match is weak (a score called Cohen's κ, 0.18 out of 1, in eval/judge_results.csv).

Gemini disagreed with us on 7 notes. On 4 of them, Gemini was right and we had missed the problem:

- Three notes say the receipt "requires review", but the receipt was actually rejected.
- c14's note says everything is "within policy limits", but the amount had been cut down to the cap.

On the other 3, Gemini was simply wrong. 

**Conclusion:** the agent's notes are mostly fine. Gemini is useful for pointing out notes a person should double-check, but not good enough to check them on its own.

### Cost and latency

Per receipt, over the 33 cases (`eval/summary.md`):

| Part | Tokens | Cost | Time (typical) | Time (slowest 5 %) |
|---|---|---|---|---|
| Vision | 2,802 | €0.00125 | 2.2 s | 5.9 s |
| Agent (all its rounds) | 3,190 | €0.00115 | 1.6 s | 2.2 s |
| **Total** | **5,980** | **€0.0024** | **4.0 s** | **7.2 s** |

The photo check and the hard rules are plain code and cost nothing; the app on Render adds about 1 second. At 6,000 receipts a month: about €14.45 of Gemini, against €7,500 of employee time today. 

## Operations

**What we log.** For every request, we log the trip, image statistics, the fields read and their confidence, the agent's recommendation, explanation and tool calls, the decision, amount and reasons, the prompt style, tokens, cost and time. Finally, we also log every 👍/👎. The live app writes to a database on Render.

**The Monitoring tab.** It shows, over time, the share sent to a person, the share of 👎, the share of uploads that are not receipts and Gemini's lowest confidence; the receipts per queue and the euros paid automatically per day; the alerts below; and the bandit (see *Bonus*).

**👎 alert.** It fires when more than 20 % of the last 20 or more rated decisions got a 👎. On the test set the app is wrong 3 % of the time. If live receipts were harder, with up to 10 % wrong, more than 4 thumbs-down out of 20 would happen by chance only 4 % of the time. If quality really dropped to 30 % wrong, the alert would fire 76 % of the time.

**Drift check.** It compares the last 100 requests with a reference set of 32 normal photos (`eval/reference.csv`: our second photos and lightly edited copies, not the test cases) on seven measures: brightness, contrast, sharpness, Gemini's lowest confidence, the number of missing fields, whether the receipt is in euros, and the size of the total. For each measure it computes a "population stability index" (PSI), a standard score of how different two distributions are: 0 means identical. It raises an alarm when the score is above 0.25 and above twice what chance alone would give for this number of photos.

**False alarms.** The alarm splits photos into 5 groups (for example, from darkest to brightest) and compares how new photos spread across them with how our reference photos do. With the course template's formula, a group that happened to get no new photos made the score explode. With only 10 photos that happens often, so the alarm went off 72 % of the time even when nothing had changed. We fixed it by counting half a photo extra in every group (monitor.py). To test it, we picked 10 photos at random from our own reference set thousands of times, so there was never any real change: the alarm now fires only 0.6 % of the time.

**Drift demo** (`main.py drift-demo`, `eval/shifted.csv`):

| Input | Shift | Result |
|---|---|---|
| 10 normal test photos | none | **quiet** (highest score: brightness 0.88 against a bar of 1.05) |
| 10 altered photos + 5 foreign receipts | dark, blurred, tilted, sideways; foreign currency | **alarm** on "in euros" (1.16 against a bar of 0.78) |

The alarm rests on the foreign receipts; brightness and sharpness land just under the bar.

**A real false alarm.** During the team's rating session (see *Bonus*), the live tab fired on **brightness (1.27) and contrast (1.19)** against a bar of 0.47, although the app got 31 of those 32 receipts right. Our reference set holds second photos and edited copies, darker than the first photo a person usually takes: the photos *are* different, but it doesn't matter for the product. Fix: rebuild the reference set from real phone photos (condition 3).

## Failures

**End to end, 1 of 33 cases failed**, and the same receipt failed again in the live session:

| Cause | Cases | What happened |
|---|---|---|
| Vision, cut photocopy | 1 (c26) | The date is cut off. Gemini made up a date at 95 % confidence, so the receipt was **rejected** for "date outside the trip" instead of going to a person for the missing date. No money was paid wrongly, but an employee would be refused unfairly. |

**Other weak spots we found:**

| Cause | Where | What happened |
|---|---|---|
| Agent prompt (strict) | c14 in the agent test | Sent a capped meal to a person instead of paying the cap. Its review showed "OK" as the reason; **fixed** (the app now says the agent asked for the check). |
| Agent explanations | 3–4 of 33 | "Requires review" written under a rejection; "within limits" under a capped amount. |
| Drift reference set | live session | False alarm on brightness and contrast (see *Operations*). |
| Not covered | — | Alcohol is not detected (vision reads totals, not item lines); "outside Spain" has no reason of its own. |

**What we would fix first:** the vision prompt, so that Gemini returns "no date" instead of guessing when part of a photocopy is cut off, plus a rule that sends every photocopy to a person until that is tested. This failure is the only one that hurts an employee, and confidence does not reveal it.

## Decision

**Review rule.** A person checks every receipt that has a review reason:
- over €150;
- a possible client or group meal (3 or more diners, or over €100);
- a pre-bill instead of an invoice;
- a date one day outside the trip;
- paid between midnight and 6 am;
- fuel, taxi or supermarket over their limits;
- a city different from the destination;
- not in euros;
- fuel, parking or tolls on a trip not made by company car;
- a supermarket receipt that doesn't look like food for the trip;
- a missing field;
- a key field read with less than 90 % confidence;
- a photo that fails the photo check;
- an unknown trip;
- an AI error;
- the agent asking for it.

**Reviews per day.** At 300 receipts a day and our test set's 33 % review rate, we get about 100 reviews a day, about 5 hours of employee time instead of 15 today. We use this as the planning figure. It is probably on the high side. Our test set deliberately includes many hard and review cases (12 of 33 should go to a person), and a typical month of receipts would have more simple meals.

**Verdict: go, with conditions.** The evidence is strong, with 97 % right on the 33 cases, no money leaked, and no wrong automatic payment risk as the agent does not have payment capabilities. 64 % of receipts handled safely without a person, about 4 seconds and €0.0024 per receipt, and the same results in a live session with the team acting as reviewers (31 of 32 right). The conditions we set are:
1. **Use a paid Gemini plan with a data-processing agreement** before any real employee's receipt is sent, so Google does not use the data to train its models (GDPR). This is a given as no medium-large company would use a free tier plan for an internal system, but still, worth mentioning.
2. **Send every photocopy to a person** until the vision prompt stops guessing cut-off dates (c26).
3. **Rebuild the drift reference set from real phone photos** in the first weeks, so the drift alarm stops firing on normal photos.
4. **Spot-check a sample of the receipts the app decides on its own**, e.g. 5 % in the first months, to confirm that the test results hold on a real month of receipts.

## Bonus: reinforcement learning

**What learns.** The policy agent has three prompt styles, **strict**, **balanced** and **lenient**. For each live receipt, a bandit chooses one, and it learns from the reviewers which style they agree with.

**The loop.** Reviewer presses 👍 or 👎 in the app. The rating becomes a reward. Before the next receipt, the bandit recomputes each style's score from the logs. That score changes which style gets picked, and the app's decision can change. On the demo receipt c14, strict sends the lunch to a person while balanced and lenient pay €26.67, so the choice of style visibly changes what the app does.

**The reward.**
- **1** for 👍 on a decision the app made on its own (paid or rejected).
- **0.5** for 👍 on a receipt sent to a person: right, but it costs a clerk about 3 minutes.
- **0** for 👎.

*What it could reward by accident:* if employees rated their own receipts, lenient would win, so only reviewers are allowed to access the platform and put in ratings. Without the 0.5, strict would win by sending everything to a person. A reviewer who rates only easy receipts would make every style look better than it is. 

*Delay Limitation:* In the demo the reward arrives as soon as the reviewer rates. In production it would come about a day later, when the employee works through the queue.

**How it explores.** *Thompson sampling.* *Cost of exploring:* some receipts get a worse style, but the hard rules limit the damage: lenient can never pay above a cap or approve what the rules reject, and strict only costs employees reviewing minutes.

**Simulated and real data.** The starting point is **simulated**: each style's rewards on the 33 test cases, each case counting as 0.2 of a real rating, i.e. about 6.6 ratings per style (`monitoring/bandit_prior.json`). Then, we acted as reviewers on the live app and **rated 32 real requests** (`eval/bandit_session.csv`); the reviewers' 👍/👎 matched the correct answer on all 32.

![How the score of each prompt style changed with the ratings](docs/bandit_scores.png)

| Prompt style | Score before (simulated only) | Score after 32 real ratings | Times picked | Average real reward |
|---|---|---|---|---|
| strict | 0.72 | 0.77 | 8 | 0.81 |
| balanced | 0.74 | 0.76 | 7 | 0.79 |
| lenient | 0.74 | 0.78 | 17 | 0.79 |

**What the evidence shows.** The loop works, because ratings moved the scores, and the scores moved the choices (lenient pulled ahead early and won 10 of the first 16 picks). But after 32 ratings, the three styles cannot be told apart. Each has roughly a one-in-three chance of being the best. That matches the offline test, where all three styles were right on almost every case. Still, we acknowledge the sample over which we tested is pretty limited and cannot fully capture the actual success of the implementation.

**Risks, with examples from our own session.**
- *The reward depends on the receipt, not only on the style.* A correct review is worth 0.5 whatever the style. Our rating sheet listed the easy automatic receipts first and the review receipts last, so lenient, which was ahead and picked most, collected more of the half-point receipts later, and its score fell from 0.88 to 0.78. The order of the receipts, not the prompt, drove that change.
- *Blame for other parts' mistakes.* Lenient's only 👎 was c26, a vision error that no prompt could fix.
- *Feedback loop.* The style that is ahead gets picked more and collects more ratings, which can lock in an early lucky lead.
- *Who gives feedback.* Only reviewers who rate count. If they rate only clear cases, scores are too optimistic.
- *Calibration.* Reviewers may disagree, and a policy or prompt change changes the rewards. We would reset the starting point after any such change.

## How to run it

Everything in [SETUP.md](SETUP.md) applies. In addition:
- **Keys:** only `GEMINI_API_KEY` is needed. `ROBOFLOW_API_KEY` is optional and used only by the detector comparison (`eval/compare_vision.py`).
- **No download step.** Every Gemini answer the evaluation and the drift demo use is saved in `eval/cache/`, so `check.py` replays them in about a minute at no cost. `DISABLE_CACHE=1` forces fresh calls; on the free plan that is slow (a few calls a minute; the scripts wait on their own).
- **Optional extras:** Tesseract (only for the comparison, see `docs/tasks.md` task 5.2); `LOGS_DATABASE_URL` for `main.py export-logs` (some networks, including the campus Wi-Fi, block the database port 5432; a phone hotspot works).
- **Charts in this report:** `uv run python eval/make_charts.py`.

## AI use

- **In the product:** Gemini 3.5 Flash-Lite reads the receipts, runs the policy agent and acts as the judge of the explanations.
- **In building it:** we used Claude Code (Anthropic) as a coding assistant. It wrote most of the code and tests. It also helped draft the planning documents and the structure of this report from our notes and results.
- **What the team did:** every decision (the problem, the components, the policy, the thresholds, the review rule, the go/no-go conditions); the 33 test cases; the labels of the receipts and of the 33 explanations; the 32 live ratings, and the final construction of the analysis and report.
