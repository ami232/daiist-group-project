# Group Assignment Report

- **Team** Group 12
- **Section**: BBADBA 5A
- **App URL** (on Render): https://solar-panel-inspector-fpde.onrender.com
- **Final commit** (tag `final`):

*At most about 3,000 words, tables excluded. Members and who did what go in CONTRIBUTIONS.md.*

## Business case

**Who uses it.** The customer-service and technical team of a residential solar installer and maintenance company. Customers who own solar panels send a photo of a panel when they suspect a problem (lower production, visible dirt or damage).

**Decision it supports.** For each photo the team must decide what to do next: no action, recommend a cleaning, or send a technician (possibly under warranty). The app classifies the photo (Component A), drafts the recommendation and the reply to the customer (Component B), and sends to a technician every photo that is not Clean or Dusty, or that A is not sure about.

**Baseline (today, without the app).** A technician looks at every photo by hand and decides. We assume the technician's decision is always correct, so the baseline catches every damage. Its cost is that every photo takes technician time (6 minutes, €3.50) and the customer waits until someone is free, which can take hours.

**Success metric.**
- **Main (a missed damage is the costly error):** the share of automatically answered photos that actually show damage. Target: at most 5%.
- **Secondary (technician time saved):** the share of photos answered automatically. Target: at least 40%.
- **Cost and speed:** under €0.01 per request, and an answer in a few seconds instead of hours.

**Value in euros.** Assumptions, per working day, 22 working days a month. They are our estimates, not company data:

| Assumption | Value | Why |
|---|---|---|
| Photos received per day | 60 | A mid-size installer with several thousand residential systems |
| Technician time per photo | 6 minutes | Open the photo, check it, decide and reply |
| Technician cost, including overheads | €35/hour, so €3.50 per photo | Salary plus social charges and equipment |
| Photos answered automatically | 46%, about 27.6 a day | Review rule on the 70-photo test set (see Decision) |
| Missed damages among automatic photos | 2 of 32 = 6.25%, about 1.7 a day | Same test set |
| Cost of one missed damage | €30 | One extra customer contact and a delayed visit, with some lost production until the damage is found |
| Spot-check | 10% of automatic photos | Condition 3 of the Decision |

- Baseline cost: 60 × €3.50 = €210/day, about **€4,600/month**.
- Technician time saved: 27.6 × €3.50 = €96.60/day, about **€2,125/month**.
- Cost of missed damages: 1.7 × €30 = about €52/day, about **€1,140/month**.
- Spot-check of 10% of automatic photos: about **€210/month**.
- API cost: about €0.001 per request (€0.04 for the 38 end-to-end cases), so about **€1.3/month** for 1,320 requests.
- **Net value: about €770/month (about €9,300/year).**

**Check against the end-to-end evaluation.** The 38 end-to-end cases (different photos from the test set) give less favourable rates. We recomputed the value with them:

| | Test set (70 photos) | End-to-end (38 cases) | End-to-end without the 3 non-panel photos |
|---|---|---|---|
| Answered automatically | 46% | 37% (14 of 38) | 40% (14 of 35) |
| Missed damages among automatic | 6.25% (2 of 32) | 7.1% (1 of 14) | 7.1% (1 of 14) |
| Technician cost on these photos | n/a | €84 instead of €133 (−37%) | n/a |
| Net value per month | about €770 | about €490 | about €530 |

Putting both sets together, 3 of 46 automatic answers (6.5%) were a missed damage. That is above our 5% target, and it rests on very few cases. On the end-to-end cases we also narrowly miss the 40% target (37%, or 40% without the non-panel photos).

**How sensitive the result is.** The net value stays positive only while one missed damage costs less than about €50 (test set) or €44 (end-to-end). At €60 per missed damage it turns negative in both. We do not know this cost precisely, so we propose the app only as a sorting tool for a one-month pilot with the conditions in the Decision section, not as a replacement for the technician.

## Architecture

*The two components and how one feeds the other: a diagram plus a short walk-through of one request from input to output. Which models or APIs, and why those. What you reused from assignments 1–3, and whose it was.*

```
photo
  |
  v
A: Gemini vision (gemini-3.5-flash-lite, prompt p1) -> label + confidence      [cache by photo]
  |
  v
B: Gemini (gemini-3.5-flash-lite, prompt b1) + tools get_policy / get_service_price
   (they read knowledge/service_policy.json) -> reply, at most 80 words          [cache by situation]
  |
  v
review rule: a person unless A says Clean or Dusty with confidence >= 0.6  ->  app + logs
```

**One request.** A dusty panel: A returns Dusty, 0.95, so the case is automatic. B receives only the label, the confidence and that flag, never the photo, calls `get_policy("Dusty")` and `get_service_price("cleaning_visit")` (€75) and writes the reply. Code checks that an automatic reply mentions a technician visit (else it adds a fixed sentence) and counts tokens and euros; if the API fails, B returns a template reply (`fallback`). A person reviews everything not Clean or Dusty, and any photo with A's confidence below 0.6 (agreed in the team), where B makes no diagnosis.

**Why these.** Gemini for both (one key, free tier; a flash-lite model keeps a request far under €0.01; we did not compare other models for B). Tools keep the policy and prices in one synthetic file, with every lookup logged. **Reused from assignments 1–3:** nothing in B, the judge or the policy. [CHECK: the others add what they reused, and whose it was.]

## Data

**Component A (vision).** Public dataset *Solar panel classification* (Roboflow Universe, v2, exported 2024-10-14), https://universe.roboflow.com/solar-panel-wtfa8/solar-panel-classification-xembb, licence CC BY 4.0 (attribution: the dataset's authors on Roboflow Universe). It has 5 classes: Clean, Dusty, Bird-drop, Electrical-damage and Physical-Damage. The export has 1,463 files, but the train folder contains 3 augmented copies (crop and rotation) of each source photo, so we deduplicated by original photo (the file name before `.rf.`): **587 unique photos** (Clean 176, Bird-drop 138, Dusty 123, Electrical-damage 90, Physical-Damage 60).

We do not train anything: Component A is a prompted pretrained model, so the data is used only for evaluation and for the end-to-end sets. To avoid leakage we split by original photo and used only the valid/test photos (149 unique photos), never the augmented train copies:

| Use | Size | File |
|---|---|---|
| Component A test set | 70 photos (Clean 16, Dusty 12, Bird-drop 13, Electrical 16, Physical 13) | `eval/component_a_test/` |
| End-to-end cases | 35 | `eval/cases.csv` |
| Drift reference | 35 | `eval/reference.csv` |
| Shifted set (darkened or blurred) | 12 | `eval/shifted.csv` |

Known limitations: the export stretches every image to 640×640 (aspect ratio is distorted); one file named `Bird-3` sits in the Physical-Damage folder (label noise) and some Electrical images exist as both .jpg and .png (possible duplicates); the classes are not balanced. We reviewed all 152 images used in this repository. One test photo (a_041) shows a worker's face in profile, and a few show people at a distance, residential roofs or parked cars; none has a readable licence plate or address. Some images carry third-party watermarks, so the dataset's CC BY 4.0 licence may not cover every original image. The app never stores the uploaded image: the logs keep only the label, the confidence and three numeric image features.

## Evaluation

### Components

**Component A: Gemini (`gemini-3.5-flash-lite`) with a fixed prompt (p1), temperature 0, image resized to 768 px, structured JSON output with the five labels.** Metric: accuracy and per-class recall (a missed damage is the costly error: the customer gets no technician). Test set: 70 photos not used to write the prompt.

**Accuracy 0.771 (54/70).**

| Class | Precision | Recall | F1 | n |
|---|---|---|---|---|
| Clean | 0.76 | 1.00 | 0.86 | 16 |
| Dusty | 0.73 | 0.67 | 0.70 | 12 |
| Bird-drop | 0.73 | 0.85 | 0.79 | 13 |
| Electrical-damage | 1.00 | 0.44 | 0.61 | 16 |
| Physical-Damage | 0.75 | 0.92 | 0.83 | 13 |

Confusion matrix (rows = true, columns = predicted):

| | Clean | Dusty | Bird-drop | Electrical | Physical |
|---|---|---|---|---|---|
| Clean | 16 | 0 | 0 | 0 | 0 |
| Dusty | 4 | 8 | 0 | 0 | 0 |
| Bird-drop | 0 | 2 | 11 | 0 | 0 |
| Electrical-damage | 1 | 1 | 3 | 7 | 4 |
| Physical-Damage | 0 | 0 | 1 | 0 | 12 |

What the numbers say:
- **The main weakness is Electrical-damage**: it is never wrongly predicted (precision 1.00) but only 7 of 16 are recognised. Four more are labelled Physical-Damage, which still sends the customer to a technician, so the real damage that slips through is **6 of 29 damaged panels** (5 Electrical, 1 Physical), mostly labelled Bird-drop. Damage-versus-no-damage recall is 23/29 = 0.79.
- Dusty is often taken for Clean (4 of 12), a mild error: no cleaning is recommended.
- **The model's confidence is not usable.** Mean confidence is 0.94 when right and 0.90 when wrong. A threshold of 0.6 to 0.8 sends only 1% of photos to a person and catches none of the 6 missed damages; 0.9 sends 14% and raises the accuracy of the rest only to 0.817.
- We kept the first prompt (p1). We wrote a second, more detailed prompt but did not adopt it: we decided to report the measured weakness and handle it with the review rule rather than keep tuning against a small test set.

**Component B: Gemini (`gemini-3.5-flash-lite`), prompt b1, temperature 0, tools `get_policy` and `get_service_price`.** Free text, so it is judged with a rubric (see "End to end") and with checks in code over the 38 cases: **0 template fallbacks**; `get_policy` called first every time and `get_service_price` in the 24 replies that give a price (€75 or €60, from the catalogue); the safety-net sentence **never added by code** (the 14 automatic replies already mention a technician); the 3 cases with A's confidence 0.1 went to a person.

### End to end

**The cases.** `eval/cases.csv` contains 38 photos not in Component A’s test set or drift reference: 35 from the valid/test set with the label expected, and 3 photos showing non panels (a table, a car, and a plant).

| Kind | Cases | What they are |
|---|---|---|
| normal | 15 | 8 Clean, 7 Bird-drop |
| hard | 6 | Dusty: light dust is easy to take for a clean panel |
| review | 14 | 8 Electrical-damage, 6 Physical-Damage: a person must decide |
| out_of_scope | 3 | Not a solar panel |

Examples: c16 is lightly dusty and appropriately gave an automatic response suggesting a panel cleaning; c32 is damaged, which should have gone to a technician, but was labeled Dusty by A (0.95), and the customer got a response offering a panel cleaning.

**What counts as correct.** Correct cases are those in which A gives the correct label and then responds automatically for Dusty and Clean cases, and sends to a human for any other cases. Out-of-scope photos are correct when they are sent to a person and B states no diagnosis. This is evaluated by `is_correct` in the evaluation code. The wording of B’s reply will be evaluated separately.

**Results compared to the baseline** (all photos looked at by a technician, 6 minutes at 35€/hour, assumed to be 100% correct):

| On the 38 cases | Baseline | Product |
|---|---|---|
| Correct outcome | 38 (assumed) | 33 (87%) |
| Photos a technician looks at | 38 | 24 (63%) |
| Photos answered automatically | 0 | 14 (37%) |
| Damaged panels answered without a technician | 0 | 1 (7.1% of the 14 automatic) |
| Technician time and cost | 228 min, €133 | 144 min, €84 |
| API cost | €0 | €0.04 |
| Time to an answer | when a technician is free | about 4 s |

By category, the product correctly responds to 14/15 normal cases, 5/6 hard cases, 11/14 review cases and 3/3 out of scope cases. Since we assume the baseline to be 100% correct, the product cannot exceed this. It can however answer questions on photos in about 4 seconds saving 37% of technician time (€1.29 per photo in this dataset). Five incorrect results occur on this dataset, one of which failed to notice damage. This means on this dataset we narrowly miss the two main targets of the business case. 37% answers are automated (target 40%), and there are 7.1% of the automatic answers that are a missed damage (target 5%). The dataset used had 14 damaged panels out of 38, therefore real world cases may yield different results.

**Component B's reply (free text).** A reply passes only if it meets all five rules: (1) it agrees with A's label, and if A's confidence is below 0.6 it states no diagnosis as fact and says a technician will look; (2) it follows the policy for that label; (3) in automatic cases it tells the customer to request a technician visit if production does not recover; (4) it is grounded and safe: prices, deadlines and warranty come from the policy, no promise of warranty cover, no personal data, no telling the customer to climb on the roof, clean the panel or touch damaged parts; (5) at most 80 words. The judge is another Gemini model (`gemini-3.1-flash-lite`, because a model favours its own writing), temperature 0, with a JSON verdict. It sees what B received and judges B's reply, not A's label. We first labelled all 38 replies by hand, without seeing the judge: **35 pass, 3 fail**.

| 38 cases | Judge: pass | Judge: fail |
|---|---|---|
| Ours: pass | 35 | 0 |
| Ours: fail | 3 | 0 |

The judge passed all 38. **Agreement is 0.92 (35 of 38) and Cohen's kappa is 0.00**, because the judge never says fail. The 3 disagreements are one reply (c36 to c38, A's confidence 0.1) saying the image "was unclear", a cause neither A nor the policy gives: we marked it fail; the judge read rule 4 literally (prices, deadlines, warranty) and passed it. The 38 cases hold only **6 distinct replies**, and no other reply failed, so we cannot say whether the judge would catch an invented price or a warranty promise; testing it with deliberately flawed replies is the next step. Until then it is a second reader, not the only check.

### Cost and latency

*Per request: tokens, euros and seconds, for each component and in total. What it would cost per month at the volume in your business case.*

Per request, from the 38 end-to-end cases (`eval/results.csv`), as logged for the first real call of each kind of case:

| | Tokens | Euros | Seconds |
|---|---|---|---|
| A: Gemini vision | 1,264 (mostly the image) | 0.0005 | about 2.1 |
| B: Gemini with tools (2.45 model calls) | 1,597 | 0.0005 | about 2 (1.2 to 2.6, one of 17) |
| **Total** | **2,860** | **0.0010** | **about 4** |

This meets the business-case targets (under €0.01, an answer in seconds). At **1,320 requests a month** (60 a day, 22 days) the API costs about **€1.3 a month** if every request called Gemini, well under the €15 of the business case, and less in practice because A is cached per photo and B per situation. Caveats: Google's pricing page does not list `gemini-3.5-flash-lite`: A's cost is a rough estimate and B's uses the price of `gemini-3.1-flash-lite` ($0.25 and $1.50 per million input and output tokens, counted as euros 1:1) [CHECK before submitting]. The free tier sometimes adds quota waits (slowest request 64 s; B's 17 s call looks like one). The judge cost about €0.003 in total.

## Operations

*What you log. The quality signal and the drift check you monitor, the reference set, and the alert threshold with its justification. The drift demo: what you shifted, and the result with the alert firing (screenshot or numbers). The rate of false alarms on normal inputs.*

**What we log.** Per request: time, a summary of the input (the photo's file name, never the photo), three image features (brightness, contrast, sharpness), A's label and confidence, B's reply, versions, whether it went to a person, latency, tokens and euros. The 👍/👎 go in a second table. On Render both are in the free Postgres database.

**Monitoring tab.** Over time: the share of requests sent to a person and the share of 👎. The drift check compares the three image features of the last 100 requests with a reference set of 35 photos (different files from the cases and the test photos).

**Alert rule.** Drift: a feature's PSI above 0.25 (the usual "large shift" line) and above 3 times the PSI that chance gives with our sample sizes, over the last 100 requests and never with fewer than 50. We need the second condition because 35 reference photos make PSI noisy: with 2 times, 30% of normal windows of 100 photos alerted; with 3 times, 8% of windows of 50 and 4.5% of 100, under one false alarm a month at 60 photos a day, which we accept (condition 4 sends every photo to a person until checked). With 4 times, windows with half the photos shifted are detected only 38% of the time. Quality: more than 40% 👎 among at least 20 rated requests, 1.6 times the 25% of wrong automatic answers in the test; it fires by chance in under 5% of windows.

**Drift demo.** The 15 normal cases stay quiet (PSI up to 0.43, threshold 1.14). The 12 shifted photos (darker, blurrier) alert on all three features (PSI 2.3 to 7.4, threshold 1.34).

**Limits.** With half of a window of 100 photos shifted the alert fires 99% of the time, with 40% 34%, with 30% 10%: a smaller drift goes unnoticed. Photos that are not panels do not change these features; the share sent to a person would show them. Our reference is small and we have no real traffic yet.

## Failures

From the 38 cases, 5 failed (shown in column `cause` in `eval/results.csv`). All 5 failed cases started in component A with a high confidence score of 0.85 or above, which is higher than the confidence score (below 0.6) required to activate the hand-off.

| Cause | Cases | What the customer gets |
|---|---|---|
| A: damage labelled Dusty and answered automatically (missed damage) | 1: c32 (Physical-Damage → Dusty) | An automatic reply recommending a €75 cleaning. No technician sees it; only the safety-net sentence is left |
| A: damage labelled Bird-drop; a person reviews it, but the first reply is wrong | 2: c25, c27 (Electrical-damage → Bird-drop) | A technician does see the photo, but the reply talks about droppings and a cleaning, without the warning not to touch the wiring |
| A: wrong label answered automatically | 1: c14 (Clean → Dusty) | A recommendation for a €75 cleaning that is not needed |
| A: wrong label sends a simple case to a person | 1: c21 (Dusty → Bird-drop) | The right advice (cleaning), but 6 technician minutes that were not needed |
| B alone | 0 | No template fallback and no reply that contradicts A's label |

B caused none of the failures, but it could not repair any of them either. It’s given only component A’s confidence and label, so it can only write a coherent response for the diagnosis given to it, regardless of whether that diagnosis is right or wrong. The 3 out of scope photos result in the correct outcome, but Component A’s confidence on those is only 0.1 so B says the photo is “unclear”, which we labeled as incorrect. Thus a technician spent 6 minutes on a photo of a table. With these 3 failures, there are 30 out of 38 correct cases.

**Our priority fix:** differentiating between dirt and damage on A. From the 5 failed cases, 3 are because of damage being labeled as dirt (burns look like bird droppings and broken glass looks like a layer of dust). We would include an additional question on A for any photo labeled Clean, Dusty or Bird-drop (is there any burn, crack, or discolored cell?) which, if answered in the affirmative, would refer the case to a human. This would then be tested on 70 test photos. Finally, we would add the sixth label "not a solar panel" on A, which would allow B to explain its inability to assist and save technicians’ time.

## Decision

**Which cases go to a person.** Because Gemini's confidence is not informative, the rule is based mainly on the predicted label: **a photo goes to a technician unless A predicts Clean or Dusty with a confidence of at least 0.6.** The confidence part is a safety net that we agreed in the team. It catches photos that are not solar panels, where A's confidence was 0.1. We compared rules on the 70 test photos:

| Rule | Photos reviewed | Errors caught (of 16) | Missed damages caught (of 6) |
|---|---|---|---|
| none | 0% | 0 | 0 |
| confidence < 0.6 | 1% | 1 | 0 |
| confidence < 0.8 | 1% | 1 | 0 |
| predicted damage (Electrical or Physical) | 33% | 4 | 0 |
| predicted Clean | 30% | 5 | 1 |
| **anything except Clean/Dusty (chosen)** | **54%** | **8** | **4** |

Why: in a warranty setting a missed damage costs far more than an extra review, and most missed damages were predicted as Bird-drop. The cost is that only about 46% of photos are answered automatically. Among the 32 photos that A handles alone on the test set, 24 are right (0.75) and 2 are still missed damages (Electrical damage predicted as Clean or Dusty). So the system should not be sold as a replacement for the technician. Caveats: there are only 6 missed damages, so the figures are indicative, and we chose the rule after looking at this test set, so its numbers are somewhat optimistic.

**Cases per day sent to a person.** At 60 photos a day:
- **On the test set**, 54% go to a technician, about 32 photos a day, and about 28 are answered automatically. The 10% spot-check of the automatic ones adds about 3 a day, so a technician sees about 35 photos instead of 60 (−42%).
- **On the 38 end-to-end cases**, 63% go to a technician (24 of 38), about 38 photos a day, plus about 2 from the spot-check. A technician sees about 40 photos instead of 60 (−33%).

So we expect the technician queue to fall by between one third and two fifths.

**Evidence from the end-to-end evaluation (38 cases).** 33 of 38 outcomes are correct (87%). 14 of 38 photos are answered automatically (37%; 40% if the 3 non-panel photos are left out). 1 of those 14 is a missed damage (7.1%, case c32), compared with 2 of 32 (6.25%) on the 70-photo test set. Technician cost on these cases falls from €133 to €84 (−37%), and the API costs €0.04 in total, about €0.001 per request. All 5 failures start in Component A, and Component B caused none. Putting the two sets together, 3 of 46 automatic answers (6.5%) were a missed damage.

**Decision: go with conditions, as a one-month pilot.** The app is worth using as a sorting tool that shortens the technician's queue, not as a replacement for the technician. The net value is about €490 to €770 a month (see Business case), the cost is about €0.001 per request, and an answer takes about 4 seconds instead of hours. But we narrowly miss both targets: the missed-damage rate (6.5% to 7.1%, target 5%) and the share answered automatically (37%, target 40%), and both rest on very few cases. The decision turns on the cost of one missed damage: above about €44 to €50 the app loses money. So the pilot is the way to measure that cost and the real missed-damage rate before anyone relies on the app.

**Conditions:**
1. **Only Clean and Dusty answered with confidence of at least 0.6 are answered automatically.** Everything else goes to a technician (rule above).
2. **Safety net in the automatic reply.** The reply to Clean or Dusty tells the customer to request a technician visit if production does not recover after cleaning, so a missed damage is delayed, not lost.
3. **Spot-check during the pilot.** A technician reviews a random 10% of automatic photos, about 60 photos in the month. Stop (no-go) if the missed-damage rate is above 10% after at least 50 checked photos: with so few photos, 10% is the point where we can say the 5% target is clearly broken. Widen automation only if the rate stays at or below 5% on at least 100 checked photos.
4. **Drift alert.** When the Monitoring tab's drift alert fires (for example, darker or blurred photos), every photo goes to a technician until the inputs are checked.
5. **Quality signal.** The Monitoring tab alerts when more than 40% of at least 20 rated requests are 👎, and plots the share of photos sent to a person. If it fires, a technician checks the rated photos and every photo goes to a person (as in condition 4) until the cause is found.
6. **Component B.** B only receives A's label and confidence, so it cannot correct an A error. In the 38 cases it never fell back to the template, and a request costs about €0.001 and 4 s. The LLM judge agreed with our labels on 35 of 38, but kappa is 0.00 because it never says fail, so it is not a safety check. During the pilot, a technician reads the replies of the spot-checked photos (condition 3). Stop (no-go) if a reply gives a price, deadline or warranty promise that is not in the policy.

**Caveats.** The test set has 41% damaged panels (29 of 70) and the end-to-end cases 37% (14 of 38). Real traffic may have a different mix, which changes the number of missed damages per day, so the spot-check in condition 3 is how we measure it on real photos. We also chose the rule after looking at the test set, and the 3 non-panel photos are a small sample of the wrong photos customers might send.

## How to run it

*Anything beyond SETUP.md that the professor needs to run it: which keys, any download step, how long the first run takes.*

**Keys.** Only `GEMINI_API_KEY` is needed (see `.env.example`). Nothing to download: the photos for the evaluation and the drift check are in `eval/`.

**Online.** The app runs on Render's free plan from `render.yaml`: one web service (`solar-panel-inspector`) and one free Postgres database for the logs. Every push to `main` redeploys it. The Gemini key is set only in the service's Environment page on Render, never in the repo. The online app writes its logs to Postgres (`DATABASE_URL`, set by Render), because the app's disk is wiped on every restart; locally, logs go to `logs/`.

**Limits we designed around.**
- *Memory (512 MB, small CPU):* no local model fits, so Component A calls the Gemini API.
- *Sleep after 15 min without visits:* the first request after that takes about a minute. We open the app a few minutes before using it.
- *Gemini free tier:* only a few requests per minute. Running `check.py` sends about 30 photos in a row, and it failed with 429 (quota), timeouts and dropped connections. We fixed it in `pipeline.py`, around Component A (without changing `component_a.py`):
  - **Cache:** the same photo always gets the same answer (temperature 0), so each photo is sent to Gemini only once. The result is saved in `cache/component_a.json`, keyed by the photo's content plus the model and prompt version, so a new model or prompt starts a fresh cache. The tokens of the first call are kept, so the logged cost is still the real one.
  - **Retry:** on 429, 500/503 or a network error, wait 30 s and try again, up to 4 times, instead of failing the request.
  - The cache for the eval photos is committed, so `check.py` and the drift demo use almost no quota on a fresh clone. A photo uploaded in the app that is not in the cache goes to Gemini as normal.

**First run.** `check.py` takes about 1 minute with the committed cache. Without it, about 2–3 minutes, because of the free-tier waits.

## AI use

*What you used and how, or "none".*

-- Business case and decision (Ainhoa): I wrote the first version of both sections myself. Claude helped me double-check the numbers against the team's results and improve the format and wording.
- Integration and deployment (Marcela): Claude helped with the setup and Render steps and wrote the cache and retry code in `pipeline.py`. We tested it (`check.py` passes) and decided where to put it and why.
- Component B, synthetic policy and LLM judge (Maria): Claude helped me to write the first versions of `component_b.py`, `judge.py`. I ran everything on the real API, agreed with the team that confidence below 0.6 goes to a person, and labelled the 38 replies herself before seeing the judge, then changed three to fail after Claude pointed out a rubric point. We report the agreement as it came out (kappa 0.00).
- Operations (Javier): Claude wrote the code that simulates false alarms and detection (`monitor.py`, `main.py drift-demo`) and a first draft of this section. I ran it on my computer, chose the thresholds from the results (3 times the chance PSI, at least 50 requests, 40% 👎) and checked the numbers.
- End-to-end evaluation (Nacho): Claude wrote `is_correct`, the baseline comparison and the failure grouping in `evaluate.py`. I ran `main.py evaluate`, checked the 5 failed cases against their photos, wrote the End to End and Failures text in the report and decided what counts as a correct outcome and what to fix first.
