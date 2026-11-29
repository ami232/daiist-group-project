# Group Assignment Report

- **Team** (Blackboard group name):
- **Section**: [BBADBA 5A | BBADBA 5B | PPLEDBA 5A]
- **App URL** (on Render):
- **Final commit** (tag `final`):

*At most about 3,000 words, tables excluded. Members and who did what go in CONTRIBUTIONS.md.*

## Business case

**Who uses it.** The claims team of a mid-size online retailer (home goods and small electronics). When a customer reports that an order arrived damaged, they submit a photo of the item and a short description through the returns portal. A claims agent then has to decide what to do with each case.

**The decision it supports.** For every damage claim: approve (refund or replacement), deny (no visible damage or out of policy), or escalate to a senior agent. The product drafts this decision and the customer reply; the agent stays in the loop for the cases the product is not confident about.

**Baseline (what happens today).** An agent opens every claim manually: looks at the photo, checks the description against the order, decides, and writes a reply. We assume 4–6 minutes per claim end to end. At a fully loaded cost of €25/hour, that is **€1.70–2.50 per claim**, and customers wait 24–48 hours for an answer because claims queue behind other support work.

**Success metric.** Three numbers, measured on `eval/cases.csv` against the baseline:

1. **Decision agreement**: on the claims the product resolves automatically, its approve/deny decision matches the human decision in ≥ 90% of cases.
2. **Automation rate**: ≥ 50% of claims are resolved without a human (the rest go to review by the confidence/value rule).
3. **Cost and speed**: < €0.05 and < 30 seconds per claim, versus ~€2 and 24–48 hours today.

**Value in euros.** Assumptions: 100 claims/day, 22 working days/month, 5 minutes of agent time saved per auto-resolved claim, €25/hour loaded agent cost.

- Agent time saved: 100 × 50% × 5 min = ~4.2 hours/day ≈ **€2,300/month**.
- API and hosting cost at that volume: roughly €15–30/month (Gemini calls at ~€0.01/claim plus hosting), i.e. ~1% of the saving.
- Not quantified but real: faster answers on damage claims measurably reduce chargebacks and repeat contacts; wrongly approved claims cost on average ~€35 (the refund), which is why claims above a value threshold always go to a person regardless of model confidence.

The go/no-go decision in the last section returns to these numbers with the measured results.

## Architecture

```
photo + claim text (+ order value)
        │
        ▼
Component A: vision (Roboflow hosted classifier damaged-box-auh4b/1)
        │  label damaged / undamaged + confidence, image features
        ▼
Component B: agentic LLM (Gemini gemini-3.5-flash-lite, backup gemini-3.8-flash)
        │  decision approve / deny / escalate, in_scope, reason, customer reply
        ▼
Review rule (pipeline.py) ──► auto-resolved, or sent to a claims agent
        │
        ▼
Log (Postgres on Render, logs/*.jsonl locally) ──► Monitoring tab
```

**One request.** The agent uploads the customer's photo and pastes the claim text (and, optionally, the order value) in the App tab.
1. `pipeline.run()` sends the photo to component A, which returns a label (`damaged` / `undamaged`) and a confidence. It also computes three image features for the drift check: brightness, contrast and sharpness, on a 256 px thumbnail.
2. Component B receives component A's output as JSON, together with the claim text and the value, and applies the claims policy in `prompts/decision_v1.txt`. It returns a structured answer: the decision, whether the request is a damage claim at all (`in_scope`), a one-sentence reason for the agent, and the customer reply.
3. The review rule sends the case to a person when any of these holds: component A's confidence is below 0.7, the order is above €100, there is no photo, component B escalated or found the request out of scope, or either call failed.
4. The app shows the result and logs the request: the input summary, both components' outputs, the model and prompt versions, latency, tokens and cost. The agent can then rate it 👍/👎.

**Why these models.**
- *Component A.* The Roboflow model is a ready, hosted classifier trained on exactly our input: photos of damaged and undamaged parcels. It needs no training and is free on the free tier. `compare_vision.py` compares it with Gemini Vision zero-shot on the same photos.
- *Component B.* Gemini returns JSON that follows a schema (`decision.SCHEMA`), so the app never has to parse free text. Flash-lite is the cheapest model, and its free tier is the least congested. When it is overloaded or out of quota, `gemini.py` retries and then falls back to gemini-3.8-flash. The model that actually answered is logged in the request's versions.
- *Robustness.* Both API calls retry with backoff and are cached by content, so evaluation re-runs cost nothing. A failed call never crashes the app: the case goes to review.

*Reused from assignments 1–3 (whose, and where):*

## Data

| Data | Used for | Source and licence | Size |
|---|---|---|---|
| damaged box | Component A's training data (hosted model), and `eval/reference.csv` (sampled by `sample_reference.py`) | [universe.roboflow.com/project-33xgh/damaged-box-auh4b](https://universe.roboflow.com/project-33xgh/damaged-box-auh4b), CC BY 4.0 | about 1,000 images, damaged vs. undamaged |
| Our own photos | `eval/cases.csv`, and their darkened and blurred copies in `eval/shifted.csv` (`make_shifted.py`) | Taken by the team | |
| Claim texts | `claim` column of `eval/cases.csv` | Written by the team | |

Component B uses no training data: it is a pretrained LLM steered by the policy prompt.

**Personal data.**
- Some dataset images show people. We check the reference sample by hand and delete those images before `reference.csv` is written.
- Our own photos are taken without faces, address labels or order numbers.
- The log stores the photo's file name, never the image or the user's path, plus the first 120 characters of the claim text.
- The prompt forbids personal data in the reply, even when the claim contains it.

*Confirm once the data is in:*

## Evaluation

### Components

*Each component on its own: the metric, the result, the test data and its size.*

### End to end

*How you wrote `eval/cases.csv` (counts by kind, two examples). Results against the baseline. Where the output is free text: the judge's rubric and your agreement with it on your own labels.*

### Cost and latency

*Per request: tokens, euros and seconds, for each component and in total. What it would cost per month at the volume in your business case.*

## Operations

**What we log.** One record per request: in Postgres on Render, because the disk is wiped at every restart, and in `logs/*.jsonl` locally. Each record holds:
- the input summary;
- the image features;
- both components' outputs;
- the model and prompt versions, including the reply style;
- whether the case went to review;
- latency, tokens and cost per component;
- the bandit's choice.

The 👍/👎 goes to a separate feedback table, joined to its request.

**Quality signals over time** (Monitoring tab): the share of 👎, the share of cases sent to review, component A's mean confidence, the decision mix (approve / deny / escalate), and the share escalated by the LLM.

**Drift check.**
- *Reference set.* 30+ images sampled from the damaged-box dataset (`eval/reference.csv`), not our test photos. Their features are stored in `monitoring/reference_features.csv`.
- *Method.* For each feature, the last 100 requests are compared with the reference using PSI over 5 quantile bins of the reference. The features are `has_photo`, brightness, contrast and sharpness.
- *Thumbnail.* The features are computed on a 256 px thumbnail, so a 12 MP phone photo and a 1024 px dataset image are comparable. An earlier `megapixels` feature fired on every normal phone photo, so we dropped it.
- *Confidence.* It is shown, but it cannot fire the alert. The reference images come from the model's own training data, so the model is more confident on them than on any new photo.

**Alert rules and thresholds.**
- **Drift:** a feature's PSI is above 0.25, the usual "large shift" line. It must also be above twice the PSI expected by chance at these sample sizes (`monitor.psi_noise`). This second condition stops a 20-request window from raising false alarms. With fewer than 20 requests the check stays silent.
- **Review rate above 60%:** the business case needs at least 50% of claims resolved automatically. With more than 60% sent to a person, the product no longer pays for itself.
- **👎 above 40% of rated requests:** far above the ~10% error the business case accepts.

An alert should only fire on a shift large enough to change the product's decisions, because a claims team stops reading an alert that cries wolf.

**Drift demo.** `make_shifted.py` resizes each of our photos to 1024 px, like the reference, and makes two copies: a darkened one (brightness × 0.35) and a blurred one (Gaussian blur, radius 8).

*Drift demo result, and the false-alarm rate on normal inputs:*

## Failures

*Failed end-to-end cases grouped by cause (which component, or the hand-off between them), with counts, and what you would fix first.*

## Decision

*Which cases go to a person: the rule, and how many cases a day that would be. Go / no-go / go with conditions: the conditions, and the evidence behind them.*

## Bonus: reinforcement learning

**What it learns.** Each time component B drafts a reply, an ε-greedy bandit (`bandit.py`) chooses one of three reply styles: formal, concise or empathetic. Each style is a prompt in `prompts/style_*.txt`, appended to the policy prompt. The bandit only chooses the wording. The decision, the claims policy and the review rule are the same for every style.

**The loop.**
1. *Feedback:* the agent clicks 👍 or 👎 in the App tab.
2. *Reward:* 👍 = 1 and 👎 = 0. Unrated requests give no reward.
3. *Update:* after every click, the policy is rebuilt from the logs. The estimate for each style is likes divided by requests. It is also rebuilt every 30 seconds, and because the logs live in Postgres it survives Render restarts.
4. *Behaviour:* 80% of requests get the style with the best estimate. Every request logs the style chosen, whether it was exploration, and the estimates used.

The Monitoring tab shows, for each style, its estimate, its simulated and real counts, and its share of recent requests. This makes the change in behaviour visible.

**The reward, and what it could reward by accident.**
- *What it measures:* whether the agent liked the reply, not whether the decision was right. If the style could change the decision, the bandit could learn that generous replies (approvals) get more 👍. That is reward hacking, and it is why the bandit only touches the wording.
- *What it can still reward by accident:* a style that wins for reasons unrelated to quality, for example "concise" because it is faster to read.
- *Delay:* the reward arrives when the agent clicks, usually within seconds.

**Exploration.** We use ε-greedy with ε = 0.2.
- *Why:* it is simple, easy to explain to a claims team, and robust with the very little traffic we have. UCB and Thompson sampling learn faster, but they rely on counts that a few dozen ratings cannot make reliable.
- *Cost:* one reply in five gets a random style, which may be the worse one. With the simulated like-rates (55–70%), that costs at most about 0.2 × 15 percentage points, so about 3 points of 👍 rate.
- *Low risk:* the decision itself is never explored.

**What is simulated and what is real.**
- *Simulated warm-up:* 1,000 requests from simulated agents, with assumed like-rates of 55% (formal), 60% (concise) and 70% (empathetic). These rates are an assumption, not data. The result is saved in `monitoring/bandit_warmup.json`.
- *Down-weighted:* the warm-up counts as at most 10 requests per style, so a few dozen real ratings can overturn it.
- *Real:* everything after the warm-up comes from 👍/👎 in the app's logs. The simulated and real counts are shown separately for each style.

*Evidence from the real logs (counts per style, and whether the choice changed):*

**Risks.**
- *Feedback loops:* the style chosen most collects the most ratings. Exploration keeps the others measured.
- *Who gives feedback:* agents rate a minority of requests, probably the ones that surprised them, often negatively. The estimates describe the rated requests, not all of them.
- *Calibration:* with a handful of real ratings per style, the differences between estimates are mostly noise. The warm-up also anchors them to our assumptions until enough real data arrives. That is why we report counts next to the estimates.
- *Off switch:* `BANDIT_ENABLED=0` turns it off. The evaluation and the drift demo never use it.

## How to run it

- **Keys:** `GEMINI_API_KEY` for component B and the judge, and `ROBOFLOW_API_KEY` for component A, both on free tiers. Every other variable in `.env.example` is optional.
- **No download step** for the app, the evaluation or the drift demo: the reference images, `monitoring/reference_features.csv` and the bandit warm-up are in the repo. `sample_reference.py`, which downloads the dataset from Roboflow, is only needed to rebuild the reference set.
- **Extra commands:**
  - after `main.py evaluate`, run `uv run python failures.py` to group the failed cases by cause;
  - `uv run python bandit.py status` prints the bandit's current policy.
- **Caching:** API responses are cached under `logs/`, so a second evaluation run makes no API calls. On the free tier, the first run may slow down when Gemini rate-limits it; the retries handle that.

## AI use

*What you used and how, or "none".*
