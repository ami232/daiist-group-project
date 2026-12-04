# Group Assignment Report

- **Team** (Blackboard group name): Group 5, Damage Claim Triage (Yasmin, Manu, Eva, Lucas, Jean, Phillip)
- **Section**: BBADBA 5A
- **App URL** (on Render): https://damage-claim-triage.onrender.com
- **Final commit** (tag `final`): see tag `final` on this repo (`git rev-parse final`)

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

- Agent time saved at the 50% target: 100 × 50% × 5 min = ~4.2 hours/day ≈ **€2,300/month**.
- At the measured automation rate (47%, see Decision): 100 × 47% × 5 min = ~3.9 hours/day ≈ **€2,150/month**. This is a conservative figure, because the test set over-represents hard cases (on `normal` cases only, 73% are resolved automatically).
- API cost at the measured ~€0.0007 per claim (list prices): about €1.45/month at 2,200 claims. Hosting is on top (Render free plan in the demo; a paid plan is not included), so the cost stays well below 1% of the saving.
- Not quantified but real: faster answers on damage claims measurably reduce chargebacks and repeat contacts; wrongly approved claims cost on average ~€35 (the refund), which is why claims above a value threshold always go to a person regardless of model confidence.

The go/no-go decision in the last section returns to these numbers with the measured results.

## Architecture

```
photo + claim text (+ order value)
        │
        ▼
Component A: vision (Roboflow boxcondition/2, Gemini Vision fallback, Gemini parcel check)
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
1. `pipeline.run()` sends the photo to component A, which returns a label (`damaged` / `undamaged`) and a confidence. A small Gemini call first checks that the photo shows a parcel; if not, confidence is set to 0 and a person reviews it. It also computes three image features for the drift check: brightness, contrast and sharpness.
2. Component B receives component A's output as JSON, together with the claim text and the value, and applies the claims policy in `prompts/decision_v1.txt`. It returns a structured answer: the decision, whether the request is a damage claim at all (`in_scope`), a one-sentence reason for the agent, and the customer reply.
3. The review rule sends the case to a person when any of these holds: component A's confidence is below 0.7, the order is above €100, there is no photo, component B escalated or found the request out of scope, or either call failed.
4. The app shows the result and logs the request: the input summary, both components' outputs, the model and prompt versions, latency, tokens and cost. The agent can then rate it 👍/👎.

**Why these models.**
- *Component A.* The Roboflow model is a ready, hosted classifier trained on exactly our input: photos of damaged and undamaged parcels. It needs no training and is free on the free tier. `compare_vision.py` compares it with Gemini Vision zero-shot on the same photos.
- *Component B.* Gemini returns JSON that follows a schema (`decision.SCHEMA`), so the app never has to parse free text. Flash-lite is the cheapest model, and its free tier is the least congested. When it is overloaded or out of quota, `gemini.py` retries and then falls back to gemini-3.8-flash. The model that actually answered is logged in the request's versions.
- *Robustness.* Both API calls retry with backoff and are cached by content, so evaluation re-runs cost nothing. A failed call never crashes the app: the case goes to review.

*Reused from assignments 1–3:* none as code; the ideas for logging, LLM-as-judge and PSI drift come from the course sessions.

## Data

| Data | Used for | Source and licence | Size |
|---|---|---|---|
| box condition | Hosted classifier for component A in the final version | Roboflow Universe, robot-arm-xlohb/boxcondition, CC BY 4.0 | 3,972 images |
| damaged box | Component A's first model (the 32-case evaluation below used the Gemini fallback instead) | [universe.roboflow.com/project-33xgh/damaged-box-auh4b](https://universe.roboflow.com/project-33xgh/damaged-box-auh4b), CC BY 4.0 | about 1,000 images |
| Eval photos | `eval/cases.csv`, `eval/reference.csv`, and darkened/blurred copies in `eval/shifted.csv` | 11 team-built synthetic images (c01–c11, stress tests) plus parcel photos; c33–c69 are real Wikimedia Commons and Flickr photos, credited in `eval/README.md` (some NC or ND, course use only) | 57 case photos, 35 reference, 114 shifted |
| Claim texts | `claim` column of `eval/cases.csv` | Written by the team | 69 cases (the first 32 are the evaluation below) |

Component A falls back to Gemini Vision when the Roboflow key cannot call hosted inference. Component B uses no training data: it is a pretrained LLM steered by the policy prompt.

**Personal data.** Confirmed: no faces, address labels or order numbers in the committed photos; logs store only the file name and the first 120 characters of the claim; the reply prompt forbids personal data.

## Evaluation

### Components

**Component A (vision).** Accuracy of the damaged/undamaged label against the expected label on the 22 labelled photo cases in `eval/cases.csv`: **95%** (mean confidence 0.98). Backend used in this run: Gemini Vision fallback (`gemini-3.5-flash-lite`), because the Roboflow publishable key is not authorised for serverless inference. Numbers: `eval/results.csv`.

**Component B (decision + reply).** Graded with the LLM judge (`judge.py`, 5 criteria in `prompts/judge_v1.txt`) and checked against **32** team labels in `eval/human_labels.csv` (both `good` and `bad`): **agreement 97%**, Cohen's **κ = 0.65**. One disagreement remains (`c19`: high-value undamaged photo — we keep escalate-to-person as correct; the judge preferred deny). The reply prompt was tightened so approve replies no longer invent refund/replacement promises; that was the main earlier source of judge `bad` labels.

### End to end

`eval/cases.csv` has **32 cases**: 15 normal, 7 hard, 6 review, 4 out_of_scope. Photo paths stay bare (`eval/inputs/c01.jpg`); claim text and order value sit in optional columns so `check.py` can verify the files exist.

Examples: `c01` — crushed box photo, claim “arrived crushed…”, expected `damaged/approve`. `c21` — “Can I change my delivery address…”, expected `/escalate` (out of scope).

| Kind | Cases | Sent to review | Correct |
|---|---|---|---|
| normal | 15 | 27% | 73% |
| hard | 7 | 43% | 57% |
| review | 6 | 100% | 100% |
| out_of_scope | 4 | 100% | 100% |

Overall end-to-end correctness (where code can check): **78%**. Auto-resolved share: **47%** (15/32; **100%** of those match the expected decision). Baseline today: every claim is manual at ~€2.08 and 24–48 h; the product is ~€0.0007 and ~4.5 s median, and removes agent time on the auto-resolved share.

### Cost and latency

Per request (production path, list prices; free tier is €0):

| Part | Tokens | € | Seconds |
|---|---|---|---|
| A vision | ~1,100 (Gemini fallback) | ~0.0003 | ~2.3 |
| B decision + reply | ~740 | ~0.0003 | ~1.1 |
| Whole product | ~1,740 | **~0.0007** | **~3.5** |

At 100 claims/day × 22 days = 2,200/month: about **€1.45/month** of API list cost vs about **€4,600/month** all-manual. Judge cost is evaluation-only.

### What changed after this evaluation

The numbers above come from the 32-case run (`eval/results.csv`, commit `0926d2a`). Three later changes mean a fresh `evaluate.py` run gives different numbers:
- **Component A** now calls Roboflow `boxcondition/2` instead of the Gemini fallback. The first Roboflow model, `damaged-box-auh4b/1`, caught only 48% of the damaged boxes in our real photos (`vision.py`).
- **Parcel check:** non-parcel photos go to a person.
- **Test set:** 37 cases with real photos added (c33–c69), for 69 cases. Re-evaluating on them with the new model is the first step before go-live.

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
- *Reference set.* 35 images in `eval/reference.csv` (same visual distribution as the case photos, but different files). Features are stored in `monitoring/reference_features.csv`.
- *Method.* For each feature, the last 100 requests are compared with the reference using PSI over 5 quantile bins of the reference. The features are `has_photo`, brightness, contrast and sharpness.
- *Thumbnail.* The features are computed on a 256 px thumbnail, so a 12 MP phone photo and a 1024 px dataset image are comparable. An earlier `megapixels` feature fired on every normal phone photo, so we dropped it.
- *Confidence and sharpness.* Both are shown but cannot fire the alert. Confidence depends on which model is deployed, so a model change would look like input drift; sharpness differs enough between crops that it false-alarms on normal traffic. Brightness and contrast catch the darkened and blurred shifted inputs.

**Alert rules and thresholds.**
- **Drift:** a feature's PSI is above 0.25, the usual "large shift" line. It must also exceed what chance alone exceeds only 1% of the time at these sample sizes (a 500-shuffle permutation test, `monitor.psi_null_threshold`), which stops a 20-request window from raising false alarms. With fewer than 20 requests the check stays silent. Alerting features: `has_photo`, `brightness`, `contrast`.
- **Review rate above 60%:** the business case needs at least 50% of claims resolved automatically. With more than 60% sent to a person, the product no longer pays for itself.
- **👎 above 40% of rated requests:** far above the ~10% error the business case accepts.

An alert should only fire on a shift large enough to change the product's decisions, because a claims team stops reading an alert that cries wolf.

**Drift demo.** `make_shifted.py` resizes each of our photos to 1024 px, like the reference, and makes two copies: a darkened one (brightness × 0.35) and a blurred one (Gaussian blur, radius 8). Result of `uv run python main.py drift-demo` on the final version: **quiet on the 23 normal cases, ALERT on the 114 shifted inputs** (brightness PSI 1.21 and contrast PSI 1.68, above their thresholds of 0.55 and 0.47). No false alarm on the normal cases (closest: contrast, PSI 0.60 vs 0.81).

## Failures

From `failures.py` on `eval/results.csv` (32 cases):

| Cause | Cases | Share | Fix first |
|---|---|---|---|
| over_cautious | 6 | 19% | review rule / B escalate on clear cases — costs agent time |
| vision_wrong | 1 | 3% | component A / confidence threshold |
| reply_bad (judge) | 1 | 3% | high-value undamaged case: we keep escalate; judge preferred deny |
| ok | 24 | 75% | — |

No missed out-of-scope or missed review cases, and no API failures in the latest eval run. First fix now: relax over-cautious escalations on clear wet/crush damage once live traffic confirms component A stays accurate.

## Decision

**Review rule** (any one fires): component A confidence < 0.7; order value > €100; no photo; component B chose `escalate` or `in_scope=false`; either API call failed.

On the test set that sends **53%** of cases to a person (~53 of 100 claims/day). On `normal` cases only it is **27%** (~27/day). The test set over-represents hard/review cases on purpose.

**Success metrics, measured** (`eval/results.csv`, 32 cases):

| Success metric | Target | Measured |
|---|---|---|
| Decision agreement on auto-resolved claims | ≥ 90% | **100%** (15 of 15) |
| Automation rate | ≥ 50% | **47%** (15 of 32; slightly below target) |
| Cost and speed per claim | < €0.05 and < 30 s | ~€0.0007 and ~4.5 s (median) |

**Go with conditions.** Evidence: component A at 95% label accuracy, end-to-end correctness 78%, judge–human agreement 97% (κ 0.65), cost ~€0.0007 and ~4.5 s vs ~€2 and 24–48 h, drift alert behaves correctly, out-of-scope and high-value paths work. Conditions before trusting it in production:
1. evaluate component A on the real photos with the Roboflow model it now uses (`boxcondition/2`), not only the Gemini fallback;
2. keep a person on every claim above €100 and every case the product escalates;
3. deploy on Render with Postgres logging and watch the Monitoring tab for a week of real traffic before raising the automation target above 50%;
4. review the six over-cautious escalations and tighten B's escalate rule only after that week of live data.

## Bonus: reinforcement learning

**What it learns.** Each time component B drafts a reply, an ε-greedy bandit (`bandit.py`) chooses one of three reply styles: formal, concise or empathetic. Each style is a prompt in `prompts/style_*.txt`, appended to the policy prompt, and tells the model to change only the wording. The bandit only chooses the style. The decision, the claims policy and the review rule are the same for every style.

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
- *Why:* it is simple, easy to explain to a claims team, and robust with very little traffic. Thompson sampling usually loses fewer 👍, but ε-greedy's cost is fixed and stated in advance, and it keeps exploring if agents' tastes change.
- *Cost:* one reply in five gets a random style. With the simulated like-rates (55–70%), a random pick is the best style a third of the time, so exploring costs about 0.2 × 8 ≈ 1.7 points of 👍 rate (at most 3).
- *Low risk:* the decision itself is never explored.

**What is simulated and what is real.**
- *Simulated warm-up:* 1,000 requests from simulated agents, with assumed like-rates of 55% (formal), 60% (concise) and 70% (empathetic). These rates are an assumption, not data. The result is saved in `monitoring/bandit_warmup.json`.
- *Down-weighted:* the warm-up counts as at most 10 requests per style, so a few dozen real ratings can overturn it.
- *Real:* everything after the warm-up comes from 👍/👎 in the app's logs. The simulated and real counts are shown separately for each style.

*Evidence from the real logs (counts per style, and whether the choice changed):* On the deployed app (Monitoring tab, `bandit.table` on the Postgres logs, 1 December), after 8 rated requests: formal 0 ratings, concise 1 (0% 👍), empathetic 7 (57% 👍). The greedy choice stayed empathetic, but its estimate fell from 0.72 (warm-up only) to 0.66; concise's single 👎 moved its estimate from 0.57 to 0.52. Over the last 50 requests, the non-greedy styles were served 18% of the time (formal 4%, concise 14%), close to the ~13% that ε = 0.2 predicts. Eight ratings show that the loop works on real feedback, not which style agents prefer.

**Risks.**
- *Feedback loops:* the style chosen most collects the most ratings. Exploration keeps the others measured.
- *Who gives feedback:* agents rate a minority of requests, probably the ones that surprised them, often negatively. The estimates describe the rated requests, not all of them.
- *Calibration:* with a handful of real ratings per style, the differences between estimates are mostly noise. The warm-up also anchors them to our assumptions until enough real data arrives. That is why we report counts next to the estimates.
- *Shared call:* the style text goes into the same Gemini call that decides, so it could still nudge a decision; we have not measured decisions per style. The fix is to decide first, then rewrite only the reply (as our alternative implementation, PR #2, does).
- *Shared signal:* the 👍/👎 is also the product's quality signal, so a 👎 for a wrong decision lowers that style's estimate too: noise, not bias, since styles are assigned independently of the case.
- *Off switch:* `BANDIT_ENABLED=0` turns it off. The evaluation and the drift demo never use it.

## How to run it

- **Keys:** `GEMINI_API_KEY` is required (component B, the judge, and the vision fallback). `ROBOFLOW_API_KEY` is optional: preferred for component A when it is a private key authorised for hosted inference; otherwise Gemini Vision is used. Every other variable in `.env.example` is optional.
- **No download step** for the app, the evaluation or the drift demo: the reference images, `monitoring/reference_features.csv` and the bandit warm-up are in the repo. `sample_reference.py`, which downloads the dataset from Roboflow, is only needed to rebuild the reference set.
- **Extra commands:**
  - after `main.py evaluate`, run `uv run python failures.py` to group the failed cases by cause;
  - `uv run python bandit.py status` prints the bandit's current policy.
- **Caching:** API responses are cached under `logs/`, so a second evaluation run makes no API calls. On the free tier, the first run may slow down when Gemini rate-limits it; the retries handle that.

## AI use

Cursor (Composer) was used to draft and edit code (`vision.py`, `pipeline.py`, `evaluate.py`, `app.py`, eval tooling, monitoring thresholds) and to help draft REPORT.md sections from measured numbers. The business case, component choice, review thresholds, test cases, claim texts, human labels and the go/no-go decision are the team's. Claude was also used to check the business-case figures against the measured results, to word the updated euro-value lines, and to help Jean build the alternative bandit (PR #2) and the input-parsing fix and review this report. Gemini was also used inside the product (component B, judge, vision fallback), which is part of the system under test, not of the report writing.
