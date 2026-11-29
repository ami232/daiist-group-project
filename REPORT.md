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

*The two components and how one feeds the other: a diagram plus a short walk-through of one request from input to output. Which models or APIs, and why those. What you reused from assignments 1–3, and whose it was.*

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

*What you log. The quality signal and the drift check you monitor, the reference set, and the alert threshold with its justification. The drift demo: what you shifted, and the result with the alert firing (screenshot or numbers). The rate of false alarms on normal inputs.*

## Failures

*Failed end-to-end cases grouped by cause (which component, or the hand-off between them), with counts, and what you would fix first.*

## Decision

*Which cases go to a person: the rule, and how many cases a day that would be. Go / no-go / go with conditions: the conditions, and the evidence behind them.*

## Bonus: reinforcement learning

A three-armed bandit chooses the **style** of the reply to the customer and learns from the App tab's 👍/👎. The arms are `standard` (component B's own reply, unchanged), `concise` and `empathetic` (`reply_styles.py`). The bandit never touches the decision (approve, deny, escalate) or the review rule. Component B decides and drafts its reply exactly as before. Then, for `concise` or `empathetic`, a second small Gemini call (`prompts/restyle_v1.txt`) rewrites **only the reply text**. That call never sees the claim text, the photo or the vision output, and its schema has no decision field, so the style cannot change the decision by construction. The customer's text also cannot inject instructions into it. We bandit the wording and not the decision on purpose: a 👍 says an agent liked a reply, not that the decision was right.

### 1. The loop

```
claim (App tab) → bandit.choose() → pipeline.run: A → B decides + drafts → restyle(reply) → shown, choice logged
     ↑                                                                                              ↓
     └──── next claim uses the new default ← bandit.refresh(): policy rebuilt from logs ← 👍/👎 logged
```

- **Choice:** `app.serve(use_bandit=True)` asks `bandit.choose()` for a style. The request's record gets an `rl` field (the style, whether it was an exploration step, the default style at that moment, every style's estimate, the number of real ratings) and `versions.reply_style`. If the rewrite fails, B's reply is served, and the record credits `standard`, the style the agent actually saw. Only App-tab requests use the bandit. `check.py`, `/run` and `evaluate.py` always get `standard`, so the evaluation numbers are not random.
- **Reward:** 👍 = 1, 👎 = 0. If the agent changes their click, only the latest one counts, as in `logbook`.
- **Update:** after every click the policy is rebuilt from the logs. Per style, estimate = (10 × simulated prior + real 👍) / (10 + real ratings). Rebuilding from Postgres survives Render's sleeps and redeploys, and it never counts a changed rating twice (`bandit.py selftest` checks both).
- **Behaviour:** the next claim is served in the new default style. Under each reply, the App tab says which style was picked and why, and after a click what changed, e.g. *"Reward 0 for the empathetic style → its estimated 👍 rate is now 0.66. Default style for the next request: concise (changed from empathetic)."* The Monitoring tab plots each style's estimate after every real rating and each style's share of recent requests.

### 2. The reward

It rewards a claims agent judging a reply good enough to send. What it could reward by accident:
- **Agreeable over accurate:** a warm reply that over-promises could earn 👍 while contradicting a *deny*. Guards: the rewrite prompt forbids new promises and any change of outcome, and `bandit.py audit` runs every case in `eval/cases.csv` under all three styles and grades each reply with our LLM judge. Same decision under all styles in **[FILL] / [FILL]** cases. Judge criteria met, by style: **[FILL: paste the audit table: reply_matches_decision, no_invented_promises, tone_ok, verdict]**.
- **Decision errors:** an agent may click 👎 because the decision was wrong, not the wording. The style is chosen without looking at the case, so these errors fall on every style alike: they add noise, not bias.
- **Convenience and speed:** `concise` is quickest for an agent to check, and `standard` needs no rewrite, so it answers about **[FILL] s** faster. Agents may reward what suits them rather than the customer.

The reward arrives when the agent clicks: median **[FILL] s**, 90th percentile **[FILL] s**. **[FILL]%** of App-tab requests were never rated. An unrated request gives no reward rather than 0, since silence is not dislike.

### 3. Exploration: ε-greedy, ε = 0.2

The default style is served with probability 0.8; otherwise a style is drawn at random, so about **13%** of claims (ε × 2/3) get a non-default style. We compared strategies in simulation (`bandit_sim.py compare`: 4,000 simulated pilots of 1,000 claims, about two working weeks at our 100 claims a day, half of them rated). We ran it once assuming our simulator is right, and once with the real ranking of the styles reversed.

| Strategy | Simulator right: 👍 lost / 100 | Right: P(default is best) | Simulator wrong: 👍 lost / 100 | Wrong: P(default is best) |
|---|---|---|---|---|
| ε-greedy ε = 0 | 1.9 | 0.75 | 4.6 | 0.42 |
| ε-greedy ε = 0.1 | 2.2 | 0.82 | 3.7 | 0.69 |
| **ε-greedy ε = 0.2 (ours)** | **2.5** | **0.86** | **3.6** | **0.76** |
| ε-greedy ε = 0.3 | 2.9 | 0.87 | 3.7 | 0.81 |
| UCB1 | 4.2 | 0.90 | 4.4 | 0.88 |
| Thompson sampling | 2.7 | 0.90 | 3.3 | 0.87 |

*👍 lost per 100 claims compared with always serving the truly best style; P(default is best) after 1,000 claims. Full table: `eval/bandit_simulation.csv`.*

The simulator is a guess, so we insure against it being wrong. In that case, no exploration finds the best style 42% of the time and ε = 0.2 finds it 76% of the time, with the fewest 👍 lost of any ε. If the simulator is right, the insurance costs 0.6 👍 per 100 claims. Thompson sampling did as well and would be our choice at scale. For the pilot we kept ε-greedy for three reasons: its cost is fixed and stated in advance, it never stops exploring if tastes change, and every exploration step is flagged in the log, so its real cost can be read directly: 👍 rate **[FILL]** on exploration requests vs **[FILL]** on default ones.

**What exploring costs:** for the customer, a less-liked wording, never a different decision. For us, one extra Gemini call per rewritten reply: **[FILL] tokens, €[FILL]** per claim (`eval/bandit_evidence.md`), about €[FILL] a month at 100 claims a day.

### 4. Simulated vs real

- **Simulated: only the prior** (`monitoring/bandit_warmup.json`, from `bandit_sim.py warmup`). 600 simulated requests ran through the policy's own code. The simulated users gave 👍 at rates we *assumed*: standard 0.60, concise 0.66, empathetic 0.72. Our reasoning: acknowledging the problem first should land better, and style matters less than the decision, hence the small gaps. Sampling noise gave a prior of 0.64 / 0.72 / 0.73, which we kept as it came out. It is **capped at 10 ratings per style**, so a few real ratings can overturn it.
- **Real: everything else**, from the deployed app's logs (`main.py export-logs`, then `bandit.py evidence --export` → `eval/bandit_evidence.md`). **[FILL: paste the per-style table.]** On the prior alone the default was **empathetic**. After **[FILL]** real ratings on **[FILL]** App-tab requests it is **[FILL]**, and real feedback changed it **[FILL]** time(s).

### 5. Risks

- **Feedback loop:** the default style gets about 87% of traffic, so the other styles' estimates rest on few ratings and stay near the prior, and a wrong prior could lock in. Exploration guarantees each other style about 7% of traffic, and the Monitoring table shows how many real ratings stand behind each estimate.
- **Who gives feedback:** agents rate, not the customers who read the replies. In our pilot the raters were the team and classmates. Agents rate selectively, more often when something annoys them, and the rated share also differs by style (**[FILL]**).
- **Calibration:** the estimates measure these raters' 👍 habits, not customer satisfaction. With 10–30 ratings per style the 95% intervals overlap (**[FILL]**), so the current default is a working hypothesis. A swap between two close styles is cheap, because only the wording changes.
- **Changes:** editing a style or the rewrite prompt bumps its version, and old ratings of that style stop counting. With more traffic we would make the bandit contextual, with one estimate per decision type: an empathetic *deny* may land differently from an empathetic *approve*.

## How to run it

*Anything beyond SETUP.md that the professor needs to run it: which keys, any download step, how long the first run takes.*

RL bonus: no extra key. `RL_EPSILON` is optional (default 0.2). `uv run python bandit.py selftest` shows the loop closing in a few seconds, offline: Gemini is stubbed and the logs are throwaway. `uv run python bandit_sim.py warmup` and `compare` rebuild the simulated prior and the strategy comparison (seeded, about 10 s).

## AI use

*What you used and how, or "none".*

RL bonus: Claude (Anthropic) helped write `bandit.py`, `bandit_sim.py`, `reply_styles.py` and `prompts/restyle_v1.txt` and draft the bonus section. The design choices (bandit on the style and not the decision, the reward, ε = 0.2, the prior cap, the simulator's assumptions) were reviewed and decided by the team.
