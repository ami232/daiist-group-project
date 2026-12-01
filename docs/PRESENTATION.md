# MaintAI: presentation script (6 minutes in total for the whole team, then 4 of questions)

Live product, not screenshots: https://maintai-238a.onrender.com. Open it **5 minutes before** (the free plan sleeps after 15 minutes and takes about a minute to wake). Keep a recorded backup video of the same demo in case the network fails. Every member must be able to answer any part: the professor chooses who answers.

Numbers come from REPORT.md, `eval/agent_v2/summary.json` and `eval/rl_evidence/analysis.md` (final campaign, 29 Nov). Check them against REPORT.md the morning of the presentation.

## Timing

| Time | Who | Part |
|---|---|---|
| 0:00–0:45 | Manuela | Problem, user, baseline, value |
| 0:45–1:30 | Ignacio | Component A: risk model and threshold |
| 1:30–2:15 | Jacobo | Component B: agent, tools, guardrails |
| 2:15–4:15 | Marta (drives) + Jacobo | Live demo: normal case, review case, out of scope |
| 4:15–5:00 | Beatriz | Monitoring: quality signal, drift alert, operations |
| 5:00–5:30 | Ana | Evaluation results against the baseline |
| 5:30–6:00 | Manuela | Decision (go with conditions) and RL bonus |

## Script

**0:00 · Problem (Manuela).** "A maintenance manager in a machining plant decides every day, for each process, whether to do nothing, inspect, or stop the machine. Today that is a fixed tool-life rule plus single-sensor alarms, and the work order is written by hand. A missed failure costs about €4,000; an unnecessary intervention €300. MaintAI estimates the failure risk of every reading and drafts a work order ready to approve, with real stock and maintenance windows. Our baseline is the best rule-based alarm system we could tune on the same data, B2."

**0:45 · Component A (Ignacio).** "Component A is a gradient-boosting classifier with four physics features (temperature difference, power, strain), calibrated so its probabilities mean something. We chose the threshold, 0.19, on validation by minimising expected cost with a recall floor of 0.80. On the test split, used once: recall 0.87, precision 0.88, PR-AUC 0.93. Its output, the risk, the band, the likely failure mode and out-of-range flags, is the input of the agent."

**1:30 · Component B (Jacobo).** "The agent gets that risk assessment. First Gemini chooses which plant tools to call (stock, windows, costs, policies) and Python runs them; then it returns the decision as validated JSON; only then it writes the text, in a style chosen by the bandit. Code checks every id and every number against the tools, and human review is decided only by fixed rules, never by the model. If Gemini fails or invents a number, a rule template writes the order."

**2:15 · Demo (Marta drives, Jacobo explains).**

1. **Normal case.** Sample *Normal operation* → Analyse. Show: low risk, the gauge and threshold, the monitor order, no review, cost per request. Click 👍.
2. **Review case.** Sample *Heat dissipation* (critical). Show: critical band, HDF first, cooling check, part and window from the tools, **"Review required"** with the reasons (critical risk, P1 supervisor approval), the agent trace. Point out the style is revealed only after the vote.
3. **Out of scope.** Sample *Out of range* (air temperature 365 K, physically impossible for this plant) → refused before any model call, 0 tokens.
4. (If time) A case it gets wrong: tool wear 225 min, type L, normal temperatures (our case `c17`): low risk, although the dataset says it failed. "This is our main known error: tool-wear failures happen at a random point between 200 and 240 minutes, and B2's simple wear rule catches them."

**4:15 · Monitoring (Beatriz).** Open the Monitoring tab → Refresh. "Quality over time: share of 👎 and of cases sent to review. Drift: PSI on nine features against 300 training inputs. The template rule gave false alarms in up to 47% of normal windows; we calibrated it on validation and it now gives 0–0.5%. In the drift demo, a hotter workshop and more worn tools trigger the alert on air temperature, process temperature and the model's own risk. Operations: tokens, cost, latency, degraded share and the daily quota."

**5:00 · Evaluation (Ana).** "On the test split MaintAI costs €52,184 per 1,000 processes against €90,250 for B2: 42% cheaper, with a bootstrap interval well above zero, and still cheaper in all 36 cells of the sensitivity grid. On our 41 end-to-end cases: 39 correct, with agent-v1 and again with the deployed agent-v2; both errors are tool-wear failures that component A rated low risk. Zero ungrounded orders, every rule-required review sent, every out-of-scope input refused before the model. Text quality is the weak point: the judge passed 79.4% of agent-v2's orders (67.6% with agent-v1), just below our 80% target, and its agreement with our own labels is low: kappa 0.49 on agent-v1 and 0.20 on agent-v2, whose orders our labels pass 85% of the time. The judge is too strict on rounding and too lenient on vague review orders, so quality is judged on our labels, not by the judge."

**5:30 · Decision and RL (Manuela).** "Following the criteria we fixed before training: **go with conditions**. Every order approved by a person, quality judged on our own labels, and a shadow pilot on real plant data first; about 36 to 40 reviews a day. For the bonus, a Thompson-sampling bandit picks the writing style from the 👍/👎 in the app, never the decision. With 28 real ratings from the six of us, it first moved to 'cost', up to 88%, then to 'root cause', 74% at the end. So the loop learns from real logs; by our pre-registered rule that is only a tentative preference, not proof that one style is better."

## Likely questions and short answers

| Question | Answer (who) |
|---|---|
| Why is this two connected components and not two demos? | Component A's `RiskAssessment` (probability, band, modes, flags) is the agent's input; the agent cannot run without it, and the review rules use both. One request, one flow, one log line. (Jacobo) |
| Why Gradient Boosting and not a neural network? | Tabular data with 10,000 rows; GB had the best validation cost and calibration, needs no GPU and fits in Render's 512 MB. (Ignacio) |
| How did you choose the threshold? Isn't 0.19 low? | It minimises expected cost on validation with recall ≥ 0.80. The simple break-even is 9.4%; 0.19 is higher because reviews and the full cost model are included. (Ignacio) |
| Did you tune anything on the test split? | No. Model, calibration, threshold and criteria were frozen before; the test split was scored once. Agent-v2 was re-evaluated only on `eval/cases.csv`, without scoring component A on the test split again. (Ana) |
| Your quality criterion failed. Why should anyone trust the text? | We don't ask them to: every order is approved by a person, the decision fields are checked in code, and the text cannot change the action or the review. That is exactly the pre-registered outcome for criterion 5. (Manuela) |
| Why is the judge's kappa low? | Agent-v1: 0.49 on 30 labels; agent-v2: 0.20 on 34 labels (76.5% agreement), all from one labeller. With 29 of 34 human passes, a few disagreements weigh a lot: the judge failed 3 orders for a probability rounded to two decimals and passed 3 review orders that ignore the main failure mode or leave the review out of the steps. We report it and do not use the judge in monitoring. (Ana) |
| What does the drift threshold mean? | Alert when PSI > 0.25 and more than five times the PSI expected by chance for that window size; calibrated on validation windows for about 1% false alarms. (Beatriz) |
| What happens if Gemini is down or the quota runs out? | Degraded mode: the rule template writes the order, the reason is logged, and those records never train the bandit. (Jacobo) |
| How much does it cost to run? | About €0.0013 per request in AI and about €40 a month at 1,000 requests a day; the human reviews cost more than the AI. (Marta) |
| Where do the € savings come from? Are they real? | A cost model with assumed costs (€300, €4,000, 80% effectiveness), tested from 5× to 50× and 0.5 to 1.0. They are model outputs, which is why the decision requires a pilot. (Marta) |
| How many cases go to a person? | 3.6% from component A's rules, up to 4.0% with the agent's P1 and window rules: 36–40 a day at 1,000 processes. (Manuela) |
| What could the bandit's reward reward by accident? | Confident or familiar text over correct text. It only controls the style; quality and safety are judged separately. Ratings from the team are a bias we report. (Manuela) |
| Which part of the RL is simulated? | The prior comparison and regret curves. The real part is the campaign on the deployed agent-v2: 28 eligible ratings from the six team members (target 30, reduced from 150 before it started for lack of time). It shows the policy updating from real feedback, not that one style is better. (Manuela) |
| So is `root_cause` the best style? | Not proven. P(best) is 0.74, which our pre-registered rule calls tentative (0.70–0.90). It rests on 7 ratings, all positive, and its interval (0.63–1.00) overlaps `cost`'s (0.64–0.95). A clear preference needed P(best) ≥ 0.90 with 30 ratings of one style. (Manuela) |
| How do you know the loop really closed? | Each request logs the style and the selection probabilities. They follow the posterior after each counted rating (`policy_history.csv`, 31 updates): `cost` went from 34% to 88% and back to 25% after 3 👎, while `root_cause` rose to 74%. (Manuela) |
| `cost` has 17 👍 of 20; why does it get only 25%? | P(best) compares the styles: `root_cause` is 7 of 7, so its posterior mean is higher (0.89 vs 0.82), and Thompson sampling serves each style in proportion to its chance of being best. (Manuela) |
| Why 28 and not 30 ratings? | 29 orders were rated in the campaign, and one of them had fallen back to the template: by the rules, degraded orders never count. Most unrated requests are readings entered again after a typing error. Nothing was added afterwards: only ratings given in the app count. (Manuela) |
| Who gave the ratings? Could they be biased? | The six of us, each on our own sheet, in the app. We know the system and are not technicians, and `root_cause` was served mostly in the later sessions, so style and rater overlap. We report it as a limitation. (Manuela) |
| Why is there a drift alert on `p_fail` in Monitoring right now? | Because the live traffic is our feedback campaign, which over-represents risky readings on purpose (40% not low, against about 3% failures in the data). The inputs really are different from normal production, so the alert is right to fire; it is the same rule that stays quiet on the normal drift-demo inputs. (Beatriz) |
| How fast is it live on Render? | During the campaign, 35 live requests: p50 2.3 s, p95 9.9 s (target 15 s), €0.0013 per request, no quota errors. (Beatriz) |
| Personal data? | None: six machine values in, outputs and a random session tag in the logs; participants are numbered, never named. (Beatriz) |
| How can I run it myself? | `cp .env.example .env`, your `GEMINI_API_KEY`, `LLM_CACHE=off`, `uv run python app.py`. `check.py` passes. (Jacobo) |
| Memory and CPU on Render? | Render's free plan shows no metrics; we measured about 210 MB locally with stub components and estimate about 315 MB with the Gemini client, and we checked Render's Events and Logs for out-of-memory failures. (Beatriz) |

## Checklist for the day

- [ ] App opened 5 minutes before; one request made so it is warm (it is real traffic: do not rate it).
- [ ] Monitoring refreshed once before starting.
- [ ] Backup video on a laptop, not only online.
- [ ] Do not push to `main` on the day: a deploy takes up to 15 minutes.
