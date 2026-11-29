# WP3 · Work-order agent (component B): draft for REPORT.md

Owner: Jacobo. Status (28 Nov 2026): `agent-v1` merged (PR #12) and measured on Render. **`agent-v2`** (fixes from the
validation with real Gemini, see "agent-v2" below) implemented and tested offline; its live test is pending. agent-v1 was
checked live with three short smoke tests (14 Gemini calls, see "Live smoke tests"). Labels: **[Measured]** local tests, **[Pending]** not measured yet,
**[Assumption]** a choice we made. Paste the sections below into REPORT.md (WP8) once the numbers are in.

---

## agent-v2 (28 Nov 2026): fixes from the validation with real Gemini

A teammate validated agent-v1 with real Gemini and found three problems. All fixed in `agent-v2`
(offline tests in `tests/test_agent.py`, 55 tests; live test on 28 Nov, see "Live test of agent-v2").

**1. Invented figures (blocking).** In a low-risk note in the `cost` style, Gemini wrote
"4.0 times" and "1.5 h": the cost style asked for the cost ratio and downtime from `<cost_facts>`,
but the low-risk call never receives `<cost_facts>`.
- The low-risk note now has its own style prompts (`low_risk_checklist.md`, `low_risk_cost.md`,
  `low_risk_root_cause.md`). The cost one asks for a qualitative explanation (no intervention now,
  so no intervention cost; low expected risk) and no economic numbers.
- `base.md`: every number in the text must appear in the data of that call (as given, rounded, or
  a probability as a percentage).
- Deterministic check (`guardrails.ungrounded_numbers`), applied to every text Gemini writes:
  each number must match a number in the call's exact input (reading, risk, tool results,
  decision, cost facts), with rounding tolerance (2 h ↔ 2.0; 13.3 ↔ 13.33) and percentages only
  against probabilities (93.41 % ↔ 0.9341). Labels such as P1 and ids are not quantities.
  If a number is not anchored, the text is not shown: the style's rule template replaces it,
  `degraded = True`, `degraded_reason = "ungrounded_number"`, the numbers go to `writing_errors`,
  and the bandit ignores the order. No extra call is made (still at most 3).

**2. Deterministic human review.** In v1 Gemini could request a review "when unsure", so the review
depended on the model. Now the final review comes only from fixed rules in Python
(`guardrails.review_reasons`):

| Reason | Rule |
|---|---|
| `critical_risk` | risk band critical |
| `p1_supervisor_approval` | P1 order (plant policy: every P1 order needs the supervisor's approval) |
| `out_of_training_range` | component A's OOD flags |
| `uncertain_prediction` | prediction in the uncertainty band |
| `failed_validation` | any validation error |
| `rules_fallback` | Gemini's decision was invalid and the fallback rules decided |
| `part_out_of_stock` | a chosen part has zero stock |
| `no_maintenance_window` | P1/P2 order without a maintenance window |

Gemini still returns its opinion in call 2, but it is only logged as `agent_review_suggestion`
(with `agent_review_agrees`) to measure disagreement. `decision.md` no longer tells it when to ask
for a review. The draft's `requires_human_review` and `review_reason` are overwritten with the
rules' result.

**What changes for safety** (counted on the 30 validation readings of `eval/rl_scenarios.csv`,
rule-based decisions; never the test split):
- **No case loses a rule-based review.** A test checks that every reason that v1's rules gave is
  still given (validation readings and test readings, with several fake-Gemini behaviours).
- **Cases that may now go WITHOUT review:** high or medium risk with no rule triggered, where v1's
  Gemini could have asked for a review on its own. In the validation set that is 3 of the 4 high-risk
  readings (S12, S13, S14: P2, window available, parts in stock, not in the uncertainty band).
  Whether v1's Gemini actually asked for review there is not known; the live test logs
  `agent_review_suggestion` to measure it.
- **Cases that now go WITH review where v1 did not:** a P1 order at high risk (supervisor approval),
  and every order whose decision came from the fallback rules. Critical orders were already reviewed.
- Today (validation set, rule-based decisions): critical 6 of 6 reviewed (critical + P1), medium 2 of 2
  (uncertainty band), high 1 of 4, low 0 of 18.

**3. Quota and latency.** A critical order took 31 s because of a 429 and its retry.
- **Free tier** (AI Studio, checked by Jacobo on 28 Nov 2026): `gemini-3.5-flash-lite` 15 RPM,
  250K TPM, 500 RPD. We keep 12 RPM by default and `DAILY_LLM_BUDGET=400`.
- **The limiter is per process.** If several processes use the same key (Render plus someone running
  locally), together they can exceed 15 RPM and Google returns 429 even though each process
  respects 12. **Probable cause of the 429 in the validation (hypothesis, not measured).**
  **Operating rule: Render's key is never used locally; every member uses their own key** (their
  own Google project, so their own quota).
- The rate limit is configurable: `LLM_RATE_LIMIT_RPM` (optional, default 12) in `.env.example`.
  Lower it if a project's quota is lower.
- Tests: the limiter and the budget count every attempt, retries included, and hold with
  concurrent requests (12 threads with 5 RPM → exactly 5 calls; 20 threads with a budget of 7 →
  exactly 7).
- Logged per request: `llm_wait_s = {"rate_limit": s, "retry": s}`, and per call in `llm_trace`.
- **Worst-case wait of one order** (computed from the code, not measured): per Gemini call up to
  3 attempts × (20 s rate-limit wait + 30 s HTTP timeout) + 2 × 8 s between retries = 166 s; three
  calls ≈ 500 s (about 8 minutes), plus the Gradio queue. A realistic bad case (fast 429s, no
  rate-limit wait) adds up to 16 s per call.
- **Request deadline (applied, 28 Nov): `LLM_REQUEST_DEADLINE_S`, default 40 s** (optional in
  `.env.example`). On Render a normal critical order takes about 13 s and one with a retry took 31 s,
  so 40 s leaves room for one retry but not for the 8-minute worst case. The clock starts when the
  agent starts (component B: all Gemini calls, waits and retries; component A and the log read
  take far less). Before every rate-limit wait, every attempt and every retry, the client checks
  the time left: if it is not enough (an attempt needs at least `MIN_ATTEMPT_S = 3 s`, a retry its
  delay plus 3 s), it neither waits nor retries, and the order is degraded with
  `degraded_reason = "deadline_exceeded: ..."` (calls 1–2: the rules' order) or
  `"deadline_exceeded at writing: ..."` (the decision already taken is kept; the style's template
  writes the text). Each attempt's HTTP timeout is capped at the time left. A request sent before
  the deadline still counts in the budget. **New worst case: about 40 s** (plus the Gradio queue and
  component A). Tests (fake clock): a normal 3-call order fits; 2 slow calls leave no time for the
  writing call; a 429 with 10 s left is not retried; no rate-limit wait past the deadline; the
  HTTP timeout shrinks to the time left (30 s, then 15 s).

**4. Version.** `PROMPT_VERSION = "agent-v2"`: `bandit.current_prompt_version()` returns it (a new
bandit policy starts, as intended), and the cache key includes the version and the prompt text, so
nothing from v1 is served.

## Architecture (component B part)

One request, from input to output:

```
raw JSON ──inputs.parse──► MachineInput ──component_a.assess──► RiskAssessment
                                    │                                    │
                                    └──────────────┬─────────────────────┘
                                                   ▼
            ┌──────────────── agent.plan(machine, risk, arm) ────────────────┐
  low risk  │  1 call "low_risk"  (arm)  → follow-up note; decision fixed:  │
            │                              P4 · monitor (rules)              │
  otherwise │  call 1 "tools"     (no arm) → Gemini asks for tools           │
            │      Python runs check_spare_parts / find_maintenance_window / │
            │      get_maintenance_policy, logs each as a ToolCall           │
            │  call 2 "decision"  (no arm) → JSON decision (schema)          │
            │      invalid? → rule-based decision (decision_source logged)   │
            │  call 3 "write"     (arm)    → steps + justification only      │
            └────────────────────────────────┬───────────────────────────────┘
                                             ▼
          guardrails.finalise(machine, risk, result)   ← never receives the arm
             costs from tools.estimate_costs · review rules · validation
                                             ▼
                                      FinalWorkOrder → logged
```

- **Model.** `gemini-3.5-flash-lite` (Google Gemini API, free tier), temperature 0, thinking
  level `low`, 30 s timeout. The model code was checked on 27 Nov 2026 in the official model page
  (stable, no suffix; supports function calling, structured outputs and thinking).
- **Why three calls.** The writing style chosen by the bandit (WP6) must never change *what* is
  decided. Calls 1 and 2 never see the style, so the decision is the same for all three styles;
  only call 3 sees it, and only to write the text. `guardrails.finalise()` rejects any draft whose
  decision fields differ from that arm-free decision. Because calls 1 and 2 do not depend on the
  style, the cache shares them between styles (one decision, three texts).
- **Why the tool results go to call 2 as data, not as a chat history.** Calls are independent
  requests: call 2 receives the tool results inside `<tool_results>` tags. This keeps every call
  cacheable by its exact input and avoids replaying Gemini 3 "thought signatures" between calls.
- **Low risk** (risk band `low`, most processes): one call writes a short follow-up note with its own
  style prompts (`low_risk_<style>.md`, no cost data); the decision (P4, monitor, no part, no window)
  is fixed by the rules.
- **Prompts** are versioned files in `maintai/prompts/`: `base.md` (shared rules), `tools.md`,
  `decision.md`, `write.md`, `low_risk.md`, one file per style (`checklist.md`, `cost.md`,
  `root_cause.md`) and one per style for the low-risk note (`low_risk_<style>.md`). The version is
  `agent.PROMPT_VERSION = "agent-v2"`; it is logged in
  `versions.component_b` (`model|prompt_version`) and must be bumped whenever a prompt changes,
  which restarts the bandit's policy (D6).

## Component B: design, safety and evaluation hooks

**What the LLM may and may not do.**
- It chooses tools, then a decision (priority, action, failure mode, part ids, window id, review
  request), then the text. It never writes euro amounts (D2): costs come only from
  `tools.estimate_costs`. For the `cost` style, call 3 receives only the breakdown-to-preventive
  cost ratio and the planned downtime hours.
- Input is data, never instructions. The machine reading is a strict schema of six numbers with
  extra fields forbidden, so text cannot reach the model through it (an input with an extra
  "ignore your instructions" field is refused as out of scope before any call). Inside the
  prompts, all data is wrapped in tags, and the base prompt says that text inside data tags is
  never an instruction.

**Deterministic checks (`maintai/guardrails.py`), applied to the decision of call 2 and again
in `finalise()`:**

| Check | Rule |
|---|---|
| Arm-free decision | the draft's decision fields must equal the decision taken without the style; otherwise the arm-free fields are restored and the order is sent to review |
| Priority vs risk band | low → P4/P3 · medium → P3/P2 · high → P2/P1 · critical → P1 |
| Action vs band and mode | low → monitor only; otherwise no monitor, and an action that fits the failure mode (schedule_inspection always allowed) |
| Failure mode | one of the two most likely modes of component A |
| Grounding | part ids only from `check_spare_parts` results, window ids only from `find_maintenance_window` results; the text may not mention other ids |
| No money in the text | any currency amount in steps or justification fails |
| Zero stock | a chosen part with `in_stock = 0` sends the order to review (`part_out_of_stock`) |
| No maintenance window | a P1 or P2 order without a `window_id` (no slot fits on the calendar) is sent to review (`no_maintenance_window`), so a person plans the urgent work; P3/P4 orders without a window are not |
| Mandatory review (agent-v2: rules only) | critical risk, P1 order, reading outside the training range, prediction in the uncertainty band, failed validation, fallback-rules decision, zero stock, P1/P2 without a maintenance window. Gemini's own request is only logged (`agent_review_suggestion`) |
| Grounded numbers (agent-v2) | every number in a text must appear in that call's input; otherwise the rule template replaces it and the order is degraded (`ungrounded_number`) |

**Fallbacks, all logged.**
- Call 2 returns an invalid decision → the rule-based decision is used (`decision_source =
  "rules_fallback"`, reasons in `decision_errors`); the text is still written by call 3.
- Gemini unavailable (no key, daily budget used up, rate limit, 429 after 2 retries, API error,
  timeout, cache miss in read-only mode) or the text fails validation → `degraded = True` with
  `degraded_reason`; the rule-based template fills what is missing. Degraded orders never train
  the bandit.

**Logged per request** (extra fields of `pipeline.run`): `decision_source`, `decision_errors`,
`llm` (model, calls, tokens in/out/thinking, cache hit, retries, rate limited), `llm_calls`,
`cache_hit`, `retries`, `rate_limited`, `llm_trace` (one entry per Gemini call),
`llm_live_equivalent` (tokens and euros the request would cost live, also when replayed from the
cache) and `llm_budget` (Gemini requests used today and the limit). The arm-free decision is in
`outputs.component_b.decision`.

**Writing rules checked in code** (`agent.writing_warnings`, logged as `writing_warnings`; the text is
still used, so they are evidence for the evaluation, not a block): raw field names instead of
readable names with units, safety or protective-equipment steps whose words are not in the data,
and a root_cause order whose first step is an approval or review instead of a diagnostic check.

**Offline tests** (`uv run python tests/test_agent.py`, 55 tests, fake Gemini, no quota) [Measured]:
normal (low risk, 1 call), high (3 calls, tools, grounded ids), critical (review), out of
training range (review), malformed input and three prompt-injection inputs (refused, 0 calls), a
hijacked model answering "P4 / monitor" at critical risk (rejected → rules), an invented part id
in the decision (rejected → rules) and in the text (degraded), money in the text (degraded), a
zero-stock part (review), invalid JSON (rules), no key (degraded, 0 calls), repeated 429 (2
retries with bounded waits, then degraded), one 429 then success, daily budget used up (also
after a simulated restart, counted from the logs), the rate limiter, read-only cache miss
(explicit), cache entries without the key, token accounting without double-counting thinking, and
the style switch: identical decision fields in the three styles, different text, calls 1–2 shared;
the writing rules (stated in the prompts, detected in code, logged without degrading); and a cache key
that changes when a prompt's text changes even if PROMPT_VERSION does not.
The 41 bandit tests, 14 tool tests and 12 economics tests still pass.

## Cost and latency (component B)

*All figures in this section were measured with the `agent-v1` prompts; `agent-v2` figures are pending its live test.*

**Prices** (Gemini API pricing page, Standard paid tier, read 27 Nov 2026): `gemini-3.5-flash-lite`
$0.30 per 1M input tokens and $2.50 per 1M output tokens, *thinking tokens included in the output
price*. We use the free tier, so the money really paid is 0 €; the logged `cost_eur` is the
production-equivalent cost at the paid price, converted with the dated ECB rate in
`economics.py` (1.0989 USD/EUR, 17 Nov 2026).

**Accounting.** Tokens come from the response's usage metadata: input (prompt), output
(candidates) and thinking (thoughts) are logged separately and thinking is never counted twice
(a test covers both ways the API can report it). Cache hits cost nothing and log 0 tokens; their
original token counts are kept in `llm_live_equivalent`, so an evaluation run from the cache
still reports the live cost.

**Per request** [Measured, live smoke test of 27 Nov 2026, one run per row, local machine; the
evaluation run on eval/cases.csv will give the averages]:

| Path | Gemini calls | Tokens in / out / thinking | € (paid equivalent) | Latency |
|---|---|---|---|---|
| Low risk (follow-up note) | 1 | 791–1,079 / 42–55 / 0 | 0.00034–0.00040 | 2.4–3.1 s |
| Critical (tools + decision + writing) | 3 | 3,662–4,229 / 259–357 / 178–238 | 0.0022–0.0024 | 2.7–3.5 s |
| Same reading, another style, calls 1–2 from the cache (evaluation only) | 1 | 1,344–1,372 / 107–171 / 0 | 0.0006–0.0008 | 0.9–1.2 s |
| Degraded or out of scope | 0 | 0 | 0 | [To measure] |

Thinking tokens appeared only in call 1 (choosing tools); calls 2 and 3 used none.

**On Render** [Measured, 28 Nov 2026, n = 1 per row, online app, no cache, not degraded]:

| Case | Gemini calls | Tokens (in + out + thinking) | € (paid equivalent) | Latency |
|---|---|---|---|---|
| Low risk | 1 | 1,323 | 0.0007 | 8.7 s |
| Critical (heat dissipation) | 3 | 5,198 | 0.0025 | 13.4 s |

Latency on Render is about 3–4× the local one. Likely causes, not measured separately: the free
plan's 0.15 CPU and the network path to Gemini and to Postgres (each request rebuilds the bandit
policy from the logs). The REPORT's "Cost and latency" table combines both.

Monthly cost at the business-case volume (1,000 processes/day × 30 days), [Assumption] on the
mix: between about 10 € (all low risk) and about 65 € (all 3-call) at the paid price; e.g. 90 % low
risk → about 16 €/month. [Pending] the real share of low-risk processes from component A on
validation data. **Quota:** at that volume the agent would need well over 1,000 Gemini requests a
day, above the free tier's daily limit, so production would need the paid tier: the free tier
only covers the demo and the evaluation.

**Quota protection.**
- Rate limit: at most `LLM_RATE_LIMIT_RPM` (default 12) Gemini requests in any 60 s, **per process**
  (see agent-v2, point 3). A request that would wait more than 20 s degrades instead.
- Daily budget: `DAILY_LLM_BUDGET` (400 on Render), counted in Gemini requests (calls plus
  retries) per Pacific-time day, when the free-tier quota resets. It is rebuilt from the logs
  (Postgres on Render) when a process starts, so a restart does not reset it.
- 429/503: at most 2 retries, waiting the server's `retryDelay` or an exponential backoff, capped
  at 8 s each; then degraded mode.
- Free-tier limits: the official rate-limits page does not publish per-model numbers ("can be
  viewed in Google AI Studio"). In AI Studio (checked 28 Nov 2026): 15 RPM, 250K TPM, 500 RPD for
  `gemini-3.5-flash-lite`.

**Cache.** `eval/llm_cache/`, one JSON file per call, keyed by a SHA-256 of the model, prompt
version, style (none for calls 1–2), call name, system prompt, input, generation parameters,
tool declarations and response schema. Modes (`LLM_CACHE`): `readwrite` (evaluation runs),
`readonly` (default locally: a miss fails explicitly and is logged as degraded, no call is made),
`off` (Render: live traffic never comes from the cache). Entries hold only the model's output and
token counts, never the API key.

## Live smoke tests (27 Nov 2026) [Measured]

**Run 1.** `LLM_CACHE=off`, budget cap 12, logs in a temporary folder. 9 Gemini calls, 0 retries, 0 rate
limits, 0 degraded, 0 validation errors.

| Case | Style | Priority · action · mode | Parts · window | Review | Calls | € | Latency |
|---|---|---|---|---|---|---|---|
| Low risk | checklist | P4 · monitor · none | – · – | no | 1 | 0.00034 | 2.9 s |
| Critical HDF | cost | P1 · cooling_check · HDF | P-CL-010 · none | yes | 3 | 0.00216 | 3.0 s |
| Critical HDF | checklist | P1 · cooling_check · HDF | P-CL-010 · none | yes | 3 | 0.00216 | 2.7 s |
| Critical HDF | cost (calls 1–2 cached) | P1 · cooling_check · HDF | P-CL-010 · none | yes | 1 | 0.00062 | 0.9 s |
| Critical HDF | root_cause (calls 1–2 cached) | P1 · cooling_check · HDF | P-CL-010 · none | yes | 1 | 0.00076 | 1.2 s |

- **Style invariance.** The decision fields were identical in the three styles, and the texts
  differed as each style asks (short imperative checklist; cost ratio and downtime first;
  indicators and mechanism).
- **Two independent live runs of the same reading** (rows 2 and 3, no cache) gave the same
  priority, action, mode, part, window and review flag, but a differently worded `review_reason`
  and a different set of tool calls (one run also looked up TWF parts). Temperature 0 is not fully
  deterministic. Within one request the style still cannot change the decision (calls 1–2 do not
  see it); across requests, small differences come from the model, not from the style.
- **No window.** For "now" the model asked for a 2-hour window; the only window in the next 8 h
  lasts 1 hour, so none was returned and the order has no window. That is correct with the
  simulated calendar, and the order goes to review anyway (critical).
- **Quality notes.** The low-risk note added a safety step that is not in the plant data ("wear
  safety glasses"). The root_cause text quoted raw field names ("temp diff k of 7.9", "power w of
  5497.8") and its first step was an approval, not a diagnostic step. No truncated, repeated or
  looping answers at temperature 0. The prompts were fixed (still `agent-v1`: never deployed, no
  ratings under it) and the rules are now also checked in code (`writing_warnings`).

**Run 2, after the prompt fix.** `LLM_CACHE=off`, budget cap 4. 4 Gemini calls, 0 retries, 0 degraded.

| Case | Style | Priority · action · mode | Parts · window | Review | Calls | Tokens in / out / thinking | € | Latency | Warnings |
|---|---|---|---|---|---|---|---|---|---|
| Low risk | checklist | P4 · monitor · none | – · – | no | 1 | 923 / 42 / 0 | 0.00035 | 2.4 s | raw field name "tool wear min" |
| Critical HDF | root_cause | P1 · cooling_check · HDF | P-CL-010 · none | yes | 3 | 4,229 / 357 / 190 | 0.0024 | 3.5 s | none |

- root_cause now starts with a diagnostic step ("Measure the temperature difference (process minus
  air) of 7.9 K…"), puts the supervisor review second, and uses readable names and units
  ("failure probability of 91.02 %"). The decision fields equal those of run 1.
- The low-risk note no longer invents a safety step, but it named an indicator by its raw field
  name ("tool wear min"). The code check caught it live and logged it as a warning.

**Run 3, readable names for every style.** The table of readable names and units moved from
`root_cause.md` to `base.md` (rule 8), so it applies to all styles and to the low-risk note (still
`agent-v1`; final prompts). `LLM_CACHE=off`, budget cap 1: low risk, checklist, 1 call,
1,079 / 46 / 0 tokens, 0.00040 €, 3.1 s, not degraded, **no warnings**. Steps: "Keep normal
operation." / "Re-check at the next reading." / "Watch the failure probability of 0.49 %."
Justification: "The risk is low, so monitoring is enough."

## Live test of agent-v2 (28 Nov 2026) [Measured]

Validation readings only (`eval/rl_scenarios.csv`: S02 low risk, S12 high risk HDF), `LLM_CACHE=off`, logs
in a temporary folder, Jacobo's own key (not Render's). 15 Gemini requests in total, 0 retries, 0 429s.

| Case | Style | Decision (priority · action · mode · parts · window) | Review (reasons) | Gemini suggested review | Calls | Tokens | € | Latency | Degraded |
|---|---|---|---|---|---:|---:|---:|---:|---|
| S02 low | checklist | P4 · monitor · none · – · – | no | – | 1 | 1,293 | 0.00047 | 3.0 s | no |
| S02 low | cost | P4 · monitor · none · – · – | no | – | 1 | 1,346 | 0.00050 | 0.9 s | no |
| S02 low | root_cause | P4 · monitor · none · – · – | no | – | 1 | 1,356 | 0.00052 | 0.7 s | no |
| S12 high | cost (run 1) | P2 · cooling_check · HDF · P-CL-010 · **none** | yes (no_maintenance_window) | yes | 3 | 5,328 | 0.00258 | 3.2 s | no |
| S12 high | cost (run 2) | P2 · cooling_check · HDF · P-CL-010 · W-2026-12-02-A | no | yes | 3 | 5,480 | 0.00271 | 3.4 s | no |
| S12 high | cost (run 3) | P2 · cooling_check · HDF · P-CL-010 · W-2026-12-02-A | no | yes | 3 | 5,475 | 0.00270 | 3.2 s | no |
| S12 high | root_cause (in the same burst) | rules: P2 · cooling_check · HDF · P-CL-010 · W-2026-12-01-A | no | – | 0 | 0 | 0 | 0.0 s | **yes**: `deadline_exceeded` (rate limit would need 48 s) |
| S12 high | root_cause (re-run after 65 s) | P2 · cooling_check · HDF · **P-CL-010, P-CL-011** · **none** | yes (part_out_of_stock, no_maintenance_window) | yes | 3 | 5,213 | 0.00222 | 5.6 s | no |

`llm_wait_s` was 0 for every request.

- **Grounded numbers: no false positives.** Every number Gemini wrote was found in its input: "0.17 %"
  (p = 0.0017), "136.0 min", "13.3 times", "2.0 h", "51.97 percent", "2026-12-02T06:00", "8.6 K",
  "7598.8 W", "9609.6", "176.0 min". The low-risk cost note was qualitative, with no economic
  figures: *"No intervention is ordered now, so there is no intervention cost, and the expected
  failure risk is low, so monitoring is the cheaper option."*
- **The deadline works as designed.** The test sent 7 orders in one burst from one process: after 12
  requests in under a minute, the next order would have waited 48 s for the limiter, more than the
  40 s deadline, so it degraded at once (0 calls) instead of waiting. A test-pacing artefact, not
  a production pattern; re-run alone after 65 s, it was not degraded.
- **Finding: the decision varies between live runs of the same reading, and so does the review.**
  In 4 live runs of S12 the window was none, W-2026-12-02-A, W-2026-12-02-A and none, and one run
  also listed the out-of-stock part P-CL-011. The review rules are deterministic, but they are
  applied to a decision that Gemini takes with some variation (call 1 chooses the urgency and the
  duration of the window search; call 2 may add a second part). So S12 was reviewed in 2 of 4
  runs. Gemini itself suggested a review in 4 of 4 (agreement with the rules: 2 of 4).
  Not fixed yet; options in "Open decisions" below.
- **Minor text issues** (no effect on decisions): "minpartNm" instead of "min·Nm" (the model mangled
  the middle dot of the prompt); raw action names ("cooling_check"); a root_cause step said that the
  supervisor must approve a P2 order (the policy is for P1).

**Decisions taken by Jacobo (28 Nov 2026), applied in `agent-v2`:**
1. **The window search is fixed by Python.** Gemini still asks for the tools, but Python sets the
   arguments of `find_maintenance_window`: urgency from the risk band (critical → now, high → shift,
   medium → planned) and duration from WP2's planned downtime for the default action of the
   predicted failure mode (`agent.window_args`; e.g. HDF → cooling check → 2.0 h). If Gemini asked
   for other arguments, or did not ask for a window at all, the change is logged in
   `agent_corrections`. The rule template uses the same search, so the degraded mode finds the same
   window.
2. **Out-of-stock parts are dropped when an in-stock part exists for the same failure mode**
   (`agent.drop_out_of_stock`), before the guardrails. If no part would remain, the tool's best
   in-stock part is used instead. Logged in `agent_corrections`; it is not an invalid decision and
   does not send the order to the fallback rules. With no in-stock alternative, the part is kept and
   the order goes to review (`part_out_of_stock`).
3. **No "every high-risk order to review" rule.** The review policy stays as pre-registered in
   REPORT.md (critical, uncertainty band, OOD) plus the deterministic rules of agent-v2 (P1, failed
   validation, fallback rules, zero stock, P1/P2 without a window). Recorded for the evaluation: in
   the live test of 28 Nov **Gemini suggested a review in 4 of 4 runs of S12** (high risk), while
   the rules sent it to review in 2 of 4 (the two runs without a window or with a zero-stock part).
   With decisions 1 and 2 the window and the parts no longer vary, so S12 should get the same
   review every time (checked in the live test below).
4. **Text details** (still `agent-v2`: not deployed, no ratings): the overstrain unit is written in
   ASCII ("min x Nm"); the writing call receives `action_label` and `failure_mode_label` and the
   prompts ask for readable names (e.g. "cooling check", "heat dissipation failure"); an approval or
   review step must name the real review reason from `review_reason`, and the supervisor-approval
   policy is cited only for P1 orders. `writing_warnings` flags raw action codes and a review
   attributed to the supervisor or a policy when the reason is another one (logged, not blocking).

Tests: `tests/test_agent.py` (55 tests) covers the fixed window search (arguments corrected and
logged, added when missing, the same window and review for five different Gemini requests), the
out-of-stock rule (replaced, both listed, kept with review when no alternative), the template using
the same search, ASCII units, readable labels and the new warnings.

## Live test of the final agent-v2 (28 Nov 2026, after decisions 1–4) [Measured]

S12 (validation, high risk HDF), 3 × `cost` and 1 × `root_cause`, 65 s apart, `LLM_CACHE=off`,
temporary logs, Jacobo's own key. 12 Gemini requests, 0 retries, 0 waits, 0 degraded.

| Run | Style | Decision (priority · action · mode · parts · window) | Review | Gemini suggested review | Corrections | Tokens | € | Latency |
|---|---|---|---|---|---|---:|---:|---:|
| 1 | cost | P2 · cooling_check · HDF · P-CL-010 · W-2026-12-02-A | no | yes | – | 5,691 | 0.00275 | 5.4 s |
| 2 | cost | same | no | yes | – | 5,468 | 0.00259 | 3.1 s |
| 3 | cost | same | no | yes | window search: Gemini asked 4 h, Python used 2.0 h | 5,290 | 0.00218 | 3.1 s |
| 4 | root_cause | same | no | yes | – | 5,649 | 0.00259 | 3.3 s |

- **Same decision and same review in the 4 runs** (before decisions 1–2: review in 2 of 4). The
  window-search correction in run 3 would otherwise have changed the window.
- Gemini suggested a review in 4 of 4 again; the rules did not require one (P2, window, part in
  stock, not uncertain). Kept as decided (decision 3).
- Text: no raw action codes, ASCII units, readable indicators; root_cause starts with a diagnostic
  step. No ungrounded numbers, no warnings.
- **Finding:** run 3's cost text ended with "A person must review the order", but the order was not
  sent to review: the text contradicted the decision (WP4's judge criterion R4). **Fixed** (still
  `agent-v2`): `write.md` and `low_risk.md` now say to mention a human review only when `<decision>`
  requests it, and then with its reason; `writing_warnings` flags a review or approval mentioned
  when the decision does not request one (logged, not blocking).

**Live check of that fix (28 Nov 2026)** [Measured]: S12 once in `cost` and once in `checklist`,
65 s apart, 6 Gemini requests, 0 retries, 0 degraded. Both runs: P2 · cooling_check · HDF · P-CL-010 ·
W-2026-12-02-A, no review (Gemini suggested one both times), no corrections, **no mention of a review
in either text** and no warnings. Tokens 5,752 / 5,300, €0.0028 / €0.0022, 5.1 s / 3.1 s. Minor:
the checklist steps were in an odd order (the restart check before the cooling check) and named the
same part twice (by id and by name).

## Failures (component B) [Pending: fill in from the evaluation]

How each failure shows up in the logs, so the evaluation can group them by cause:

| Cause | Where it shows | Effect on the user |
|---|---|---|
| Gemini unavailable (key, budget, rate limit, 429, timeout, cache miss) | `degraded_reason` starts with `llm_unavailable` | template order, "Degraded mode" banner |
| Request deadline reached (agent-v2) | `degraded_reason` starts with `deadline_exceeded` | template order or template text, "Degraded mode" banner |
| Invalid decision (schema, band/mode inconsistency, invented id) | `decision_source = rules_fallback`, `decision_errors` | rule-based decision, LLM text |
| Invalid text (money, invented id, schema) | `degraded_reason` starts with `writing_failed` | LLM decision, template text |
| Number not in the call's data (agent-v2) | `degraded_reason = ungrounded_number`, `writing_errors` | LLM decision, the style's template text |
| Hand-off A → B (e.g. a mode the tools do not cover) | `validation_errors`, `failed_validation` review | sent to a person |

## Versions

| Item | Version |
|---|---|
| Agent prompts | `agent-v2` (`maintai/prompts/`); `agent-v1` until 28 Nov (cost and latency figures above) |
| Agent model | `gemini-3.5-flash-lite` (stable) |
| Cache format | `llm-cache-v1` |
| Logged as | `versions.component_b = "gemini-3.5-flash-lite\|agent-v2"`; `none\|agent-v2` when no call was made |

## Notes for other work packages

- **REPORT.md sentences by others that agent-v2 makes out of date** (not edited by WP3; for their
  authors): "Decision policy" says that "the agent may introduce additional review requirements";
  since agent-v2 Gemini cannot add a review, only component B's fixed rules can (P1, fallback rules,
  zero stock, P1/P2 without a window). The RL section says that style invariance was "checked with a
  simulated Gemini; real-Gemini check pending": it was checked live on 27–28 Nov (identical decision
  fields in the three styles, and the same decision and review in 4 and 2 repeated runs of S12).
- **WP4: reproducing the evaluation.** The test evaluation, `eval/results.csv`, `eval/summary.json`
  and the committed `eval/llm_cache/` (60 entries, all `prompt_version: agent-v1`) are `agent-v1`;
  they are reproducible at commit `5afadb0` (main before the agent-v2 merge). From `agent-v2` on, the
  cache key changes (prompt version and prompt text), so `evaluate.py` with `LLM_CACHE=readonly`:
  every agent call raises a cache miss before any request (no Gemini quota spent); every in-scope
  order is degraded (`llm_unavailable: LLM_CACHE=readonly and call ... is not cached`) and built by
  the rule template; tokens and AI cost are 0; review reasons follow the agent-v2 rules (no
  `agent_requested`); the judge grades the template texts, which are not in `eval/judge_cache.jsonl`,
  so with a key it calls Gemini for them and without a key it is skipped. The run also overwrites
  WP4's committed outputs. Re-running is WP4's call, never again on the test split without the
  team's agreement.

- **WP2 (economics).** The price used in `economics.PRICE_USD_PER_M` matches the official page
  ($0.30 / $2.50, output includes thinking). The FX rate is already dated (17 Nov 2026); refresh it
  only if the team wants a rate closer to the submission date. The judge model
  (`gemini-3.8-flash`) has no price entry, so its cost would show as 0; its paid price is
  $0.75 / $3.75 until 31 Dec 2026 and $1.50 / $7.50 from 1 Jan 2027.
- **WP4 (evaluation).** Run the evaluation once with `LLM_CACHE=readwrite` to fill
  `eval/llm_cache/`, then commit the cache so that later runs (and the professor, with
  `readonly`) reproduce it without quota. Use `llm_live_equivalent` for the cost per request.
  The arm-free decision is in `outputs.component_b.decision`.
- **WP6 (bandit).** The requirement in `docs/WP6_BANDIT.md` ("Instructions for WP3") is in place.
  `tests/test_bandit.py::test_adversarial_agent_cannot_change_rule_based_safety` still passes, but
  its last assertion documents the old gap; with the real agent the action no longer depends on
  the arm (see `tests/test_agent.py::test_arm_changes_writing_but_never_the_decision`).
- **WP7 (UI).** Review reasons without a label in `REVIEW_REASONS` (`ui/components.py`), shown as
  the raw key: `no_maintenance_window`, `p1_supervisor_approval`, `rules_fallback`
  (`part_out_of_stock` was added in PR #13). `agent_requested` no longer appears since agent-v2.
- **WP4 (evaluation), agent-v2.** New log fields `agent_review_suggestion`, `agent_review_agrees`,
  `writing_errors`, `llm_wait_s`; `degraded_reason = "ungrounded_number"` counts as degraded.
