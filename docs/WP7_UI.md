# WP7 · Interface (MaintAI)

Owner: Manuela. Status at closure (28 Nov 2026): integrated with the real component A (WP1), agent-v2 (WP3), monitoring (WP5) and the bandit (WP6), deployed at https://maintai-238a.onrender.com (commit `2061162`). No new features after this point.

## Design

- **Identity: Aerospace Blue.** Colours: Deep Ocean `#102E4A` for the header and primary actions, Petrol `#007C9E` for accents, Cloud Grey `#F1F5F9` for the background and white cards. Two darker variants are used for text so they meet WCAG AA: Petrol `#006D8C` and Steel `#5F6B7E`. Ice Blue `#A8D8EA` is used only for fills. Semantic colours (low / medium / high / critical, review, stub) are separate from the brand colours.
- **Type and logo.** The font is Inter, with system fallbacks if Google Fonts is unavailable. The logo is original: an "M" drawn as a sensor signal, with the AI-detected point in Ice Blue (`assets/logo.svg`, `assets/favicon.svg`). The icons are custom inline SVGs. The interface has no emoji.
- **Design system.** It lives in `assets/styles.css` as `--mai-*` tokens and reusable `mai-*` classes: cards, KPI tiles, badges, banners, alerts, tables and charts. WP5 can use them in Monitoring.

## Structure

| File | Role |
|---|---|
| `app.py` | Layout and events only. `serve()` is unchanged. The visible form builds the JSON reading, and a hidden text box sends it to the public `/run` endpoint as a single argument (compatible with `check.py`). All other events are `api_visibility="private"`, so `/run` is the only published endpoint. |
| `ui/components.py` | HTML views of a logged record (App tab). Every value goes through `html.escape`, including LLM text and tool results. |
| `ui/charts.py` | Gauge, bars, limit bars, stacked costs, line and column charts, all in SVG/CSS with no dependencies. Each chart has a text alternative for screen readers. |
| `ui/dashboard.py` | Monitoring layout. It only presents what `monitor.summary/quality/drift/alerts` (WP5) return, plus plain counts of the logs. |
| `ui/presets.py`, `ui/theme.py`, `ui/icons.py` | Hand-written sample readings, the Gradio theme built from the tokens, and the icon set. |

## Features

- **App tab: input.** A compact form with units. The ranges are read from `schemas.MachineInput`, so they are not repeated by hand. A dropdown loads six sample readings, marked as hand-written and not plant data.
- **App tab: states.** Empty (no invented results), loading, missing values, out of scope (no model is called), service error, degraded mode, and development build.
- **App tab: results.**
  - Executive summary.
  - Semicircular probability gauge with the decision threshold marked. The text explains that the threshold (chosen on validation with the full cost model) is not the simplified break-even probability from economics.py.
  - Bars for the failure-mode probabilities. Each comes from its own classifier (WP1), so they are independent and need not add up to 100%; the card says so.
  - Physical indicators drawn against the failure rules of the synthetic AI4I 2020 dataset. These are labelled as dataset rules, not universal industrial limits.
  - Work order: priority, procedure, justification, window, parts with stock, policy notes.
  - Financial insight: expected cost without action vs with the order (intervention, residual risk, human review, AI cost). Assumed costs and token-based costs are labelled separately. The figures are computed with the same formula as `economics.outcome_cost`.
  - Agent trace as a timeline.
  - Feedback buttons. The bandit's writing style is revealed only after the vote, so it cannot bias the feedback.
- **Monitoring tab.**
  - KPI tiles, alerts with severity and the rules applied.
  - Charts of requests per period, quality signals, latency, outcome mix and risk bands.
  - PSI per feature against its threshold (real traffic only).
  - An Operations card with WP5's `monitor.operations()` table (cost, tokens, latency p50/p95, degraded share, quota).
  - The Adaptive Intelligence (RL) section, built in WP6 (`ui/rl_dashboard.py`, see `docs/WP6_BANDIT.md`).
  - An empty state for every section when there is not enough data.
  - A "Provisional data" banner that counts the stub records.

## Hardening (2026-11-26)

- **No false zeros in Monitoring.** The KPIs read `monitor.summary()` (WP5) defensively. A metric that is missing, renamed, "-" or not a number is shown as **N/A**, never as 0 or €0.0000. If `summary()` raises, every KPI shows N/A and the page still renders. A real zero (for example €0 cost with stub components) is still shown as 0. A missing latency is a gap in the chart, not a zero.
- **Concurrency.** `demo.queue(max_size=16, default_concurrency_limit=1)`, so `/run` handles 2 requests at a time (Render free: 0.15 CPU, 512 MB; requests mostly wait for Gemini once WP3 is live). Feedback handles 2 and Monitoring refresh 1. Both values can be set through `MAINTAI_RUN_CONCURRENCY` / `MAINTAI_QUEUE_MAX_SIZE`. When the queue is full, Gradio refuses the request instead of piling it up.
- **Feedback limits.** Per session: 3 clicks per order and 60 per session; further clicks show a message (`maintai/feedback_guard.py`, see `docs/WP6_BANDIT.md`).
- **Compatibility checked.**
  - `get_api_info()` lists only `/run`, with the single parameter `raw_input`. `gr.Request` is injected and is not an API input.
  - check.py step 3 (`serve(raw_input)`) passes, and so does step 6 against a local server.
  - Six parallel `gradio_client` calls succeed.
- **Adaptive Intelligence.** A data-label legend (Real logs, Simulated, Assumption, Pending), new KPIs (response rate, reward delay, sessions, changed or very fast ratings) and new cards: served probabilities, coverage by style, observed reward vs belief vs selection, feedback loop and non-response. The simulation section adds interval calibration. New CSS: `.mai-provenance`, `.mai-num--warn`.

## WP5 monitoring integration (2026-11-28)

Patch written by Beatriz (WP5) and applied unchanged; review, adjustments and integration by Manuela (WP7).

- **Real traffic only in drift.** The drift panel and the "Waiting" notice under Alerts count `monitor.real_traffic(logs)`, the same requests the drift alert uses. Smoke tests, check runs, simulations and stub versions are left out. With 30 stub and 10 real requests the notice reads "10 so far", not 40.
- **Operations card.** It shows the `monitor.operations()` table: real requests, Gemini requests without the cache, tokens, mean cost, p50/p95 latency, degraded share, 429s, retries and today's quota. A footnote gives the real-traffic denominators (requests, rated, negative). The quota line counts every request, because tests spend the same Gemini quota.
- **Alert rules.** The footnote under Alerts now also lists the review (> 50% of the last 100, at least 20), quota (> 80% of the daily budget) and degraded (> 20% of the last 50 Gemini requests, at least 10) rules.
- **Thresholds footnote.** It says the drift rule is calibrated on validation data (`docs/WP5_DRIFT.md`) and the operational ones are stated assumptions (`docs/WP5_OPERATIONS.md`).
- **Review adjustments (Manuela).** (1) The Operations footnote first said the "Quality signals" were real traffic only. The Quality chart and the KPI tiles still use all logs, so the footnote now gives just the real-traffic counts and the quota exception. (2) The minimum number of requests is now written in the review and degraded rules.
- **Still on all logs (on purpose).** The KPI tiles, requests over time, quality signals, latency and outcome mix show every logged request. The "Provisional data" banner counts the stub ones.
- **Checked.**
  - `tests/test_monitor.py` passes 22/22, including the patch's two dashboard tests.
  - The page renders with no data, with no reference set, with low traffic (stubs and 10 real requests), with stubs only and with 120 real requests.
  - The new cards were viewed at 1280 px and 375 px with synthetic logs in a temporary folder (no PostgreSQL, no Gemini), and the Operations table fits the 375 px screen.
- **Known, earlier than this patch.** The screen-reader-only tables of the RL simulation charts (`.mai-sr`) are wider than a 375 px screen. Nothing shows and the page does not scroll sideways (`overflow-x: hidden`). It is noted for a later CSS fix.

## Tests (local, stub components, no Gemini calls)

- The app starts. Through `gradio_client`, the only public endpoint is `/run`. It returns a result for a critical reading and refuses non-JSON input as out of scope.
- The `check.py` app step passes: the app loads, serves a request and logs it with all required fields. The full `check.py` stops at step 2 because `eval/cases.csv` is still empty (WP4).
- All six samples run. Injected `<script>` text is shown escaped. The writing style does not appear before feedback.
- The financial figures were checked against `economics.outcome_cost` for low, high and critical cases.
- Viewed at 1440 px and 390 px with no horizontal scroll. Text contrast is ≥ 4.5:1, the keyboard focus is visible, states use `role="status"` / `role="alert"`, and reduced motion is respected.
- Test logs went to a temporary folder, not to `logs/`.

## Pending and limitations

- **Integration.**
  - Real outputs of WP1 and WP3: done; the "Stub output" badges and the degraded-mode banner no longer appear for real requests.
  - Agent-v2 review reasons: labelled in the UI on 28 Nov (`p1_supervisor_approval`, `rules_fallback`, `no_maintenance_window`; `agent_requested` kept for agent-v1 records).
  - WP6 posterior chart: done in `ui/rl_dashboard.py` (posterior density of the reward rate per style), next to the posterior mean, the 95% interval and the selection probability of each style.
  - WP5 monitoring: integrated on 28 Nov (section above). The p95 latency is in the Operations card.
- **Coupling with WP5.** The dashboard reads the metric and signal names of `monitor.py`. If WP5 renames them, update the two label maps in `ui/dashboard.py`.
- **Feedback reason.** A reason for a 👎 cannot be stored without changing `logbook.py`, which is a fixed template file.
- **Charts waiting for data.** The drift, requests-over-time and quality charts show their empty states until there is a drift reference and more than one hour of logs.
- **Assumed costs.** The costs are business-case assumptions. Every financial figure is an expected value, labelled as assumption-based.
