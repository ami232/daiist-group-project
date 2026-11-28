# Integration checklist (27–30 Nov 2026)

How the remaining work packages go into `main`, what to run after each merge, and the submission checklist. Owner: Manuela (coordination). Status of each package: `docs/TEAM_PLAN.md`, section 0.

**Progress (28 Nov, 10:45):** steps 1 (WP1, PR #9), 2 (WP2, PR #8) and 3 (WP3, PR #12) are in `main` and deployed; Render serves the real agent. WP4 is finished on its branch `feat/wp4-evaluation` (no PR yet); it merged with `main` without code conflicts in a test on 27 Nov. WP5 has not started in GitHub. The live status is in `docs/TEAM_PLAN.md`, section 0.

**Rule for every merge:** one PR per package, reviewed and approved by someone else, merged only if every check in section 2 passes. Every merge into `main` redeploys Render, so a broken `main` is a broken public app.

## 1. Recommended order

| Step | Package | Why in this position | Blocks |
|---|---|---|---|
| 1 | **WP1 · real component A** (`component_a.assess()`, chosen model in `models/`, `model_card.json`, threshold from the full cost model on validation) | Every other result depends on the real risk and its `p_fail` | WP3 tests, WP5 reference, WP4 evaluation, RL scenarios |
| 2 | **WP2 · tools data and economics** (`maintai/data/*.json`, `tools.py`, `economics.py`, sensitivity script) | The agent's grounding is checked against these data | WP3 grounding, WP4 cost results |
| 3 | **WP3 · LLM client, agent, prompts, guardrails** (one prompt per style, fixed prompt version, arm only changes the text) | Needs real risk and real tools; closes the safety gap of `docs/WP6_BANDIT.md` | WP4 end-to-end, RL campaign |
| 4 | **WP5 · drift reference and shifted set** (`main.py reference`, `monitoring/reference_features.csv`, `eval/reference.csv`, `eval/shifted.csv`, threshold calibrated on validation) | `p_fail` is a drift feature, so the reference must be built **after** the real model | check.py step 4 |
| 5 | **WP4 · evaluation** (`eval/cases.csv` ≥ 30 with all kinds, baselines B1/B2, `evaluate.py`, judge, `human_labels.csv`: at least 20 labels required by the professor and check.py, 30 as our internal target) | Needs the final pipeline; uses the test split once | check.py step 2, REPORT Evaluation, Decision |
| 6 | **WP6 · real feedback campaign** (`docs/RL_FEEDBACK_PROTOCOL.md`) | Needs real model and real agent deployed, frozen prompts | REPORT bonus |
| 7 | **WP8 · REPORT, CONTRIBUTIONS, tag `final`** | Last numbers from steps 1–6 | Submission |

WP4's hand-written `hard`, `review` and `out_of_scope` cases and WP5's design can be merged earlier if they do not depend on the model. If WP2 is late, WP3 can merge against the stub tools, but the grounding results must be re-run after WP2.

## 2. Checks after every merge

Run on the merged `main`, locally, before announcing it:

```bash
git switch main && git pull
```
```bash
uv sync --frozen && uv lock --check
```
```bash
uv run python tests/test_bandit.py
```
```bash
uv run python check.py
```

| Check | Expected | If not |
|---|---|---|
| `uv lock --check` | Lock file matches `pyproject.toml` | The PR added a dependency without `uv add`: fix in the PR |
| `tests/test_bandit.py` | 41/41 (more if tests were added) | The merge broke the pipeline contract or the bandit: revert or fix before anything else |
| `check.py` | Steps that the merged packages make possible pass (step 2 needs WP4, step 4 needs WP5) | Fix before the next merge |
| App starts: `uv run python app.py` | App and Monitoring tabs load; one sample reading gives an order | — |
| Render redeploy | "Live" in the Render dashboard; the app opens; banner lists only the stubs still pending | Read the Render logs; revert the merge if the app does not start |
| Render stability (section 6.1) | Free plan: no Metrics charts. No out-of-memory event in Events, no memory error in Logs, Monitoring refresh works | See section 3, "Memory" |

## 3. Known incompatibilities to watch

| Area | Risk | Check |
|---|---|---|
| **Contracts** (`maintai/schemas.py`) | A package changes a field and breaks another module or `logbook.REQUIRED_FIELDS` | Contract changes only in their own PR, announced; run the tests and `check.py` step 3 |
| **Training/serving skew** (WP1) | `component_a` builds features differently from `training/feature_engineering.py`, or maps the dataset columns (`Air temperature [K]`, …) to `MachineInput` fields wrongly | Re-score the validation split through `component_a.assess()` and compare with the training script's validation metrics (same numbers expected) |
| **Model file** (WP1) | `training/candidate_models.joblib` holds several candidates (about 0.7 MB). Production should load **one** chosen model from `models/`, pickled with the same scikit-learn as `uv.lock` (1.9.1) | Load it in a clean clone; check its size and load time; `MODEL_VERSION` must not start with `stub` |
| **Calibration and threshold** (WP1) | Threshold or calibration chosen on the test split | Only train and validation; the test split is used once, for the report |
| **Prompt versions** (WP3) | Any prompt change creates a new prompt version, which starts a new bandit policy (earlier ratings stop counting) | Freeze prompts before the RL campaign |
| **Arm and safety** (WP3/WP6) | The real LLM changes action, priority or the review request with the style | The adversarial-agent test in `tests/test_bandit.py` must pass with the real agent |
| **LLM cache** (WP3) | Live traffic served from the cache | `LLM_CACHE=off` on Render (already set in `render.yaml`); the cache is allowed only in local tests and evaluation re-runs |
| **Quota** (WP3/WP4/WP6) | Evaluation, demos and the RL campaign share 500 calls a day | `DAILY_LLM_BUDGET=400` on Render; evaluation uses each member's own key and the cache; RL budget in the protocol, section 8 |
| **Drift reference** (WP5) | Reference built before the real model, so `p_fail` drifts at once | Re-run `main.py reference` after WP1 merges |
| **API** (WP7) | A new handler becomes a public endpoint | `/?view=api` shows only `/run` with `raw_input` |
| **Logs** | New fields missing from Postgres, or personal data in a record | Section 6.3; records keep only readings, outputs and versions |
| **Dependencies** | A heavy library (e.g. a second ML framework) pushes Render past 512 MB | Announce before `uv add`; measure memory after the merge |

## 4. Acceptance criteria per package

- **WP1:** validation metrics and the chosen threshold documented (`model_card.json`); `assess()` returns calibrated `p_fail`, band and likely modes; no test-split use before the final evaluation; app latency for component A under 1 s on Render.
- **WP2:** every part, window, cost and policy the agent can cite exists in `maintai/data/`; the sensitivity script reproduces the grid of the business case.
- **WP3:** at most 3 Gemini calls per request; 429 and budget handled with the degraded mode; tokens and cost logged; zero ungrounded orders after the guardrails; review rules applied in 100% of the cases that need them.
- **WP4:** `eval/cases.csv` ≥ 30 with ≥ 1 normal, ≥ 5 hard, ≥ 5 review, ≥ 3 out_of_scope (check.py minimums; target 90); baselines tuned on train/validation; judge agreement (kappa) reported against `human_labels.csv` (at least 20 own labels are required by the brief and `check.py`; our internal target is 30).
- **WP5:** drift alert fires on `eval/shifted.csv` and stays quiet on normal inputs; false-alarm rate reported.
- **WP6:** campaign run as pre-registered, or reported as not run, with the evidence export.
- **All:** `CONTRIBUTIONS.md` line in the same PR; no keys, personal data or logs committed.

## 5. Contracts, dependencies, memory, API, cache and logs (final pass)

| Item | Command or place | Pass |
|---|---|---|
| Contracts | `git diff <first-commit>..main -- maintai/schemas.py` reviewed by all owners | ☐ |
| Dependencies | `uv lock --check`; `pyproject.toml` lists only what the code imports | ☐ |
| Memory | Free plan without Metrics: Events and Logs check (section 6.1) | ☐ |
| API | `https://maintai-238a.onrender.com/?view=api`: only `/run`, parameter `raw_input` | ☐ |
| Cache | Render → Environment: `LLM_CACHE=off`; logs show no cached live calls | ☐ |
| Logs | Section 6.3: required fields, `session_tag`, `arm`, `arm_probs`, feedback rows | ☐ |

## 6. Render and PostgreSQL (manual steps)

### 6.1 Memory and CPU on Render's free plan

**Limitation (checked by Manuela on 28 Nov 2026).** Render shows the Metrics charts (memory and CPU) only on paid plans. Our service uses the free plan: 512 MB of RAM and 0.15 CPU. The team decided not to pay for a plan. **Production memory and CPU are therefore not measured.** Three kinds of figures must never be mixed:

| Kind | What we have | Where |
|---|---|---|
| Production measurement (Render) | **None** for memory and CPU. Latency, tokens and cost per request do come from production (PostgreSQL logs, Operations card) | — |
| Local measurement (development Mac, arm64; not Render's Linux) | Peak 205–210 MB for the whole app **with the stub components** (26 Nov) | `docs/WP6_BANDIT.md`, "Latency and memory" |
| Estimate (no measurement) | About 315 MB peak with the real model and the Gemini client (the 210 MB above plus about 43 MB for the client, with margin) | Section 6.5 |

A local measurement with the real model and agent is still pending. Any such measurement must block Gemini in code, not only through the environment: `env.load_env()` fills an empty `GEMINI_API_KEY` from `.env` (see the note in section 6.5).

**Alternative stability check (free plan, no Gemini, no new feature).**
1. **Events** (service → Events): note every deploy, restart and spin-down since the agent went live (27 Nov). A memory problem appears as a failed-instance event that mentions memory, followed by an automatic restart. Expected: deploys and restarts we made ourselves, and nothing else.
2. **Logs** (service → Logs): search for `memory`, `Killed`, `137`, `Traceback`, `MemoryError` and `429`. Expected: no out-of-memory message; after each restart, the normal startup lines (Gradio running on port `$PORT`).
3. **The app works:** open the app, then Monitoring → Refresh (this loads scipy and the RL panel, the heaviest page, without Gemini). In the App tab, the **Out of range** sample is refused before any model call (0 Gemini requests). It writes one non-eligible record to PostgreSQL, so do it **after** the persistence check (section 6.6).
4. **During the campaign:** check Events again at the end of each shift. Unexpected restarts, out-of-memory events or a long run of degraded orders would count as instability. The Operations card gives the production latency p50/p95.
5. Free-plan spin-downs after 15 minutes without traffic are normal and appear in Events; the first request after one waits about a minute (cold start). They are not crashes.

Screenshots for the report: the Events list for the campaign days (with a note saying no out-of-memory event appeared, if none did) and a Logs search for "memory" with no results. Each screenshot should be labelled "Render free plan, production, date".

### 6.2 LOGS_DATABASE_URL, safely

1. Render dashboard → click the database **maintai-logs** → **Connect** → **External** tab.
2. Copy the **External Database URL**. It contains the password: treat it like a key.
3. On your laptop, open `.env` (git-ignored; never `.env.example`) and set `LOGS_DATABASE_URL=<paste>`.
4. Check that it will not be committed: `git status` must not list `.env`.
5. Export: `uv run python main.py export-logs`. It writes `logs/requests-export.jsonl` and `logs/feedback-export.jsonl` (git-ignored).
6. Do not paste the URL in chats, issues, PRs, screenshots or the report. When the campaign is over, delete the line from `.env`. If the URL is ever exposed, rotate the password in Render (database → **Info** → reset credentials).
7. Free Render databases are deleted 30 days after creation (about 25 Dec 2026, plus 14 days of grace): export the final logs before the presentation.

### 6.3 New fields persist in PostgreSQL

After `export-logs`, run:

```bash
uv run python -c "import pandas as pd; r=pd.read_json('logs/requests-export.jsonl', lines=True); f=pd.read_json('logs/feedback-export.jsonl', lines=True); cols=['session_tag','arm','arm_probs','bandit_policy_from','source']; print(len(r), 'requests;', len(f), 'feedback rows'); print({c: int(r[c].notna().sum()) if c in r else 'missing' for c in cols}); print(r[[c for c in ['timestamp','versions','session_tag','arm'] if c in r]].tail(3).to_string())"
```

Expected after the hardening deploy (27 Nov 2026):

- requests made **before** the deploy have no `session_tag` (the field did not exist yet);
- a request made from the App tab **after** the deploy has a 16-character `session_tag`, plus `arm`, `arm_probs` and `bandit_policy_from`;
- a request made through `/run` from a script (check.py, the professor) has `session_tag` empty: that is correct, it has no browser session;
- no name, e-mail, IP address or user agent anywhere in the records.

To create the record to check, make **one** request from the App tab of the online app. Do not rate it unless you would genuinely rate it: today it is a `stub` request, so it is excluded from the bandit and the evaluation either way, and no artificial feedback is needed for this check.

### 6.4 Results of the check on 27 Nov 2026

Logs exported by Manuela at 20:55 with `main.py export-logs` (the database URL stays in `.env`; `logs/` is git-ignored and nothing from it is committed):

| Check | Result |
|---|---|
| Rows in PostgreSQL | 3 requests and 2 ratings, all from 25 Nov 2026 (the deployment smoke tests) |
| Fields of the request rows | `id`, `timestamp`, `versions`, `arm`, `arm_probs`, `source`, `status`, `degraded`, `outputs`, `features`, `latency_s`, cost and token fields: all present |
| `versions` | `component_a = stub-a-v0`, `component_b = none\|stub-agent-v0`, `bandit = stub-bandit-v0` |
| `arm_probs` | Present, but from the first (deterministic) bandit: `checklist` 1.0, the others 0.0 |
| `session_tag`, `bandit_policy_from` | Absent in all 3 rows. **Expected:** these fields were added by the hardening (27 Nov), after these rows were written |
| Feedback rows | `id`, `feedback`, `timestamp`. By design they carry no session tag: the tag is joined from the request |
| Personal data | None: no name, e-mail, IP address or user agent |
| Stub records | 3 of 3 (all) |
| Eligible for RL (`bandit.eligible_requests` / `eligible_feedback` on the export) | **0 requests, 0 ratings**, as expected: stub versions, old bandit version, degraded |

**Verified on 27 Nov 2026 (export of 21:24, 4 requests and 2 ratings).** Manuela made one request from the App tab of the online app (sample *Normal operation*, not rated) after the hardening deploy. Its PostgreSQL record has every bandit field:

| Field | Value in PostgreSQL |
|---|---|
| `session_tag` | Present, 16 hexadecimal characters (random, temporary; no personal data) |
| `bandit_policy_from` | `logs` (the policy was rebuilt from PostgreSQL) |
| `arm_probs` | Three probabilities from the `ts-v1` policy, summing to 1 (about one third each: neutral prior) |
| `arm`, `bandit_n_feedback` | A style and 0 counted ratings |
| `bandit_explore`, `bandit_greedy_arm` | Empty, as designed: under the neutral prior the styles are tied, so "exploration" is undefined |
| `versions` | `component_a = maintai-gb-sigmoid-v1`, `bandit = ts-v1`, `component_b = none\|stub-agent-v0` |
| Other fields | `source = real`, `status = ok`, risk band, review flag, features, latency, cost and tokens present; no IP address, user agent, name or e-mail |
| RL eligibility | **Not eligible**, as expected: stub agent (`stub-agent-v0`), degraded order, no rating. 0 eligible requests and 0 eligible ratings in the whole export |

**Persistence of the bandit fields in PostgreSQL: verified.** The logs were read locally from the export (git-ignored); nothing from `logs/` and no database URL is committed.

### 6.5 WP3 compatibility (checked on 27–28 Nov 2026 with a simulated Gemini)

WP3 (PR #12) was merged on 27 Nov 2026 and Render now serves the real agent (`agent-v1`): **every online request may use Gemini quota**. The checks below used WP3's offline fake Gemini (`tests/test_agent.py`), so **no Gemini call was made**:

| Check | Result |
|---|---|
| Tests after the merge | `test_agent.py` 26/26, `test_bandit.py` 41/41, `test_economics.py` 12/12, `test_tools.py` 14/14 |
| Decisions vs styles | Calls 1–2 (tools, decision) never see the style; call 3 writes the text with it. The decision fields are identical in the three styles, and `guardrails.finalise()` rejects a draft that differs from the arm-free decision (`test_arm_changes_writing_but_never_the_decision`, `test_guardrails_reject_a_draft_that_differs_from_the_arm_free_decision`) |
| Bandit | `bandit.current_prompt_version()` = `agent-v1`; a non-degraded order logged as `gemini-3.5-flash-lite\|agent-v1` is eligible (excluded only until it is rated) |
| Interface | App renders low-risk (1 call), high and critical (3 calls) orders, the agent trace and the new review reason `part_out_of_stock`; Monitoring renders the records |
| Quota and cache | Daily budget rebuilt from the logs, at most 12 calls a minute, at most 2 retries on 429, degraded mode when exhausted; `LLM_CACHE=off` on Render, `readonly` locally (no calls on a cache miss) |
| Memory | The Gemini client adds about 43 MB locally; estimated local peak about 315 MB (limit 512 MB) |

**Real Gemini (28 Nov 2026):** controlled validation with 16 Gemini requests, isolated from PostgreSQL and the bandit: [`docs/GEMINI_VALIDATION.md`](GEMINI_VALIDATION.md). Decisions identical across the three styles; three problems recorded (economic faithfulness in low-risk `cost` notes, variable agent review request across requests, 31 s latency after a 429). **Pending:** WP3's fix (`agent-v2`) and memory and CPU on Render with the real agent.

**Unauthorised Gemini use (28 Nov 2026, about 14:33 Madrid).** A local memory measurement (by Claude Code for Manuela) was meant to run without Gemini. It set `GEMINI_API_KEY=` (empty) and `LLM_CACHE=off`, but `env.load_env()` treats an empty variable as missing and filled the key in from `.env`, so the agent called Gemini. Two runs of six samples spent **27 Gemini requests** (22 calls plus 5 retries after 429), about €0.013 at paid prices (free tier), on the local key's project. Isolation held: logs went to a temporary folder (`source = controlled_test`), not PostgreSQL. Nothing was cached, no rating was given and no data split was read. The memory figures were not obtained. **Lesson:** to prevent Gemini calls, block them in code (replace `llm._call_api`) or leave `LLM_CACHE=readonly` with no matching cache entry. An empty `GEMINI_API_KEY` set before the import is not enough.

### 6.6 PostgreSQL logs persist after a restart

The export (`main.py export-logs`) writes one JSON record per line: `logs/requests-export.jsonl` (the full request record, unique `id`) and `logs/feedback-export.jsonl` (`id` of the request, `timestamp`, `feedback` = +1/−1; one row per vote, so an `id` can repeat). Both files are git-ignored.

1. **Before.** `uv run python main.py export-logs`, then copy both files to `logs/before-restart/` and note their SHA-256 (`shasum -a 256`).
2. **Restart.** Render → service → **Restart service**. Do not change variables or deploy, and do not use the app until the service shows **Live** again.
3. **After.** Export again and compare with `logs/compare_exports.py` (local, git-ignored; it prints only counts and the first 8 characters of ids). Requests are compared by `id` and full content; feedback rows by full content (`id`, `timestamp`, `feedback`).
4. **Pass:** every request and every feedback row from before is present and identical (missing 0, changed 0); new 0 if nobody used the app in between.

Screenshots for the report (no URLs with credentials, no record contents): the terminal with the counts and the comparison result; Render Events with the restart and its time; the Monitoring tab before and after with the same number of requests.

**Result (28 Nov 2026): PASS.** Export before at 14:21 (Madrid), copied to `logs/before-restart/`. Three redeploys followed, each one a restart of the service (GitHub deployments of Render): #19 at 15:06, #20 at 16:05 and #22 at 20:48, *Live* at 20:49 (commit `2061162`). Export after at about 21:00:

```
requests  before=6 after=6 identical=6 missing=0 changed=0 new=0
feedback  before=2 after=2 identical=2 missing=0 changed=0 new=0
RESULT: PASS - every row from before the restart is still there, unchanged
```

A manual **Restart service** can be added as an extra check (steps 1–4 again); its screenshot of Render Events is the evidence that cannot be taken from GitHub.

## 7. Full check.py in a clean clone

Run this on the final candidate commit, not in your working folder (which has `.env`, `logs/` and local files the professor will not have):

```bash
cd "$(mktemp -d)" && git clone https://github.com/manueladominguez/daiist-group-project.git && cd daiist-group-project
```
```bash
uv sync --frozen && cp .env.example .env
```

Put your own `GEMINI_API_KEY` in the new `.env` (it stays in the temporary folder), then:

```bash
uv run python check.py --url https://maintai-238a.onrender.com
```

- Expected: all steps pass (5 + 1 with `--url`). Warnings about `human_labels.csv` or empty member rows must be fixed, not ignored.
- `check.py` without `--url` logs only to a temporary folder. With `--url`, it sends **one** real request to Render, which is logged in PostgreSQL as real traffic (unrated, so it does not train the bandit) and may use one Gemini call.
- Delete the temporary folder afterwards.

## 8. Submission checklist (Mon 30 Nov, 23:59)

| # | Item | Who | Done |
|---|---|---|---|
| 1 | All package PRs merged; `main` green in sections 2 and 7 | All | ☐ |
| 2 | REPORT.md complete, about 3,000 words without tables; pre-registered criteria unchanged; App URL; final commit filled in after tagging | WP8 | ☐ |
| 3 | CONTRIBUTIONS.md: every member's row (first name, GitHub username, areas), log complete | All | ☐ |
| 4 | Render stability checked with Events and Logs on the final version (memory and CPU charts need a paid plan); app live | Manuela | ☐ |
| 5 | RL evidence exported (or "campaign not run" stated) | WP6 | ☐ |
| 6 | Logs exported before the database expires; nothing from `logs/` committed | Manuela | ☐ |
| 7 | Secret scan: no keys, database URLs or personal data in the repo (`git grep -nE "AIza|postgres(ql)?://" -- ':!docs/INTEGRATION_CHECKLIST.md'` returns nothing) | Manuela | ☐ |
| 8 | Tag: `git tag final && git push --tags` on the agreed commit (only fixes that keep the app running after the deadline) | Manuela | ☐ |
| 9 | PR from `manueladominguez/daiist-group-project:main` to https://github.com/ami232/daiist-group-project | Manuela | ☐ |
| 10 | Blackboard: PR link, app link and a zip of the repo (`git archive --format=zip -o maintai.zip final`) | Manuela | ☐ |
| 11 | Presentation and backup video ready (1–3 Dec) | WP8 | ☐ |
