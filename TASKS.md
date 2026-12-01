# Retention Copilot — who does what

**Deadline: Tue 1 Dec, 23:59** (tag `final`, PR to ami232, Blackboard). Presentations 1–3 Dec.

## The product in one paragraph

For a university's student success office. At the end of the 1st semester, for each
student: **A** (tabular ML, done) estimates the dropout probability and the factors behind
it → **B** (Gemini agent) chooses the intervention that matches those factors (academic
tutoring, financial support, career guidance, mentoring for working students, or nothing),
its priority and a brief for the tutor → borderline cases go to a person. Baseline: today
the office gives tutoring to everyone who failed ≥ 2 units. Read `REPORT.md` → Business
case and Architecture first (15 min), and `pipeline.py` for the input/output contract.

## How we work

1. Accept the GitHub invite, `git clone https://github.com/tomasroschge/daiist-group-project`, `uv sync`, `cp .env.example .env` (add your own `GEMINI_API_KEY`).
2. `uv run python app.py` → http://127.0.0.1:7860 should work right away.
3. Work on your branch (`feat/agent`, `feat/app`, `feat/eval`), only in **your files** (table below), and open a PR to `main`. Someone else reviews and merges.
4. **Every merge to `main` deploys to Render.** Never merge something that breaks `uv run python app.py`.
5. Add a line to `CONTRIBUTIONS.md` for every piece of work, and write your sections of `REPORT.md` (they are marked with your name).

| Who | Branch | Your files |
|---|---|---|
| Julián | `feat/agent` | `components/agent.py`, `components/interventions.json`, `prompts/` |
| Antonio | `feat/app` | `app.py`, `monitor.py`, `logbook.py` (add fields only) |
| Juampi | `feat/eval` | `eval/cases.csv`, `eval/human_labels.csv`, `evaluate.py`, `judge.py`, `REPORT.md` (final assembly) |

## ✅ Tomás — component A, business case (done)

- `components/tabular.py`: assignment 1's model ported (sklearn only), record validation and refusals, risk factors. AUC 0.891 on test.
- `pipeline.py`: the A → B chain and the contract. `components/agent.py`: a rule-based placeholder with the final output keys.
- `eval/reference.csv` (200), `eval/shifted.csv` (15), `monitoring/reference_features.csv`, `scripts/sample_students.py`, `scripts/drift_false_alarms.py`.
- `REPORT.md`: Business case, Architecture, Data and Components (A) sections. Review band proposal: 0.12 ≤ p < 0.22.
- Fork, Render, keys.

## Julián — component B: the agent

Replace `plan()` in `components/agent.py` with a Gemini agent. **Keep its output keys** (listed at the top of the file); you can add more.
- Input: the record and A's output (probability, risk band, risk/protective factors as sentences).
- Tools (function calling): read the intervention catalogue, check capacity, and anything else that helps (e.g. eligibility: no financial support if the student already has a scholarship).
- Output: structured JSON (`response_schema`). The `intervention` must be one of the catalogue ids. The rationale must cite A's factors.
- Its own review reasons: contradictory factors, no clear cause, low confidence. A's borderline band already goes to review.
- Version the prompt (`VERSION = "gemini-…/prompt-v1"`), and count tokens and €/request (Gemini price per token).
- If `GEMINI_API_KEY` is missing, the app must say so, not crash. Uncomment `GEMINI_API_KEY` in `.env.example` with a comment.
- Cache answers by (record, prompt version) for the evaluation runs, because of free-tier limits. **Don't re-run `main.py reference`** (it runs the pipeline 200 times); the reference only depends on A.
- Metric for B on its own: on the cases of `eval/cases.csv`, is the intervention right (exact match with `expected`) and does the rationale only cite real factors (via Juampi's judge).
- REPORT: your parts of Architecture, Data and Components (marked *Julián*), plus the Bonus section if you do RL.
- **Bonus RL (+10%), only if B is done by Tuesday ~15:00:** a bandit over 3 prompt variants (brief styles), rewarded with 👍/👎 from the logs. Read the README's 5 conditions first.

## Antonio — the product online, monitoring and drift

- **App tab:** a form for the record (dropdowns, numbers and checkboxes for the fields in `components/tabular.RECORD_FIELDS`) that builds the JSON for `pipeline.run()`. Show A (probability, band, factors) and B (intervention, priority, brief) in a readable way, plus the review banner, 👍/👎, and 3–4 example students (`scripts/sample_students.py`). Keep `serve()` and `api_name="run"`.
- **Monitoring tab:** quality over time (share sent to review, share 👎, mean dropout probability), the drift table, and the alert.
- **Alert rule, first thing to fix.** With the template's rule, normal windows of 15 inputs give false alarms 60% of the time (`uv run python scripts/drift_false_alarms.py`). Two causes: PSI with empty bins (clip at 1e-4) and 9 features tested at once. Measured options, all still firing on `shifted.csv`:

  | Rule | False alarms, window 12 | Window 20 |
  |---|---|---|
  | Template rule | 81% | 63% |
  | Smoothed PSI (+0.5 per bin), noise × 2 | 13% | 26% |
  | Smoothed PSI, noise × 2, **≥ 2 features drifting** | 1% | 7% |
  | Smoothed PSI, **noise × 3** | 0% | 6% |

  Note: `input_valid` (0 for refused inputs) is also a feature. With the template's rule, 2 refused inputs in a window of 20 already fire a "drift" alert on it. Decide whether that is an alert you want (a rise in invalid inputs) or a feature to drop.
  Choose one, justify it in REPORT → Operations, and make `uv run python main.py drift-demo` pass (it needs Juampi's `normal` cases).
- `uv run python check.py` in a **fresh clone**, then `check.py --url https://retention-copilot.onrender.com`.
- Submission: `git tag final && git push --tags`, PR to ami232/daiist-group-project, Blackboard (PR link, app link, repo zip).
- REPORT: Operations section.

## Juampi — evaluation, decision and the report

- **`eval/cases.csv`, 30+ cases** (start now, it doesn't depend on anyone). Inputs come from the **test cohorts**:
  - `normal` (≥ 12): a **random** sample, not hand-picked, because the drift demo uses them as normal traffic. `uv run python scripts/sample_students.py --cohorts 2016 2017 --n 12 --seed 3`
  - `hard` (≥ 5): students who pass their units but still drop out, mixed signals, extreme ages… (`--where "s1_units_approved == s1_units_enrolled" --outcome Dropout`)
  - `review` (≥ 5): borderline probabilities (0.12–0.22) or contradictory profiles.
  - `out_of_scope` (≥ 3): free text, a record with a name/email, a 2nd-year student, impossible numbers.
  - `expected`: **your** label, e.g. `intervene:financial_support`, `no_action`, `review`, `refuse`. Use the real outcome (the script prints it) and your judgement, not the model's output.
  - `baseline`: what today's rule does: `intervene:academic_tutoring` if failed units ≥ 2, otherwise `no_action`.
- **`eval/human_labels.csv`, 20+ labels** on B's briefs: is the rationale correct and supported by A's factors (yes/no + comment). Done once Julián's agent works (Tuesday morning).
- **`judge.py`:** an LLM judge (Gemini) for the brief and rationale, as in assignment 3, plus its agreement with your labels (accuracy, Cohen's kappa).
- **`evaluate.py`:** `is_correct()` (exact match on the decision/intervention), product vs baseline on the same cases, results by kind, and cost per request (tokens, €, seconds). It writes to `eval/`.
- **Decision (REPORT):** the review rule (Tomás's proposal: A's band 0.12–0.22 plus the agent's reasons) with the evaluation numbers, cases per day, go / no-go / go with conditions.
- **REPORT assembly:** Evaluation, Failures, Decision, How to run, AI use. Then a final pass so it reads as one document (≤ 3,000 words).

## Timeline (Tuesday)

| By | What |
|---|---|
| 12:00 | Agent v1 in `main` (Julián) · App form (Antonio) · cases.csv done (Juampi) |
| 16:00 | Alert passes drift-demo (Antonio) · human labels + judge (Juampi) · agent final (Julián) |
| 20:00 | evaluate.py final, REPORT complete, check.py green in a fresh clone |
| 21:00 | **Joint review, all four** |
| 23:00 | Tag `final`, PR, Blackboard |
