# Implementation Plan

Deadline: **Mon 30 Nov 2026, 23:59**. Presentations are 1–3 Dec. The team builds everything. Requirements are in [requirements.md](requirements.md); components and decisions are in [design.md](design.md).

## Project boundaries

| Tier | Items |
|---|---|
| **Must** | Quality gate → Gemini vision → agent with tools → guardrails; App tab (photo + trip); logging; Monitoring tab with quality signals, drift and alerts; drift demo passing; vision comparison rows 1, 3 and 4; agent evaluation; end-to-end evaluation against the baseline; judge with 20 labels; cost and latency; REPORT.md; `check.py` passing in a fresh clone; `final` tag + PR |
| **Should** | Thompson bandit with 3 variants, prior from the evaluation, Monitoring views, real feedback session |
| **Nice** | Tesseract row (comparison row 2); cumulative daily caps; a page showing the queues |
| **Out** | Payment through MCP; hotels, trains and flights; non-euro handling; submission deadlines; alcohol rules |

**What to cut first if late:** Tesseract row → queue page → bandit charts → the bandit itself. The bandit goes only as a last resort.

---

- [ ] **0. Setup and deploy** — *Fri 27*

  - [x] 0.1 Put the template online under the product's name
    - Change `name` in `render.yaml`; set `TITLE` and `DESCRIPTION` in `app.py`
    - Create the Render Blueprint with `GEMINI_API_KEY`; confirm the placeholder app is online
    - **Live at <https://expenseflow-vkvb.onrender.com>** (`expenseflow` was taken, so Render added `-vkvb`)
    - _Requirements: REQ-18_ · ~1 h

  - [x] 0.2 Test that the trip ID survives the upload (decision D5)
    - Placeholder `run()` returns the filename it received; commit `eval/inputs/test__T-001.jpg`
    - `check.py --url <url>`: the filename must end in `__T-001.jpg`. If it doesn't, switch to a fallback (e.g. a small JSON sidecar) before building on it
    - **Passed 2026-11-27, D5 holds:** the live `/run` (Gradio 6.31, `gr.Image(type="filepath")`) received `test__T-001.jpg` unchanged. Tested with `check.py`'s own `gradio_client` call, because `check.py --url` only reaches that step once the eval files and drift demo pass. An RGBA PNG (re-saved by Gradio) also kept its name locally
    - _Requirements: REQ-1.2, REQ-1.3_ · _Depends on: 0.1_ · ~0.5 h

  - [x] 0.3 Dependencies and keys
    - `uv add google-genai pillow pydantic`; `uv add --group dev pytesseract pytest`
    - `.env.example`: `GEMINI_API_KEY`, `ROBOFLOW_API_KEY (optional)`, `DISABLE_CACHE (optional)`
    - _Requirements: REQ-18.3, REQ-18.6_ · ~0.5 h

  - [x] 0.4 Choose the Gemini model and record its prices
    - List the models available to a free key; pin a Flash model ID in `VERSIONS`; put the € prices and the date checked in `receipts/llm.py`
    - **Chose `gemini-3.5-flash-lite` for vision and agent** (<1 s; 3.6 Flash took 18–298 s on the free key). €0.27 / €2.28 per 1M tokens in/out, checked 2026-11-27. Revisit at 2.4 if it misreads receipts
    - _Requirements: REQ-17, NFR-2_ · ~0.5 h

- [x] **1. Data foundations** — *Fri 27 – Sat 28*

  - [x] 1.1 Collect the receipts
    - 15–20 Spanish receipts, **2 photos each** (different light, angle or phone): `eval/inputs/rNNa.jpg`, `rNNb.jpg`
    - Mix: meals (various hours), café, supermarket, fuel, parking, toll, taxi; plus a few to reject (pharmacy, clothes) and some non-receipts (a menu, a screenshot)
    - **Cover card digits, people's names and personal tax IDs before committing**
    - **Added 2026-11-28:** 6 more receipts `r23`–`r28` (all personal: beauty salon, gift card, clothes) and a parking fine `n01` (not a receipt), each with `a` and `b`. Seller names, card digits, the gift-card number and the fine's plate, number and QR are covered. Labels: 45 rows
    - **Done 2026-11-27:** 22 receipts, 31 photos. `r01a`–`r13a` are old low-res photocopies with no second photo; `r14`–`r22` have `a` and `b`. No more photos are coming, so the gaps (supermarket, café, parking, toll, taxi, hotel/train, non-receipts) stay open. Waiter, cashier and customer names, card digits and one owner's NIF are covered with black boxes; no resizing, no EXIF data
    - _Requirements: REQ-4.4, REQ-19_ · ~3 h (team)

  - [x] 1.2 Label the vision ground truth
    - `eval/vision_labels.csv`, one row per image (both photos of a receipt share the same values)
    - **Checked by the team 2026-11-28.** Galp date and time are taken from the bottom of the receipt; r06 and r10 are cut there, so they have none. Empty fields mean the value is not on the receipt
    - _Requirements: REQ-13.1_ · _Depends on: 1.1_ · ~1.5 h

  - [x] 1.3 Write the policy
    - `data/policy.csv` from design §8
    - **Check €26.67 against art. 9 RIRPF**
    - **Checked 2026-11-28 against the BOE consolidated text of RD 439/2007, art. 9.A.3.a:** €26.67 a day without an overnight stay and €53.34 with one, in Spain. These amounts are unchanged since RD 1804/2008 (in force 1 Jan 2008); the 2023 order changed only the mileage rate
    - Encoding: `review_above` = 0 means always review (`unknown`); the €40 parking cap covers the whole `parking_tolls` category
    - _Requirements: REQ-6_ · ~0.5 h

  - [x] 1.4 Write the trip register and the paid ledger
    - `data/trips.csv`, written around the receipts: for each receipt, 1 trip that fits it, and 1–2 that don't (dates shifted, train instead of car, a day trip for a big dinner)
    - Include one 1-day client trip, one 3-day trip by car, one 1-week trip to New York (non-EUR)
    - `data/paid_receipts.csv` with ≥2 receipts that will be resubmitted as duplicates
    - **Done 2026-11-28:** 16 trips (T-101–T-116), all from Valencia so that Madrid receipts are away from home. 3-day car trip T-101, 1-day client trip T-104, New York week T-112; decoys: train instead of car (T-113), day trip for a big dinner (T-114), one day off (T-115), dates shifted (T-116). Ledger: r02 Galp and r09 Beata Pasta are the duplicates; Galp 2 Jun and Goiko 24 Nov are near-duplicate traps (same merchant, other date)
    - _Requirements: REQ-5, REQ-6_ · _Depends on: 1.2_ · ~1.5 h

  - [x] 1.5 Write the end-to-end cases
    - `eval/cases.csv`: 30+ cases, at least 10 `normal`, 5 `hard`, 5 `review` and 3 `out_of_scope`
    - Inputs are copies named `rNNa__T-xxx.jpg`
    - `expected` = `to_pay;<amount>` / `pending_review` / `rejected`; `baseline` = `to_pay;<total>`
    - **Done 2026-11-28:** 33 cases (13 normal, 6 hard, 11 review, 3 out_of_scope; 5 to_pay, 12 pending_review, 16 rejected). Meals for 3+ diners or over €100 go to review (`CLIENT_MEAL_SUSPECTED`)
    - _Requirements: REQ-15, REQ-19.1, REQ-19.4_ · _Depends on: 1.4_ · ~2 h

  - [x] 1.6 Write the reference set
    - `eval/make_variants.py`: one mild variant `rNNv.jpg` of each `a` photo (REQ-19.2); no downscaling
    - `eval/reference.csv`: the 9 real `b` photos + the 22 variants = 31, each named with its valid trip; none of them may appear in `cases.csv`
    - **Done 2026-11-28:** 32 inputs = 12 real `b` photos + 20 variants (11 photocopies from `a`; 9 from `b`, so no variant is a near-copy of a case input). Óptica (r18–r20) and the out-of-scope r03/r08 are left out. Receipts no trip covers get the nearest trip in the same area; the trip does not change any drift feature. Fixed seed per photo, so the files are the same on every run
    - The photocopy variants are in on purpose: the quality-gate thresholds then let the readable photocopies through
    - _Requirements: REQ-19.2_ · _Depends on: 1.4_ · ~0.5 h

  - [x] 1.7 Build the shifted set
    - `eval/make_shifted.py`: darkened, blurred and rotated copies of some `a` photos
    - Plus ≥4 foreign receipts from the Roboflow dataset (CC BY 4.0; credit in REPORT.md)
    - `eval/shifted.csv` with 10+ inputs
    - **Done 2026-11-28:** 15 inputs. 10 synthetic (4 dark, 3 blurred, 1 sideways, 1 tilted 25°, 1 dark+blurred photocopy); median brightness 85 vs 135 in the reference, contrast 21 vs 51, blur 65 vs 549. 5 foreign receipts from receipt-rlnml v1 test split (US ×3, Malaysia, Indonesia), all on the New York trip T-112, names and card digits covered; provenance in `eval/inputs/foreign/SOURCE.md`
    - _Requirements: REQ-11.3, REQ-19.3_ · _Depends on: 1.1_ · ~1 h

- [x] **2. Vision component** — *Fri 27*

  - [x] 2.1 Gemini client (`receipts/llm.py`)
    - Calls, 1 retry with backoff, token → € accounting, disk cache (`eval/cache/`), `DISABLE_CACHE`
    - **Done 2026-11-28:** `call(model, contents, config, cache_key, component, check)` → `(response, usage, seconds, cache_hit)`. Retries once on 408/429/5xx, timeouts and network errors (2–3 s wait, or the 429's own `retryDelay` if ≤20 s); 400s are not retried. `check` (e.g. Pydantic) makes invalid JSON a failed attempt: retried once, billed, never cached. After the retry it raises `LLMError` carrying the tokens and € spent, for `TOOL_ERROR`. Output tokens include thinking. A cache hit costs €0 and needs no key; `usage["live"]` keeps the original tokens, € and seconds so 5.6 works on cached runs. The model is always in the key; `make_key(*parts)` hashes the rest. `DISABLE_CACHE=1` neither reads nor writes the cache. 16 unit tests in `tests/test_llm.py`; live check: 1,095 tokens in, €0.00033, 2.1 s, then 0.01 s from cache
    - _Requirements: REQ-3.3, REQ-17, REQ-18.4_ · _Depends on: 0.3, 0.4_ · ~1.5 h

  - [x] 2.2 Quality gate (`receipts/quality.py`)
    - EXIF orientation; brightness, contrast, blur (Laplacian in numpy), size; resize to ≤1,600 px
    - Placeholder thresholds
    - **Done 2026-11-28:** `check(path)` → `Quality(passed, failed, stats, jpeg, source_sha256)`; `summary()` is the log entry. Statistics on a grey copy ≤1,000 px; width and height are the original's after the EXIF rotation; transparency → white; a file that isn't an image → `failed=["unreadable"]`, empty stats (never NaN). Gemini gets an RGB JPEG ≤1,600 px, quality 85; small photos are not upscaled. **The vision cache must use `source_sha256` (the uploaded file), not the re-encoded JPEG, which can change between Pillow versions.** Placeholders (`placeholder-v0`): brightness 40, contrast 15, blur 20, shorter side 200 px. With them 0/32 reference and 0/33 case inputs fail, and 7/15 shifted do (3 dark ones on contrast, 3 blurred on blur, the dark+blurred photocopy on both). Reference: brightness min 69 / median 135, contrast 22 / 51, blur 160 / 616, shorter side min 252 px. ~35 ms per photo; a 12 MP photo 0.34 s, process peak 166 MB. 13 unit tests in `tests/test_quality.py`
    - _Requirements: REQ-2_ · ~1 h

  - [x] 2.3 Vision extractor (`receipts/vision.py`, `prompts/vision_v1.txt`)
    - Response schema of design §7.1; Pydantic validation; the no-personal-data instruction
    - **Done 2026-11-28:** `extract(quality) → Vision(fields, usage, seconds, cache_hit, error)`; `summary()` is `outputs["vision"]`. **Schema change agreed with the team:** `document_type` (invoice / pre_bill / card_slip / other) and `diners` added to §7.1, because the agent doesn't see the image. The same Pydantic model is the Gemini `response_schema` and the validator; temperature 0. Card numbers and DNI/NIE are removed from merchant and city even if the model writes them. Cache key = uploaded-file hash + model + prompt version and text (line endings normalised) + schema + copy size and quality. `min_confidence()` covers the fields that decide (is_receipt, document_type, category, date, total, currency). 15 unit tests in `tests/test_vision.py`
    - **Live on 6 receipts:** all valid, ~2 s and ~2,300 tokens each. Totals, dates and times match the labels; the r05 tip left out; r13, r16, r17 → `pre_bill`; the fine n01 → `is_receipt=false`. **For 2.4:** r11 Goiko (c20) comes back with `diners=null` at confidence 1.0, although it lists 4 drinks and 4 burgers; merchants are often in capitals (normalise case in 5.1)
    - _Requirements: REQ-3, REQ-4.1_ · _Depends on: 2.1, 2.2_ · ~1.5 h

  - [x] 2.4 Try it on 5 receipts and adjust the prompt; write down what changed
    - **Done 2026-11-28:** tried v1 on 17 photos (all 11 meal photos, the 3 pre-bills, the fine, 3 non-meals). New prompt `prompts/vision_v2.txt` (v1 kept for the record); `vision.PROMPT_VERSION = "vision_v2"`. What changed and why:

      | Problem with v1 | Example | v2 rule | v2 result |
      |---|---|---|---|
      | `diners` only when printed; null at confidence 1.0 otherwise | r11 Goiko (c20): 4 drinks, 4 burgers → null; r05 "2 pan y servicio" → null | Steps: printed count → quantity of "pan / servicio / cubierto" → the **smaller** of drinks and main dishes → null (food by weight, takeaway, no drinks) | r11 → 4 (0.75), r05 → 2 (0.85); r15 bakery and r21 canteen stay null, so c01–c03 stay payable |
      | Two photos of one bill disagree on `document_type` | r22a `invoice`, r22b `pre_bill` (La Marca: table no., "propina sugerida", no ticket no., no payment line) | Lists the signs of each type; a table bill with a suggested tip, or with no number and no payment line, is a pre-bill; printed words decide | r22a and r22b → `pre_bill` |
      | Merchant made up from the web address | r12 "MAKOTO MADRID" (only "INTERNATIONAL MAKO MADRID SL." printed) | Only the legal name printed → give it without S.L./S.A.; never from a web or e-mail address | r12 "INTERNATIONAL MAKO MADRID", r21 "Mediterranea" |
      | City of the head office, not of the outlet | r01 Galp → "Alcobendas" (registered office) instead of "E.S. Boadilla" | City where the purchase happened; the outlet's name helps | r01, r02, r06 → Boadilla del Monte |
      | First of several times | r01 15:55 (transaction) vs 15:59 (payment, as labelled) | Several times → the last one | r01 → 15:59 |
      | Black boxes | — | They hide personal data on purpose; not "missing" | — |

    - Cost: the prompt grew from ~2,300 to ~2,800 tokens per call: about €0.001 per receipt for vision at paid prices, still well under NFR-2 (€0.01); 1.1–2.4 s per call
    - Left for 5.1: r02 time 18:01 vs 18:08 (one digit misread; c11 is rejected as a duplicate anyway); merchants in capitals ("GOIKO") → compare without case or accents; r20 card slip read as `invoice` with merchant "Óptica" (c15 is rejected as personal either way)
    - These runs used a scratchpad cache, not `eval/cache/`; the committed cache is filled by the evaluation runs in phase 5
    - _Requirements: REQ-3_ · _Depends on: 1.1, 2.3_ · ~0.5 h

- [x] **3. Agent and guardrails** — *Sat 28*

  - [x] 3.1 Policy data and tools (`receipts/policy.py`)
    - Load the CSVs; `get_trip`, `get_policy`, `check_duplicate`; cap lookup
    - **Done 2026-11-28:** the CSVs load once (`reload()` to re-read). The 3 tools return JSON-ready dicts; `run_tool(name, args)` never raises, so a bad call comes back to the agent as `{"error": ...}`. `get_trip` never shows the employee ID. `get_policy` also gives the rules for every receipt (€150, 00:00–05:59, ±1 day, EUR only, no tips). `check_duplicate` = same merchant (case, accents and S.L. ignored; "Galp" = "Galp Energia") + same date + same total to the cent; same merchant on another date or total is listed apart and is **not** a duplicate (Galp 2 Jun, Goiko 24 Nov). Code helpers for 3.2: `trip()`, `rule()`, `cap(category, trip)` (overnight → €53.34, day trip → €26.67, parking €40, no trip → the stricter cap), `find_duplicates()`, and the constants `AUTO_LIMIT_EUR`, `ODD_HOURS`, `DATE_TOLERANCE_DAYS`. A test keeps the policy categories equal to the vision schema's. `FunctionDeclaration.from_callable` builds the 3 Gemini declarations from the functions as they are. 35 unit tests in `tests/test_policy.py`
    - _Requirements: REQ-5.2_ · _Depends on: 1.3, 1.4_ · ~1 h

  - [x] 3.2 Guardrails (`receipts/rules.py`)
    - Hard rules and reason codes (design §7.4); precedence (§7.3); `min(total, cap)`
    - Unit tests: one per reason code, plus the precedence
    - **Done 2026-11-28:** `apply(fields, quality_failed, trip_id, agent) → Decision(decision, amount_eur, reason_codes, hits, proposed_eur, ignored_agent_codes)`; `summary()` is `outputs["guardrails"]`. Follows §7.3: a confident hard rejection wins; one resting on a field below T goes to review with `LOW_CONFIDENCE`; then hard review rules; then the agent, which can't reject on its own (`AGENT_REQUESTED_REVIEW`). `amount_eur` = `min(total, cap)` only when paid, else 0; `proposed_eur` shows the reviewer what would be paid. Choices: `LOW_CONFIDENCE` checks is_receipt, category, date, total and currency (city, diners, vat are not used by any rule); `MISSING_FIELD` = no date, total or currency; for a non-receipt only `NOT_A_RECEIPT` is checked; `unknown` is always reviewed via `OVER_CATEGORY_THRESHOLD` (policy.csv `review_above` = 0); the agent's review codes (`CLIENT_MEAL_SUSPECTED`, `NOT_AN_INVOICE`, `NOT_A_MEAL`) force review even if it says `to_pay`; code-owned codes the agent writes (e.g. `DUPLICATE`) are ignored and recorded. **`CONFIDENCE_T = 0.6` is a placeholder** until 5.1
    - 51 unit tests in `tests/test_rules.py`: one per code, the precedence, the cap, and a check that the codes match design §7.4
    - **On the 33 cases with labelled fields and an agent that always says `to_pay`: 29/33 right.** The 4 misses are the agent's to catch, as designed: c19, c20 (group meals) and c22, c23 (pre-bills)

  - [x] 3.3 Policy agent (`receipts/agent.py`, `prompts/agent_*_v1.txt`)
    - Our own tool-calling loop (≤4 rounds); output schema §7.2; the strict, balanced and lenient prompts
    - **Done 2026-11-28:** `decide(fields, trip_id, variant) → AgentResult`; `as_input()` feeds `rules.apply()`, `summary()` is `outputs["agent"]`. Automatic function calling is off: our loop runs each call against `policy.run_tool()`, logs it, and stops after 4 model calls (then `error` → `TOOL_ERROR`). `tool_calls` comes from what ran, not from the model. Tools + `response_schema` work together on Flash-Lite; reason codes are an enum of the §7.4 codes, because without it the model invented `VALID_TRIP`, `WITHIN_DATES`. Tools declared by hand (stable cache key), with the policy categories as `get_policy`'s enum. Each round cached under the whole conversation so far + variant + prompts + tools, so a cached run replays exactly and a CSV or prompt edit invalidates it. No vision fields → no call. Prompts: `agent_base_v1.txt` (tools, the 6 judgments, codes) + one short style file per variant. 17 unit tests in `tests/test_agent.py`
    - **Live, balanced, real vision v2 → agent → guardrails: 12/12 cases right** (c01, c13, c14, c19–c23, c27, c29, c07, c33). Always 2 rounds and 3 tools; median 3,050 tokens in and 144 out, €0.0012 and 1.6 s per receipt (vision + agent ≈ €0.0022, under NFR-2's €0.01). The 4 cases the code can't settle are caught: c19, c20 `CLIENT_MEAL_SUSPECTED`; c22, c23 `NOT_AN_INVOICE`; c29 adds `CITY_MISMATCH`
    - **Strict and lenient, same pipeline, on the 8 cases where style could matter** (c01, c13, c14, c19, c20, c22, c23, c29): **8/8 each.** The 3 variants agree on every case so far, because these cases are clear-cut. For the bandit (7.4) we will need borderline receipts where the arms differ: e.g. a city near but not in the destination, diners inferred at confidence ~0.7, a meal just over €100
    - **Free-tier quota:** after ~40 calls in a few minutes Gemini answered 429 "wait 38 s". The client doesn't wait that long (>20 s) → `TOOL_ERROR` → review, as designed, so nothing was paid wrongly. **The evaluation runs in phase 5 must pace their calls** (or split them across keys or days); finished rounds stay cached, so a rerun resumes
    - _Requirements: REQ-5_ · _Depends on: 2.1, 3.1_ · ~2.5 h

  - [x] 3.4 Wire up `pipeline.run(raw_input, variant=None)`
    - Parse the trip ID → quality → vision → (bandit) → agent → guardrails → record (§7.5)
    - Features never NaN
    - **Done 2026-11-29:** `pipeline.py` rewritten; the placeholder components are gone. The record has every `REQUIRED_FIELDS` field plus `trip_id`, `decision`, `amount_eur`, `reason_codes`, `variant`, `bandit_state`, `cache_hit`; `outputs` = quality, vision, agent, guardrails; `versions` = both models and prompts, variant, policy, rules, quality thresholds, bandit, price date. `input_summary` = `receipt image WxH, trip T-xxx`. Trip ID = after the last `__`, must match `T-\d{3}`, case ignored; none or unknown → `NO_TRIP`. Text, a missing file, a non-image or an unreadable image → `pipeline.InputError` (the app shows it, logs nothing). Vision runs even when the quality gate fails; the agent is skipped only without vision fields. `variant=None` → `choose_variant()`, which returns `balanced` / `not_built` until task 7; **`main.py` (reference, drift-demo) and `evaluate.py` now pass `EVAL_VARIANT`** (REQ-12.5). Features: brightness, contrast, blur, min_confidence, n_missing (of merchant, city, date, time, total, currency), is_eur, log_total (= log(1+total)); left out when missing. `vision.min_confidence()` now skips null fields (c25's missing date gave 0.0; `n_missing` counts it instead)
    - Minimal fixes so nothing breaks before 4.1 and 5.4: the App tab shows the decision and the agent's explanation, and turns `InputError` into `gr.Error`; `evaluate.is_correct()` compares the decision and the amount to the cent
    - 22 tests in `tests/test_pipeline.py`. Live on 6 cases (c01, c14, c20, c25, c27, c33): all right, every record passes `logbook.validate`. **`check.py` passes steps 1–3** (real request served in 5 s and logged with 7 features); step 4 waits for `monitoring/reference_features.csv` (task 6.1)
    - _Requirements: REQ-1.3, REQ-8, REQ-12.5_ · _Depends on: 2.3, 3.2, 3.3_ · ~1.5 h

- [ ] **4. App and logging** — *Sat 28*

  - [x] 4.1 App tab
    - `gr.Image(type="filepath")` + trip dropdown; temp copy `upload__<trip>.<ext>`
    - Show fields, decision, amount, codes, explanation, variant, cost and latency
    - "Reviewer: was this decision correct?" 👍/👎; keep `serve()` and `api_name="run"`
    - **Done 2026-11-29:** the "Check receipt" button takes the photo and the trip (dropdown of the 16 trips: `T-101 · Madrid · 2026-11-25 → 2026-11-27 · company car`), copies the photo byte for byte to a temporary `upload__<trip>.<ext>`, calls `serve()` and deletes the copy. `/run` is a separate event on the same image with one input, the photo whose name carries the trip, as `check.py --url` sends it. `image_mode=None` makes Gradio pass the upload through untouched, so the vision cache key matches the file on disk. Shown: a headline (✅ To pay €X, with the receipt total when capped / ⚠️ Pending review, "a person must check" + what would be paid / ❌ Rejected), each reason code with a plain-English line, the agent's explanation (plus any Gemini error, e.g. a missing `GEMINI_API_KEY`), the 11 fields with their confidences, and trip, variant, image check, latency, cost (vision and agent) and tokens. Feedback buttons "👍 Correct" / "👎 Not correct" under "Reviewer: was this decision correct?"; the last answer counts. The Monitoring tab is unchanged (6.2)
    - 12 tests in `tests/test_app.py` (serve() replaced). **Tried locally:** `/run` via `gradio_client` with `r05a__T-103.jpg` → To pay €26.67, capped (c14); in the browser, the Goiko photo uploaded as `IMG_goiko.jpg` on trip T-105 → Pending review, `CLIENT_MEAL_SUSPECTED`, 4 diners, 4.1 s, €0.0024; 👍 reached the feedback log; no temp copy left behind. `.claude/launch.json` (not committed) starts the app for the browser preview
    - _Requirements: REQ-1, REQ-7, REQ-9_ · _Depends on: 3.4_ · ~2 h

  - [x] 4.2 Extra log fields; `check.py` passes locally (with temporary eval files if needed)
    - _Requirements: REQ-8_ · _Depends on: 4.1_ · ~0.5 h
    - **Done 2026-11-29: `check.py --url` passes all 6 steps** (after the 6.3 fix; warnings only for human labels, REPORT.md's App URL and CONTRIBUTIONS.md, which are later tasks). The extra log fields (`trip_id`, `decision`, `amount_eur`, `reason_codes`, `variant`, `bandit_state`, `cache_hit`) are in the record since 3.4
    - **Free-tier quota:** offline runs set `llm.PATIENT = True` (`main.py`, `evaluate.py`): a 429 then waits for the quota (the 429's own delay, ≤90 s, ≤8 times per call) without using up the one retry, and the waits are left out of the recorded latency. The live app still fails fast (→ `TOOL_ERROR` → review). `main.py reference` needed 6 waits, `drift-demo` 5; no input failed
    - **Drift demo result: false alarm on the normal cases.** PSI on normal (threshold 0.865): brightness 3.47, contrast 1.96, blur 1.77, n_missing 1.10, log_total 1.46. On shifted (0.783): brightness 3.06, blur 2.06, is_eur 2.84, log_total 1.69 → fires, as it should. Medians and 10–90 % ranges of normal and reference are close (brightness 157 vs 135, blur 658 vs 616), so this is small-sample noise: 13 normal inputs (10 distinct photos: r15a ×3, r21a ×2) in 5 quantile bins leave bins empty, and `psi()` clips an empty share to 0.0001, so each empty bin adds ~1.5. One row per photo doesn't fix it (brightness still 3.44). **To fix in 6.3** (resampling, smoothing or fewer bins, more normal inputs), and justify in REPORT.md
    - `eval/cache/` now holds every Gemini answer of the reference, normal and shifted runs (178 files, 788 KB), so `check.py`'s drift step replays them for free

  - [ ] 4.3 Deploy
    - `check.py --url`; check memory on Render's Metrics page (< 512 MB) and live latency
    - _Requirements: REQ-18.1, NFR-1, NFR-3_ · _Depends on: 4.2_ · ~0.5 h
    - **Status 2026-11-29:** pushed `f23ce1a`; Render redeployed on its own (`autoDeployTrigger: commit`). The live page has the new App tab. `/run` via `gradio_client`, as `check.py --url` does: `r05a__T-103.jpg` → To pay €26.67 `OVER_CAP` from the committed cache (3.4 s app latency, 4.1 s round trip); `r12a__T-104.jpg` → Pending review `CLIENT_MEAL_SUSPECTED`, agent called live from Render (€0.0012, 2.1 s, 2.5 s round trip). After 6.3, **`check.py --url` passes all 6 steps** (the deployed app answered c01 in 5.4 s). **Still open:** memory on Render's Metrics page (needs the team's login)

- [x] **5. Evaluation** — *Sun 29*

  - [x] 5.1 Vision evaluation
    - Exact match, category accuracy, merchant CER, `is_receipt`; accuracy by confidence band → choose the threshold T
    - _Requirements: REQ-13.1, REQ-13.2_ · _Depends on: 1.2, 2.3_ · ~1.5 h
    - **Done 2026-11-29:** `evaluate.py vision` (also part of `main.py evaluate`) runs vision v2 on the 45 labelled photos → `eval/vision_results.csv` (label, prediction, confidence and score per field per photo) and `eval/vision_calibration.csv`. Null label = not on the receipt, so null = null is right; fields are scored only on receipts; merchant CER after `policy.normalise_merchant`. 15 tests in `tests/test_evaluate.py`
    - **Results (43 receipts, after the r07 label fix in 5.2):** total 100 %, date 95 %, time 91 %, category 100 %, currency 100 %, city 91 %, merchant CER 0.07; `is_receipt` 100 % (both photos of the fine caught). Phone photos (30): total and date 100 %. Photocopies (13): total 100 %, date 85 %, city 77 %. 8 pre-bills spotted. Live cost €0.0012 median per photo, 2.2 s median, 5.3 s p95
    - **Update 2026-11-29 (after 5.3):** 3 more receipts r29–r31 (labels only, no cases; agreed): El Castor and Crepes & Waffles proformas (pre-bills, 2 diners, waiters' names covered) and a €120 rehearsal-room invoice (Box in Box Music, personal; one photo, r31b made with `make_variants.mild_variant`). `document_type` and `diners` are now scored too. **49 receipts, 51 photos:** total 100 %, date 96 %, time 92 %, category 100 %, currency 100 %, city 92 %, document_type 100 %, diners 98 % (r16a only), merchant CER 0.07 (r29a reads the stylised logo as "EL CA?ON"). Calibration: 2 wrong of 246 values (the same two photocopy dates); T = 0.9 unchanged
    - **Errors in the fields the rules use (2 of 216 values, both photocopies, both at confidence 0.95):** r07a date 06-06 for 06-04 (the photocopy reads 06 or 08 Jun; c08 is rejected as personal anyway; its total 46.96 was right, the label was wrong, fixed in 5.2); **r10a: a made-up date (2020-10-25) on a photocopy whose date is cut off** → c26 would be rejected (date outside the trip) instead of reviewed for the missing date: no money paid wrongly, but a wrong rejection. Minor: times off by 1–2 min (r20b, r28a/b), city spellings, Alcobendas again on the cut r06a, no merchant on r24 (Adolfo Dominguez)
    - **T = 0.9** (`rules.CONFIDENCE_T`, agreed with the team). Accuracy by band: phone photos 100 % in every band; photocopies 17/19 at 0.95, 100 % elsewhere. [0.90, 0.95) holds 18 values, all right; below 0.9 only 3 values, too few to trust. Receipts sent to review with `LOW_CONFIDENCE`: T 0.6/0.8 → 0 of 43, **0.9 → 2**, 0.95 → 18, 0.96 → 33 (the first T that catches both errors). **For REPORT.md:** confidence doesn't flag these photocopy errors; low-resolution photocopies (an unclear digit in a date, a cut date made up) are the main known vision risk. A prompt fix (v3) would invalidate the vision cache and the reference features: left for Monday if there is time
    - Note: the agent's balanced prompt says "trust a field read with a confidence of 0.6 or more"; that is the agent's own judgement and is left as it is (changing it would invalidate the agent cache). The guardrails apply T = 0.9 on their own

  - [x] 5.2 Vision comparison (`eval/compare_vision.py`)
    - Roboflow over plain HTTP → `TotalPrice` box rate and confidence → crops → Gemini on the crop; Gemini on the full image
    - **Nice:** Tesseract (`spa`) on the crops
    - Writes `vision_comparison.csv`
    - _Requirements: REQ-13.3, REQ-13.4_ · _Depends on: 5.1_ · ~2.5 h (+1.5 h for Tesseract)
    - **Built 2026-11-29:** `uv run python eval/compare_vision.py` → `eval/vision_comparison.csv` (method × photo group) and `eval/vision_comparison_photos.csv` (one row per photo). Photos: the 43 labelled receipts (not the fine) + the 5 foreign receipts f01–f05 from the detector's own test split, labelled in `eval/foreign_labels.csv`, so the detector gets a fair chance. Agreed choices: the most confident `TotalPrice` box is cropped with 15 % padding; no box = wrong for methods 2–3 (also reported over photos with a box); Gemini reads the crop with a short total-only prompt `prompts/crop_total_v1.txt`; Gemini on the full image reuses the 5.1 cache; Tesseract 5.4 (`spa`, `--psm 6`, the best of modes 6/7/11 on these crops) takes the largest money-looking amount in its text. Roboflow answers are cached in `eval/cache/roboflow/` (committed, reruns need no key); a missing key or Tesseract skips those rows with a warning. 20 tests in `tests/test_compare_vision.py`
    - **With r29–r31 (49 Spanish receipts):** box on 63 %; totals right: Tesseract 45 % (22/49), Gemini on the crop 61 % (30/49), Gemini on the full image 100 % (49/49). Same conclusion; the numbers below are the first run on 43
    - **Results:** detector finds a `TotalPrice` box on **63 %** of the Spanish receipts (phone 60 %, photocopies 69 %), mean confidence 0.73, vs **100 %** on the 5 foreign ones (0.74). Total right on the Spanish receipts: detector + Tesseract **49 %** (21/43; 78 % when there is a box), detector + Gemini on the crop **61 %** (26/43; 96 % when there is a box), Gemini on the full image **100 %** (43/43). Foreign: Tesseract 2/5 (empty or garbled text on 3), Gemini on the crop and on the full image 5/5. Tesseract's misses are real OCR failures: empty text (r13, r14b), garbled digits ("7112_0" for 71,20 on r17a, "472 . .98" for 42,98 on r25b), the photocopy r03. It only draws boxes (no text, currency or tip), and it misses some receipts on both photos (r15, r18, r19, r24, r28), so a second photo doesn't help. Cost per photo: crop €0.00027 + Roboflow (free tier) vs full image €0.00125; median 2.0 s vs 2.2 s. On r07 it boxed the SUBTOTAL line and Gemini rightly returned null. **For REPORT.md:** finding the box is the first failure (37 % of our receipts get no box, a cap on methods 2–3); reading it is the second, where Tesseract loses another fifth and Gemini almost nothing; this backs D1. Setup: Tesseract via `winget install UB-Mannheim.TesseractOCR --interactive`; if the Spanish download fails, copy `spa.traineddata` from github.com/tesseract-ocr/tessdata into `C:\Program Files\Tesseract-OCR\tessdata\` (as administrator)
    - **Label fix (agreed 2026-11-29):** r07's crop and its item lines (22.99 + 19.99 + 3.98) say **46.96**, not 46.86 (the figure in the source file name). Fixed in `vision_labels.csv` and c08's baseline (`to_pay;46.96`); 5.1 rerun from the cache. The date (06 or 08 Jun) can't be told apart at this resolution, so the label stays 06-04

  - [x] 5.3 Agent evaluation
    - Labelled fields + trip × 3 variants → accuracy, confusion matrix, amount match → `agent_results.csv`
    - _Requirements: REQ-14_ · _Depends on: 1.5, 3.3_ · ~1 h
    - **Done 2026-11-29:** `evaluate.py agent` (also part of `main.py evaluate`) runs the 33 cases × strict / balanced / lenient on the *labelled* fields at confidence 1.0, with the case's trip and no quality failures → agent → guardrails → `eval/agent_results.csv` (99 rows: the agent's own recommendation and codes, the final decision and amount, `reward` per design §11 for the bandit prior in 7.1, tokens, €, seconds) and `eval/agent_confusion.csv` (3×3 per variant, final and agent's own). Agreed: score both, the final decision as the headline (the amount exists only after the guardrails, and the bandit rewards the final decision). 6 tests added to `tests/test_evaluate.py`
    - **New labels (agreed):** `document_type` and `diners` added to `eval/vision_labels.csv`, read by hand from every case photo with the vision prompt's own diners rules (printed count → per-person charge → smaller of drinks and mains → null). Pre-bills: r08, r13, r16, r17, r22; diners: r05 2, r08 2, r09 1, r11 4, r12 4, r17 2, r22 3; n01 `other`. Gemini v2 agrees on all but r16a (2 diners from two beers; label null). Judgement calls: r22 pre_bill (table + suggested tip, no invoice number), r11 invoice ("#08", no payment line), r04/r20 invoice (El Corte Inglés "justificante de pago" listing the items, not a bare card slip). None changes an expected decision
    - **Results (final decision):** strict **97 %** (32/33), balanced **100 %**, lenient **100 %**; amount exact 4/4, 5/5, 5/5; review rate 39 / 36 / 36 %; mean reward 0.788 / 0.818 / 0.818; no tool errors; €0.0012 and 1.5 s per case (median 2 rounds, ~3,200 tokens). Strict's miss: c14 (meal for 2, €59.50 on a day trip) sent to review for `OVER_CAP`, although the base prompt says never to review a meal only for the cap → €26.67 held back
    - **The agent's own recommendation:** 76 / 82 / 79 %. Every variant recommends review, not rejection, on the 6 hard rejections (dates outside the trip c09, c10, c12, c18; duplicate c16; the fine c33): the guardrails reject them, as designed. Strict and lenient recommend `rejected` for fuel on a train trip (c27), turned into review (`AGENT_REQUESTED_REVIEW`). **For REPORT.md:** with correct fields the agent + guardrails make no costly error (nothing wrongly paid); the agent is softer than the code on hard rules and the code is the safety net; variants differ only at the margin, so the bandit's prior will be nearly flat

  - [x] 5.4 End-to-end evaluation against the baseline
    - `is_correct()`; € leaked, € wrongly held back, wrong auto-approvals, safe automation rate, review rate, by kind → `results.csv`, `summary.md`
    - _Requirements: REQ-15_ · _Depends on: 1.5, 3.4_ · ~1.5 h
    - **Done 2026-11-29:** `evaluate.py cases` runs the 33 cases through `pipeline.run` with `balanced` and scores the product and the baseline (the `baseline` column: approve at face value) → `eval/results.csv` (one row per case: decision, amount, correct, money columns for both systems, reason codes, the agent's explanation for 5.5, live tokens/€/seconds per component for 5.6, the full `outputs` as JSON) and `eval/summary.md` (written by code: product vs baseline overall and by kind, definitions, wrong cases). **Agreed definition:** € leaked = paid on a case that should be rejected + paid above the right amount; money paid automatically on a case that needed a person is a separate "€ paid unchecked" column (some of it would be paid after the check). 3 tests added
    - **Results:** product **97 %** (32/33) vs baseline 12 %; **€0 leaked** vs €6,193.43; €0 paid unchecked vs €1,322.53; €0 held back; **0 wrong auto-approvals** vs 29; **safe automation 64 %** vs 12 %; review rate 33 %. By kind: normal 13/13, hard 6/6, review 10/11, out of scope 3/3. The one miss is **c26**: the cut photocopy r10a, where vision made up a date at confidence 0.95 (see 5.1) → `rejected` (DATE_OUTSIDE_TRIP) instead of review for the missing date; no money paid. Live cost €0.0024 per receipt (vision + agent), latency 4.0 s median, 8.2 s max (model time only; the app adds about 1 s)
    - **For REPORT.md:** the three Óptica glasses receipts (c05, c15, c17) are €5,035 of the baseline's €6,193 leaked; without them it is €1,158. Value at 6,000 receipts/month: 64 % safe automation × €7,500 ≈ €4,800/month of reviewer time, plus leakage avoided; the 33 % review rate is the price. Go with conditions: photocopies remain the known vision risk (c26)

  - [x] 5.5 LLM judge
    - `prompts/judge_v1.txt` rubric; 20+ labels by the team in `human_labels.csv`; agreement + Cohen's κ → `judge_results.csv`
    - _Requirements: REQ-16_ · _Depends on: 5.4_ · ~1.5 h
    - **Done 2026-11-30:** `evaluate.py judge` (also part of `main.py evaluate`) has Gemini (`gemini-3.5-flash-lite`, temperature 0) label each of the 33 explanations of `results.csv` good or bad, given the final decision and reason codes the reviewer sees, the explanation, and the facts (receipt fields, the tool results recomputed with `policy.run_tool`, and, from v2, the agent's rules) → `eval/judge_results.csv`, plus accuracy and Cohen's κ against `eval/human_labels.csv`. It also writes `eval/explanations_to_label.md`, the sheet the team labelled from (no judge answers in it). **Agreed:** judge against the *final* decision shown (not the agent's own); the team labelled on its own before seeing the judge. 6 tests added. Judge cost €0.012 for 33
    - **Team labels:** all 33 (32 good, 1 bad: c33, the fine, whose explanation talks about dates and the company car instead of "not a receipt"). The team chose to keep its labels rather than re-check rule 1 ("review" written under a rejection), so that difference is one of criteria
    - **Rubric v1 → v2:** v1 marked c19, c20, c30 bad for stating "3+ diners or over €100 → review", a rule that lives in the agent's prompt, not in the tool results the judge saw: a defect in the judge, so v2 also gets the agent's rules. Both: **79 % agreement (26/33), κ 0.18**. v2 fixes c19, c20, c30 but flips c11, c17, c25 to bad on weak grounds; we stop there rather than tune the judge on its own 33 test items
    - **Disagreements (v2):** c09, c16, c26 (the explanation says "requires review" under a rejection: rule 1, which the team didn't apply), c14 ("everything is within policy limits" when the cap cut €59.50 to €26.67: the rubric's own example), c11, c17, c25 (judge noise). κ is low partly because the team's labels are 97 % good, so chance agreement is high
    - **For REPORT.md:** (1) the explanations are mostly sound, but in 3–6 cases the agent writes "requires review" while the guardrails reject; fix for v2: show the guardrails' reason in the app next to the explanation, or tell the agent that rejections are final when a hard rule fires. (2) The judge (same small model as the agent) is not reliable enough to monitor explanations on its own (κ 0.18); use it only to flag explanations for a person. (3) Known limits raised while labelling: explanations aren't standardised (c09 cites the dates, c10 doesn't); alcohol isn't detected (the vision step reads totals, not lines; no policy rule); "outside Spain" has no reason code (c30, c31)

  - [x] 5.6 Cost and latency
    - Per component, median and p95; the monthly figure at 6,000 receipts
    - _Requirements: REQ-17_ · _Depends on: 5.4_ · ~0.5 h
    - **Done 2026-11-30:** `evaluate.py cost` (no model calls; the `cases` part also writes it) reads the `live` usage that every Gemini call recorded in `results.csv`, so cached runs report the real cost → a "Cost and latency" section in `eval/summary.md`: median, p95 and mean of tokens, € and seconds for vision, the agent (all its rounds) and the total, and the monthly figures. 2 tests added
    - **Results (33 cases):** vision 2,802 tokens, €0.00125, 2.2 s median (5.9 s p95); agent 3,190 tokens, €0.00115, 1.6 s (2.2 s p95); **total €0.0024 and 4.0 s per receipt** (7.2 s p95; model time, the app adds ~1 s on Render). **Per month at 6,000 receipts: €14.45 of Gemini** vs €7,500 of manual checking today; with the case set's 33 % review rate the reviewer still costs ~€2,500/month (the case set over-represents review cases on purpose, 12 of 33). One Gemini check is ~500× cheaper than one manual check (€1.25). Not included: hosting (Render free tier) and evaluation-only calls (judge €0.012 per run, Roboflow free tier)

  - [x] 5.7 Set the quality-gate thresholds from the reference set (about the 2nd percentile)
    - _Requirements: REQ-2.2_ · _Depends on: 1.6, 2.2_ · ~0.5 h
    - **Done 2026-11-30:** `receipts/quality.py` thresholds `ref-min-v1`: **brightness 60, contrast 20, blur 150, short side 200 px**, just below the worst reference photo (69.2, 21.6, 160.3, 252 px). **Agreed:** not the plain 2nd percentile (71, 23, 211, 254): with 32 photos it is the second-lowest value, so it sent 4 readable reference photos and 4 cases to review (c13, a to_pay case, among them) and split the photocopies (252–257 px) at random, although Gemini reads all of them correctly (5.1)
    - **Effect:** no reference, case or labelled photo fails; 8 of the 10 synthetic shifted photos fail (all dark and blurred ones); the sideways and tilted ones pass, and Gemini reads them. 5.4 rerun from the cache: unchanged (97 %, €0 leaked); drift demo still passes. 2 tests pin the thresholds to the data (every reference/case/labelled photo passes, every dark or blurred shifted photo fails). `summary.md` now names the thresholds version
    - **For REPORT.md:** the gate is a cheap safety net for photos Gemini can't be trusted on, set so it never costs a review on a readable photo; photocopies stay in (short side ≥ 200 px) because Gemini reads them; its real weakness is a cut photocopy (c26), which no image statistic can see

- [x] **6. Monitoring and drift** — *Sun 29*

  - [x] 6.1 `main.py reference` → commit `monitoring/reference_features.csv`
    - _Requirements: REQ-11.1_ · _Depends on: 1.6, 3.4, 5.7_ · ~0.25 h
    - **Done early, 2026-11-29 (during 4.2):** 32 rows × 7 features, none missing. The dependency on 5.7 doesn't hold: the quality thresholds decide pass/fail, not the features, and vision runs either way. Reference: brightness 69–211 (median 135), contrast 22–77 (51), blur 160–1549 (616), min_confidence 0.80–1.00, n_missing 0–2, all EUR, log_total 0.56–5.34. Rerun (free, from the cache) if 6.3 changes the features

  - [x] 6.2 Monitoring tab
    - Quality signals (review share, 👎 share, `min_confidence`, not-a-receipt share); queues per day; € auto-approved; alert thresholds
    - _Requirements: REQ-10.1, REQ-10.2, REQ-11.2, REQ-11.4_ · _Depends on: 4.1_ · ~2 h
    - **Done 2026-11-30:** "Quality over time" now plots the 4 signals per hour: share sent to review, share 👎 of rated, share not a receipt (`NOT_A_RECEIPT` in the reason codes) and the mean lowest field confidence (the template looked for `f_confidence`, which doesn't exist, so that line never showed). New: "Requests per day and decision" (stacked bars) and a "Queues per day" table (to_pay / pending_review / rejected and € approved automatically, by Madrid day). Summary adds rejected share, not-a-receipt share, € approved automatically and the prompt variant of the last request. `monitor.queues()`, `monitor.per_day()`; 6 tests added to `tests/test_monitor.py`. Checked in the browser on the local logs
    - **👎 alert: `THUMBS_DOWN_ALERT = 0.2`** (more than 20 % 👎 among the last 20+ rated requests). End to end the product was wrong on 1 of 33 (3 %); allowing live receipts to be harder, up to 10 % wrong, more than 4 👎 out of 20 happens by chance 4 % of the time (binomial), while a real fall to 30 % wrong fires 76 % of the time. **For REPORT.md**

  - [x] 6.3 Drift demo passes
    - Estimate the false-alarm rate by resampling; adjust discrete features if they cause false alarms
    - _Requirements: REQ-11.3, REQ-11.5_ · _Depends on: 1.7, 6.1_ · ~1 h
    - **Done 2026-11-29 (choices 1a, 2a, 3a, 4a, agreed with the team).** Measured by resampling the 32 reference photos (inputs with no drift): the template rule (an empty bin clipped to a share of 0.0001) raised an alert **72 %** of the time with 13 inputs; each empty bin added ~1.5 to the PSI. Alternatives tried: 3 bins (16 % false alarms, missed our own shifted photos), per-feature 99 % thresholds from resampling (5 %, still fired on normal brightness)
    - **1a** `monitor.psi()`: half a count added to every bin (Jeffreys smoothing, `PSI_SMOOTHING = 0.5`); the rule stays PSI > 0.25 and > 2 × chance. `monitor.false_alarm_rate()` measures it: **0.6 % with 10 inputs** (printed by the drift demo; REPORT.md quotes it). **2a** `main.drift_demo()` counts each photo once (`one_per_photo`): 13 normal cases → 10 photos (r15a ×3, r21a ×2 were repeats with other trips)
    - **Result:** normal quiet (highest: brightness 0.88 vs 1.05); shifted fires on `is_eur` 1.16 vs 0.78 (the 5 foreign receipts). **3a/4a, for REPORT.md:** our first photos (`a`) are brighter than the reference (second photos and variants): 8 of 13 normal photos are above the reference's 80th percentile. So brightness (0.783) and blur (0.768) on the shifted set land just at the threshold (0.783) without crossing it; the alarm rests on the foreign receipts. Without them, the 10 synthetic photos fire on blur alone in the resampling study. 7 tests in `tests/test_monitor.py`

- [ ] **7. Bandit (RL bonus)** — *Sun 29*

  - [x] 7.1 `receipts/bandit.py`
    - Reward mapping, posteriors rebuilt from the logs, Thompson choice
    - Prior from 5.3 → `monitoring/bandit_prior.json` (×0.2, `source: sim`)
    - Unit tests
    - _Requirements: REQ-12.1–12.4_ · _Depends on: 5.3_ · ~1.5 h
    - **Done 2026-11-30:** `reward(decision, feedback)`: 👍 on to_pay/rejected 1, 👍 on pending_review 0.5, 👎 0, unrated None. `posteriors(logs)` = prior + every rated live request (bandit_state ≠ `fixed`), recomputed on every request; the 90 % interval from 4,000 Beta draws (no scipy). `choose()` draws θ per arm and takes the largest; if the logs can't be read → prior only, `bandit_state: "prior_only"`. **Prior** (`uv run python -m receipts.bandit`, also written by `evaluate.py agent`): Beta(1, 1) + 0.2 × the 33 rewards of 5.3 → strict Beta(6.2, 2.4) mean 0.721, balanced and lenient Beta(6.4, 2.2) mean 0.744: nearly flat, as 5.3 predicted, so live ratings decide. 17 tests in `tests/test_bandit.py` (reward, prior = committed file, posteriors, fixed runs ignored, Thompson converges to the arm reviewers like, every arm explored on a flat history, the fallback)

  - [x] 7.2 Wire it into the live path
    - Show the variant in the App tab; Monitoring view: posterior means and intervals, selection share, `n_real`
    - _Requirements: REQ-12, REQ-10.3_ · _Depends on: 7.1, 6.2_ · ~1.5 h
    - **Done 2026-11-30:** `pipeline.choose_variant()` → `bandit.choose()` for `variant=None`; the record gets `bandit_state: "thompson"`, `versions.bandit = "thompson-v1"` and `outputs.bandit` (the draws and the posteriors used), so every choice can be traced; fixed-variant runs (evaluate, reference, drift demo) are untouched. App tab already showed the variant and state. Monitoring tab: "Prompt-variant bandit" with the posterior table (mean, 90 % interval, prior mean, simulated weight 6.6, `n_real`, mean real reward) and the share of requests per arm over time. **Loop checked locally:** `serve(r05a__T-103.jpg)` → Thompson picked balanced (draws strict 0.45, balanced 0.86, lenient 0.81) → To pay €26.67; 👍 → balanced α 6.9 → 7.9, `n_real` 1 → 2. `check.py` passes; 274 tests pass. Note: strict and lenient answers aren't in the committed cache, so a live request on those arms calls Gemini (~€0.0012)

  - [x] 7.3 Real feedback session on the live app
    - The team acts as reviewers, ≥30 rated requests; `export-logs`; posteriors before and after
    - _Requirements: REQ-12.6_ · _Depends on: 7.2, 4.3_ · ~1 h
    - **Status 2026-11-30 11:00:** pushed `0238cde`; Render serves the bandit (live `/run` on r15a/T-101 → To pay €18.54, variant balanced, state `thompson`). **Before:** the live logs hold 4 requests, 0 rated, so the posteriors are the prior (strict 0.721, balanced 0.744, lenient 0.744, `n_real` 0). Rating sheet: `eval/feedback_session.md` (the 33 cases: photo, trip, right answer; 👍 only if decision and amount match; ~20 s between receipts for the free tier; don't rate a `TOOL_ERROR`, rerun it). **Waiting for:** the team's ≥30 ratings, then `LOGS_DATABASE_URL` in `.env` (Render login) and `main.py export-logs` for the after. Caveat for REPORT.md: the session reuses the evaluation photos that the prior was built from (with labelled fields there, Gemini's here)
    - **Done 2026-11-30 (session 11:44–11:57 Madrid):** the team rated **32 requests** on the live app (the sheet's 33 cases, c10 skipped). Exported over a phone hotspot (the campus network blocks port 5432). Each request matched to its case by image size + trip (ambiguous ones by the sheet's order) → `eval/bandit_session.csv` (one row per rating: case, arm, decision, right, 👍/👎, reward, and the posterior mean, 90 % interval and `n_real` of every arm after it)
    - **Results:** 31/32 decisions right (97 %, the same as 5.4); the miss is again c26 (the cut photocopy, vision made up a date → rejected), rated 👎. **The ratings agree with the right answer on 32/32.** Picks: lenient 17, strict 8, balanced 7. Posterior mean before → after: **strict 0.721 → 0.765 (n_real 8), balanced 0.744 → 0.763 (7), lenient 0.744 → 0.777 (17)**; mean real reward 0.81 / 0.79 / 0.79; P(best) ≈ ⅓ each (0.33 / 0.32 / 0.34); every arm was right on every case it got, except lenient's c26
    - **For REPORT.md (the loop and its limits):** (1) the loop closes: ratings move the posteriors and the picks (lenient led early, 10 of the first 16 picks, then 7 of the last 16). (2) The arms can't be told apart, and the differences are about *which cases* each arm drew, not the prompt: the sheet put the automatic decisions (reward 1) first and the review cases (0.5) last, so lenient, ahead early, collected more review cases later and its mean fell from 0.88 to 0.78; reward depends on the case mix (a non-stationary, order-confounded reward). (3) Credit assignment: lenient's only 👎 (c26) is a vision error no prompt could fix, yet the arm pays for it. (4) Real vs simulated: 32 real ratings now outweigh the prior's 6.6 per arm. (5) Side effect in Monitoring: the session's photos (first photos, `a`) fired the **drift alert on brightness (PSI 1.27) and contrast (1.19)** against a threshold of 0.47, the brightness gap already seen in 6.3: an alarm on inputs the product handles fine (97 % right), worth showing as a false positive of the drift rule

  - [x] 7.4 Find a borderline receipt whose decision changes between arms, for the demo
    - _Requirements: REQ-12.6_ · _Depends on: 7.3_ · ~0.5 h
    - **Done 2026-11-30: c14, `r05a.jpg` on trip T-103** (photocopy; a €59.50 meal for 2 on a day trip). The only case of the 33 whose final decision changes with the arm in 5.3, and it holds end to end with Gemini's own fields: **strict → Pending review** ("the total exceeds the day trip meal cap of 26.67 EUR and requires human review"), **balanced and lenient → To pay €26.67** (capped by the guardrails). The right answer is to pay the cap: the base prompt says never to send a meal to review only for the cap, so strict is the one wrong here, and a reviewer's 👎 (or a 👍 worth 0.5) is exactly what the bandit should learn from. The 3 agent answers are now in `eval/cache/agent/`, so once pushed the live app replays them for free. Also c27 (fuel on a train trip): strict and lenient recommend `rejected`, balanced review; the guardrails make all three Pending review, so the final decision doesn't change
    - **Demo:** the app can't force an arm; upload `r05a.jpg`, pick T-103 and run it until the details line says *prompt variant strict* (about 1 run in 3), then once more for balanced or lenient. Or show this table from the notes
    - **Found on the way:** strict's review showed reason code **OK** ("Nothing to note") under *Pending review*: the agent's only code, `OVER_CAP`, is code-owned, so the guardrails drop it (`ignored_agent_codes`) and no review code was left. **Fixed (`rules-v2`, agreed):** when the agent recommends review and no other code explains it, the guardrails add `AGENT_REQUESTED_REVIEW` (the app now reads "The agent asked for a person to check: it would reject it, or it has a doubt the rules don't cover"). No decision or amount changes; of the 99 agent-evaluation rows only c14/strict changes its codes (patched in `eval/agent_results.csv`; a rerun from the cache would write 0 tokens, because cached answers report no usage, so the files were not regenerated). 2 tests added. And balanced's explanation says "everything is within policy limits" although the cap cut €59.50 to €26.67 (the judge's c14 finding in 5.5)

- [ ] **8. Ship** — *Mon 30*

  - [ ] 8.1 `check.py` and `check.py --url` in a **fresh clone**, with only the keys in `.env.example`
    - _Requirements: REQ-18.2_ · ~0.5 h

  - [ ] 8.2 REPORT.md: every section, numbers traced to the `eval/` files
    - Review rule and reviews per day; go / no-go / go with conditions; data licences; AI use
    - _Requirements: REQ-20, REQ-13, REQ-12.6_ · ~4 h

  - [ ] 8.3 CONTRIBUTIONS.md up to date
    - ~0.25 h

  - [ ] 8.4 **Stop deploying by 15:00**; `git tag final && git push --tags`; PR to `ami232/daiist-group-project`; Blackboard (PR link, app link, zip)
    - _Depends on: 8.1, 8.2_ · ~0.5 h

- [ ] **9. Presentation** — *Tue 1 – Thu 3 Dec*

  - [ ] 9.1 Demo script
    - One normal case, one case sent to review (or wrong), the Monitoring tab with drift and the bandit
    - Backup video; wake the app before presenting
    - ~2 h

  - [ ] 9.2 Walkthrough so every member can explain every part
    - ~1 h

---

## Requirement coverage

| Requirement | Tasks |
|---|---|
| REQ-1 Submit | 0.2, 3.4, 4.1 |
| REQ-2 Quality gate | 2.2, 5.7 |
| REQ-3 Vision | 2.1, 2.3, 2.4 |
| REQ-4 Privacy | 1.1, 1.4, 2.3, 3.4 |
| REQ-5 Agent | 3.1, 3.3 |
| REQ-6 Guardrails | 1.3, 3.2 |
| REQ-7 Show the decision | 4.1 |
| REQ-8 Logging | 3.4, 4.2 |
| REQ-9 Feedback | 4.1 |
| REQ-10 Monitoring | 6.2, 7.2 |
| REQ-11 Drift and alerts | 1.7, 6.1, 6.3 |
| REQ-12 Bandit | 3.4, 7.1–7.4 |
| REQ-13 Vision evaluation and comparison | 1.2, 5.1, 5.2 |
| REQ-14 Agent evaluation | 5.3 |
| REQ-15 End to end | 1.5, 5.4 |
| REQ-16 Judge | 5.5 |
| REQ-17 Cost | 0.4, 2.1, 5.6 |
| REQ-18 Deploy and reproducibility | 0.1, 0.3, 4.3, 8.1 |
| REQ-19 Data sets | 1.1, 1.5, 1.6, 1.7 |
| REQ-20 Report and decision | 8.2 |

## Effort per day (build + data)

| Day | Phases | ~Hours |
|---|---|---|
| Fri 27 | 0, 1.1–1.3, 2 | 12 |
| Sat 28 | 1.4–1.7, 3, 4 | 15 |
| Sun 29 | 5, 6, 7 | 20 (Tesseract included) |
| Mon 30 | 8 | 5 |

**Sunday is the overloaded day.** If Saturday slips, move 5.2 Tesseract and 7.2's charts to the cut list right away.
