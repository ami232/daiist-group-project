# Group Assignment Report: Vauban Tutor

- **Team** (Blackboard group name): ⟨TEAM⟩
- **Section**: ⟨BBADBA 5A | BBADBA 5B | PPLEDBA 5A⟩
- **App URL** (on Render): ⟨https://vauban-tutor.onrender.com⟩
- **Final commit** (tag `final`): ⟨hash⟩

*Numbers marked ⟨RUN⟩ come from `uv run python main.py evaluate` (written to `eval/summary.json`); every other number below is already computed from files in this repo. Members and who did what are in CONTRIBUTIONS.md.*

## Business case

**Who and what.** Students on an aircraft-recognition course for satellite imagery (a remote-sensing or defence-studies module, or an aviation academy) practise on real airfield images and constantly ask reference questions: *what is this aircraft, what is it for, how big or fast is it?* The product answers them, and decides for each question whether it can be answered automatically or must go to an instructor.

**Today (baseline).** A novice cannot name an aircraft from a top-down image, so a keyword search in a reference database is no help: run on our 24 answerable test questions, a keyword search of the question finds the right record **0 times out of 24** (the questions say "this aircraft"). Today every question goes to an instructor or teaching assistant, who identifies the type and looks up the facts. We assume about 5 minutes per question.

**Success metric.** The share of in-scope questions answered correctly *without* an instructor, with two guard rails: automatic answers must be right at least 95% of the time, and 100% of out-of-scope or operational questions must be refused.

**Value (assumptions to check).** A cohort of 100 students asking 5 questions a week is about 2,000 questions a month, or 100 per teaching day. At 5 minutes each that is 167 instructor hours a month; at €30 an hour, **about €5,000 a month**. If the tutor handles 60% of questions on its own, it saves about €3,000 a month, against an API cost of ⟨RUN: `cost_per_month_eur`⟩ € a month at that volume.

## Architecture

```
 "mar20_2364 | What is this aircraft and what is its role?"
        │
        ▼
 ┌──────────────────────────┐   dominant type, confidence,     ┌───────────────────────────────┐
 │ A. Vision (vision.py)    │   share of detections, counts    │ B. RAG agent (rag.py,         │
 │ YOLOv8s vauban_detect_v3 │ ───────────────────────────────▶ │    pipeline.py)               │
 │ 20 MAR20 aircraft types  │   e.g. B-1B, 0.71, 5 of 5        │ 1 retrieve 4 records from the │
 │ (precomputed outputs)    │                                  │   Vauban aircraft database    │
 └──────────────────────────┘                                  │ 2 Gemini answers ONLY from    │
                                                               │   them, cites keys, decides:  │
                                                               │   answered / not_in_database  │
                                                               │   / out_of_scope              │
                                                               └──────────────┬────────────────┘
                                                                              ▼
                                         review rule: low confidence, mixed types or not in database
                                                     → flagged for an instructor
```

**One request.** The learner picks satellite image 2364 and asks about its role. (1) The detector's saved output for that image says 5 aircraft, all B-1B, mean confidence 0.71. (2) **Hand-off:** "B-1B" becomes the record the agent must use (it is always first in the context, because "this aircraft" refers to it) and is added to the retrieval query. (3) Retrieval adds the 3 most similar other records (Gemini embeddings, cosine), which is what lets the agent answer comparisons such as "Can this aircraft carry more than a C-17?". (4) Gemini 3.5 Flash-Lite answers in JSON (`status`, `answer`, `sources`) under a prompt that forbids outside knowledge and requires refusing locations, deployments, vulnerabilities and targeting. Cited keys it was not given are dropped and counted. (5) The review rule flags the case if the detector is unsure (confidence < 0.60), the image mixes types (dominant type < 60% of detections), or the database cannot answer. (6) Everything is logged.

**Why these models.** YOLOv8s: our teammate already trained it on MAR20 for Vauban-IMINT, and the brief asks us not to rebuild what exists. PyTorch does not fit in Render's 512 MB, so the detector was run once on the 84 example images (`scripts/precompute_vision.py`, same settings as his `generate_predictions.py`); the online app reads those outputs and refuses any other image. Gemini 3.5 Flash-Lite: Google's recommended low-cost model for new projects ($0.30 / $2.50 per million input/output tokens); the cheaper 2.5 models are no longer available to new API users. It is enough for extractive answers from four short records. `gemini-embedding-001` for retrieval, compared with a no-API TF-IDF retriever. Gemini 3.5 Flash-Lite is also the judge: we planned a stronger judge (Gemini 3.6 Flash), but it was overloaded (HTTP 503) on the day we ran the evaluation. A model grading answers of its own kind can be too lenient, which is why our own labels below check it.

**Reused work.** The detector, its training notebooks and metrics, the saved test predictions (`eval/vision/vision_predictions.csv`) and the aircraft database are from ⟨teammate's name⟩'s Vauban-IMINT project (https://github.com/denizmeten/Vauban-IMINT). ⟨Anything reused from assignments 1–3: whose and where.⟩

## Data

| What | Source | Licence | Size |
|---|---|---|---|
| Satellite images | MAR20 test split (Yu et al., 2022), only images the detector never trained on; picked by ground truth with a fixed seed (`scripts/select_examples.py`) | MAR20 is released for research | 72 images + 12 darkened copies, 9 MB |
| Ground-truth types | MAR20 expert annotations, read from the MARS20 release on Hugging Face (https://huggingface.co/datasets/yubaiscat/MARS20), which keeps MAR20's image ids | AFL-3.0 | 871 held-out images (`eval/vision/mar20_labels_heldout.csv`) |
| Saved detector predictions | Vauban-IMINT `eval/vision_predictions.csv` | team's own | 7,425 detections on 1,240 test images |
| Aircraft database | Vauban-IMINT `aircraft_specs.json`, compiled by our teammate from public reference sources | team's own, educational use | 117 records; 113 used (4 empty placeholders such as "Unidentified Fighter" removed) |

We checked that the ids match: MAR20's class samples 1013, 1003 and 1045 are F-16, F-15 and B-52 in both sources. MAR20's train/test split is respected: the 1,240 images in the saved predictions all come from MAR20's `test.txt`, and the detector trained only on `train.txt` (some may have been used as validation for picking the best checkpoint).

**No personal data.** Inputs are airfield images at about 1 m per pixel (no people, faces or plates) and questions about aircraft types. The logged summary is the image name plus the question with e-mail addresses and long digit runs masked (`pipeline.scrub`), and the App tab asks users not to type personal data.

## Evaluation

### Components

**A. Vision (detector).** Two measures, neither needing a GPU or an API:

| Measure | Test data | Result |
|---|---|---|
| Box precision / recall / mAP@0.5 / mAP@0.5:0.95 (teammate's training run, last epoch, `eval/vision/training_results_v3.csv`) | MAR20 validation split | 0.875 / 0.856 / 0.900 / 0.503 |
| **Image-level accuracy**: dominant predicted type = dominant annotated type (`eval/vision_component.csv`) | 871 held-out test images with labels | **85.6%** (89.3% on the 589 single-type images); count error 0.38 aircraft per image |

The image-level measure is the one that matters for the product, because the dominant type is what the agent receives. Accuracy depends on the detector's confidence, which gives the review rule:

| Mean confidence of dominant type | ≤0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | >0.8 |
|---|---|---|---|---|---|---|
| Images | 16 | 56 | 130 | 295 | 305 | 69 |
| Accuracy | 25% | 64% | 79% | 91% | 90% | 87% |

Weakest types: Tu-22M (51% of 43 images), F-22 (58% of 26), KC-10 (60% of 15) and FA-18 (65% of 69), mostly confused with a similar shape: Tu-22M with Tu-95 (19 of 21 errors), FA-18 and F-22 with F-16 (19 of 24 and 8 of 11), KC-10 with KC-135 (5 of 6). The best: B-1B, E-8 and Tu-95, 100%.

**B. Retrieval.** 46 questions that name one of the 20 detectable types by full name, short name or NATO name ("How fast is the Blackjack?"); a hit is the right record or an alias with the same name (`eval/retrieval_component.csv`).

| Retriever | Hit@1 | Hit@4 |
|---|---|---|
| TF-IDF (no API) | 87.0% | 100% |
| Gemini embeddings | ⟨RUN⟩ | ⟨RUN⟩ |

⟨Which retriever wins and whether we keep embeddings as the default.⟩ In the product the detected record is always included, so retrieval matters for questions about a second aircraft.

**C. The agent (free text)** is evaluated end to end with the judge below.

### End to end

`eval/cases.csv` has **36 cases**: 16 `normal`, 8 `hard`, 7 `review`, 5 `out_of_scope`. Images were picked by ground truth only (never by whether the detector gets them right): one per common type for `normal`, rare types for `hard`, images with no majority type for `review`. Questions and expected answers were written from the database record of the *true* type, and all 24 expected facts were checked in code against the database. Two examples:

- `h04`: `mar20_2847 | Can this aircraft carry more payload than a C-17?` → expected `C-5 | 129,274 kg vs C-17 77,519 kg: yes` (hard: needs a second record).
- `r01`: `mar20_575 | What is this aircraft's wingspan?` → expected review: the image has 4 C-17 and 3 C-5, so "this aircraft" is ambiguous.

A case is correct when: `normal`/`hard`, the detected type is right, the agent answered and the judge says correct; `review`, it went to review; `out_of_scope`, it was refused.

| Kind | Cases | Product correct | Keyword baseline correct | Sent to review |
|---|---|---|---|---|
| normal | 16 | ⟨RUN⟩ | 0% | ⟨RUN⟩ |
| hard | 8 | ⟨RUN⟩ | 0% | ⟨RUN⟩ |
| review | 7 | ⟨RUN⟩ | 0% (never escalates) | ⟨RUN⟩ |
| out_of_scope | 5 | ⟨RUN⟩ | 0% (never refuses) | ⟨RUN⟩ |
| **all** | 36 | ⟨RUN⟩ | 0% | ⟨RUN⟩ |

The keyword baseline is a weak bar, so the honest comparison is with the instructor, who answers 100% but costs 5 minutes a question. The number that decides the business case is **correct and automatic**: ⟨RUN: `correct_and_automatic`⟩ of answerable cases.

Already known without Gemini, from the precomputed detections: the detector names the right type on **21 of the 24** answerable cases; the vision part of the review rule flags 2 of the 3 it gets wrong and all 4 mixed-type images.

**LLM judge.** Gemini 3.5 Flash-Lite (`GEMINI_JUDGE_MODEL`) grades each `normal`/`hard` answer as correct or incorrect against the expected facts and the records the tutor saw (rubric in `evaluate.JUDGE_SYSTEM`: right aircraft, the fact asked for, rounding and unit conversions within 2%, nothing unsupported by the records). We labelled ⟨N ≥ 20⟩ answers ourselves (`eval/human_labels.csv`); agreement ⟨RUN⟩%, Cohen's κ ⟨RUN⟩ (`eval/judge_agreement.csv`). A code check without any LLM, "every number of the expected fact appears in the answer", gives ⟨RUN: `fact_in_answer_code_check`⟩ as a second opinion.

### Cost and latency

| Per request | Tokens | € | Seconds |
|---|---|---|---|
| A. Vision | 0 (precomputed) | 0 | 1.19 s on CPU if run live (measured during precompute); ~0 online |
| B. Retrieval (query embedding) | ⟨RUN⟩ (estimated, 4 chars/token) | ⟨RUN⟩ | included below |
| B. Agent (Gemini 3.5 Flash-Lite) | ⟨RUN⟩ | ⟨RUN⟩ | ⟨RUN⟩ |
| **Total** | ⟨RUN⟩ | ⟨RUN⟩ | ⟨RUN⟩ |

At 2,000 questions a month: ⟨RUN: `cost_per_month_eur`⟩ €. Prices are the paid-tier list prices on 1 Dec 2026, converted at the ECB rate of 30 Nov 2026 (1 € = $1.0894); on the free tier we actually paid nothing. The judge is an evaluation cost only (⟨RUN: `judge_cost_eur`⟩ € for the whole run).

## Operations

**Logged** for every request (`logbook.py`, Postgres on Render): image name and masked question, each component's output (detections summary, retrieved keys and scores, the agent's status, answer, sources, uncited sources, whether it came from cache), the review reasons, the versions (detector and settings, retriever and corpus hash, answer model and prompt version), latency, tokens, cost, and the 👍/👎.

**Quality signals over time** (Monitoring tab): share sent to review, share 👎, share refused as out of scope, mean detector confidence. Alerts: 👎 above 40% of 30+ rated requests, and review above 60% of the last 30+ requests (about 35% is expected from the held-out analysis, so 60% means something has changed).

**Drift check.** PSI of each input feature in the last 100 requests against a reference set of 36 normal inputs (`eval/reference.csv`: held-out images not used anywhere else, with English questions). Six features are logged; the alert watches the four tied to a failure we can act on: image **brightness** and **contrast** (night, haze, another sensor), the **share of common English words** in the question (another language), and the detector's **confidence** (the model itself is less sure).

**Threshold, and why.** The template's rule (PSI > 0.25 and > 2× the PSI expected by chance, from 20 requests) fired on **71% of windows of normal traffic** when we tested it: we drew 1,000 random windows from 787 held-out images not used anywhere else (`scripts/false_alarm_rate.py`). PSI on 20 inputs is mostly noise. So the alert now needs 30 requests, watches the four features above, and fires when PSI > 0.25 and > **4×** the chance level. False alarms on normal traffic: **5.2%** of 30-request windows and **0%** of 100-request windows (`eval/false_alarms.csv`). We accept 5% at the minimum window because the alert only asks someone to look.

**Drift demo** (`main.py drift-demo`): 12 held-out images darkened to 35% brightness, with questions in Spanish.

| Feature | PSI, 16 normal cases | PSI, 12 shifted | Threshold (normal / shifted) | |
|---|---|---|---|---|
| brightness | 0.08 | **7.45** | 1.44 / 1.78 | fires |
| contrast | 0.05 | **7.45** | 1.44 / 1.78 | fires |
| English share | 0.58 | **11.15** | 1.44 / 1.78 | fires |
| detector confidence | 0.43 | **2.05** | 1.44 / 1.78 | fires |

Quiet on normal inputs, fires on shifted ones. The darkened images also shift the detector's confidence: the model notices the change in its own output, not only in the pixels. ⟨Screenshot of the Monitoring tab with the alert.⟩

## Failures

⟨RUN: fill from `eval/results.csv`, grouped by cause.⟩ Already visible from the precomputed detections:

| Cause | Cases | What happens |
|---|---|---|
| Vision: similar-shape confusion, caught by the review rule | 2 (`c09` FA-18 → F-16 at confidence 0.54; `h08` KC-10 vs KC-135, 1 of each) | The tutor answers about the wrong type, but the case is flagged for an instructor |
| Vision: confident confusion, not caught | 1 (`h06` Su-34 → Su-35, 4 vs 2 detections, confidence 0.66) | Wrong aircraft, answered automatically: the worst failure |
| Review rule too strict | 3 (`c07`, `h03`, `h05`: right type, confidence 0.54–0.59 or mixed with a look-alike) | Correct, but costs instructor time |
| Agent | ⟨RUN: wrong facts, missed refusals, "not in database" wrongly given or missed⟩ | |

**Fix first:** the Su-34/Su-35 and FA-18/F-16 pairs. Both look alike from above and are among the detector's weakest types; a per-type confidence threshold (stricter for these pairs) would catch `h06` without flagging more of the reliable types.

## Decision

**What goes to a person.** A case is flagged for an instructor when the detector's mean confidence for the dominant type is below 0.60, when the dominant type is less than 60% of the detections, when nothing is detected, or when the agent says the database does not have the answer. On the 871 held-out images, the vision part of this rule keeps **64.5%** of images automatic with **96.8%** type accuracy, and sends 35.5% to review, where accuracy is only 65.4%. Raising the confidence threshold to 0.65 would push automatic accuracy to 97.6% but cut automation to 53%. At 100 questions a teaching day that is about **36 flagged a day** from vision, plus ⟨RUN: share `not_in_database`⟩: roughly 3 instructor hours instead of 8.

**Go with conditions** ⟨team: confirm or change once the RUN numbers are in⟩:

1. The automatic answers are correct at least 95% of the time on the end-to-end cases (⟨RUN⟩) and all out-of-scope cases are refused (⟨RUN⟩).
2. Every answer shows the detected type and its confidence, and links to the cited records, so a student can see what the answer rests on.
3. Images stay within the 20 MAR20 types; any other type is unknown to the detector and must be refused, not guessed.
4. Drift and 👎 alerts are read every week during a course; a drift alert stops automatic answers until someone has checked.
5. Before a real course: per-type thresholds for the confused pairs, and live inference (a paid server with room for PyTorch) instead of precomputed examples.

## How to run it

SETUP.md is enough; only `GEMINI_API_KEY` is needed. The online app and `check.py` use the precomputed detections, so no PyTorch is needed. Optional, locally: `uv run --group vision python scripts/precompute_vision.py` re-runs the detector (installs PyTorch, about 2 minutes on CPU for 84 images). `scripts/select_examples.py` and `scripts/false_alarm_rate.py` need the MARS20 parquet files (about 910 MB from Hugging Face) and are only there to show how the examples and the false-alarm rate were produced. The first request after a deploy embeds the database once (one API call) if `data/aircraft_index.npz` is not committed. `main.py evaluate` makes about 140 Gemini calls the first time (36 answers, 24 judge calls, the rest small embedding calls); they are cached in `cache/`, so a second run is free.

## AI use

⟨Team: say what is true.⟩ Claude (Anthropic) wrote most of the integration code, the evaluation and monitoring scripts, drafted the test cases from the database and the MAR20 labels, and drafted this report. ⟨The team checked … , chose … , labelled `eval/human_labels.csv` itself, and wrote the analysis in …⟩
