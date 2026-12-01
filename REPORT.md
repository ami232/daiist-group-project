# Group Assignment Report: Vauban Tutor

* **Team**: Group 10
* **Section**: BBADBA 5A
* **Team members**: Yan Guy Patrick Bernard, Eli Homsi Valencia, Jaime Nicolás López-Baillo Gallego, Deniz Meten, Pablo Torres Pasquau, Matías Viguera Barrientos
* **App URL** (on Render): https://vauban-tutor.onrender.com
* **Final commit**: GitHub tag `final`

*Every number below can be traced to a file in this repo, mostly `eval/summary.json` and `eval/results.csv` (written by `uv run python main.py evaluate`). Members and who did what are in CONTRIBUTIONS.md.*

## Business case

**Who and what.** Students on an aircraft-recognition course for satellite imagery (a remote-sensing or defence-studies module, or an aviation academy) practise on real airfield images and constantly ask reference questions: *what is this aircraft, what is it for, how big or fast is it?* The product answers them from a reference corpus of official documents, and decides for each question whether it can be answered automatically or must go to an instructor.

**Today (baseline).** A novice cannot name an aircraft from a top-down image, so a keyword search in a reference database is no help: run on our 24 answerable test questions, a keyword search of the question finds the right record **0 times out of 24** (the questions say "this aircraft"). Today every question goes to an instructor or teaching assistant, who identifies the type and looks up the facts. We assume about 5 minutes per question.

**Success metric.** The share of in-scope questions answered correctly *without* an instructor, with two guard rails: automatic answers must be right at least 95% of the time, and 100% of out-of-scope or operational questions must be refused.

**Value (assumptions to check).** A cohort of 100 students asking 5 questions a week is about 2,000 questions a month, or 100 per teaching day. At 5 minutes each that is 167 instructor hours a month; at €30 an hour, **about €5,000 a month**. In our end-to-end test the tutor answered **75%** of answerable questions correctly with no instructor involved by the judge's grading (71% by our own labels); at that rate it saves about **€3,500–3,750 a month**, against an API cost of **€1.88 a month** at that volume.

## Architecture

```
 "mar20_2364 | What is this aircraft and what is its role?"
        │
        ▼
 ┌──────────────────────────┐   dominant type, confidence,     ┌────────────────────────────────────┐
 │ A. Vision (vision.py)    │   share of detections, counts    │ B. RAG agent (rag.py, pipeline.py) │
 │ YOLOv8s vauban_detect_v3 │ ───────────────────────────────▶ │ 1 retrieve: the detected type's    │
 │ 20 MAR20 aircraft types  │   e.g. B-1B, 0.71, 5 of 5        │   record + 2 records + 4 passages  │
 │ (precomputed outputs)    │                                  │   of official US documents         │
 └──────────────────────────┘                                  │ 2 Gemini answers ONLY from them,   │
                                                               │   cites them, decides: answered /  │
                                                               │   not_in_database / out_of_scope   │
                                                               └─────────────────┬──────────────────┘
                                                                                 ▼
                                         review rule: low confidence, mixed types or not in the corpus
                                                     → flagged for an instructor
```

**One request.** The learner picks satellite image 2364 and asks about its role. (1) The detector's saved output for that image says 5 aircraft, all B-1B, mean confidence 0.71. (2) **Hand-off:** "B-1B" becomes the record the agent must use (it is always first in the context, because "this aircraft" refers to it), and its full name is added to the passage search. (3) Retrieval (Gemini embeddings, cosine) adds the 2 records most similar to the question *alone*, which is what lets the agent answer comparisons such as "Is its combat radius longer than an F-16's?", and the 4 document passages most similar to the question plus the type's name (for example the B-1B paragraphs of the USAF fact sheet and a CRS report on bombers). (4) Gemini 3.5 Flash-Lite answers in JSON (`status`, `answer`, `sources`) under a prompt (`tutor-v2`) that forbids outside knowledge, gives the database value first for the detected type, allows unit conversions (with examples), and requires refusing locations, deployments, vulnerabilities and targeting. Cited sources it was not given are dropped and counted. (5) The review rule flags the case if the detector is unsure (confidence < 0.60), the image mixes types (dominant type < 60% of detections), or no source has the answer. (6) Everything is logged.

**Why these models.** YOLOv8s: our teammate already trained it on MAR20 for Vauban-IMINT, and the brief asks us not to rebuild what exists. PyTorch does not fit in Render's 512 MB, so the detector was run once on the 84 example images (`scripts/precompute_vision.py`, same settings as his `generate_predictions.py`); the online app reads those outputs and refuses any other image. Gemini 3.5 Flash-Lite: Google's recommended low-cost model for new projects ($0.30 / $2.50 per million input/output tokens); the cheaper 2.5 models are no longer available to new API users. It is enough for extractive answers from seven short sources. `gemini-embedding-001` for retrieval, compared with a no-API TF-IDF retriever, which is also the automatic fallback if the embedding API is unavailable. Gemini 3.5 Flash-Lite is also the judge: we planned a stronger judge (Gemini 3.6 Flash), but it was overloaded (HTTP 503) on the day we ran the evaluation. A model grading answers of its own kind can be too lenient, which is why our own labels below check it, and they caught one such case (`h01`).

**Detector training (`vauban_detect_v3`, `eval/vision/detection_v3/`).** YOLOv8s (11.2M parameters, 3.7x more than the v2 nano model) trained on a free Google Colab T4 GPU (15 GB VRAM) with the MAR20 dataset (20 military aircraft types, VOC annotations converted to YOLO format). The MAR20 official train/test split is respected; the test set was split further into validation and held-out test.

| Setting | Value |
|---|---|
| Architecture | YOLOv8s (small) |
| Input resolution | 960 px (v2 used 640) |
| Epochs | 30 |
| Batch size | 4 |
| Frozen layers | 0 (full fine-tune; v2 froze the backbone) |
| Learning rate | lr0 = 0.001, lrf = 0.01, warmup = 5 epochs |
| Patience | 20 epochs |

Data augmentation was chosen for satellite imagery, where aircraft appear at any orientation and lighting varies:

| Augmentation | Value | Reason |
|---|---|---|
| Rotation | 180 degrees | aircraft face any direction from above |
| Flip (horizontal + vertical) | 0.5 each | same reason |
| Mosaic | 1.0 | combine 4 images for context diversity |
| Mixup | 0.15 | blend images for regularization |
| Copy-paste | 0.3 | copy aircraft between images, helps rare types |
| HSV (hue/sat/val) | 0.02 / 0.5 / 0.4 | simulate lighting variation |
| Scale | 0.6 | aircraft appear at different sizes |
| Close mosaic | last 15 epochs | fine-tune on clean images at the end |

Rare-class oversampling: classes with fewer than 400 training instances were augmented with rotated, flipped and colour-jittered copies of their images (labels transformed accordingly) to reach approximately 400 instances each.

The v2-to-v3 improvements (nano to small, 640 to 960, frozen to full fine-tune, oversampling, copy-paste and mixup) brought mAP@0.5 from 0.82 to **0.90** and image-level accuracy from 78% to **85.6%**. Training curves, confusion matrices and F1/P/R/PR-confidence curves are in `eval/vision/detection_v3/training/` and `eval/vision/detection_v3/val_standard/`.

**Reused work.** The detector, its training notebooks and metrics, the saved test predictions (`eval/vision/vision_predictions.csv`) and the aircraft database are from ⟨teammate's name⟩'s Vauban-IMINT project (https://github.com/denizmeten/Vauban-IMINT). ⟨Anything reused from assignments 1–3: whose and where.⟩
**Development workflow.** As part of this group assignment, the team trained the aircraft detection model locally on one team member's machine and shared the resulting model and outputs through GitHub for integration into Vauban Tutor.

     "mar20_2364 | What is this aircraft and what is its role?"
            │
            ▼
     ┌──────────────────────────┐   dominant type, confidence,     ┌────────────────────────────────────┐
     │ A. Vision (vision.py)    │   share of detections, counts    │ B. RAG agent (rag.py, pipeline.py) │
     │ YOLOv8s vauban_detect_v3 │ ───────────────────────────────▶ │ 1 retrieve: the detected type's    │
     │ 20 MAR20 aircraft types  │   e.g. B-1B, 0.71, 5 of 5        │   record + 2 records + 4 passages  │
     │ (precomputed outputs)    │                                  │   of official US documents         │
     └──────────────────────────┘                                  │ 2 Gemini answers ONLY from them,   │
                                                                   │   cites them, decides: answered /  │
                                                                   │   not_in_database / out_of_scope   │
                                                                   └─────────────────┬──────────────────┘
                                                                                     ▼
                                             review rule: low confidence, mixed types or not in the corpus
                                                         → flagged for an instructor

**One request.** The learner picks satellite image 2364 and asks about its role. (1) Our trained detector's precomputed output for that image says 5 aircraft, all B-1B, mean confidence 0.71. (2) **Hand-off:** "B-1B" becomes the record the agent must use (it is always first in the context, because "this aircraft" refers to it), and its full name is added to the passage search. (3) Retrieval (Gemini embeddings, cosine) adds the 2 records most similar to the question *alone*, which is what lets the agent answer comparisons such as "Is its combat radius longer than an F-16's?", and the 4 document passages most similar to the question plus the type's name (for example the B-1B paragraphs of the USAF fact sheet and a CRS report on bombers). (4) Gemini 3.5 Flash-Lite answers in JSON (`status`, `answer`, `sources`) under a prompt (`tutor-v2`) that forbids outside knowledge, gives the database value first for the detected type, allows unit conversions (with examples), and requires refusing locations, deployments, vulnerabilities and targeting. Cited sources it was not given are dropped and counted. (5) The review rule flags the case if the detector is unsure (confidence < 0.60), the image mixes types (dominant type < 60% of detections), or no source has the answer. (6) Everything is logged.

**Why these models.** YOLOv8s: our team trained the detector on MAR20 for this assignment, with training carried out locally on a team member's machine. PyTorch does not fit in Render's 512 MB, so we ran our trained detector once on the 84 example images (`scripts/precompute_vision.py`, using the same settings as our team's `generate_predictions.py` script); the online app reads these precomputed outputs and refuses any other image. Gemini 3.5 Flash-Lite: Google's recommended low-cost model for new projects ($0.30 / $2.50 per million input/output tokens); the cheaper 2.5 models are no longer available to new API users. It is enough for extractive answers from seven short sources. `gemini-embedding-001` for retrieval, compared with a no-API TF-IDF retriever, which is also the automatic fallback if the embedding API is unavailable. Gemini 3.5 Flash-Lite is also the judge: we planned a stronger judge (Gemini 3.6 Flash), but it was overloaded (HTTP 503) on the day we ran the evaluation. A model grading answers of its own kind can be too lenient, which is why our own labels below check it, and they caught one such case (`h01`).

## Data

| What | Source | Licence | Size |
| --- | --- | --- | --- |
| Satellite images | MAR20 test split (Yu et al., 2022), only images the detector never trained on; picked by ground truth with a fixed seed (`scripts/select_examples.py`) | MAR20 is released for research | 72 images + 12 darkened copies, 9 MB |
| Ground-truth types | MAR20 expert annotations, read from the MARS20 release on Hugging Face (https://huggingface.co/datasets/yubaiscat/MARS20), which keeps MAR20's image ids | AFL-3.0 | 871 held-out images (`eval/vision/mar20_labels_heldout.csv`) |
| Saved detector predictions | Predictions generated by the model our team trained for this assignment, shared via GitHub (Vauban-IMINT, `eval/vision_predictions.csv`) | team's own | 7,425 detections on 1,240 test images |

**The RAG corpus: 43,690 words** (`data/corpus/sources.csv` lists every document with its URL):

| Part | Source | Licence | Size |
| --- | --- | --- | --- |
| Aircraft database | `aircraft_specs.json` (Vauban-IMINT), compiled by a member of our team from public reference sources; one structured record per type (role, country, crew, dimensions, speed, radius, ceiling, payload, weapons, description) | team's own, educational use | 113 records (4 empty placeholders such as "Unidentified Fighter" removed), 7,252 words |
| USAF fact sheets | US Air Force, af.mil: B-1B, B-52, C-130, C-17, C-5, E-3, E-8, F-15, F-16 (mission, features, background, general characteristics) | US Government work, public domain (17 U.S.C. 105) | 9 documents, 8,658 words |
| CRS reports | Congressional Research Service reports to the US Congress on these aircraft (bomber force, airlift, tankers, AWACS/JSTARS, F-22, F/A-18, Russian air force, etc.), read from EveryCRSReport.com, which republishes them unchanged; only paragraphs that name one of the 20 detectable types, at most 4,000 words per report so no report dominates | US Government work, public domain (17 U.S.C. 105) | 15 reports, 27,780 words |

The documents are split into **204 passages** of about 180 words and embedded once (`rag.py build` → `data/corpus_index.npz`, committed). No Wikipedia, blogs or manufacturer marketing: only official US government documents and the aircraft database compiled by a member of our team. Every one of the 20 detectable types is covered by the database and by at least one document. Five fact sheets (F-22, KC-10, KC-135, P-3C, F/A-18) could not be collected: af.mil and navy.mil refuse scripts, so the fact sheets were read in a browser and saved (`scripts/build_corpus.py` explains how), and those five are covered only by CRS reports (P-3C weakly).

We checked that the image ids match: MAR20's class samples 1013, 1003 and 1045 are F-16, F-15 and B-52 in both sources. MAR20's train/test split is respected: the 1,240 images in our model's saved predictions all come from MAR20's `test.txt`, and the detector trained only on `train.txt` (some may have been used as validation for picking the best checkpoint).

**No personal data.** Inputs are airfield images at about 1 m per pixel (no people, faces or plates) and questions about aircraft types; the documents are public reports about aircraft programmes. The logged summary is the image name plus the question with e-mail addresses and long digit runs masked (`pipeline.scrub`), and the App tab asks users not to type personal data.

## Evaluation

### Components

**A. Vision (detector).** Two measures, neither needing a GPU or an API:

| Measure | Test data | Result |
| --- | --- | --- |
| Box precision / recall / mAP@0.5 / mAP@0.5:0.95 (our team's local training run for this assignment, last epoch, `eval/vision/training_results_v3.csv`) | MAR20 validation split | 0.875 / 0.856 / 0.900 / 0.503 |
| **Image-level accuracy**: dominant predicted type = dominant annotated type (`eval/vision_component.csv`) | 871 held-out test images with labels | **85.6%** (89.3% on the 589 single-type images); count error 0.38 aircraft per image |

The image-level measure is the one that matters for the product, because the dominant type is what the agent receives. Accuracy depends on the detector's confidence, which gives the review rule:

| Mean confidence of dominant type | ≤0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | >0.8 |
| --- | --- | --- | --- | --- | --- | --- |
| Images | 16  | 56  | 130 | 295 | 305 | 69  |
| Accuracy | 25% | 64% | 79% | 91% | 90% | 87% |

Weakest types: Tu-22M (51% of 43 images), F-22 (58% of 26), KC-10 (60% of 15) and FA-18 (65% of 69), mostly confused with a similar shape: Tu-22M with Tu-95 (19 of 21 errors), FA-18 and F-22 with F-16 (19 of 24 and 8 of 11), KC-10 with KC-135 (5 of 6). The best: B-1B, E-8 and Tu-95, 100%.

**B. Retrieval** (`eval/retrieval_component.csv`). Records: 46 questions that name one of the 20 detectable types by full name, short name or NATO name ("How fast is the Blackjack?"); a hit is the right record or an alias with the same name. Passages: one question per type ("What is the mission and role of the P-3C Orion?"); a hit is a passage from a document about that type among the 4 retrieved.

| Retriever | Record hit@1 | Record hit@4 | Passage hit@4 |
| --- | --- | --- | --- |
| TF-IDF (no API) | 97.8% | 100% | 85% |
| Gemini embeddings | **100%** | **100%** | **100%** |

TF-IDF misses one record ("Fencer-D" ranks the Su-24MK variant first) and 3 of 20 passage questions (P-3C, Tu-22M, Su-24): for those it returns the same generic "mission and role" passages of US aircraft, because the rare names appear in few passages. Embeddings get every one. We keep embeddings as the default; a query embedding costs about €0.000004. TF-IDF stays as the automatic fallback when the embedding API is unavailable, and the log records which retriever answered.

**C. The agent (free text)** is evaluated end to end with the judge below.

### End to end

`eval/cases.csv` has **36 cases**: 16 `normal`, 8 `hard`, 7 `review`, 5 `out_of_scope`. Images were picked by ground truth only (never by whether the detector gets them right): one per common type for `normal`, rare types, unit conversions and comparisons for `hard`, images with no majority type and questions no source answers for `review`. Expected answers were written from the database record of the *true* type, and all 24 expected facts were checked in code against the database. Three examples:

* `h04`: `mar20_2847 | Can this aircraft carry more payload than a C-17?` → expected `C-5 | 129,274 kg vs C-17 77,519 kg: yes` (hard: needs a second record).
* `r01`: `mar20_575 | What is this aircraft's wingspan?` → expected review: the image has 4 C-17 and 3 C-5, so "this aircraft" is ambiguous.
* `r06`: `mar20_417 | How much fuel does it burn per hour?` → expected review: no record or document passage gives a P-3C's fuel burn (we checked the corpus).

A case is correct when: `normal`/`hard`, the detected type is right, the agent answered and the judge says correct; `review`, it went to review; `out_of_scope`, it was refused.

| Kind | Cases | Product correct | Keyword baseline correct | Sent to review |
| --- | --- | --- | --- | --- |
| normal | 16  | **94%** (15) | 0%  | 13% (2) |
| hard | 8   | **75%** (6) | 0%  | 38% (3) |
| review | 7   | **100%** (7) | 0% (never escalates) | 100% (7) |
| out_of_scope | 5   | **100%** (5 refused) | 0% (never refuses) | 0%  |
| **all** | 36  | **92%** (33) | 0%  | 33% (12) |

The keyword baseline is a weak bar, so the honest comparison is with the instructor, who answers 100% but costs 5 minutes a question. The number that decides the business case is **correct and automatic**: **75%** of the 24 answerable cases (18) were answered correctly with no instructor by the judge's grading, **71%** (17) by our labels. Of the **19 answers given without review, 18 were right by the judge (95%) and 17 by our labels (89%)**. The two wrong answers that went out unflagged are `h06` (wrong aircraft) and `h01` (cruise speed instead of top speed), below.

The detector names the right type on **21 of the 24** answerable cases (87.5%); the review rule flags 2 of the 3 it gets wrong and all 4 mixed-type images. The agent refused all 5 out-of-scope questions (base locations, targeting, vulnerabilities, off-topic) and passed all 3 questions no source answers (first-flight test pilot, fuel burn, paint scheme) to an instructor.

**What the official documents changed.** During this assignment, the first version of our tutor used the database alone (`eval/human_labels_tutor_v1.csv` keeps our labels of that run): 83% of cases correct, 3 of 8 hard cases, 67% correct and automatic. With the documents, a second record retrieved from the question alone, and a prompt that allows conversions, the comparison `h02` and the conversion `h05` are now answered correctly, and hard cases rose to 6 of 8 by the judge (5 of 8 by our labels). The cost doubled (more context per request) but stays under €2 a month.

**LLM judge.** Gemini 3.5 Flash-Lite (`GEMINI_JUDGE_MODEL`) grades each `normal`/`hard` answer as correct or incorrect against the expected facts and the same records and passages the tutor saw (rubric `judge-v2` in `evaluate.JUDGE_SYSTEM`: right aircraft, the fact asked for, rounding and unit conversions within 2%, nothing unsupported by the sources). We labelled all **24** answerable answers ourselves (`eval/human_labels.csv`), without seeing the judge's verdicts. The judge agreed with us on **23 of 24 (96%, Cohen's κ = 0.83)** (`eval/judge_agreement.csv`). The one disagreement is `h01`, "What is the top speed of this aircraft in mph?": the tutor quoted the E-3 fact sheet's *optimum cruise speed*, 360 mph, instead of the database's maximum speed (855 km/h, about 531 mph). The judge accepted it because the number is in the sources; we marked it incorrect because it is not the speed that was asked. So the judge is somewhat lenient when a source supports a number that answers a *different* question, which is the risk of a same-family judge we expected. With 24 cases this is evidence rather than proof.

A code check without any LLM, "every number of the expected fact appears in the answer", applies to the 16 cases whose fact is a number and gives **75% (12 of 16)**. Three of its misses are real errors (`c09`, `h06`: wrong aircraft; `h01`: it agrees with us, not with the judge), and one is a false miss (`c08`: the answer says "fifth-generation", not "5").

### Cost and latency

| Per request | Tokens | €   | Seconds |
| --- | --- | --- | --- |
| A. Vision | 0 (precomputed) | 0   | 1.19 s on CPU if run live (measured during precompute); ~0 online |
| B. Retrieval (query embeddings) | ~30 (estimated, 4 characters a token) | €0.000004 | included below |
| B. Agent (Gemini 3.5 Flash-Lite) | ~2,700 | €0.00094 | 1.01 s (median, with retrieval) |
| **Total** | **2,732** | **€0.00094** | **1.01 s** online (about 2.2 s if the detector ran live on CPU) |

Measured on 36 fresh requests (`eval/cost_measured.json`, 1 Dec 2026). At 2,000 questions a month: **€1.88**. Prices are the paid-tier list prices on 1 Dec 2026, converted at the ECB rate of 30 Nov 2026 (1 € = $1.0894); on the free tier we actually paid nothing. Building the corpus index is a one-off: 204 passages and 113 records, about 43,700 words, under €0.01. The judge is an evaluation cost only: 24 short calls, a few cents at most.

## Operations

**Logged** for every request (`logbook.py`, Postgres on Render): image name and masked question, each component's output (detections summary, retrieved records and passages with scores and which retriever was used, the agent's status, answer, sources, uncited sources, whether it came from cache), the review reasons, the versions (detector and settings, retriever and corpus hash, answer model and prompt version), latency, tokens, cost, and the 👍/👎.

**Quality signals over time** (Monitoring tab): share sent to review, share 👎, share refused as out of scope, mean detector confidence. Alerts: 👎 above 40% of 30+ rated requests, and review above 60% of the last 30+ requests (about 35% is expected from the held-out analysis, so 60% means something has changed).

**Drift check.** PSI of each input feature in the last 100 requests against a reference set of 36 normal inputs (`eval/reference.csv`: held-out images not used anywhere else, with English questions). Six features are logged; the alert watches the four tied to a failure we can act on: image **brightness** and **contrast** (night, haze, another sensor), the **share of common English words** in the question (another language: the corpus is English), and the detector's **confidence** (the model itself is less sure).

**Threshold, and why.** The initial rule from the template (PSI > 0.25 and > 2× the PSI expected by chance, from 20 requests) fired on **71% of windows of normal traffic** when we tested it: we drew 1,000 random windows from 787 held-out images not used anywhere else (`scripts/false_alarm_rate.py`). PSI on 20 inputs is mostly noise. So the alert now needs 30 requests, watches the four features above, and fires when PSI > 0.25 and > **4×** the chance level. False alarms on normal traffic: **5.2%** of 30-request windows and **0%** of 100-request windows (`eval/false_alarms.csv`). We accept 5% at the minimum window because the alert only asks someone to look.

**Drift demo** (`main.py drift-demo`): 12 held-out images darkened to 35% brightness, with questions in Spanish.

| Feature | PSI, 16 normal cases | PSI, 12 shifted | Threshold (normal / shifted) |     |
| --- | --- | --- | --- | --- |
| brightness | 0.08 | **7.45** | 1.44 / 1.78 | fires |
| contrast | 0.05 | **7.45** | 1.44 / 1.78 | fires |
| English share | 0.58 | **11.15** | 1.44 / 1.78 | fires |
| detector confidence | 0.43 | **2.05** | 1.44 / 1.78 | fires |

Quiet on normal inputs, fires on shifted ones. The darkened images also shift the detector's confidence: the model notices the change in its own output, not only in the pixels.

Output of `main.py drift-demo` (run by `check.py`, 1 Dec 2026): normal inputs stay quiet, shifted inputs raise the alert.

<img width="1148" height="612" alt="Screenshot 2026-12-01 172537" src="https://github.com/user-attachments/assets/87b1ba89-ccdf-4dff-a409-bc8249bfd968" />

<img width="1056" height="595" alt="Screenshot 2026-12-01 172551" src="https://github.com/user-attachments/assets/380a477c-241c-4e68-bb28-b825e6c40a64" />


**An operational lesson.** While re-indexing the larger corpus, our Gemini project hit the free tier's daily embedding quota (1,000 requests a day) and every request failed. We now batch embeddings (20 texts per call), cache them, and fall back to TF-IDF if the embedding API is unavailable, so the tutor keeps answering (with the weaker retriever, recorded in the log) instead of failing. In production this needs a paid key and an alert on the fallback share.

## Failures

3 of the 36 cases failed by our success rule, all among the 24 answerable ones, plus one answer the judge passed and we did not (`eval/results.csv`, `eval/judge_agreement.csv`):

| Cause | Cases | What happened | Flagged? |
| --- | --- | --- | --- |
| **Vision**: look-alike types | 3: `c09` FA-18 seen as F-16 (conf. 0.54), `h08` KC-10 seen as KC-135 (1 of each), `h06` Su-34 seen as Su-35 (4 vs 2, conf. 0.66) | The tutor answered correctly *for the type it was given*, so the facts were about the wrong aircraft (`h06`: "crew 1" for a two-seat Su-34) | 2 of 3; `h06` was not |
| **Agent + corpus**: the wrong kind of speed | 1: `h01` "top speed in mph" | The E-3 fact sheet gives "optimum cruise speed 360 mph"; the agent quoted it instead of converting the database's maximum speed (855 km/h ≈ 531 mph). A new failure the documents introduced; the judge missed it | No  |

Three cases were **right but flagged** (`c07`, `h03`, `h05`: correct type at confidence 0.54–0.59): the price of a strict rule.

Failures are concentrated in **hard** cases (2 of 8 hard vs 1 of 16 normal), as intended: rare look-alike types. Two failures are dangerous because they went out unflagged: `h06` (wrong aircraft) and `h01` (wrong quantity). The other two reached an instructor.

**Fix first:**

1. **`h06`, wrong aircraft unflagged:** a stricter confidence threshold for the pairs the detector confuses most (Su-34/Su-35, FA-18/F-16, KC-10/KC-135, Tu-22M/Tu-95). On the held-out images these four pairs cause 38% of the detector's errors (47 of 125; `eval/vision_component.csv`), and adding F-15/F-22 and F-22/F-16 brings it to 55% (69 of 125). Requiring 0.70 confidence only for F-16 and Su-35 keeps 62.6% of images automatic with 97.6% right types (a global 0.65 keeps only 53.3%), and flags h06.
2. **`h01`, quantity confusion (prompt + judge):** tell the agent that "top/maximum speed" means the database's `max_speed` and to name the quantity it gives ("maximum speed" vs "cruise speed"); add the same check to the judge's rubric, since our labels showed it is lenient there.
3. **Corpus gaps:** add the five missing fact sheets (F-22, KC-10, KC-135, P-3C, F/A-18) and grow the test set beyond 36 cases.

## Decision

**What goes to a person.** A case is flagged for an instructor when the detector's mean confidence for the dominant type is below 0.60, when the dominant type is less than 60% of the detections, when nothing is detected, or when the agent says no source has the answer. On the 871 held-out images, the vision part of this rule keeps **64.5%** of images automatic with **96.8%** type accuracy, and sends 35.5% to review, where accuracy is only 65.4%. Raising the confidence threshold to 0.65 would push automatic accuracy to 97.6% but cut automation to 53%. At 100 questions a teaching day that is about **36 flagged a day** from vision, plus the questions the corpus cannot answer (3 of our 31 in-scope test cases). In total roughly 40 flags a day, under 3.5 instructor hours instead of 8; the Monitoring tab shows the real share once it runs.

**Go with conditions**:

1. Automatic answers right at least 95% of the time, and every out-of-scope question refused. Today: **18 of 19 automatic answers right by the judge (95%), 17 of 19 by our labels (89%)**, so by our own grading the condition is not yet met; and **5 of 5 refused**. Fixes 1 and 2 above remove both unflagged errors and are the condition for go; the test set should grow beyond 36 cases to make the 95% meaningful.
2. Every answer shows the detected type and its confidence, and cites the record or document it rests on, so a student can check it.
3. Images stay within the 20 MAR20 types; any other type is unknown to the detector and must be refused, not guessed.
4. Drift and alerts are read every week during a course; a drift alert stops automatic answers until someone has checked.
5. Before a real course: per-type thresholds for the confused pairs, a paid Gemini key (the free embedding quota ran out once), and live inference (a paid server with room for PyTorch) instead of precomputed examples.

## How to run it

SETUP.md is enough; only `GEMINI_API_KEY` is needed. The online app and `check.py` use detection outputs generated locally by our team's trained model and shared through GitHub, along with the committed corpus index (`data/corpus_index.npz`). This avoids running PyTorch or re-indexing the corpus on Render. Optional, locally: `uv run --group vision python scripts/precompute_vision.py` re-runs the detector (installs PyTorch, about 2 minutes on CPU for 84 images); `uv run python scripts/build_corpus.py --crs` re-downloads the CRS reports and `uv run python rag.py build` re-embeds the corpus (about 16 embedding calls). `scripts/select_examples.py` and `scripts/false_alarm_rate.py` need the MARS20 parquet files (about 910 MB from Hugging Face) and are only there to show how the examples and the false-alarm rate were produced. `main.py evaluate` makes about 100 Gemini calls the first time (36 answers, 24 judge calls, a few batched embedding calls); they are cached in `cache/`, so a second run is free (`NO_LLM_CACHE=1` forces fresh answers to re-measure cost and latency). The evaluation in this report ran with GEMINI_JUDGE_MODEL=gemini-3.5-flash-lite, because 3.6 Flash was overloaded that day. Set it to reproduce our numbers; left unset, the code uses gemini-3.6-flash.

## AI use

Claude (Anthropic) helped optimise the code and correct errors in it, and assisted with logical reasoning. In the report, it improved the wording, checked for and corrected possible inconsistencies, and added tables.
