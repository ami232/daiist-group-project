# Things to Know — Presentation Prep

Everyone must be able to explain every part. The professor picks who answers.

---

## 1. What the Product Is (30 seconds)

**Vauban Tutor** — an aircraft-recognition tutor for students learning to read satellite imagery. The student picks a satellite image, asks a question ("What is this aircraft's wingspan?"), and the app:

1. **Detects** aircraft in the image (YOLOv8)
2. **Retrieves** relevant facts from a database + official documents (RAG)
3. **Answers** using only those sources (Gemini LLM)
4. **Decides** whether to answer automatically or flag for an instructor

**Who it's for:** Students on aircraft-recognition courses (defence studies, aviation academies).

**Baseline it beats:** Without this, every question goes to an instructor (~5 min each). The tutor answers 75% of questions correctly without an instructor, saving ~3,500/month at 2,000 questions/month. API cost: 1.88/month.

---

## 2. The Two AI Components

### Component A: Vision (vision.py)

- **Model:** YOLOv8s (small, 11M parameters) — `vauban_detect_v3.pt`
- **Dataset:** MAR20 (Military Aircraft Recognition, 20 types)
- **Training:** Done on Google Colab free T4 GPU
  - Input resolution: 960px (upgraded from 640px in v2)
  - 80 epochs, batch size 4
  - Full fine-tune (no frozen layers)
  - Augmented oversampling for rare classes (target 400 instances each)
  - Copy-paste augmentation + mixup
  - 180-degree rotation (aircraft face any direction in satellite images)
- **20 aircraft types:** Su-35, C-130, C-17, C-5, F-16, Tu-160, E-3, B-52, P-3C, B-1B, E-8, Tu-22M, F-15, KC-135, F-22, FA-18, Tu-95, KC-10, Su-34, Su-24
- **Performance:**
  - mAP@0.5: **0.900**, mAP@0.5:0.95: **0.503**
  - Precision: 0.875, Recall: 0.856
  - Image-level accuracy: **85.6%** (89.3% on single-type images)
  - Best types: B-1B, E-8, Tu-95 (100%)
  - Weakest: Tu-22M (51%), F-22 (58%), KC-10 (60%)
- **On Render:** PyTorch doesn't fit in 512MB RAM, so detections are **precomputed** on the 84 example images. The online app reads saved JSON outputs. It refuses images it hasn't seen.
- **Training metrics are in:** `eval/vision/detection_v3/` (confusion matrices, F1/P/R curves, train/val samples)

### Component B: RAG Agent (rag.py + pipeline.py + llm.py)

- **LLM:** Gemini 3.5 Flash-Lite (Google's recommended low-cost model)
- **Embeddings:** gemini-embedding-001 (768 dimensions)
- **Retriever:** Gemini embeddings with cosine similarity (default), TF-IDF fallback if API unavailable

**The RAG corpus (43,690 words):**
- 113 aircraft records from Vauban-IMINT database (specs, weapons, role, country)
- 9 USAF fact sheets (B-1B, B-52, C-130, C-17, C-5, E-3, E-8, F-15, F-16)
- 15 Congressional Research Service reports
- Split into 204 passages of ~180 words, embedded once

**How retrieval works for one question:**
1. The detected type's database record is always included (since "this aircraft" refers to it)
2. 2 additional records closest to the question alone (enables comparisons like "longer than an F-16?")
3. 4 document passages closest to the question + detected type name

**The agent prompt (tutor-v2):**
- Must use ONLY facts from the sources provided
- Must cite which records/passages it used
- Must refuse out-of-scope questions (locations, deployments, vulnerabilities, targeting)
- Must say "not_in_database" if no source has the answer
- Max 4 sentences, respond in the question's language
- Returns JSON: `{status, answer, sources}`

---

## 3. How They Chain Together (the hand-off)

```
Image + Question
      |
      v
  VISION (YOLOv8)
      |
      | dominant type = "B-1B", confidence = 0.71, 5 detections
      v
  RAG AGENT
      |
      | 1. "B-1B" record always included in context
      | 2. "B-1B" name added to passage search query
      | 3. Gemini answers from retrieved sources only
      v
  Answer + Review Decision
```

The vision output DIRECTLY determines what the RAG agent retrieves and answers about. Without the detector, the agent can't know what "this aircraft" is.

---

## 4. The Review Rule

A case goes to an instructor when:
- Detector confidence < 0.60
- Dominant type < 60% of detections (mixed types)
- No aircraft detected
- Agent says "not_in_database"

**Result:** 64.5% of images stay automatic with 96.8% type accuracy. ~36 flags per 100 questions from vision alone.

---

## 5. Key Numbers for the Demo

| Metric | Value |
|---|---|
| Overall accuracy | 92% (33/36 cases) |
| Normal cases correct | 94% (15/16) |
| Hard cases correct | 75% (6/8) |
| Review cases caught | 100% (7/7) |
| Out-of-scope refused | 100% (5/5) |
| Automatic + correct | 75% of answerable (judge), 71% (our labels) |
| Unflagged wrong answers | 2 of 19 automatic answers |
| Median latency | 1.01 s online |
| Cost per request | 0.00094 |
| Monthly cost at 2,000 q | 1.88 |
| Baseline (keyword search) | 0% correct |

---

## 6. Demo Plan (6 minutes)

### Show 1: Normal case (~2 min)
- Pick a clear image (e.g. mar20_2364 — B-1B bombers)
- Ask "What is this aircraft and what is its role?"
- Show: detection boxes on image, aircraft intel card with specs, tutor answer with sources cited
- Point out: confidence score, cited sources, latency/cost

### Show 2: Review/failure case (~1.5 min)
- Pick mar20_575 (mixed C-17 and C-5) or a darkened image
- Ask a question
- Show: it gets flagged for review, explain why (mixed types / low confidence)
- This is the safety mechanism working

### Show 3: Monitoring tab (~1.5 min)
- Hit Refresh
- Show: summary stats, quality bar chart, drift table, recent requests
- Explain: PSI drift check compares current inputs vs reference set
- Mention: alert fires on darkened/Spanish inputs, stays quiet on normal

### Wrap-up: Business decision (~1 min)
- **Go with conditions**: automatic answers must be right 95%+ (currently 89-95% depending on grading), all out-of-scope refused (100%)
- Conditions: fix the 2 unflagged errors (per-type confidence thresholds for confused pairs, prompt fix for speed), grow test set, paid Gemini key, live inference on a proper server

---

## 7. Likely Questions & Answers

**Q: Why precomputed detections instead of live?**
Render's free plan has 512MB RAM. PyTorch + YOLOv8 needs ~2GB. We ran the detector once on all example images and saved the outputs. For production: a paid server with GPU.

**Q: Why Gemini and not GPT-4 / Claude?**
Free tier, no credit card needed. The task is extractive (copy facts from sources), so a cheap model is enough. Gemini 3.5 Flash-Lite costs $0.30/1M input tokens.

**Q: How do you prevent hallucination?**
The prompt says "use ONLY the sources given to you." The agent gets exactly 1+2 records + 4 passages. It must cite what it used. Cited keys that weren't given are dropped and counted. Out-of-scope and unanswerable questions are refused/escalated, not guessed.

**Q: What if the detector gets the type wrong?**
The tutor answers correctly for the type it was given — but it's the wrong aircraft. The review rule catches this when confidence is low (<0.60) or types are mixed. 2 of 3 wrong-type cases were flagged. The unflagged one (Su-34 seen as Su-35) needs per-pair thresholds.

**Q: How does the drift check work?**
PSI (Population Stability Index) compares the distribution of features (brightness, contrast, English share, confidence) in the last 100 requests vs a reference set. Alert fires when PSI > 0.25 AND > 4x the noise level. False alarm rate: 5.2% at 30 requests, 0% at 100.

**Q: What's the retriever fallback?**
If the Gemini embedding API is unavailable (rate limit, outage), retrieval automatically switches to TF-IDF (word-level, no API needed). Slightly worse (97.8% vs 100% record hit@1) but keeps the app answering. The log records which retriever was used.

**Q: What data did you use?**
MAR20 dataset (military aircraft recognition, 20 types, expert-annotated satellite images). Corpus: USAF fact sheets (public domain, US gov) and CRS reports (public domain). No Wikipedia, no blogs. Aircraft specs database compiled from public reference sources.

**Q: What is the LLM judge?**
Gemini 3.5 Flash-Lite grades each answer against expected facts. We checked it against 24 of our own labels: 96% agreement (Cohen's kappa = 0.83). It disagreed once (h01, cruise speed vs top speed) — the judge was too lenient. Using the same model family for judging can be lenient; our labels caught this.

---

## 8. File Map

| File | What it does |
|---|---|
| `pipeline.py` | Chains vision -> RAG agent, defines review rule, the `run()` function |
| `vision.py` | Reads precomputed YOLOv8 detections, draws bounding boxes |
| `rag.py` | Corpus loading, passage splitting, embedding/TF-IDF retrieval |
| `llm.py` | Gemini API client with caching, retries, cost tracking |
| `app.py` | Gradio UI: App tab + Monitoring tab |
| `monitor.py` | Quality signals, PSI drift check, alert rules |
| `logbook.py` | Logs every request to Postgres (Render) or JSON files (local) |
| `evaluate.py` | Runs test cases, LLM judge |
| `data/aircraft_specs.json` | Aircraft database (113 types with specs, weapons, role) |
| `data/corpus/` | Official documents (USAF fact sheets + CRS reports) |
| `data/corpus_index.npz` | Pre-embedded corpus vectors |
| `data/detections.json` | Precomputed YOLOv8 outputs for 84 images |
| `eval/cases.csv` | 36 test cases |
| `eval/vision/detection_v3/` | Training & validation metrics, confusion matrices, curves |

---

## 9. Training Details (if asked)

**Dataset preparation:**
- MAR20 VOC XML annotations converted to YOLO format
- Train/val/test split from MAR20's official split
- 20 class mapping (A1->Su-35, A2->C-130, etc.)

**Augmented oversampling:**
- Rare classes boosted to ~400 instances each
- Random rotation (0/90/180/270), horizontal/vertical flip
- Brightness, contrast, color, sharpness jitter
- Gaussian blur

**Training config (YOLOv8s):**
- 80 epochs, imgsz=960, batch=4
- lr0=0.001, lrf=0.01, warmup=5 epochs
- degrees=180 (aircraft face any direction)
- mosaic=1.0, mixup=0.15, copy_paste=0.3
- close_mosaic=15 (fine-tune on clean images at the end)
- patience=20

**v2 -> v3 improvements:**
- YOLOv8n (3M params) -> YOLOv8s (11M params)
- 640px -> 960px input
- Frozen backbone -> full fine-tune
- Added augmented oversampling, copy-paste, mixup
