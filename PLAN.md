# Art Discovery Engine — project plan (daiist group project)

## Context
Course group project: build a public Gradio app on Render that chains **two AI components from different modules** (here: **Vision → Tabular ML**), logs every request, monitors itself (quality signal, drift check, alert), is evaluated per component and end-to-end against a baseline, and ends with a go/no-go decision. Optional RL bonus (bandit).

Product idea: a curator uploads a painting image → the app **sees** it (style embedding, motifs/symbols, colour/light/composition) → a **tabular ML** layer places it in the collection (predicted school / period / genre), finds its most related works in the Prado collection and flags **"hidden connections"** (visually/iconographically close but far apart in time, school or artist) as exhibition or attribution leads. Cases it is unsure about go to curator review.

Constraints found in exploration:
- Repo = untouched template (`pipeline.py`, `app.py`, `monitor.py`, `evaluate.py`, `logbook.py`, `check.py`, `main.py`, `env.py`, `render.yaml`); all `eval/*.csv` header-only. Keep `run()` return keys, `app.serve()`, `/run` endpoint, `logbook.REQUIRED_FIELDS`. Don't edit `env.py`, `main.py`, `check.py`; `render.yaml` only `name`.
- `check.py` needs: cases.csv ≥30 (≥5 hard, ≥5 review, ≥3 out_of_scope, ≥1 normal, unique ids, every `eval/…` path exists), reference.csv ≥30, shifted.csv ≥10, human_labels ≥20 (warn only), all non-optional env vars set, `monitoring/reference_features.csv`, drift-demo must pass (normal quiet, shifted fires) within 900 s.
- Render free = 512 MB RAM → no torch. Allowed services: Gemini, Roboflow, Hugging Face. Python 3.12, uv.
- **Only modify the daiist repo.** MdP (`/Users/jimenasanchezcurto/Desktop/Portfolio/Computational Analysis of MdP`) is read-only source material: data, images, code to copy.
- Timeline: **urgent (1–2 days)**; solo for now. Build in priority order; each phase leaves a working, pushable app.

## Reusable assets from MdP (read-only; copied/derived into daiist)
- `data/processed/catalogue.parquet` (6,419 paintings × 68 cols) + `creators.csv` (school) → collection metadata.
- `data/interim/work_1024_full/<key>.jpg` (3,976 images, 1,024 px) — key = `"c"+sha1(image_file)[:16]`.
- `src/prado/vision/measure.py` (numpy/PIL/sklearn: OKLab, `border_crop`, `background_mask`, palette k-means, light stats), `composition.py` (scipy), `quality.py` (blur/sharpness) → port the needed functions into `vision_features.py`.
- `src/prado/vision/embed.py` recipe: `facebook/dinov2-small`, vector = concat(CLS, mean patch tokens) = 768-d, L2-normalised. Model already in local HF cache; torch 2.8 in MdP `.venv`.
- `interim/commons_images.csv` / `image_manifest.csv` → Commons `thumb_url`, licence (for showing related works); `in_copyright` flag → never display those images.
- `depicts` / `depicts_iconclass.csv` → ground truth for the motif tagger + motif features of collection works.
- Known MdP findings to cite as priors: same-artist nearest neighbour 47.5% vs 3.8% chance; genre from image balanced acc 0.62–0.68.

## Architecture (the chain)
```
image ──► Component A: VISION ─────────────────────────► Component B: TABULAR ML ──► result
          A1 DINOv2-small ONNX (int8) → 768-d embedding      B1 classifiers: school, period (half-century), genre
          A2 Gemini vision → motif tags (fixed vocab ~30)       (LogReg on PCA(emb) + colour/light feats), with probs
          A3 numpy colour/light/composition/sharpness         B2 kNN retrieval over 3.9k collection embeddings
                                                              B3 link scorer (LogReg on pair features: cosine,
                                                                 palette dist, light diff, motif Jaccard, date gap)
                                                                 → top-5 related works + "hidden connections"
review = (B1 max-prob < τ_conf) OR (top cosine < τ_ood → "not a painting / out of scope")
```
- A's outputs (embedding, motif tags, measures) are B's input features — one flow, one request.
- Motif features: training side uses Wikidata `depicts` mapped to the vocab; serving side uses Gemini tags. Measure the gap in evaluation (tagger precision/recall vs depicts).
- Gemini degrades gracefully: missing key / API error → empty tags + flag in output, app still answers (B3 drops motif feature).
- Gemini calls cached by image SHA-256 (in-memory + `eval/gemini_cache.json` for eval reruns). Model name chosen at build time from the API's model list (Flash tier); cost from `usage_metadata` × published price constant.

## Files in daiist (new / changed)
| Path | Purpose |
|---|---|
| `PLAN.md` | copy of this plan, kept in repo |
| `build/` | offline, local-only scripts reading MdP via `MDP_ROOT` env var (never run on Render) |
| `build/export_onnx.py` | export DINOv2-small (CLS+mean patch) to ONNX with MdP's torch, quantise int8 with onnxruntime; check cosine vs torch > 0.99 (else ship fp32) |
| `build/make_collection.py` | holdout split; re-embed collection with the **same ONNX + preprocessing used online**; compute A3 features; write `assets/` |
| `build/train_tabular.py` | train B1 classifiers + B3 link scorer, `StratifiedGroupKFold` grouped by artist; save `assets/models.joblib` + `eval/component_metrics.json` |
| `build/make_eval_inputs.py` | write downscaled (≤512 px JPEG) eval/reference/shifted images to `eval/inputs/` and fill the CSVs |
| `assets/` | `dinov2s_int8.onnx` (~25 MB), `collection.parquet` (key, qid, title, creator, date_mid, school, genre, thumb_url, licence, in_copyright, motif flags), `embeddings.npy` float16 (~6 MB), `features.parquet`, `models.joblib` |
| `vision.py` | Component A: `embed(img)`, `motifs(img)` (Gemini), `measures(img)` (ported MdP code) |
| `tabular.py` | Component B: `classify(feats)`, `related(feats, k)`, `hidden_connections(...)` |
| `pipeline.py` | wire A→B; keep `run()` contract; `features` = drift-friendly scalars (mean_L, mean_chroma, contrast_rms, sharpness, top_similarity, confidence); `VERSIONS` = model ids + prompt version; `REVIEW_BELOW_CONFIDENCE` tuned on eval |
| `app.py` | `gr.Image(type="filepath")` input; outputs: predicted context (school/period/genre + probs), motif chips, gallery of related works (Commons thumbs, PD only), hidden-connection cards, review banner; keep `serve()`, `/run`, 👍/👎 |
| `monitor.py` | quality-over-time (share 👎, share to review, mean confidence, mean top-similarity); drift on chosen features; alert rule with justified thresholds |
| `evaluate.py` | component metrics + end-to-end vs baseline + cost/latency → `eval/results.csv`, `eval/summary.json` |
| `.env.example` | `GEMINI_API_KEY` required (+ comment); DB vars optional |
| `pyproject.toml`/`uv.lock` | add `onnxruntime`, `scikit-learn`, `scipy`, `pillow`, `google-genai`, `joblib`, `pyarrow` (`uv add`) |
| `render.yaml` | `name` only (e.g. `art-discovery-engine`) |
| `REPORT.md`, `CONTRIBUTIONS.md`, `SETUP.md` (build-script note) | write-ups |

## Data plan
- Universe: 3,976 imaged Prado paintings. Drop `in_copyright`/`copyright_uncertain` from anything displayed or committed as an image; keep only PD/CC0 images in `eval/inputs/`.
- **Holdout (~150 keys, stratified by school × century, PD only)** removed from index AND training: used for `eval/cases.csv` normal/hard/review, `eval/reference.csv` (60), `eval/shifted.csv` (20). Prevents trivial self-matches.
- Labels for B1: school (from creator nationality; top 5 + "other"), period (half-century bins, `date_mid`), genre (`genre_facet`, 8 classes). B3 positive pairs = same creator (+ `series_or_part_of` / `based_on` where present); negatives sampled; grouped by artist.
- Privacy: no faces of real people, no names of living people in demos. Portrait paintings are artworks (fine); avoid 20th-c. sitters and the two possibly living painters; avoid post-1900 private owners in shown provenance.

## Evaluation plan
- **A1 embedding**: same-artist hit@5 / genre@1 by kNN on holdout (compare to MdP priors).
- **A2 Gemini motifs**: micro precision/recall/F1 vs Wikidata `depicts` mapped to vocab on ~50 holdout works.
- **A3 measures**: sanity vs MdP's stored values (correlation ≈1) — proves port is exact.
- **B1**: balanced accuracy + macro-F1 per target (grouped CV + holdout), calibration (reliability/Brier) since confidence drives review.
- **B3**: ROC-AUC / PR-AUC on held-out pairs; hit@5 same artist end-to-end.
- **End-to-end on cases.csv (≥36)**: kinds — normal 20 (holdout Prado), hard 6 (anonymous/workshop/copies, small/blurry, rare schools), review 6 (detail crops, oval/odd formats, ambiguous genre), out_of_scope 4 (synthetic non-paintings generated with PIL: gradient, text screenshot, chart, noise — no faces). `expected` = "school|period|genre|creator" or `out_of_scope`; `is_correct` = school & period correct (or correctly routed to review/out-of-scope).
- **Baseline** (written in REPORT before models): today a curator searches the catalogue by known metadata; for an unattributed/new work there's no metadata → baseline = majority class (Spanish, 1600–1650, Religious) and "related works" = random same-genre works. Compare accuracy, hit@5, and minutes per case (manual ≈ 30–60 min vs app seconds).
- **No free-text component** → no LLM judge required; still fill `eval/human_labels.csv` with 20+ own labels of "is this hidden connection curatorially interesting? yes/no" to measure the serendipity output (agreement = precision of hidden connections).
- **Cost**: tokens, € (Gemini price × tokens), seconds (median/p95) per request, from eval run + live logs.

## Monitoring & drift
- `features` logged per request: `mean_L`, `mean_chroma`, `contrast_rms`, `sharpness`, `top_similarity`, `confidence`.
- **Shifted set**: holdout paintings transformed like dim-gallery phone photos (brightness ×0.4, desaturate, blur, JPEG q30). Expect huge PSI on mean_L/chroma/sharpness.
- Thresholds: 60 reference + 20 normal → noise floor `2·4·(1/60+1/20)≈0.53` > 0.25. Run drift-demo, check normal stays quiet on every feature; if a feature is noisy, drop it from `features` or enlarge reference. Justify in REPORT.
- Alerts: drift (PSI > max(0.25, 2×noise)) and 👎 share > 0.4 on ≥20 rated; plus review-share alert if > (eval review rate + margin).

## Execution order (priority for 1–2 days)
1. **Setup**: copy plan to `PLAN.md`; `uv add` deps; `.env` with Gemini key; rename in `render.yaml`; confirm Render + Postgres are connected (SETUP.md).
2. **Build assets**: `export_onnx.py` (validate) → `make_collection.py` → `train_tabular.py`. Measure app RSS locally (`/usr/bin/time -l`) < ~400 MB.
3. **Pipeline + app**: `vision.py`, `tabular.py`, `pipeline.py`, `app.py`. Commit + push → live on Render (first deploy early!).
4. **Eval data**: `make_eval_inputs.py` → cases/reference/shifted + images; `main.py reference`; `main.py drift-demo` green; `check.py` green.
5. **Evaluate**: `evaluate.py` metrics + baseline + cost; tune `REVIEW_BELOW_CONFIDENCE` / OOD threshold on eval; write human labels.
6. **Monitoring tab**: extra views (motif frequency, review share, similarity distribution); justify thresholds.
7. **REPORT.md** (business case + € value, architecture, data, eval tables, ops, failures, decision go-with-conditions + review volume/day), **CONTRIBUTIONS.md**, demo script (normal case, review/wrong case, Monitoring tab), tag `final`, PR to `ami232/daiist-group-project`.
8. **Stretch — RL bonus**: Thompson-sampling bandit over 3 ranking styles for related works (style-first / iconography-first / serendipity-across-centuries); reward = 👍/👎 joined from logs; policy refit from logs on each request; simulator warm-up clearly labelled; report reward-hacking, exploration cost, feedback bias.

Business numbers to put in REPORT: users = curators/registrars/researchers; task = finding related works for exhibitions and attribution leads for 634 anonymous + 114 copy works; baseline ≈ 30–60 min manual catalogue/visual search per work; value ≈ hours saved × ~€35/h + exhibition-idea value; review volume = eval review rate × expected daily uploads.

## Risks & fallbacks
- ONNX int8 drifts from torch → ship fp32 (~88 MB) or fp16. If RAM on Render is too tight → drop A1 online, retrieve by A3 + motifs only (the "Gemini + numpy" fallback), keep precomputed embeddings for collection-side analysis.
- Gemini quota/latency → caching + graceful degradation; eval run uses cache.
- Drift-demo flaky on normal → reduce monitored features to robust ones, enlarge reference.
- Deadline already passed per README (30 Nov) → confirm with professor; submit MVP ASAP, polish after.

## Verification
- `uv run python main.py reference` → writes `monitoring/reference_features.csv`.
- `uv run python main.py drift-demo` → normal quiet, shifted fires (exit 0).
- `uv run python main.py evaluate` → `eval/results.csv`, `eval/summary.json`, component metrics printed.
- `uv run python check.py` → all PASS; then `uv run python check.py --url <render-url>` after deploy.
- `uv run python app.py` → manual test in browser pane at http://127.0.0.1:7860: normal painting, out-of-scope image, 👍/👎, Monitoring tab refresh shows charts + alert.
- Local memory check of `app.py` process < 400 MB; Render logs show healthy boot.
