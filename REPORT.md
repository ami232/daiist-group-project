# Group Assignment Report: Antojo sin culpa

- **Team** (Blackboard group name): New Group 10 
- **Section**: BBADBA 5B 
- **App URL**: https://daiist-group-project-5g0z.onrender.com
- **Final commit** (tag `final`): tag `final` in https://github.com/mdelpreeieu/daiist-group-project

*Members and who did what are in CONTRIBUTIONS.md. Every number below comes from a file in `eval/` or `data/` and can be regenerated with `uv run python main.py evaluate`.*

## Business case

**Who and what.** The customer app of a Spanish supermarket chain. A shopper photographs a snack they like (crisps, biscuits, chocolate, a yogurt, a soft drink). The app reads the label, estimates its Nutri-Score and suggests a product of similar taste with a better grade, preferably the chain's own brand: *"Si te gustan estas patatas, prueba estas"*.

**The decision it supports.** Which product to put in the basket, at the shelf, in a few seconds. For the chain, it steers part of that choice towards its own brand, which has a higher margin, while giving customers something they value (a better product they will actually like) instead of a lecture.

**Why it is needed.** Nutri-Score is voluntary in Spain, and many packs don't print it. In our Open Food Facts extract of 354,678 products sold in Spain, only 97,864 have a Nutri-Score in the database, and labels rarely give the two inputs the official formula needs most: fibre (on 36% of products) and the share of fruit, vegetables and legumes (practically never on the label).

**Baseline (today, without the product).** The customer looks at the label and guesses. We model the best simple guess as "the typical grade of that kind of product" (crisps are usually D, yogurts C...), taken from the training data. On our 27 test products this guess is right **19%** of the time (56% within one letter). A more informed shopper who applies the official formula to what the label shows does better, **59%** (81% within one letter), but almost no shopper does that.

**Success metric.** Exact Nutri-Score accuracy and share within one letter on real pack photos; for the swap, the share of suggestions that our labels and the LLM judge accept as a fair, better alternative; and, in production, the 👍 rate and the share of suggestions that are own brand.

**Rough value.** If 5% of one million app users scan three products per month, the app handles 150,000 scans. In our evaluation, 10 of 36 scans produced at least one private-label suggestion. If that rate held in stores, 3% of those scans led to an additional private-label sale, and each sale earned €0.25 in extra margin, the **estimated gain** would be about **€313 per month** (150,000 × 10/36 × 0.03 × €0.25). Estimated Gemini **costs** are **€172 per month**, leaving about €140 before staff review and other operating costs. This is an illustrative scenario. Our test set deliberately includes difficult and out-of-scope cases, and the catalogue combines private-label brands from several retailers. A pilot with one chain would need to measure how often shoppers receive and buy an alternative from that chain’s own range.

## Architecture

```
 photo(s) of the pack
      │  (the App tab joins front + back side by side)
      ▼
 [1] VISION — Gemini 3.5 Flash-Lite, structured output (vision.py)
      reads: product type, name, brand, flavour, label language, nutrients per 100 g/ml,
             printed Nutri-Score, how legible the table is
      │  nutrients + product type
      ▼
 [2] TABULAR ML — HistGradientBoosting on 97k Spanish Open Food Facts products (nutriscore.py)
      predicts: grade A–E + probabilities
      │  grade + product type
      ▼
 [3] AGENT — Gemini 3.5 Flash-Lite with a search_catalog tool (agent.py)
      searches the catalogue for the same type and a better grade (own brand first),
      writes the message; a code guardrail drops any product the tool did not return,
      of another type, without a strictly better grade, duplicated, or that loses a
      dietary claim of the original (gluten-free, lactose-free, vegan); it also checks
      the message (grades match, no diet/medical claims, no shaming) and rewrites it
      from a template if anything was intercepted
      ▼
 grade + swap + message  ──►  log (logbook.py)  ──►  Monitoring tab (monitor.py)
```

**One request.** The customer uploads a photo of the back of a bag of Takis Fuego (`eval/inputs/ref19.jpg`). (1) Gemini returns `category: salty_snacks`, `flavour: fuego`, and the eight nutrients per 100 g, legibility 1.0. (2) The model predicts **D** with 74% confidence, above the 60% review threshold. (3) The agent calls `search_catalog("tortilla chips picantes", own_brand_only=true)`, gets 8 candidates with grades better than D, and answers *"Si te gusta este sabor, prueba estos tortilla chips de marca propia con Nutri-Score C"*. The guardrail confirms the product exists, is a salty snack and is graded C. Total: 2.1 s, 3,080 tokens, €0.0013.

**Why these models.** Gemini 3.5 Flash-Lite is the cheapest Gemini that reads labels reliably (it read every nutrient right on our first test photo) and supports structured output and tool calling. Gemini 2.5 Flash is no longer available to new API keys, and 3.8 Flash was overloaded while we built the app. The Nutri-Score model is a scikit-learn gradient-boosted tree: it handles missing fibre natively, trains in 14 s and its 4 MB file fits Render's 512 MB. Deep models would not fit, and are not needed for 9 numbers.

**Why a model and not the formula** (the obvious question). The formula needs fibre and the % of fruit/vegetables/legumes. Labels usually don't print them, so the formula applied to the label is wrong 27% of the time on the test split (73% accuracy). The model learns what products like this usually contain and reaches **91%** with the same inputs.

**Reuse.** The template's logging, monitoring and checks (course template). No code from assignments 1–3 was reused.

## Data

| Data | Source and licence | Size | Used for |
|---|---|---|---|
| Open Food Facts product database | [huggingface.co/datasets/openfoodfacts/product-database](https://huggingface.co/datasets/openfoodfacts/product-database), ODbL | 354,678 products sold in Spain; 97,864 with a Nutri-Score | training the model (`training/01–03`), the catalogue |
| Catalogue for the agent | the 700 most-scanned products per snack group from the above | 4,900 products, 36% private label | `data/catalog.csv` |
| Pack photos | Open Food Facts images, CC BY-SA 3.0; one link per file in `eval/sources.csv` | 86 photos (front + nutrition table, 400 px) | `eval/inputs/` |

The 87 products whose photos we use for evaluation are removed from the training data (`data/eval_codes.txt`), so the end-to-end test is on products the model never saw. "Own brand" means a private-label brand of any Spanish retailer (Hacendado, Carrefour, Eroski, Dia...): in a real deployment it would be the chain's own catalogue.

**No personal data.** The photos show packs; some show a hand holding the pack, never a face, and we checked all 86 by eye. The prompt tells Gemini never to write a person's name. Logs store the product type and name, the nutrients and the outputs, never the image.

## Evaluation

### Components

**1. Vision** (59 photos of normal and hard products, against Open Food Facts; a value counts as right within ±5% or ±0.15 g):

| energy | fat | saturates | carbs | sugars | fibre | protein | salt | all 8 right | product type |
|---|---|---|---|---|---|---|---|---|---|
| 86% | 85% | 83% | 81% | 85% | 78% | 86% | 83% | 56% | 85% |

These numbers are a lower bound. We checked by eye the 6 photos with the clearest disagreements (c01, c02, c05, c15, c17, c25), and in all 6 **the photo agrees with Gemini and not with Open Food Facts**: the database holds values from another version of the recipe or pack. Example: the Lindt 99% bar's label says 0.7 g of salt, the database says 0.06 g. Most of the remaining misses come from 4 photos that, correctly, produced no reading at all: 2 with a table per serving only or hard to read, and 2 throat pastilles that Gemini classed as a supplement (see Failures).

**2. Tabular model** (held-out 20% of the training data, n = 19,351):

| | accuracy | macro F1 | within one letter |
|---|---|---|---|
| model | **0.908** | 0.899 | 0.983 |
| model, fibre hidden (as on many labels) | 0.869 | 0.855 | 0.976 |
| model, snack groups only | 0.941 | 0.914 | 0.990 |
| official formula on label data only | 0.729 | 0.699 | 0.892 |
| typical grade of the type (baseline) | 0.380 | 0.307 | 0.741 |

On our 59 evaluation products the model gets **88%** right with the true nutrients and **78%** with what Gemini read. That 10-point gap is the cost of the hand-off, and most of it is the database mismatch above, not misreading.

**3. Agent.** The agent searched the catalogue in 35 evaluated runs and suggested at least one alternative in 25 of them (71%). In 22 of those 25 runs (88%), the suggestions included an own-brand product. 33 of the 35 runs (94%) passed the guardrail untouched; the other 2 (`ref04`, `ref25`) proposed ordinary products for a **gluten-free** original, so the guardrail dropped them and told the customer there was no safe alternative. The suggested products scored an average of 2.04 Nutri-Score grades better than the original product. The agent averaged 1.6 catalogue searches per run.

### End to end

`eval/cases.csv` has 36 cases written by us from real pack photos: 18 `normal` (snacks across the five grades), 9 `hard` (3 drinks, which follow different Nutri-Score rules; 2 cheeses, with their special protein rule; nuts; dark chocolate with lots of fibre; 2 products outside the snack groups), 6 `review` (3 front-only photos with no table, 3 tables photographed too blurry to read) and 3 `out_of_scope` (wine, beer, a supplement: no Nutri-Score applies). Two examples:

- `c24` (hard): Alesto roasted hazelnuts, expected **A**; the label does not print fibre.
- `c29` (review): the front of a pack only; expected: sent to a person and asked for a photo of the table.

| | correct |
|---|---|
| Nutri-Score, normal + hard (n = 27): **the product** | **74%** exact, **96%** within one letter |
| baseline: customer guesses the typical grade of the type | 19% exact, 56% within one |
| baseline: official formula on what the label shows | 59% exact, 81% within one |
| review cases sent to a person | 6 / 6 |
| out-of-scope cases refused | 3 / 3 |
| all 36 cases | 81% |

**Judge.** The swap message is free text, so it is graded in two layers (`judge.py`). First, rule checks with facts the LLM cannot be trusted with: catalogue grades, product type, dietary claims (gluten-free, lactose-free, vegan) and the message rules; if one fires, the output fails without an LLM call. Then a Gemini judge applies a rubric for what code cannot check: the suggestion must be a similar kind of product and the message honest, friendly and free of health claims. The judge grades what the agent *proposed*, before the guardrail, so it measures the agent and not the safety net. On the 35 outputs, the judge and the labels in `eval/human_labels.csv` agreed on 32 (91%). The judge passed 27 outputs (77%), and the label file marked 30 as passes (86%). All 27 outputs the judge passed also passed according to the label file (100% precision on pass). The rule layer intercepted 2 outputs: `ref04`, where the agent swapped **gluten-free** biscuits for ordinary ones (which the LLM judge alone had passed), and `ref25`, gluten-free pastries for ordinary biscuits. The 3 disagreements are all the judge being stricter than us: flavour (`ref20`, plain crisps for Pringles sour cream & onion), a grade it found implausible although it comes from the catalogue (`ref26`, pistachios C → A), and `ref25`, which our labels accepted as borderline but the rules fail because a coeliac customer could not eat it.

### Cost and latency

Prices: Gemini 3.5 Flash-Lite list price, $0.30 / $2.50 per million input / output tokens, at €0.86 per dollar (`llm.py`). Latency measured on 12 requests without the cache (`latency.py`, `eval/latency.csv`):

| per request | tokens | € | seconds (median) |
|---|---|---|---|
| 1 vision | ~1,400 (mostly the image) | €0.0007 | 1.2 |
| 2 model | 0 | €0 | 0.03 |
| 3 agent (when it runs) | ~1,600–4,500 | €0.0005–0.0012 | 1.1 |
| **total** | **2,702.5 on average** | **€0.001148** | **2.23** (p90 10.54) |

Across the 36 evaluation cases, the estimated Gemini cost averaged €1.15 per 1,000 scans. At 150,000 scans per month, that would be about €172 per month if the mix of requests were similar. Cases flagged for review skip the recommendation agent. The latency figures come from a separate benchmark of 12 uncached requests recorded before this change.

## Operations

**Logs** (`logbook.py`, Postgres on Render): for every request, the summary (product type, name, predicted grade), the output of each component, the model and prompt versions, the seconds per component, tokens, cost, the review flag and reasons, and the 👍/👎.

**Quality signals** (Monitoring tab): share sent to review, share 👎, share out of scope, mean model confidence over time; plus the distribution of predicted grades, live vs reference.

**Drift check.** The reference set is 32 normal pack photos (`eval/reference.csv` → `monitoring/reference_features.csv`), different from the cases. We watch three things:
- **the photo itself**: brightness and contrast (PSI), and sharpness, checked on one side only: alert if more than 35% of recent photos are blurrier than the blurriest 10% of the reference;
- **what Gemini read**: whether the label is in Spanish;
- **what the model says**: confidence and predicted grade.

**Alert rule and its justification.** A feature alerts when its PSI exceeds 0.25 *and* 2.5 times the PSI expected by chance for the sample sizes. With 18–32 photos, chance alone gives PSI around 0.35, so the usual 0.25 rule would alert all the time. We changed two things from the template, both measured on our data (`eval/drift_false_alarms.json`):
1. **Laplace smoothing in PSI.** With the template's 1e-4 floor, a single value unseen in the reference (one French label, one grade A) made PSI explode: 68% false alarms on random splits of normal photos.
2. **The noise multiple raised from 2 to 2.5.** Calibrated on 400 random splits of our 50 normal photos into 32 reference + 18 live: the false-alarm rate is now **6%**, and the shifted set still fires.

We dropped legibility and the number of nutrients read from the PSI check (they are still logged): Gemini reports them on a coarse scale, and one unseen value broke PSI. Separately, an alert fires if over 35% of the last requests go to review (3× the rate on our cases), or over 40% of rated ones are 👎.

**Drift demo** (`uv run python main.py drift-demo`): 18 shifted photos, 12 made darker (brightness × 0.33) and slightly blurred, plus 6 with labels in French, German, Portuguese or English. **Normal inputs: quiet.** **Shifted inputs: alert** on brightness (PSI 0.89 > 0.87), contrast (1.09 > 0.87) and sharpness (67% of photos below the reference's 10th percentile > 35%). The language shift alone (PSI 0.84) stays just under its threshold with only 6 foreign labels.

Gemini read the dark photos almost as well as normal ones: grades were stable. The alert is therefore a warning that inputs have changed, not proof that quality has dropped. That is the right behaviour for a drift alert, and the 👎 and review-rate alerts cover quality directly.

## Failures

The 7 wrong cases out of 27 graded, by cause:

| cause | cases | which component |
|---|---|---|
| Label does not print fibre; the model, missing it, goes one letter too low | c18 (dark chocolate 90%, D → E), c24 (hazelnuts, A → B) | model, with the information available |
| Open Food Facts data is from another version of the product; our prediction follows the photo | c01 (salt 0.7 vs 0.06), c05 (salt 1 vs 0) | test data, not the product |
| Fibre "not printed" (missing) vs "0" changes the model's answer for a drink | c21 (Coca-Cola Zero, C → B) | hand-off |
| Model wrong with full information | c06 (baked crisps, B → C) | model |
| Table only per serving: sent to review, no grade shown | c11 | by design (safe) |

All the errors are within one letter. **What we would fix first:**
1. **Handle missing fibre explicitly.** Train with fibre randomly hidden, and for drinks treat "not printed" as 0.
2. **Hard constraints in the agent.** Done: "gluten-free", "lactose-free" and "vegan" now carry over to the suggestion (search filter + guardrail + judge rule; `ref04`, `ref25`). Allergens such as nuts or soy are not covered yet.
3. **Catalogue quality checks.** Reject implausible grades such as a milk chocolate graded B (`ref13`).

## Decision

**Which cases go to a person.** A case goes to review when:
- the photo shows no nutrition table per 100 g/ml, or energy, fat, sugars or salt are missing;
- Gemini rates its own reading below 0.70;
- the model's confidence is below **0.60**;
- the grade printed on the pack disagrees with the prediction.

Why 0.60: on the test split, predictions under that confidence are right only 53% of the time, versus 94% above it, and only 6% of products fall below it.

On our cases this sends **11% of normal and hard cases** (3/27) and every unreadable photo to review. At 5,000 scans a day that would be about 550 cases a day, too many for people. But a review is per *product*, not per scan: the same products are scanned again and again, and the nutrition team checks each one once and stores the verified grade. With the 4,900 catalogue products checked up front, we estimate **20–50 new products a day** at launch. When a scan is flagged for review, the app withholds the model’s estimated grade and skips the recommendation agent. If a Nutri-Score was read from the pack, the app displays it as the printed grade. In case c09, the customer saw the C from the pack and a review notice. The model’s B was kept in the log.

**Go with conditions.** On the 27 normal and hard cases, the model predicted the exact grade in 20 (74%) and came within one grade in 26 (96%). The category-based baseline was correct in 5 cases (19%), and the formula using available label data was correct in 16 (59%). All six designated review cases were flagged, and all three out-of-scope cases were recognised. The judge agreed with the recorded labels on 32 of 35 agent outputs (91%), and every output it passed was also a pass in our labels. Across all 36 scans, the estimated Gemini cost averaged €1.15 per 1,000 scans. A limited pilot would let the team test the following conditions:

1. For automatically resolved scans, label the predicted grade as an estimate and show the model’s confidence. For scans flagged for review, withhold the prediction and any recommendation. If the app reads a grade from the pack, identify it as the printed grade.
2. Before launch, extend the agent's **dietary constraints** from gluten-free, lactose-free and vegan (enforced now) to allergens, which need allergen data in the catalogue.
3. Run **catalogue data checks** and keep the product-level review queue.
4. Move to the **paid Gemini tier**: on the free tier Google may use the data.
5. Re-build the drift **reference set from the first two weeks of real customer photos**: 32 photos from Open Food Facts are a small, cleaner-than-real reference.

## Bonus: reinforcement learning

We didn't do it.

## How to run it

Only `GEMINI_API_KEY` is needed (free at <https://aistudio.google.com/apikey>). `uv run python check.py` runs offline-cheap: the Gemini answers for every photo in `eval/` are cached in `cache/gemini.json`, so `evaluate`, `reference` and `drift-demo` spend nothing. New photos in the App tab always call Gemini. To redo everything from scratch: `NO_LLM_CACHE=1`. To rebuild the model and catalogue: `training/01_extract_spain.py` (reads the 7.7 GB Open Food Facts parquet remotely with DuckDB, about 10 minutes), `02_prepare.py`, `03_train.py`, `04_catalog.py`. These need `uv sync` with the dev group (pyarrow, duckdb).

## AI use

- Sergio used Claude (Anthropic) to write most of the code, build the first version of the evaluation sets and draft this report.
- Mariano used Claude for the guardrail and judge changes.
- We used Claude to brainstorm the product idea, plan the tasks, follow the merge and deployment steps, and draft the report and contributions text.
- We chose the product idea together and reviewed the labels in `eval/human_labels.csv`: Aitana changed `c05` to fail because the agent suggested the same crisps (same barcode). We went through the code and the 36 test cases together on Sergio's computer.
- The product itself uses Gemini as described above.
