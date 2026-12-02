# Group Assignment Report — Collection Scout

- **Team** (Blackboard group name): DCF (Discovering Connections in Fine-art)
- **Section**: PPLEDBA 5A
- **App URL** (on Render): <https://art-discovery-engine.onrender.com> (website at `/`, Gradio App and Monitoring tabs at `/gradio`)
- **Final commit** (tag `final`): the last commit on `main`, tagged `final`: <https://github.com/JimenaSCurto/daiist-group-project/tree/final>

*The repository and Render service keep the working name "Art Discovery Engine". Every number below comes from a file in `eval/`; Gemini's answers are cached there, so re-runs make no new calls.*

## Business case

**Who uses it.** Art museum curators and researchers; we test it on the Museo del Prado's 3,976 paintings with an image. Take an anonymous painting recently added into the collection. Who painted it, and what does it belong next to? In today's art museum, a curator answers these questions using the catalogue, personal knowledge, and much browsing. Yet an anonymous work lacks metadata for searching, and the Prado alone has 634 anonymous paintings and 114 copies. So the initial stage, putting together a list of comparable works, is slow and depends on who happens to be looking.

Collection Scout supports two linked tasks:

1. **Identify related artworks.** Upload a painting and get the five works in the collection most likely to share its hand, workshop, style or iconography, plus "hidden connections": strong visual similarities to works from another school or a century later. These are leads for attribution research and catalogue entries.
2. **Draft a small exhibition.** Use those leads to create an exhibition space of 4–8 works that hang together and, with a weight the curator sets, that should draw visitors. Gemini drafts a title and wall text for the curator to modify. An exhibition can also start from an idea (a subject, school, artist, motif or period) instead of a painting.

**Baseline.** Without the tool there will be no related list until someone makes one, taking an estimated 45 minutes of expert time per work (an assumption from curatorial practice, not measured). Default assumption regarding the context is the majority of the collection: Spanish, 1600–1649, Religious. Attendance to exhibitions is known only months later, through the Prado's annual report.

**Success metric.** The main one is *same-artist hit@5*: does the top-5 list include another work by the same painter? This is an objective measure of "useful leads". There are several others, including the context hints (school, date within ±50 years, genre), the share handled without review, the share of live requests rated useful and, for exhibitions, the visitor estimate's error against published counts.

**Value.** At 10 queries a day over 220 working days, saving ~35 of the 45 minutes (a curator would spend ~10 reviewing the leads) at €35/hour: 10 × 220 × 0.58 h × €35 ≈ **€45k a year** in professional labor. We cannot attach any figures to the exhibit drafts, because they don't replace a task that exists today; their value is an early, and data-driven view of what the exhibit can be. Running cost is close to zero (see Cost).

## Architecture

```
painting image                                       or   an idea (subject, school, artist…)
  ▼ A. VISION (vision.py)                                          │
  │  A1 DINOv2-small, ONNX int8 (24 MB) → 768-d embedding          │
  │  A2 Gemini flash-lite → 33 motif flags; is it a painting?      │
  │  A3 colour / light / sharpness measures                        │
  ▼ B. TABULAR ML (tabular.py)                                     │
  │  B1 three logistic regressions → school, period, genre + probabilities
  │  B2 cosine search over 3,802 collection embeddings → candidates
  │  B3 pair model → P(same hand) → top-5 related + hidden connections
  ▼ C. CURATOR (curator.py, payoff.py) ◄────────────────────────────┘
  │  greedy room of k works: coherence + variety vs expected visitors
  │  → pitch.py: Gemini drafts title and wall text (website)
  ▼ review rule (pipeline.py): out of scope / weak match / low confidence → curator
```

**One request.** A user uploads a painting on the website or in the Gradio App tab; both call the same `app.serve()`. The vision component embeds the image, measures its colour and light, and asks Gemini which motifs it shows (if Gemini fails, the request still completes without motifs). Those outputs are the input row of the tabular component: the embedding and measures feed the classifiers, the embedding retrieves candidates, and all three together are what the pair model scores. The curator then takes B's candidates and their P(same hand) as its pool. Everything is logged as one record.

**The curator.** It picks the k works that maximise

`(1 − λ) · [0.85 · coherence + 0.15 · variety] + λ · expected visitors`

Coherence is how strongly each work links to the painting and to the other works, so the room reads as one story. Variety came from using the app: with coherence alone, a portrait of a man in black gave us a room of six portraits of men in black. So we also reward rooms that span more genres, schools and centuries. Expected visitors comes from a small model trained on past Prado shows (see Evaluation).

The risk with a visitor term is obvious: it could fill the room with famous pictures. So the limits are hard rules, not weights: only the 30 works most connected to the painting are eligible, λ is capped at 0.5, at most 3 works per artist, and at least one "discovery" (a work with no Wikipedia article). The page also shows the room at λ = 0, so the curator sees what the visitor term changed.

**Why these models.** DINOv2 learns from images alone, so its neighbours reflect how a painting looks, not how it was captioned: on this collection a painting's nearest neighbour is by the same painter 47.5% of the time, against 3.8% by chance. Torch doesn't fit in Render's 512 MB, so we exported it to ONNX and quantised it (median cosine to the original 0.985. Gemini adds iconography, which the embedding can't name and curators reason with. Logistic regressions are fast, easy to explain and calibrated enough (ECE 0.02–0.06) to drive a review threshold. The curator is a greedy search because the pool is only ~30 works: it is instant, and every choice can be explained.

**Reuse.** The Prado data, the image-measurement code and the embedding recipe come from Jimena’s own project *Computational Analysis of the Museo del Prado* (not a course assignment), ported into `vision.py` and `build/`. The attendance series in `data/visitors/` were compiled by Jimena from the museum's published figures. The logging, monitoring and check scripts are the course’s templates.

## Data

| Data | Source / licence | Size | Used for |
|---|---|---|---|
| Catalogue metadata | Wikidata (CC0), snapshot 28/11/2026 | 6,419 paintings; 3,976 with an image | labels, motif ground truth |
| Painting images | Wikimedia Commons (public domain 3,935, CC BY-SA 61, CC0 7) | 1,024 px copies, 1.2 GB, git-ignored | embeddings and measures (build time) |
| Prado exhibitions (`data/exhibitions/`) | Prado annual reports 2021–2025, BOE, press; every record lists its URLs | 73 shows, 861 listed works | payoff model, "closest past shows" |
| Visitors per exhibition | annual reports | 21 published, 2 interim, 5 inferred, 45 not counted | payoff model target |
| Museum attendance (`data/visitors/`) | Prado official figures | monthly 2008–2026 | traffic while a show is open |
| Fame | Wikidata sitelinks (CC0) | 225 artists | "discovery" rule, star-power test |
| `eval/inputs/` | 102 holdout paintings, 4 synthetic non-paintings, 4 examples | 110 images, 12.7 MB | cases, reference, shifted set |

**Holdout.** 174 public-domain paintings are kept out of training and out of the search index, so the evaluation never matches a painting to itself. Classifier splits are grouped by artist.

**Visitors per exhibition.** The Prado only counts shows in its Jerónimos rooms. For the 5 there without a published figure, we inferred one from museum traffic during the run. The 45 Villanueva displays are never counted, so they get no number and don't train the model.

**No personal data.** The inputs are paintings (portraits are artworks, not photos of people) and synthetic images. Logs store an image hash and a few colour and brightness features, never pixels or file names. Works that may still be in copyright are never shown, and none are in `eval/inputs/`.

## Evaluation

### Components

| Component | Test data | Metric | Result | Reference point |
|---|---|---|---|---|
| A1 embedding | 154 holdout vs 3,802 searchable | same artist in top 5 / nearest has same genre | **0.41** / **0.71** | chance 0.03 / 0.32 |
| A2 Gemini motifs | 46 holdout with Wikidata *depicts* | precision / recall / F1 | 0.26 / **0.82** / 0.40 | precision is a lower bound |
| A2 "is it a painting?" | 36 end-to-end cases | non-paintings / paintings flagged | **4 of 4** / 0 of 32 | — |
| B1 school | 3,491, 5-fold CV grouped by artist | accuracy / balanced acc. | 0.62 / 0.23 | majority 0.62 / 0.17 |
| B1 period (half-century) | 3,791, same | accuracy / balanced acc. | **0.45** / 0.38 | majority 0.23 / 0.11 |
| B1 genre | 2,757, same | accuracy / balanced acc. | **0.80** / 0.53 | majority 0.50 / 0.13 |
| B3 link model | 100,000 pairs, grouped CV | PR-AUC / same-artist hit@5 | **0.092** / **0.60** | cosine alone 0.065 / 0.58 |
| C visitor inference | 23 counted shows, leave-one-out | mean abs. log error | **0.329** | one capture rate for all 0.401 |
| C payoff model | 16 counted shows, leave-one-out | mean abs. log error / rank corr. | **0.219** / 0.52 | constant 0.285 |

What we take from this: the embedding really does pick up on who painted something and what genre it is, and Gemini catches most of the motifs Wikidata lists. Its precision looks low, but that's mostly Wikidata's problem. Things like hats, tables and crosses are clearly in the paintings, but nobody on Wikidata ever tagged them, so they count as mistakes when they aren't. The weak spot is school. If the model has never seen a painter, it's barely better than just guessing "Spanish", which makes sense because 62% of the Prado is Spanish and a lot of schools look alike. The pair model helps a bit compared to plain cosine (PR-AUC +40%), but it's not a huge jump.
Payoff model. It guesses how many visitors a show will get from the room and how long it runs, then adjusts that using how the 5 most similar past shows did. We thought artist fame would matter, so we tested it, and it ended up with a weight of 0. Within a room, shows built around famous names didn't pull in more people. So what the model rewards is content that has drawn people before, not fame. One caveat: it's based on only 16 shows, and it's typically off by ×1.24.

**What the visitor weight changes** (`eval/curator_eval.json`). On the 26 normal and hard test paintings, a 6-work room at each λ:

| λ | Mean coherence | Expected visitors vs λ = 0 | Works swapped in | Rooms changed |
|---|---|---|---|---|
| 0 | 0.556 | — | 0 | 0% |
| **0.2 (default)** | 0.558 | +2.6% | 0.88 | 46% |
| 0.5 (cap) | 0.558 | +3.3% | 1.35 | 62% |

At the default, the visitor term swaps about one work in half the rooms, for +2.6% expected visitors. That is far inside the model's own error (about ±25%), so the slider is a nudge between rooms of similar quality, not a lever on attendance, which is what the guardrails were for. The variety term, for its part, raised the genres per room from 1.42 to 2.12 at a coherence cost of 0.016.

**Wall text and the LLM judge.** The wall text is the product's only free-text output. We drafted 22 rooms exactly as the website does (14 around holdout paintings, 8 from the site's example ideas). One of us labelled each PASS/FAIL against a written rubric: no invented facts, nothing outside the room, 110–150 words in two paragraphs, a real title, no hype words. A different model, `gemini-3.5-flash-lite`, judged the same drafts with the same rubric (`eval/walltext_eval.json`).

| | Team | LLM judge |
|---|---|---|
| Drafts passed | 20 of 22 | 18 of 22 |
| Agreement with the team | — | 16 of 22 (73%), Cohen's κ = −0.14 |
| Team FAILs the judge also failed | — | 0 of 2 |

At first 73% agreement looks fine. But κ below zero means the judge agrees with us no more than chance would. Our two FAILs were drafts that say a lot without saying anything, and since the rubric didn't name vagueness, the judge missed both. Meanwhile two of its own FAILs rest on word counts it got wrong (163 and 156 for drafts of 132 and 145). In other words, the judge is bad at what code does well (counting) and wasn't told to look for what we cared about (vagueness). So format checks belong in code, the rubric needs a vagueness rule, and until then the wall text stays a draft a curator edits. We found no invented fact in any draft.

### End to end

`eval/cases.csv` has **36 cases**: 20 *normal* (untouched holdout paintings), 6 *hard* (anonymous works, copies, two tiny 180-px photos), 6 *review* (crops of ~20% of a painting, which a curator should look at) and 4 *out of scope* (a gradient, a text screenshot, a bar chart, noise). For example, `n01` expects `school=Spanish; period=1600-1649; genre=Religious`, and `o03`, a synthetic bar chart, expects `out_of_scope`.

A decision is correct when the product flags out-of-scope inputs, sends review cases to review, and for a painting either gets school and date right or sends it to review when it would have been wrong. These cases cover A, B and the review rule; the curator is evaluated above.

| Kind | Cases | Sent to review | Correct decision |
|---|---|---|---|
| normal | 20 | 45% | 65% |
| hard | 6 | 33% | 50% |
| review | 6 | 67% | 67% |
| out of scope | 4 | 100% | 100% |

| On the 26 paintings (normal + hard) | Product | Baseline |
|---|---|---|
| Same-artist work in the top 5 | **0.58** | 0 (no list until a curator builds one) |
| Genre | **0.88** | 0.62 |
| School | 0.61 | 0.57 |
| Date within ±50 years | 0.54 | 0.69 |
| Time to a first list | **~1.5 s** | ~45 min |

The product clearly wins where the task needs it: related works, genre and time. It does **not** beat the majority guess on the date within ±50 years (the window 1550–1699 covers half the Prado), and it is only slightly better on school. That is an honest limit, and it's why the decision below treats school and date as hints, not attributions.

### Cost and latency

| | Per request |
|---|---|
| Latency, local, without Gemini | median 0.11 s (first request ~2.5 s to load the model) |
| Latency, local, with Gemini (36 cases) | median 1.5 s, p95 11.7 s (free-tier rate limits) |
| Latency online (31 live requests, Render free plan) | median 10.7 s (shared CPU, model loads after waking up, new images) |
| Gemini motifs | ~1,350 tokens, ≈ **€0.0004** at paid-tier prices, €0 on the free tier or when cached |
| Gemini wall text | ~1,000 input tokens + ~250 words, ≈ €0.001 per room, cached per room |
| Hosting | Render free plan (512 MB; peak ≈ 415 MB) |

At 10 queries a day, Gemini costs about €0.10 a month even at paid-tier prices. If Gemini is down, the request still gets an answer, ranked by style only.

## Operations

**What we log** (`logbook.py`, Postgres on Render): an image hash and five input features (no pixels), every component's output (context, related works, motifs, the proposed room with its visitor estimate and the λ = 0 comparison), review reasons, confidence, the bandit's arm, model and prompt versions, latency, tokens, cost and the user's 👍/👎. Not logged yet: rooms built from an idea (there is no image, so nothing to monitor) and the wall-text calls.

**Quality signals.** The Monitoring tab plots, over time, the share sent to review, the share of 👎 and mean confidence.

**Drift check.** We compute PSI (5 quantile bins) on five features: brightness, colour, contrast, sharpness and how close the best collection match is, against a reference of 50 holdout paintings.

The threshold took some thought. The usual "large shift" level is PSI 0.25, but with only 20 requests in a window, sampling noise alone can push PSI past that. So the alert fires when PSI > max(0.25, 2 × the PSI expected from noise). For a 20-request window that bar is 0.56; it falls to 0.32 at 50 requests and to 0.25 from about 100. We also tried watching the model's confidence, but at n = 20 it swung with the mix of schools (PSI 0.62 on normal inputs), so it is a quality signal, not a drift feature.

**Drift demo.** `eval/shifted.csv` holds 20 holdout paintings "photographed badly", the way a phone would in a dim gallery: darker, less colour, blurred, 560 px, heavy JPEG compression. Normal inputs stay at PSI 0.06–0.13 on every feature, so no alert. Shifted inputs reach 2.6–2.8 on brightness, colour, contrast and sharpness and 0.88 on top similarity, so the alert fires. False alarms on normal inputs: 0 of 5 features.

**Other alerts:** 👎 share above 40% of at least 20 rated requests, and more than 60% of the window sent to review (normal is 45%).

## Failures

12 of the 36 decisions were wrong:

| Cause | Component | Cases | Count |
|---|---|---|---|
| Confident but wrong school or date, mostly collapsing to "Spanish, 1600–1649" | B1 (class imbalance, unseen painter) | n05 n09 n11 n14 n20 h03 h06 | 7 |
| A detail crop not recognised as a fragment | A1 → B hand-off | r01 r05 | 2 |
| Sent to review although right (a cost, not a risk) | review rule | n16 n18 h01 | 3 |

Most of the damage comes from the classifier falling back on the majority class for painters it has never seen. What we would fix first:

1. **School.** Balanced class weights raise balanced accuracy from 0.23 to 0.32, but they hurt accuracy and calibration. Predicting the date first and the school given the date, or adding non-Spanish training data from other open collections, would help more.
2. **Fragments.** Gemini can already say "detail of a larger work", so a crop check is cheap to add.
3. **The wall-text judge.** Counts in code, vagueness in the rubric, and fresh labels to re-check it.

The curator's limit is data: the visitor model knows only 16 shows, so its estimate is an order of magnitude, not a forecast.

## Decision

**Review rule** (`pipeline.py`). A case goes to a curator if:

- the best match has cosine < 0.40, or Gemini says it isn't a painting → *out of scope*. All normal paintings score ≥ 0.46 and all non-paintings ≤ 0.29, so the line sits in a clear gap;
- the best match is < 0.65 → *weak match*: the related list is a poor lead (crops, bad photos);
- confidence, min(P(school), P(date within ±50 years)), is < 0.50.

Why 0.50? On the threshold sweep (`eval/threshold_sweep.csv`) it sends 36% of normal paintings to review on confidence alone, and the ones it lets through are right 53% of the time against 24% for the ones it holds back. Raising it to 0.60 would make the automatic ones more accurate (67%) but send 61% to review, which defeats the point of the tool. With all three rules, 45% of normal cases go to review: at 10 queries a day, that is **4–5 cases a day** for a curator.

**Go, with conditions.** Go as a research-lead and exhibition-drafting tool, not as an attribution or attendance-forecasting tool.

1. The related works are the product: hit@5 of 0.58 against 0, in seconds instead of 45 minutes. School and date are shown as hints with their probabilities and never written to the catalogue without a curator.
2. Hidden connections are leads, not findings: only ~17% of flagged pairs are truly by the same hand, so a curator checks any that gets used.
3. The exhibition is a draft. The visitor figure is shown with its 80% interval and the past shows behind it, and the wall text is always edited by a person, since the judge can't screen it (κ = −0.14).
4. If the drift alert fires, results are treated as unreviewed until the input quality is fixed.
5. A monthly check on fresh holdout works: hit@5 ≥ 0.5 and live 👎 ≤ 40%, otherwise retrain or roll back.

**No-go** for automated attribution or dating, since it doesn't beat the majority guess on the date, and for using the visitor estimate as a budget forecast, since it is typically off by ×1.25.

## Bonus: reinforcement learning

**The loop.** For each request a bandit (`rl.py`) chooses how the related works are ranked: `style` (by P(same hand)), `iconography` (bonus for shared motifs) or `serendipity` (bonus for other schools or centuries). The user's 👍/👎 is logged with the arm. Every 30 seconds the posterior is rebuilt from the logs, and the next request samples from it. The Monitoring tab shows each arm's counts and P(best), so you can watch the behaviour change.

**Reward.** 1 for 👍, 0 for 👎, nothing for unrated requests (silence isn't failure). It is meant to reward useful lists, but a list full of Velázquez may get a 👍 because it is attractive, not because it is a good lead. On the website the rating also sits under the exhibition, so a 👍 may partly reward the room, which the bandit doesn't control. And the reward we actually care about, a confirmed attribution, arrives months later and is never observed. Even our simulator can be gamed: its reward counts shared motifs, which the `iconography` arm optimises directly, so of course it wins the simulation (0.74 vs 0.65 vs 0.43).

**Exploration.** Thompson sampling on Beta posteriors: it explores in proportion to uncertainty and, unlike ε-greedy, needs no tuning. Exploring is cheap here, because a user who gets the worse arm still sees five real related works, just in a different order.

**Simulated vs real.** The prior comes from a simulation on 112 holdout paintings and is worth 10 ratings per arm, so about 10 real ratings outweigh it. On 2 Dec we uploaded 25 holdout paintings to the live app, and one of us rated each related list (would these be useful leads?) on a page that hid which arm had produced it. The ratings went through the app's own feedback endpoint, so they are in the Postgres logs like any user's: 22 👍 and 3 👎.

| Arm | Shown (real) | 👍 / 👎 (real) | Posterior mean, before → after | P(best), before → after |
|---|---|---|---|---|
| `style` | 10 | 5 / 0 | 0.627 → 0.736 | 0.285 → 0.268 |
| `iconography` | 19 | 16 / 2 | 0.701 → 0.814 | 0.668 → **0.729** |
| `serendipity` | 2 | 1 / 1 | 0.441 → 0.449 | 0.047 → **0.003** |

The visible change: `serendipity` is now chosen ~0.3% of the time instead of ~5%, and `iconography` 73% instead of 67%. But we wouldn't read too much into it. There is one rater, and the arms weren't shown equally: the prior already favoured `iconography`, so it was shown 19 times and `serendipity` twice, while `style` went 5 for 5 and barely got a chance. That is the feedback loop below, happening in our own data.

**Risks.** *Feedback loop:* the arm shown most gets rated most, so an early wrong estimate can stick (Thompson sampling softens this by still sampling the others). *Who rates:* a few enthusiastic users, or only unhappy ones, bias the reward, and ratings are per request, not per user, so one person can dominate. *Calibration:* the simulated prior isn't calibrated to real curators, which is why it only counts for 10 ratings.

## How to run it

Follow SETUP.md. The only key is `GEMINI_API_KEY`; without it the app still works and ranks by style only. Everything it needs is in the repo (`assets/`, 33 MB), so there is no download. The first request takes ~2–3 s to load the models, and Render's free plan takes about a minute to wake after 15 idle minutes.

## AI use

We used Claude Code (Anthropic) to write and debug much of the code and to edit this report for length. The problem, the components and how they connect, the metrics, the drift threshold, the review rule, the test cases, our PASS/FAIL labels and the analysis are the team's.
