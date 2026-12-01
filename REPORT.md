# Group Assignment Report

- **Team** (Blackboard group name):
- **Section**: [BBADBA 5A | BBADBA 5B | PPLEDBA 5A]
- **App URL** (on Render):
- **Final commit** (tag `final`):

*At most about 3,000 words, tables excluded. Members and who did what go in CONTRIBUTIONS.md.*

## Business case

*Who uses it, which decision or task it supports, what happens today without it (the baseline), the success metric, and a rough value in euros with the assumptions behind it.*

## Architecture

*The two components and how one feeds the other: a diagram plus a short walk-through of one request from input to output. Which models or APIs, and why those. What you reused from assignments 1–3, and whose it was.*

## Data

**Component A (vision).** Public dataset *Solar panel classification* (Roboflow Universe, v2, exported 2024-10-14), https://universe.roboflow.com/solar-panel-wtfa8/solar-panel-classification-xembb, licence CC BY 4.0 (attribution: the dataset's authors on Roboflow Universe). It has 5 classes: Clean, Dusty, Bird-drop, Electrical-damage and Physical-Damage. The export has 1,463 files, but the train folder contains 3 augmented copies (crop and rotation) of each source photo, so we deduplicated by original photo (the file name before `.rf.`): **587 unique photos** (Clean 176, Bird-drop 138, Dusty 123, Electrical-damage 90, Physical-Damage 60).

We do not train anything: Component A is a prompted pretrained model, so the data is used only for evaluation and for the end-to-end sets. To avoid leakage we split by original photo and used only the valid/test photos (149 unique photos), never the augmented train copies:

| Use | Size | File |
|---|---|---|
| Component A test set | 70 photos (Clean 16, Dusty 12, Bird-drop 13, Electrical 16, Physical 13) | `eval/component_a_test/` |
| End-to-end cases | 35 | `eval/cases.csv` |
| Drift reference | 35 | `eval/reference.csv` |
| Shifted set (darkened or blurred) | 12 | `eval/shifted.csv` |

Known limitations: the export stretches every image to 640×640 (aspect ratio is distorted); one file named `Bird-3` sits in the Physical-Damage folder (label noise) and some Electrical images exist as both .jpg and .png (possible duplicates); the classes are not balanced. We reviewed all 152 images used in this repository. One test photo (a_041) shows a worker's face in profile, and a few show people at a distance, residential roofs or parked cars; none has a readable licence plate or address. Some images carry third-party watermarks, so the dataset's CC BY 4.0 licence may not cover every original image. The app never stores the uploaded image: the logs keep only the label, the confidence and three numeric image features.

## Evaluation

### Components

**Component A: Gemini (`gemini-3.5-flash-lite`) with a fixed prompt (p1), temperature 0, image resized to 768 px, structured JSON output with the five labels.** Metric: accuracy and per-class recall (a missed damage is the costly error: the customer gets no technician). Test set: 70 photos not used to write the prompt.

**Accuracy 0.771 (54/70).**

| Class | Precision | Recall | F1 | n |
|---|---|---|---|---|
| Clean | 0.76 | 1.00 | 0.86 | 16 |
| Dusty | 0.73 | 0.67 | 0.70 | 12 |
| Bird-drop | 0.73 | 0.85 | 0.79 | 13 |
| Electrical-damage | 1.00 | 0.44 | 0.61 | 16 |
| Physical-Damage | 0.75 | 0.92 | 0.83 | 13 |

Confusion matrix (rows = true, columns = predicted):

| | Clean | Dusty | Bird-drop | Electrical | Physical |
|---|---|---|---|---|---|
| Clean | 16 | 0 | 0 | 0 | 0 |
| Dusty | 4 | 8 | 0 | 0 | 0 |
| Bird-drop | 0 | 2 | 11 | 0 | 0 |
| Electrical-damage | 1 | 1 | 3 | 7 | 4 |
| Physical-Damage | 0 | 0 | 1 | 0 | 12 |

What the numbers say:
- **The main weakness is Electrical-damage**: it is never wrongly predicted (precision 1.00) but only 7 of 16 are recognised. Four more are labelled Physical-Damage, which still sends the customer to a technician, so the real damage that slips through is **6 of 29 damaged panels** (5 Electrical, 1 Physical), mostly labelled Bird-drop. Damage-versus-no-damage recall is 23/29 = 0.79.
- Dusty is often taken for Clean (4 of 12), a mild error: no cleaning is recommended.
- **The model's confidence is not usable.** Mean confidence is 0.94 when right and 0.90 when wrong. A threshold of 0.6 to 0.8 sends only 1% of photos to a person and catches none of the 6 missed damages; 0.9 sends 14% and raises the accuracy of the rest only to 0.817.
- We kept the first prompt (p1). We wrote a second, more detailed prompt but did not adopt it: we decided to report the measured weakness and handle it with the review rule rather than keep tuning against a small test set.

### End to end

*How you wrote `eval/cases.csv` (counts by kind, two examples). Results against the baseline. Where the output is free text: the judge's rubric and your agreement with it on your own labels.*

### Cost and latency

*Per request: tokens, euros and seconds, for each component and in total. What it would cost per month at the volume in your business case.*

## Operations

*What you log. The quality signal and the drift check you monitor, the reference set, and the alert threshold with its justification. The drift demo: what you shifted, and the result with the alert firing (screenshot or numbers). The rate of false alarms on normal inputs.*

## Failures

*Failed end-to-end cases grouped by cause (which component, or the hand-off between them), with counts, and what you would fix first.*

## Decision

Because confidence does not work, the rule for Component A is based on the predicted label: **a photo goes to a person unless A predicts Clean or Dusty.** We compared rules on the 70 test photos:

| Rule | Photos reviewed | Errors caught (of 16) | Missed damages caught (of 6) |
|---|---|---|---|
| none | 0% | 0 | 0 |
| confidence < 0.6 | 1% | 1 | 0 |
| confidence < 0.8 | 1% | 1 | 0 |
| predicted damage (Electrical or Physical) | 33% | 4 | 0 |
| predicted Clean | 30% | 5 | 1 |
| **anything except Clean/Dusty (chosen)** | **54%** | **8** | **4** |

Why: in a warranty setting a missed damage costs far more than an extra review, and most missed damages were predicted as Bird-drop. The cost is that only 46% of photos are handled automatically. Among the 32 photos A handles alone, 24 are right (0.75) and 2 are still missed damages (Electrical predicted Clean or Dusty), so the system should not be sold as a replacement for the technician. Caveats: there are only 6 missed damages, so the figures are indicative; and we picked the rule after looking at this test set, so its numbers are somewhat optimistic.


## Bonus: reinforcement learning

*Delete this section if you did not do it. The loop (feedback → reward → update → behaviour), the reward and what it could reward by accident, the exploration strategy and its cost, the evidence from real logs (and which part was simulated), the risks.*

## How to run it

*Anything beyond SETUP.md that the professor needs to run it: which keys, any download step, how long the first run takes.*

## AI use

*What you used and how, or "none".*
