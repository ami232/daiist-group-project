# AI4I model data

The proposed product supports a maintenance planner deciding which machine readings to review first.
One possible baseline for the team to assess is the plant's existing manual screening or fixed sensor limits.
The current prototype only recommends a queue.

`risk_tree.json` is an exported classification tree derived from the [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C), UCI Machine Learning Repository, 2020, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source is synthetic. The model uses the product variant and five sensor fields. It excludes row and product identifiers and failure-mode flags.

To reproduce the tree, download and unzip the dataset from UCI and run `uv run python train_risk.py /path/to/ai4i2020.csv`. It compares three trees using the first 55% of rows for training and the next 15% for validation, then refits the selected tree on the first 70%. The last 30% are scored with the exported tree. See [risk_evaluation.json](risk_evaluation.json) for counts, average precision and precision/recall at different thresholds. The app does not need scikit-learn or the original CSV at runtime.

The three trees compare raw sensor inputs with a compact set of derived features: temperature gap, mechanical power and torque times wear. The wear-only score is a comparison for the fault model. The end-to-end business baseline is a separate team decision. The model thresholds in the output are options to assess, and the flagged share there covers only the score threshold, before Gemini and the out-of-range rule. The data are synthetic, with derived features that reflect the same physics as the data generator. An earlier prototype also used the last 30% for reporting. Treat these results as a benchmark on this dataset.

## Model audit

Run `uv run python audit_risk.py /path/to/ai4i2020.csv` after training. It checks the CSV hash and verifies that the exported model, as loaded by the app, reproduces the holdout average precision. It writes [risk_audit.json](risk_audit.json).

- `matched_review_capacity` gives the tree, the wear-only benchmark and a rule based on sensor limits the same number of reviews on the holdout. The sensor rule uses the most unusual reading across low temperature gap, low or high mechanical power, high torque times wear and high tool wear. It learns nothing from the holdout labels. Its reference distributions use only nonfault rows in the training portion. This is a retrospective batch comparison. Equal scores are ordered by source row order, and the output shows possible catches under different choices at the cutoff.
- `by_reported_failure_mode`, `by_product_variant` and `by_holdout_period` report denominators and catches at the prototype threshold. Some fault types overlap, so their counts cannot be added. A slice with no labeled faults has undefined recall. The failure mode flags are used for diagnosis after scoring.
- `earlier_expanding_window_replay` fits on past rows and scores the next window four times. It provides an earlier view of modes missing from the last 3,000 rows. These are replay models built from successively larger prefixes, separate from the final deployed tree.
- `experimental_wear_override` measures the cost of also reviewing readings at 200 minutes of wear or above. The cutoff is a synthetic-data experiment and is not part of the app’s queue policies.
- `paired_average_precision_intervals` resamples contiguous blocks of 100 rows with the same draws for each method and includes the difference between the tree and each benchmark. These intervals describe uncertainty within the synthetic holdout under that resampling scheme.

The Gemini tool selects a queue ID from the policies allowed for the assessment. The display uses a fixed description for each queue. In the prototype the cost field assumes the Gemini free tier. Use a free-tier key for that assumption and have the team document the scenario it evaluates.

The team should agree on its baseline, scoring rules, review thresholds and drift design. It should write the evaluation cases and report analysis, and disclose the AI coding assistance in the final report.
