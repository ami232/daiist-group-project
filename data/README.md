# AI4I model data

The proposed product supports a maintenance planner deciding which machine readings to review first.
One possible baseline for the team to assess is the plant's existing manual screening or fixed sensor limits.
The current prototype only recommends a queue.

`risk_tree.json` is an exported classification tree derived from the [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C), UCI Machine Learning Repository, 2020, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source is synthetic. The model uses the product variant and five sensor fields. It excludes row and product identifiers and failure-mode flags.

To reproduce the tree, download and unzip the dataset from UCI and run `uv run python train_risk.py /path/to/ai4i2020.csv`. The script trains on the first 70% of rows in file order and prints initial holdout metrics on the remaining 30%. The exported model is already included and the app does not need scikit-learn or the raw dataset at runtime.

The Gemini tool selects a queue ID from the policies allowed for the assessment. The display uses a fixed description for each queue. In the prototype the cost field assumes the Gemini free tier. Use a free-tier key for that assumption and have the team document the scenario it evaluates.

The team should agree on its baseline, scoring rules, review thresholds and drift design. It should write the evaluation cases and report analysis, and disclose the AI coding assistance in the final report.
