"""
How many test postings have an identical twin in the training set?  `uv run python check_duplicates.py`

Why: the EMSCAD dataset contains many duplicate postings, and train.py splits it at random,
so the same text can end up on both sides (train AND test). That makes the test numbers look
better than they are. This script counts those twins and re-scores the saved model on the
test postings that have no twin. It does not change the model or any file.

Needs: data/fake_job_postings.csv (train.py downloads it), data/test_ids.csv and models/component_a.joblib.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from features import posting_text
from train import combined_input  # builds the same table of text + features that the model was trained on

ROOT = Path(__file__).resolve().parent


def same_text(text: str) -> str:
    """Normalise spaces so that two copies of a posting count as identical."""
    return " ".join(str(text).split())


def main() -> None:
    # 1. The whole dataset, one text per posting (the same text the model saw).
    df = pd.read_csv(ROOT / "data" / "fake_job_postings.csv")
    df["text"] = df.apply(posting_text, axis=1)
    df["key"] = df["text"].map(same_text)

    # 2. Which postings are in the test split (train.py saved their ids).
    test_ids = set(pd.read_csv(ROOT / "data" / "test_ids.csv")["job_id"])
    df["in_test"] = df["job_id"].isin(test_ids)

    # 3. For every text: how many copies are there in total, and how many are in the test split?
    counts = df.groupby("key")["in_test"].agg(copies="size", in_test="sum")
    print(f"Distinct texts: {len(counts)} of {len(df)} postings")

    # 4. A test posting has a "twin" if the same text also appears in the training set.
    test = df[df["in_test"]].copy()
    test["twin_in_train"] = test["key"].map(lambda k: counts.loc[k, "copies"] - counts.loc[k, "in_test"] > 0)
    fraud = test["fraudulent"] == 1
    print(f"Test postings with an identical text in train: {test['twin_in_train'].sum()} of {len(test)} "
          f"({test['twin_in_train'].mean() * 100:.1f}%)")
    print(f"  of the fraudulent ones: {(test['twin_in_train'] & fraud).sum()} of {fraud.sum()}")

    # 5. Score the saved model on all test postings, then without the ones that have a twin.
    saved = joblib.load(ROOT / "models" / "component_a.joblib")
    proba = saved["model"].predict_proba(combined_input(test["text"]))[:, 1]
    y = test["fraudulent"].to_numpy()
    twin = test["twin_in_train"].to_numpy()

    def report(name: str, keep) -> None:
        pred = proba[keep] >= saved["threshold"]
        print(f"{name}: n={keep.sum()}, fraudulent={y[keep].sum()}, "
              f"precision={precision_score(y[keep], pred):.3f}, recall={recall_score(y[keep], pred):.3f}, "
              f"F1={f1_score(y[keep], pred):.3f}, PR-AUC={average_precision_score(y[keep], proba[keep]):.3f}")

    report("All test postings      ", np.ones(len(y), dtype=bool))
    report("Without a twin in train", ~twin)
    report("With a twin in train   ", twin)


if __name__ == "__main__":
    main()
