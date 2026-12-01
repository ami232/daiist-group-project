"""
Train component A (scam probability). `uv run python train.py`

1. Downloads the dataset (if missing) and builds one text per posting.
2. Stratified train/test split (80/20).
3. Compares 4 models: keyword rule (baseline), LR on our features, TF-IDF + LR, and TF-IDF + our features + LR (the one the app uses).
4. Picks the decision threshold from costs, and the "unsure" review band.
5. Saves the chosen model to models/component_a.joblib and the test ids to data/test_ids.csv.
"""

import json
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import MODEL_FEATURES, posting_text, text_features

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "fake_job_postings.csv"
DATA_URL = "https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction/resolve/main/fake_job_postings.csv"
TEST_IDS = ROOT / "data" / "test_ids.csv"
MODEL_FILE = ROOT / "models" / "component_a.joblib"
METRICS_FILE = ROOT / "eval" / "component_a_metrics.csv"

# Costs of each mistake, in euros (justified in REPORT.md, "Business case").
COST_FALSE_NEGATIVE = 300  # a student trusts a scam: fees paid, ID risk, time lost
COST_FALSE_POSITIVE = 10   # a real posting is flagged: careers office checks it by hand (~15 min)

CHOSEN = "combined_lr"  # which model the app uses (see REPORT.md for why)


def load_dataset() -> pd.DataFrame:
    """The Kaggle/EMSCAD dataset (17,880 postings). Downloaded once, not in git (50 MB)."""
    if not DATA.is_file():
        print("Downloading the dataset (50 MB)...")
        DATA.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA)
    df = pd.read_csv(DATA)
    df["text"] = df.apply(posting_text, axis=1)  # same kind of text as a pasted ad
    return df


def feature_table(texts) -> pd.DataFrame:
    """One row of explainable features per text (same function as in the app)."""
    return pd.DataFrame([text_features(t) for t in texts])[MODEL_FEATURES]


def make_models() -> dict:
    """The two learned models we compare. class_weight='balanced' because only ~5% are fake."""
    return {
        "features_lr": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "tfidf_lr": make_pipeline(
            TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True),
            LogisticRegression(class_weight="balanced", max_iter=1000),
        ),
        # Words AND our features in one logistic regression: accurate and still explainable.
        "combined_lr": make_pipeline(
            ColumnTransformer([
                ("words", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True), "text"),
                ("flags", StandardScaler(), MODEL_FEATURES),
            ]),
            LogisticRegression(class_weight="balanced", max_iter=2000),
        ),
    }


def model_input(name: str, df: pd.DataFrame):
    """features_lr reads our feature table, tfidf_lr the raw text, combined_lr both."""
    if name == "features_lr":
        return feature_table(df["text"])
    if name == "tfidf_lr":
        return df["text"]
    return combined_input(df["text"])


def combined_input(texts) -> pd.DataFrame:
    """A table with the text column + one column per feature (input of combined_lr)."""
    table = feature_table(texts)
    table.insert(0, "text", list(texts))
    return table


def keyword_rule(df: pd.DataFrame) -> np.ndarray:
    """Baseline 'by eye': call it a scam if 2+ obvious red-flag keywords appear."""
    f = feature_table(df["text"])
    flags = ["money_upfront", "personal_contact", "no_experience", "urgency", "easy_money", "asks_personal_data"]
    return (f[flags].sum(axis=1) >= 2).astype(float).to_numpy()


def cost_threshold(y, proba) -> float:
    """Threshold with the lowest total cost (FN x cost + FP x cost) on cross-validated predictions."""
    grid = np.linspace(0.05, 0.95, 91)
    costs = [COST_FALSE_NEGATIVE * ((proba < t) & (y == 1)).sum() + COST_FALSE_POSITIVE * ((proba >= t) & (y == 0)).sum() for t in grid]
    return float(grid[int(np.argmin(costs))])


def review_band(y, proba) -> tuple[float, float]:
    """Unsure band [LOW, HIGH]: under LOW we still catch 98% of scams; over HIGH 80% of flags are real scams."""
    grid = np.linspace(0.01, 0.99, 99)
    low = max(t for t in grid if recall_score(y, proba >= t) >= 0.98)  # flagging from LOW up keeps recall >= 98%
    high = min(t for t in grid if precision_score(y, proba >= t, zero_division=0) >= 0.80)  # precision >= 80% above HIGH
    return float(min(low, high)), float(max(low, high))


def scores(y, proba, threshold) -> dict:
    pred = proba >= threshold
    return {
        "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
        "f1": f1_score(y, pred), "pr_auc": average_precision_score(y, proba),
        "roc_auc": roc_auc_score(y, proba), "threshold": threshold,
        "flagged_share": pred.mean(),
    }


def main() -> None:
    df = load_dataset()
    train, test = train_test_split(df, test_size=0.2, stratify=df["fraudulent"], random_state=42)
    y_train, y_test = train["fraudulent"].to_numpy(), test["fraudulent"].to_numpy()
    print(f"train {len(train)}, test {len(test)}, share fake {y_train.mean():.3f}")

    rows, fitted = [], {}
    # Baseline: keyword rule, no learning (0/1 output, so PR-AUC is low by design).
    rows.append({"model": "keyword_rule (baseline)"} | scores(y_test, keyword_rule(test), 0.5))

    for name, model in make_models().items():
        x_train, x_test = model_input(name, train), model_input(name, test)
        cv_proba = cross_val_predict(model, x_train, y_train, cv=5, method="predict_proba")[:, 1]
        threshold = cost_threshold(y_train, cv_proba)  # chosen on TRAIN only, never on test
        band = review_band(y_train, cv_proba)
        model.fit(x_train, y_train)
        proba = model.predict_proba(x_test)[:, 1]
        in_band = ((proba >= band[0]) & (proba <= band[1])).mean()  # share of postings sent to a person
        rows.append({"model": name} | scores(y_test, proba, threshold) | {"band_low": band[0], "band_high": band[1], "share_in_band": in_band})
        fitted[name] = (model, threshold, band)

    table = pd.DataFrame(rows).round(3)
    print(table.to_string(index=False))
    METRICS_FILE.parent.mkdir(exist_ok=True)
    table.to_csv(METRICS_FILE, index=False)

    # Save the chosen model + its thresholds in one small file (committed to git).
    model, threshold, band = fitted[CHOSEN]
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "name": CHOSEN, "threshold": threshold, "band": band, "features": MODEL_FEATURES}, MODEL_FILE)
    test[["job_id"]].to_csv(TEST_IDS, index=False)  # the test split as ids (the text is in the dataset)
    print(f"\nSaved {MODEL_FILE.relative_to(ROOT)} ({CHOSEN}, threshold {threshold:.2f}, review band {band[0]:.2f}-{band[1]:.2f}).")

    # Coefficients of the features model, to explain it (bigger = pushes towards 'scam').
    lr = fitted["features_lr"][0][-1]
    coefs = pd.Series(lr.coef_[0], index=MODEL_FEATURES).sort_values()
    print("\nFeature coefficients (features_lr):\n" + coefs.round(2).to_string())
    (ROOT / "eval" / "component_a_coefficients.json").write_text(json.dumps(coefs.round(3).to_dict(), indent=1))


if __name__ == "__main__":
    main()
