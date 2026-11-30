"""
Component 2 (tabular ML): predicts the Nutri-Score (A-E) from what a label shows.

Model: scikit-learn HistGradientBoostingClassifier trained on ~97,000 Spanish
products of Open Food Facts (training/03_train.py). Features: the 8 nutrients of
an EU nutrition table per 100 g/ml plus the product type that component 1 reads.
Fibre is often missing from labels; the model handles missing values natively.
It never sees the % of fruit/vegetables/legumes, which the official formula needs
but labels don't print: that is why a model and not the formula.
"""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "data" / "nutriscore_model.joblib"

# vision categories -> model groups
GROUP_OF = {
    "salty_snacks": "salty_snacks", "biscuits_cakes": "biscuits_cakes", "chocolate_sweets": "chocolate_sweets",
    "dairy_desserts": "dairy_desserts", "breakfast_cereals": "breakfast_cereals", "nuts": "nuts",
    "beverages": "beverages", "cheese": "cheese", "fats_oils": "fats_oils", "other_food": "other",
}


@lru_cache(maxsize=1)
def bundle() -> dict:
    return joblib.load(MODEL_FILE)


def version() -> str:
    return bundle()["version"]


def predict(label: dict) -> dict:
    b = bundle()
    group = GROUP_OF.get(label.get("category"), "other")
    row = {f: (np.nan if label.get(f) is None else float(label[f])) for f in b["features"] if f != "group"}
    row["group"] = b["groups"].index(group)
    X = pd.DataFrame([row], columns=b["features"])
    proba = b["model"].predict_proba(X)[0]
    i = int(np.argmax(proba))
    return {
        "grade": b["grades"][i].upper(),
        "confidence": round(float(proba[i]), 3),
        "probabilities": {g.upper(): round(float(p), 3) for g, p in zip(b["grades"], proba)},
        "group": group,
    }
