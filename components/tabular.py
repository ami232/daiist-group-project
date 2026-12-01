"""
Component A — tabular ML: dropout risk at the end of a student's 1st semester.

Reused from Tomás Roschge's assignment 1 (github.com/tomasroschge/daiist-assignment-1,
branch `assignment-1`): same dataset (UCI #697), same leakage rules (no 2nd-semester
columns, no tuition/debtor flags), same cohort split and the same L2 logistic
regression (C = 0.03) with a cost-chosen threshold. Only the scikit-learn version is
kept: PyTorch does not fit in Render's 512 MB.

What changed for the product: the model now reads a *student record* (the JSON the
App tab sends, see `RECORD_FIELDS`) instead of a raw UCI row, validates it, and
explains each prediction with the factors that push the risk up or down. Training
goes through the same `record_from_uci_row -> features_from_record` path, so the
app transforms inputs exactly like training did.

    uv run python -m components.tabular train      # fits the model -> models/dropout_model.joblib
    uv run python -m components.tabular evaluate   # test-cohort metrics -> eval/component_a_metrics.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "students.csv"
MODEL_PATH = ROOT / "models" / "dropout_model.joblib"
METRICS_PATH = ROOT / "eval" / "component_a_metrics.json"

VERSION = "dropout-logreg-v1"  # bump when the model or its features change

SEED = 42
C = 0.03                 # chosen in assignment 1 by validation log loss
COST_FN = 3000           # missed dropout: remaining tuition lost (€)
COST_FP = 300            # intervention offered to a student who would have graduated (€)

# Cohorts: the macro columns identify the enrollment year (see assignment 1).
UNEMPLOYMENT_TO_COHORT = {
    7.6: 2008, 9.4: 2009, 10.8: 2010, 12.7: 2011, 15.5: 2012,
    16.2: 2013, 13.9: 2014, 12.4: 2015, 11.1: 2016, 8.9: 2017,
}
TRAIN_COHORTS = list(range(2008, 2014))
VAL_COHORTS = [2014, 2015]
TEST_COHORTS = [2016, 2017]

# ----------------------------------------------------------------------------- record

COURSES = {
    33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
    8014: "Social Service (evening)", 9003: "Agronomy", 9070: "Communication Design",
    9085: "Veterinary Nursing", 9119: "Informatics Engineering", 9130: "Equinculture",
    9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
    9556: "Oral Hygiene", 9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication", 9853: "Basic Education",
    9991: "Management (evening)",
}
APPLICATION_MODES = {
    1: "general_1st_phase", 17: "general_2nd_phase", 18: "general_3rd_phase",
    39: "over_23", 43: "change_of_course", 44: "tech_specialization_diploma",
    7: "holder_of_other_higher_course", 42: "transfer", 51: "change_of_institution",
    16: "special_madeira", 53: "short_cycle_diploma", 15: "international",
}
PREVIOUS_QUALIFICATIONS = {
    1: "secondary", 39: "tech_specialization", 19: "basic_3rd_cycle", 3: "degree",
    12: "other_11th_year", 40: "higher_ed_1st_cycle", 42: "professional_higher_technical",
}
HIGHER_ED_CODES = {2, 3, 4, 5, 6, 40, 41, 42, 43, 44}

# The fields of a student record: name -> (type, required, help). This is the input
# contract of the whole product (App tab form, eval/cases.csv, reference/shifted).
RECORD_FIELDS: dict[str, tuple[type, bool, str]] = {
    "course": (str, True, "degree programme, one of COURSES"),
    "evening": (bool, False, "attends in the evening"),
    "age_at_enrollment": (int, True, "age when enrolling"),
    "displaced": (bool, False, "lives away from home to study"),
    "special_needs": (bool, False, "has educational special needs"),
    "scholarship": (bool, False, "holds a scholarship"),
    "application_mode": (str, False, "how the student entered, one of APPLICATION_MODES or 'other'"),
    "application_order": (int, False, "rank of this programme in the application (1 = first choice)"),
    "previous_qualification": (str, False, "one of PREVIOUS_QUALIFICATIONS or 'other'"),
    "previous_qualification_grade": (float, False, "95-200 (Portuguese 0-200 scale)"),
    "admission_grade": (float, False, "95-200 (Portuguese 0-200 scale)"),
    "parents_higher_ed": (int, False, "how many parents have higher education: 0, 1 or 2"),
    "s1_units_credited": (int, False, "1st-semester units credited from earlier studies"),
    "s1_units_enrolled": (int, True, "1st-semester units enrolled"),
    "s1_units_evaluated": (int, True, "1st-semester evaluations taken"),
    "s1_units_approved": (int, True, "1st-semester units approved"),
    "s1_grade_average": (float, True, "average 1st-semester grade, 0-20 (0 = nothing approved)"),
    "s1_units_without_evaluation": (int, False, "1st-semester units with no evaluation"),
}
DEFAULTS = {
    "evening": False, "displaced": False, "special_needs": False, "scholarship": False,
    "application_mode": "general_1st_phase", "application_order": 1,
    "previous_qualification": "secondary", "previous_qualification_grade": 130.0,
    "admission_grade": 125.0, "parents_higher_ed": 0, "s1_units_credited": 0,
    "s1_units_without_evaluation": 0,
}
# Keys that would mean personal or sensitive data reached the product. The record is refused.
PERSONAL_KEYS = {"gender", "sex", "nationality", "marital_status", "religion", "ethnicity", "name", "first_name", "last_name", "full_name", "email", "phone", "student_id",
                 "id_number", "dni", "passport", "address", "photo", "date_of_birth"}


class InvalidRecord(ValueError):
    """The input is not a usable 1st-semester student record."""


def record_from_uci_row(row: pd.Series) -> dict:
    """A UCI row as the student record the product receives (no 2nd-semester data)."""
    s1 = "Curricular units 1st sem ({})".format
    mother, father = int(row["Mother's qualification"]), int(row["Father's qualification"])
    return {
        "course": COURSES.get(int(row["Course"]), str(row["Course"])),
        "evening": bool(row["Daytime/evening attendance"] == 0),
        "age_at_enrollment": int(row["Age at enrollment"]),
        "displaced": bool(row["Displaced"]),
        "special_needs": bool(row["Educational special needs"]),
        "scholarship": bool(row["Scholarship holder"]),
        "application_mode": APPLICATION_MODES.get(int(row["Application mode"]), "other"),
        "application_order": int(row["Application order"]),
        "previous_qualification": PREVIOUS_QUALIFICATIONS.get(int(row["Previous qualification"]), "other"),
        "previous_qualification_grade": float(row["Previous qualification (grade)"]),
        "admission_grade": float(row["Admission grade"]),
        "parents_higher_ed": int(mother in HIGHER_ED_CODES) + int(father in HIGHER_ED_CODES),
        "s1_units_credited": int(row[s1("credited")]),
        "s1_units_enrolled": int(row[s1("enrolled")]),
        "s1_units_evaluated": int(row[s1("evaluations")]),
        "s1_units_approved": int(row[s1("approved")]),
        "s1_grade_average": round(float(row[s1("grade")]), 2),
        "s1_units_without_evaluation": int(row[s1("without evaluations")]),
    }


def _coerce(name: str, value, kind: type):
    if kind is bool:
        if isinstance(value, str):
            if value.strip().lower() in {"true", "yes", "1", "si", "sí"}:
                return True
            if value.strip().lower() in {"false", "no", "0"}:
                return False
            raise InvalidRecord(f"`{name}` must be true or false, got {value!r}")
        return bool(value)
    try:
        number = kind(value)
    except (TypeError, ValueError):
        raise InvalidRecord(f"`{name}` must be a {kind.__name__}, got {value!r}") from None
    if kind in (int, float) and (isinstance(number, float) and math.isnan(number)):
        raise InvalidRecord(f"`{name}` is missing")
    return number


def parse_record(raw) -> dict:
    """Validate a record (dict or JSON text) and fill optional fields with defaults.

    Raises InvalidRecord with a message a user can act on.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raise InvalidRecord("The input is not a student record (expected a JSON object with the "
                                "student's 1st-semester data).") from None
    if not isinstance(raw, dict):
        raise InvalidRecord("The input is not a student record (expected a JSON object).")
    keys = {k.strip().lower() for k in raw}
    if found := sorted(keys & PERSONAL_KEYS):
        raise InvalidRecord(f"The record contains personal data ({', '.join(found)}). Remove it: the "
                            "product only needs anonymous academic data.")
    # an unknown field would be silently ignored: a 2nd-year record (year_of_study, s3_...) or a
    # misspelled optional field (its default would be used instead) must not get a normal plan
    if unknown := sorted(keys - set(RECORD_FIELDS)):
        raise InvalidRecord(f"Unknown fields: {', '.join(unknown)}. The product only scores 1st-year "
                            f"students at the end of the 1st semester, with these fields: "
                            f"{', '.join(RECORD_FIELDS)}.")
    missing = [k for k, (_, required, _) in RECORD_FIELDS.items() if required and raw.get(k) in (None, "")]
    if missing:
        raise InvalidRecord(f"Missing required fields: {', '.join(missing)}.")

    record = {}
    for name, (kind, _, _) in RECORD_FIELDS.items():
        value = raw.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            value = DEFAULTS.get(name)  # an empty optional field (e.g. from a form) gets its default
        record[name] = _coerce(name, value, kind) if kind is not str else str(value).strip()

    # categories: an unknown value would silently become "infrequent" and move the prediction
    for name, allowed in (("course", COURSES.values()),
                          ("application_mode", [*APPLICATION_MODES.values(), "other"]),
                          ("previous_qualification", [*PREVIOUS_QUALIFICATIONS.values(), "other"])):
        match = {a.lower(): a for a in allowed}.get(record[name].lower())
        if match is None:
            raise InvalidRecord(f"Unknown `{name}` {record[name]!r}. Expected one of: {', '.join(allowed)}.")
        record[name] = match

    # grades are on Portugal's 0-200 scale, and 95 is the minimum to be admitted (all 4,424
    # students are within 95-190); this also catches a grade typed on the 0-20 scale
    for name, low, high in (("admission_grade", 95, 200), ("previous_qualification_grade", 95, 200),
                            ("parents_higher_ed", 0, 2), ("application_order", 0, 9)):
        if not low <= record[name] <= high:
            raise InvalidRecord(f"`{name}` must be between {low} and {high}, got {record[name]}.")

    enrolled, approved = record["s1_units_enrolled"], record["s1_units_approved"]
    counts = ("s1_units_enrolled", "s1_units_approved", "s1_units_evaluated", "s1_units_credited",
              "s1_units_without_evaluation")
    if min(record[c] for c in counts) < 0:
        raise InvalidRecord("Unit counts cannot be negative.")
    if approved > enrolled:
        raise InvalidRecord(f"More units approved ({approved}) than enrolled ({enrolled}).")
    if not 0 <= record["s1_grade_average"] <= 20:
        raise InvalidRecord("`s1_grade_average` must be between 0 and 20.")
    if not 15 <= record["age_at_enrollment"] <= 80:
        raise InvalidRecord("`age_at_enrollment` must be between 15 and 80.")
    return record


# ----------------------------------------------------------------------------- features

NUMERIC = [
    "s1_enrolled", "s1_approval_rate", "s1_failed_units", "s1_evals_per_unit",
    "s1_grade", "s1_units_without_eval", "admission_grade", "prev_qual_grade",
    "log_age_at_enrollment", "application_order", "parents_higher_ed",
]
BINARY = [
    "s1_no_grade", "s1_no_evaluations", "s1_has_credits",
    "scholarship", "mature_student", "evening", "displaced",
    "special_needs",
]
# Not used on purpose: gender, nationality and marital status. An intervention should not
# depend on them, and leaving them out costs 0.004 AUC on test (0.895 -> 0.891).
CATEGORICAL = ["course", "application_mode", "prev_qualification"]
FEATURES = NUMERIC + BINARY + CATEGORICAL


def features_from_record(r: dict) -> dict:
    """The model's features, as in assignment 1's `engineer_features`."""
    enrolled, approved, evals = r["s1_units_enrolled"], r["s1_units_approved"], r["s1_units_evaluated"]
    grade = r["s1_grade_average"]
    return {
        "s1_enrolled": enrolled,
        "s1_approval_rate": approved / enrolled if enrolled > 0 else 0.0,
        "s1_failed_units": max(enrolled - approved, 0),
        "s1_evals_per_unit": evals / enrolled if enrolled > 0 else 0.0,
        # grade 0 means "nothing approved", not 0/20: flag it, let the imputer fill it
        "s1_grade": grade if grade > 0 else np.nan,
        "s1_units_without_eval": r["s1_units_without_evaluation"],
        "admission_grade": r["admission_grade"],
        "prev_qual_grade": r["previous_qualification_grade"],
        "log_age_at_enrollment": math.log(r["age_at_enrollment"]),
        "application_order": r["application_order"],
        "parents_higher_ed": r["parents_higher_ed"],
        "s1_no_grade": int(grade == 0),
        "s1_no_evaluations": int(evals == 0),
        "s1_has_credits": int(r["s1_units_credited"] > 0),
        "scholarship": int(r["scholarship"]),
        "mature_student": int(r["age_at_enrollment"] >= 23),
        "evening": int(r["evening"]),
        "displaced": int(r["displaced"]),
        "special_needs": int(r["special_needs"]),
        "course": r["course"],
        "application_mode": r["application_mode"],
        "prev_qualification": r["previous_qualification"],
    }


def _describe(feature: str, r: dict) -> str:
    """A tutor-readable sentence for one factor of this student."""
    enrolled, approved = r["s1_units_enrolled"], r["s1_units_approved"]
    text = {
        "s1_failed_units": f"failed {max(enrolled - approved, 0)} of {enrolled} 1st-semester units",
        "s1_approval_rate": f"approved {approved} of {enrolled} units ({approved / enrolled:.0%})" if enrolled else "enrolled in no units",
        "s1_grade": f"average 1st-semester grade {r['s1_grade_average']}/20",
        "s1_no_grade": "no 1st-semester grade (nothing approved)",
        "s1_evals_per_unit": f"{r['s1_units_evaluated']} evaluations for {enrolled} units",
        "s1_no_evaluations": "took no evaluations in the 1st semester",
        "s1_enrolled": f"enrolled in {enrolled} units",
        "s1_units_without_eval": f"{r['s1_units_without_evaluation']} units without evaluation",
        "s1_has_credits": f"{r['s1_units_credited']} units credited from earlier studies",
        "scholarship": "holds a scholarship" if r["scholarship"] else "no scholarship",
        "mature_student": "mature student (23 or older)" if r["age_at_enrollment"] >= 23 else "enrolled straight after school (under 23)",
        "log_age_at_enrollment": f"enrolled at age {r['age_at_enrollment']}",
        "evening": "evening attendance" if r["evening"] else "daytime attendance",
        "admission_grade": f"admission grade {r['admission_grade']:.0f}/200",
        "prev_qual_grade": f"previous qualification grade {r['previous_qualification_grade']:.0f}/200",
        "application_order": f"this programme was choice #{r['application_order']}",
        "parents_higher_ed": f"{r['parents_higher_ed']} parent(s) with higher education",
        "displaced": "lives away from home" if r["displaced"] else "lives at home",
        "special_needs": "has special educational needs" if r["special_needs"] else "no special educational needs",
        "course": f"programme: {r['course']}",
        "application_mode": f"entered via {r['application_mode'].replace('_', ' ')}",
        "prev_qualification": f"previous qualification: {r['previous_qualification'].replace('_', ' ')}",
    }
    return text.get(feature, feature)


# ----------------------------------------------------------------------------- data + training

def load_uci() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df["cohort"] = df["Unemployment rate"].map(UNEMPLOYMENT_TO_COHORT)
    if df["cohort"].isna().any():
        raise ValueError("Unknown macro combination: cohort mapping is incomplete")
    return df


def labelled(df: pd.DataFrame) -> pd.DataFrame:
    """'Enrolled' students have no known outcome yet: excluded from training and metrics."""
    df = df[df["Target"] != "Enrolled"].copy()
    df["dropout"] = (df["Target"] == "Dropout").astype(int)
    return df


def frame_from_records(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([features_from_record(r) for r in records], columns=FEATURES)


def records_of(df: pd.DataFrame) -> list[dict]:
    return [record_from_uci_row(row) for _, row in df.iterrows()]


def _build_preprocessor():
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = OneHotEncoder(min_frequency=30, handle_unknown="infrequent_if_exist", sparse_output=False)
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("bin", "passthrough", BINARY),
        ("cat", categorical, CATEGORICAL),
    ])


def cost(y, proba, threshold, cost_fn=COST_FN, cost_fp=COST_FP) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    y = np.asarray(y)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "cost_eur": fn * cost_fn + fp * cost_fp}


def train() -> dict:
    from sklearn.linear_model import LogisticRegression

    df = labelled(load_uci())
    parts = {name: df[df["cohort"].isin(c)] for name, c in
             [("train", TRAIN_COHORTS), ("val", VAL_COHORTS), ("test", TEST_COHORTS)]}
    X = {k: frame_from_records(records_of(v)) for k, v in parts.items()}
    y = {k: v["dropout"].to_numpy() for k, v in parts.items()}

    pre = _build_preprocessor().fit(X["train"])
    Xtr = pre.transform(X["train"])
    model = LogisticRegression(C=C, max_iter=10_000).fit(Xtr, y["train"])

    # threshold by business cost on the validation cohorts, as in assignment 1
    p_val = model.predict_proba(pre.transform(X["val"]))[:, 1]
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    threshold = float(grid[int(np.argmin([cost(y["val"], p_val, t)["cost_eur"] for t in grid]))])

    bundle = {
        "version": VERSION,
        "preprocessor": pre,
        "model": model,
        "threshold": threshold,
        "train_means": Xtr.mean(axis=0),
        "columns": list(pre.get_feature_names_out()),
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print(f"Wrote {MODEL_PATH.relative_to(ROOT)}  (threshold {threshold}, {Xtr.shape[1]} columns)")
    return bundle


# ----------------------------------------------------------------------------- inference

_BUNDLE: dict | None = None


def _bundle() -> dict:
    global _BUNDLE
    if _BUNDLE is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"{MODEL_PATH.relative_to(ROOT)} is missing: run "
                                    "`uv run python -m components.tabular train`.")
        _BUNDLE = joblib.load(MODEL_PATH)
    return _BUNDLE


def _source_feature(column: str) -> str:
    """'cat__course_Nursing' -> 'course'; 'num__s1_grade' -> 's1_grade'."""
    kind, _, name = column.partition("__")
    if kind == "cat":
        for feature in CATEGORICAL:
            if name.startswith(feature + "_"):
                return feature
    return name


# Review band (REPORT.md, "Decision"): students whose probability lies between the
# cost-chosen threshold and REVIEW_UPPER go to a tutor. Chosen on the validation cohorts
# as the cheapest band (missed dropout €3,000, unneeded intervention €300, 20 min of
# review €10) that sends at most 15% of students to review; on test: 16% reviewed,
# cost €96,410 against €120,600 with no review band.
REVIEW_UPPER = 0.22
HIGH_RISK = 0.50  # above this, dropout is more likely than not


def risk_band(probability: float, threshold: float) -> str:
    """low < threshold <= borderline < REVIEW_UPPER <= medium < HIGH_RISK <= high."""
    if probability < threshold:
        return "low"
    if probability < REVIEW_UPPER:
        return "borderline"
    return "high" if probability >= HIGH_RISK else "medium"


def predict_proba_records(records: list[dict]) -> np.ndarray:
    b = _bundle()
    return b["model"].predict_proba(b["preprocessor"].transform(frame_from_records(records)))[:, 1]


def predict(record: dict, n_factors: int = 3) -> dict:
    """Component A's output for one validated record (the contract is in pipeline.py)."""
    b = _bundle()
    x = b["preprocessor"].transform(frame_from_records([record]))[0]
    probability = float(b["model"].predict_proba(x[None, :])[0, 1])

    # contribution of each feature to the log-odds, relative to the average train student
    contributions: dict[str, float] = {}
    for column, coef, value, mean in zip(b["columns"], b["model"].coef_[0], x, b["train_means"]):
        feature = _source_feature(column)
        contributions[feature] = contributions.get(feature, 0.0) + float(coef * (value - mean))
    ranked = sorted(contributions.items(), key=lambda kv: kv[1], reverse=True)

    def factors(items):
        return [{"feature": f, "description": _describe(f, record), "log_odds": round(v, 3)} for f, v in items]

    return {
        "dropout_probability": round(probability, 4),
        "threshold": b["threshold"],
        "at_risk": probability >= b["threshold"],
        "risk_band": risk_band(probability, b["threshold"]),
        "in_review_band": risk_band(probability, b["threshold"]) == "borderline",
        "risk_factors": factors([kv for kv in ranked if kv[1] > 0.05][:n_factors]),
        "protective_factors": factors([kv for kv in reversed(ranked) if kv[1] < -0.05][:n_factors]),
        "model_version": b["version"],
    }


# ----------------------------------------------------------------------------- evaluation

def evaluate() -> dict:
    """Component A on the untouched test cohorts (2016-2017), against today's rule."""
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    b = _bundle()
    df = labelled(load_uci())
    test, val = df[df["cohort"].isin(TEST_COHORTS)], df[df["cohort"].isin(VAL_COHORTS)]
    rec_test = records_of(test)
    y = test["dropout"].to_numpy()
    p = predict_proba_records(rec_test)
    t = b["threshold"]

    def policy(flags, name):
        flags = np.asarray(flags, dtype=int)
        c = cost(y, flags, 0.5)
        return {"policy": name, "flagged_share": round(float(flags.mean()), 3),
                "recall": round(c["tp"] / max(c["tp"] + c["fn"], 1), 3),
                "precision": round(c["tp"] / max(c["tp"] + c["fp"], 1), 3),
                **c, "cost_per_student_eur": round(c["cost_eur"] / len(y), 1)}

    failed = np.array([max(r["s1_units_enrolled"] - r["s1_units_approved"], 0) for r in rec_test])
    policies = [
        policy(p >= t, f"model (threshold {t})"),
        policy(failed >= 2, "today's rule: >= 2 failed units"),
        policy(failed >= 1, "rule: >= 1 failed unit"),
        policy(np.ones_like(y), "intervene with everyone"),
        policy(np.zeros_like(y), "intervene with nobody"),
    ]
    metrics = {
        "model_version": b["version"],
        "test_cohorts": TEST_COHORTS,
        "n_test": int(len(y)),
        "dropout_rate": round(float(y.mean()), 3),
        "roc_auc": round(float(roc_auc_score(y, p)), 3),
        "pr_auc": round(float(average_precision_score(y, p)), 3),
        "log_loss": round(float(log_loss(y, p)), 3),
        "threshold": t,
        "costs_assumed_eur": {"missed_dropout": COST_FN, "unneeded_intervention": COST_FP},
        "policies": policies,
        "validation_dropout_rate": round(float(val["dropout"].mean()), 3),
    }
    METRICS_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "policies"}, indent=2))
    print(pd.DataFrame(policies).to_string(index=False))
    print(f"\nWrote {METRICS_PATH.relative_to(ROOT)}")
    return metrics


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "train":
        train()
    elif command == "evaluate":
        evaluate()
    else:
        raise SystemExit("usage: python -m components.tabular [train|evaluate]")
