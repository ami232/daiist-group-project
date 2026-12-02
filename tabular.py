"""Component B — TABULAR ML: where the painting fits and what it connects to.

Input: the vision component's output for one image (vision.see), turned into one
row of numbers: PCA of the DINOv2 embedding + colour/light measures (+ motif
flags for the pair scorer). Output:

B1  classify()  predicted school, period (half-century) and genre, each with
                class probabilities (logistic regressions trained on the Prado
                collection, cross-validated grouped by artist).
B2  candidates  nearest neighbours by embedding cosine over the searchable
                collection (holdout excluded).
B3  related()   a pair model (logistic regression on pair features: cosine,
                colour/light differences, shared motifs) scores how likely each
                candidate is "by the same hand" -> top related works, and the
                "hidden connections": strong links to works from another school
                or more than a century apart.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
TARGETS = ["school", "period", "genre"]
MEASURE_COLS = ["mean_L", "contrast_rms", "dark_share", "bright_share", "chiaroscuro_index",
                "mean_chroma", "mean_a", "mean_b", "blur_lapvar", "dynamic_range", "aspect_w_over_h"]
PAIR_COLS = ["cosine", "rank_pct", "d_mean_L", "d_contrast", "d_chroma", "d_a", "d_b",
             "d_log_aspect", "motif_jaccard", "motif_known"]
N_CANDIDATES = 50
PERIOD_ORDER = ["before 1500", "1500-1549", "1550-1599", "1600-1649", "1650-1699",
                "1700-1749", "1750-1799", "1800-1849", "1850 and later"]


@lru_cache(maxsize=1)
def load():
    """Collection, its embeddings and the trained models (read once per process)."""
    col = pd.read_pickle(ASSETS / "collection.pkl")   # pickle: no pyarrow import (~40 MB) online
    E = np.load(ASSETS / "embeddings.npy").astype(np.float32)
    models = joblib.load(ASSETS / "models.joblib")
    search = ~col["holdout"].to_numpy()
    motif_cols = [c for c in col.columns if c.startswith("m_")]
    return {"col": col, "E": E, "models": models, "search": np.flatnonzero(search),
            "motif_cols": motif_cols, "M": col[motif_cols].to_numpy(dtype=np.int8)}


def row_features(emb: np.ndarray, measures: dict, models: dict) -> np.ndarray:
    """One classifier input row: PCA(embedding) + measures."""
    z = models["pca"].transform(emb[None].astype(np.float32))
    m = np.array([[measures[c] for c in MEASURE_COLS]], dtype=np.float64)
    m[:, MEASURE_COLS.index("blur_lapvar")] = np.log10(m[:, MEASURE_COLS.index("blur_lapvar")] + 1e-6)
    m[:, MEASURE_COLS.index("aspect_w_over_h")] = np.log(m[:, MEASURE_COLS.index("aspect_w_over_h")])
    return np.hstack([z, m])


def classify(X: np.ndarray, models: dict) -> dict:
    out = {}
    for t in TARGETS:
        clf = models[t]
        p = clf.predict_proba(X)[0]
        order = np.argsort(-p)
        out[t] = {"label": str(clf.classes_[order[0]]), "prob": round(float(p[order[0]]), 3),
                  "top3": {str(clf.classes_[i]): round(float(p[i]), 3) for i in order[:3]}}
        if t == "period":
            # probability that the date falls within +-50 years (+-1 bin) of the prediction
            best = str(clf.classes_[order[0]])
            near = [i for i, c in enumerate(clf.classes_) if _period_gap(str(c), best) <= 1]
            out[t]["prob_pm50y"] = round(float(p[near].sum()), 3)
    return out


def pair_features(q_emb, q_meas, q_motifs, cand_idx, data) -> pd.DataFrame:
    """Pair features between one query and candidate rows of the collection."""
    col, E, M = data["col"], data["E"], data["M"]
    c = col.iloc[cand_idx]
    cos = E[cand_idx] @ q_emb
    n = len(cand_idx)
    if q_motifs is None:                      # no motif information for the query
        jac, known = np.zeros(n), np.zeros(n)
    else:
        q = np.asarray(q_motifs, dtype=bool)
        cm = M[cand_idx].astype(bool)
        inter, union = (cm & q).sum(1), (cm | q).sum(1)
        jac = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
        known = c["has_depicts"].to_numpy(dtype=float)
        jac = jac * known
    return pd.DataFrame({
        "cosine": cos,
        "rank_pct": np.arange(n) / max(n - 1, 1),
        "d_mean_L": np.abs(c["mean_L"].to_numpy() - q_meas["mean_L"]),
        "d_contrast": np.abs(c["contrast_rms"].to_numpy() - q_meas["contrast_rms"]),
        "d_chroma": np.abs(c["mean_chroma"].to_numpy() - q_meas["mean_chroma"]),
        "d_a": np.abs(c["mean_a"].to_numpy() - q_meas["mean_a"]),
        "d_b": np.abs(c["mean_b"].to_numpy() - q_meas["mean_b"]),
        "d_log_aspect": np.abs(np.log(c["aspect_w_over_h"].to_numpy()) - np.log(q_meas["aspect_w_over_h"])),
        "motif_jaccard": jac,
        "motif_known": known,
    })


def candidates(q_emb: np.ndarray, data, exclude_key: str | None = None, k: int = N_CANDIDATES):
    idx = data["search"]
    if exclude_key is not None:
        idx = idx[data["col"]["key"].to_numpy()[idx] != exclude_key]
    sims = data["E"][idx] @ q_emb
    top = np.argsort(-sims)[:k]
    return idx[top], sims[top]


def _period_gap(a: str | None, b: str | None) -> int:
    if a not in PERIOD_ORDER or b not in PERIOD_ORDER:
        return 0
    return abs(PERIOD_ORDER.index(a) - PERIOD_ORDER.index(b))


def _val(v):
    """Missing metadata -> None (pandas NaN is not valid JSON, and Postgres rejects it)."""
    return None if v is None or (not isinstance(v, (list, dict)) and pd.isna(v)) else v


def _card(row, prob, cos, shared) -> dict:
    return {"key": row["key"], "title": _val(row["title_es"]) or _val(row["title_en"]),
            "creator": _val(row["creator"]),
            "date": None if pd.isna(row["date_mid"]) else int(row["date_mid"]),
            "school": _val(row["school"]), "genre": _val(row["genre"]),
            "catalogue_number": _val(row["catalogue_number"]),
            "link_prob": round(float(prob), 3), "cosine": round(float(cos), 3), "shared_motifs": shared,
            "thumb_url": _val(row["thumb_url"]) if row["public_domain"] else None, "page": _val(row["img_page"])}


def related(q_emb, q_meas, q_motif_flags, context: dict, data=None, exclude_key=None,
            k: int = 5, style: str = "style") -> dict:
    """Top related works + hidden connections, ranked by the pair model.

    style: how the top-k list is ordered (the bandit in rl.py picks one):
      "style"        by link probability (same hand / workshop)
      "iconography"  link probability boosted by shared motifs
      "serendipity"  link probability boosted for other schools / centuries
    """
    data = data or load()
    models = data["models"]
    idx, sims = candidates(q_emb, data, exclude_key)
    P = pair_features(q_emb, q_meas, q_motif_flags, idx, data)
    prob = models["link"].predict_proba(P[PAIR_COLS].to_numpy())[:, 1]
    col = data["col"]
    names = np.array(data["motif_cols"])
    rows = col.iloc[idx]
    other_school = (rows["school"].to_numpy() != context["school"]) & rows["school"].notna().to_numpy()
    far = np.array([_period_gap(p, context["period"]) >= 2 for p in rows["period"]])
    hidden_mask = (other_school | far) & (prob >= models["hidden_min_prob"])
    score = prob.copy()
    if style == "iconography":
        score = prob + 0.5 * P["motif_jaccard"].to_numpy()
    elif style == "serendipity":
        score = prob + 0.15 * (other_school | far)
    order = np.argsort(-score)

    def shared(i):
        if q_motif_flags is None:
            return []
        return [n[2:] for n in names[(data["M"][idx[i]] == 1) & (np.asarray(q_motif_flags) == 1)]]

    top = [_card(rows.iloc[i], prob[i], sims[i], shared(i)) for i in order[:k]]
    hid_order = [i for i in np.argsort(-prob) if hidden_mask[i]][:3]
    hidden = [_card(rows.iloc[i], prob[i], sims[i], shared(i)) | {
        "why": ("other school" if other_school[i] else "") + (" · " if other_school[i] and far[i] else "")
               + ("≥100 years apart" if far[i] else "")} for i in hid_order]
    return {"related": top, "hidden_connections": hidden, "top_cosine": round(float(sims[0]), 4),
            "top_link_prob": round(float(prob.max()), 4), "style": style}
