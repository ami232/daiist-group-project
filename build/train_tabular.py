"""Train the tabular component (tabular.py) on the Prado collection. Local only:

    uv run python build/train_tabular.py

Reads assets/collection.parquet + assets/embeddings.npy (build/make_collection.py),
writes assets/models.joblib and eval/component_metrics.json.

Validation is grouped by artist (StratifiedGroupKFold): a work by a painter the
model has never seen is the realistic case for an unattributed painting, and
it stops the classifier from scoring well by recognising the painter.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tabular  # noqa: E402

SEED = 0
N_PCA = 64


def ece(prob_max, correct, bins=10):
    """Expected calibration error of the top-class probability."""
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob_max >= lo) & (prob_max < hi)
        if m.any():
            e += m.mean() * abs(prob_max[m].mean() - correct[m].mean())
    return float(e)


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))


def main():
    col = pd.read_parquet(ROOT / "assets/collection.parquet")
    E = np.load(ROOT / "assets/embeddings.npy").astype(np.float32)
    train = ~col["holdout"].to_numpy()
    groups_all = col["creator_qid"].fillna("anon_" + col["key"]).to_numpy()

    pca = PCA(N_PCA, random_state=SEED).fit(E[train])
    models = {"pca": pca}
    X = np.vstack([tabular.row_features(E[i], col.iloc[i], models) for i in range(len(col))])

    metrics = {"n_collection": int(len(col)), "n_train": int(train.sum()),
               "n_holdout": int((~train).sum()), "classifiers": {}}
    for t in tabular.TARGETS:
        y = col[t].to_numpy()
        m = train & pd.notna(y)
        Xt, yt, gt = X[m], y[m].astype(str), groups_all[m]
        oof_p = np.zeros((len(yt), len(np.unique(yt))))
        classes = np.unique(yt)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xt, yt, gt):
            clf = classifier().fit(Xt[tr], yt[tr])
            p = clf.predict_proba(Xt[te])
            for j, c in enumerate(clf.classes_):
                oof_p[te, np.searchsorted(classes, c)] = p[:, j]
        pred = classes[oof_p.argmax(1)]
        pmax = oof_p.max(1)
        majority = pd.Series(yt).value_counts().index[0]
        clf = classifier().fit(Xt, yt)
        models[t] = clf
        hm = (~train) & pd.notna(y) & (col["attribution_status"] == "autograph_or_unqualified").to_numpy()
        hp = clf.predict(X[hm])
        metrics["classifiers"][t] = {
            "classes": classes.tolist(), "n": int(len(yt)),
            "cv_grouped_by_artist": {
                "accuracy": round(accuracy_score(yt, pred), 3),
                "balanced_accuracy": round(balanced_accuracy_score(yt, pred), 3),
                "macro_f1": round(f1_score(yt, pred, average="macro"), 3),
                "ece_top_class": round(ece(pmax, pred == yt), 3),
                "accuracy_when_prob_ge_0.6": round(float((pred == yt)[pmax >= 0.6].mean()), 3),
                "share_prob_ge_0.6": round(float((pmax >= 0.6).mean()), 3),
            },
            "majority_baseline": {"label": majority, "accuracy": round(float((yt == majority).mean()), 3),
                                  "balanced_accuracy": round(1 / len(classes), 3)},
            "holdout": {"n": int(hm.sum()), "accuracy": round(accuracy_score(y[hm].astype(str), hp), 3),
                        "balanced_accuracy": round(balanced_accuracy_score(y[hm].astype(str), hp), 3)},
        }
        print(t, metrics["classifiers"][t]["cv_grouped_by_artist"], "majority",
              metrics["classifiers"][t]["majority_baseline"]["accuracy"], flush=True)

    # ---- B3: pair model "same hand" over each work's nearest neighbours ------------
    data = {"col": col, "E": E, "search": np.flatnonzero(train),
            "motif_cols": [c for c in col.columns if c.startswith("m_")]}
    data["M"] = col[data["motif_cols"]].to_numpy(dtype=np.int8)
    rng = np.random.default_rng(SEED)
    anchors = np.flatnonzero(train & col["creator_qid"].notna().to_numpy()
                             & (col["attribution_status"] == "autograph_or_unqualified").to_numpy())
    anchors = rng.choice(anchors, size=min(2000, len(anchors)), replace=False)
    frames = []
    for a in anchors:
        row = col.iloc[a]
        idx, _ = tabular.candidates(E[a], data, exclude_key=row["key"])
        flags = data["M"][a] if row["has_depicts"] else None
        P = tabular.pair_features(E[a], row, flags, idx, data)
        P["y"] = (col["creator_qid"].to_numpy()[idx] == row["creator_qid"]).astype(int)
        P["anchor"] = a
        P["group"] = row["creator_qid"]
        frames.append(P)
    pairs = pd.concat(frames, ignore_index=True)
    Xp, yp, gp = pairs[tabular.PAIR_COLS].to_numpy(), pairs["y"].to_numpy(), pairs["group"].to_numpy()
    oof = np.zeros(len(yp))
    for tr, te in GroupKFold(5).split(Xp, yp, gp):
        oof[te] = classifier().fit(Xp[tr], yp[tr]).predict_proba(Xp[te])[:, 1]
    pairs["oof"] = oof

    def hit_at(score_col, k=5):
        hits = []
        for _, g in pairs.groupby("anchor"):
            if g["y"].sum() == 0:
                continue
            hits.append(g.nlargest(k, score_col)["y"].max())
        return float(np.mean(hits))

    pairs["cos_score"] = pairs["cosine"]
    # threshold for "hidden connection": the lowest link probability at which the
    # flagged pairs are by the same hand at least 4x as often as a random
    # candidate (out-of-fold precision >= 4 x base rate), with >= 100 pairs flagged.
    base = float(yp.mean())
    thr, prec_at = 0.5, None
    for t in np.arange(0.02, 0.95, 0.005):
        sel = oof >= t
        if sel.sum() >= 100 and yp[sel].mean() >= 4 * base:
            thr, prec_at = float(round(t, 3)), float(yp[sel].mean())
            break
    link = classifier().fit(Xp, yp)
    models["link"] = link
    models["hidden_min_prob"] = thr
    lr = link[-1]
    metrics["link_model"] = {
        "n_pairs": int(len(yp)), "n_anchors": int(len(anchors)), "positive_rate": round(float(yp.mean()), 4),
        "roc_auc_oof": round(roc_auc_score(yp, oof), 3), "pr_auc_oof": round(average_precision_score(yp, oof), 3),
        "pr_auc_cosine_only": round(average_precision_score(yp, pairs["cosine"]), 3),
        "same_artist_hit@5_link": round(hit_at("oof"), 3),
        "same_artist_hit@5_cosine": round(hit_at("cos_score"), 3),
        "same_artist_hit@1_link": round(hit_at("oof", 1), 3),
        "hidden_min_prob": thr,
        "hidden_precision_oof": None if prec_at is None else round(prec_at, 3),
        "hidden_share_of_pairs_flagged": round(float((oof >= thr).mean()), 4),
        "coefficients": {c: round(float(w), 3) for c, w in zip(tabular.PAIR_COLS, lr.coef_[0])},
    }
    print("link", {k: v for k, v in metrics["link_model"].items() if k != "coefficients"}, flush=True)
    models["meta"] = {"n_pca": N_PCA, "targets": tabular.TARGETS, "pair_cols": tabular.PAIR_COLS,
                      "version": "tabular-v1"}
    joblib.dump(models, ROOT / "assets/models.joblib", compress=3)
    (ROOT / "eval").mkdir(exist_ok=True)
    (ROOT / "eval/component_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("saved")


if __name__ == "__main__":
    main()
