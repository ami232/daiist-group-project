"""Expected visitor payoff of a proposed exhibition (Component C, runtime side).

The model predicts an exhibition's CAPTURE RATE, the share of the museum's visitors
during its run who also see the exhibition, in two parts:

    log capture = base(room, run length)                         [linear]
                + SHRINK × mean residual of the K past shows most similar in content

  base       Jerónimos salas A-B vs sala C/D, and log days open. On the counted
             shows these two explain most of the variation.
  similar    the content profile (school, genre and period mix) is compared with every
             past show; the K nearest ones say whether shows "like this" drew more or
             fewer visitors than their room and length predict (Guadalupe, Veronese and
             Reni did much better; Polke, Reversos and a drawings show did worse).
             The effect is halved (SHRINK = 0.5) because it rests on few shows.

Trained in build/train_payoff.py on the exhibitions the Prado counts (the Jerónimos
rooms) outside the COVID capacity limits. What was tested and dropped, all scored
leave-one-out: a ridge model on the full candidate feature set (school, genre, period,
breadth, star power), and star power alone (the Wikipedia reach of the best-known
artist): constrained to be non-negative its weight is exactly 0, i.e. within a room,
shows built around famous names did not draw more visitors.

A proposal is scored as the core of a sala C/D show open DAYS days. Expected visitors =
capture × museum traffic projected over the run (visitors.projected_traffic), with an
80 % interval from the model's leave-one-out errors.
"""
from __future__ import annotations

import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ASSET = ROOT / "assets" / "payoff.joblib"
BASE = ["fmt_major", "log_open_days"]
CONTENT = ["sh_spanish", "sh_italian", "sh_flemish_dutch", "year_mid_c",
           "g_religious", "g_portrait", "g_mythology", "g_landscape_still"]
K, SHRINK, DAYS = 5, 0.5, 90
Z80 = 1.2816

_SCHOOL = {"spanish": "spanish", "españa": "spanish", "italian": "italian", "venetian": "italian",
           "flemish": "flemish_dutch", "dutch": "flemish_dutch", "netherlandish": "flemish_dutch"}
_GENRE = {"religious": "religious", "portrait": "portrait", "portraiture": "portrait",
          "mythology": "mythology", "mythological": "mythology", "landscape": "landscape_still",
          "still life": "landscape_still", "still-life": "landscape_still"}


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]+", " ", s).strip()


def _shares(labels: list[str], table: dict) -> dict:
    labels = [l for l in labels if l]
    keys = [table.get(str(l).strip().lower()) for l in labels]
    n = max(len(labels), 1)
    return {v: sum(k == v for k in keys) / n for v in set(table.values())}


def features(schools: list[str], genres: list[str], years: list, fmt: str = "medium",
             open_days: int = DAYS, artist_fame: list | None = None) -> dict:
    """One row. schools/genres: DISTINCT labels present (past shows are described by tag
    lists, so a proposal is too: one entry per school/genre, not one per work)."""
    yrs = [y for y in years if y is not None and not pd.isna(y)]
    s, g = _shares(schools, _SCHOOL), _shares(genres, _GENRE)
    fame = [math.log1p(x) for x in (artist_fame or []) if x is not None and not pd.isna(x)]
    return {"fmt_major": float(fmt == "major"), "log_open_days": math.log(max(open_days, 1)),
            "sh_spanish": s["spanish"], "sh_italian": s["italian"], "sh_flemish_dutch": s["flemish_dutch"],
            "year_mid_c": (float(np.mean(yrs)) - 1650) / 100 if yrs else np.nan,
            "g_religious": g["religious"], "g_portrait": g["portrait"], "g_mythology": g["mythology"],
            "g_landscape_still": g["landscape_still"],
            "fame_max": max(fame) if fame else np.nan}


@lru_cache(maxsize=1)
def load() -> dict | None:
    try:
        return joblib.load(ASSET)
    except (OSError, EOFError):
        return None


def features_from_works(rows: pd.DataFrame, model: dict | None = None, fmt: str = "medium",
                        days: int = DAYS) -> dict:
    """Features of a proposed collection: rows of assets/collection.pkl."""
    fame = (model or {}).get("fame_by_qid", {})
    creators = list(dict.fromkeys(q for q in rows["creator_qid"].fillna("") if q.startswith("Q")))
    return features(schools=sorted(set(rows["school"].dropna())),
                    genres=sorted(set(rows["genre"].dropna().str.lower())),
                    years=rows["date_mid"].tolist(), fmt=fmt, open_days=days,
                    artist_fame=[fame.get(q) for q in creators])


def log_capture(feat: dict, model: dict, n_similar: int = 3) -> tuple[float, list[dict]]:
    """Predicted log capture and the past shows that drove the content adjustment."""
    b = model["base_intercept"] + sum(model["base_coef"][c] * feat[c] for c in BASE)
    z = np.array([feat[c] if not pd.isna(feat[c]) else model["content_fill"][c] for c in CONTENT])
    z = (z - model["content_mu"]) / model["content_sd"]
    d = np.linalg.norm(model["train_Z"] - z, axis=1)
    nn = np.argsort(d)[:K]
    w = 1 / (d[nn] + 0.5)
    adj = SHRINK * float((model["train_resid"][nn] * w).sum() / w.sum())
    sim = [{"id": model["train_ids"][i], "title": model["train_titles"][i],
            "visitors": int(model["train_visitors"][i]),
            "vs_expected": round(float(np.exp(model["train_resid"][i])) - 1, 2)} for i in nn[:n_similar]]
    return float(b + adj), sim


def predict(feat: dict, model: dict | None = None, days: int = DAYS) -> dict:
    """Expected visitors over a `days`-day sala C/D run, with an 80 % interval."""
    model = model or load()
    if model is None:
        return {"status": "no_model"}
    logc, similar = log_capture(feat, model)
    # never extrapolate beyond the capture rates actually seen at the Prado
    logc = float(np.clip(logc, min(model["train_logc"]), max(model["train_logc"])))
    traffic = model["traffic_by_days"].get(days) or model["traffic_by_days"][DAYS] * days / DAYS
    sd = model["loo_sd"]
    return {"status": "ok", "visitors": int(round(math.exp(logc) * traffic, -2)),
            "capture": round(math.exp(logc), 4),
            "lo80": int(round(math.exp(logc - Z80 * sd) * traffic, -2)),
            "hi80": int(round(math.exp(logc + Z80 * sd) * traffic, -2)),
            "days": days, "museum_traffic": int(traffic), "similar_past_shows": similar,
            # where this sits among the counted past shows (0 = lowest capture, 1 = highest)
            "percentile": round(float(np.mean(np.asarray(model["train_logc"]) <= logc)), 3)}
