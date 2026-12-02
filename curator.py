"""Component C — CURATOR: a small exhibition built around the uploaded painting.

Not just "the k most similar works": a set of works chosen for how well they hang
together AND for the visitors such a show can be expected to draw, with guardrails so
a prestigious museum never trades scholarship for footfall.

    score(S) = (1 - λ) · [(1 - β) · coherence(S) + β · variety(S)] + λ · payoff(S)
               λ ∈ [0, MAX_LAMBDA], β = VARIETY_WEIGHT

coherence(S)  0.6 × mean link of each work to the anchor painting (the pair model's
              same-hand probability and the embedding similarity, half each)
            + 0.4 × mean similarity among the works themselves (does the room read
              as one argument, not five separate echoes of the anchor?)
variety(S)    how many genres, schools and half-centuries the room spans (each counted
              only where the catalogue records it, so a missing value adds nothing):
              0 when all works share all three, 1 when no two share any. Without it the room is k look-alikes of the
              anchor (a portrait of a man in black → six portraits of men in black).
              It weighs VARIETY_WEIGHT inside the curatorial score; the coherence the
              user sees is reported without it.
payoff(S)     the payoff model's predicted capture rate for a sala C/D show of S
              (payoff.py: room, run length and how past shows with similar content
              did), scaled 0–1 between the 10th and 90th percentile of the counted
              sala C/D shows.

Guardrails (hard constraints, not weights):
  * curatorial floor: only the POOL_SIZE works most connected to the anchor are eligible,
    so no amount of λ can bring in a famous but unrelated picture;
  * λ is capped at MAX_LAMBDA = 0.5: visitors can at most weigh as much as coherence;
  * at most MAX_PER_ARTIST works by one artist (lifted when a brief names the artist);
  * at least one "discovery": a work with no Wikipedia article in any language, so each
    show also brings a lesser-known picture to the public.

Greedy selection (k ≤ 8 from ~30 eligible works) and, for transparency, the same
selection with λ = 0 (curatorial only), so the user sees what the payoff term changed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import payoff
import tabular

MAX_LAMBDA = 0.5
DEFAULT_LAMBDA = 0.25
DEFAULT_K = 6
POOL_SIZE = 30
N_CANDIDATES = 80
MAX_PER_ARTIST = 3
SAME_IMAGE_COSINE = 0.985   # the anchor itself, if it is in the collection
VARIETY_WEIGHT = 0.15       # β: share of the curatorial score given to variety
VARIETY_COLS = ("genre", "school", "period")
VERSION = "curator-v2 (greedy, coherence + variety + λ·payoff, guardrails)"


def _rescale_cos(c):
    return np.clip((np.asarray(c, dtype=float) - 0.30) / 0.60, 0.0, 1.0)


def _theme(rows: pd.DataFrame, shared: list[str]) -> str:
    def top(col):
        v = rows[col].dropna()
        if v.empty:
            return None
        lab, n = v.value_counts().index[0], v.value_counts().iloc[0]
        return lab if n >= 0.5 * len(rows) else None
    parts = [p for p in (top("school"), top("genre")) if p]
    yrs = rows["date_mid"].dropna()
    span = f"{int(yrs.min())}–{int(yrs.max())}" if len(yrs) else None
    creators = rows["creator"].dropna()
    lead = creators.value_counts().index[0] if len(creators) else None
    text = " ".join(parts).strip() or "Mixed schools"
    if lead and (creators == lead).sum() >= 0.5 * len(rows):
        text += f", around {lead}"
    if span:
        text += f", {span}"
    if shared:
        text += f"; shared motifs: {', '.join(m.replace('_', ' ') for m in shared[:3])}"
    return text


def _variety_codes(rows: pd.DataFrame, cols) -> list[np.ndarray]:
    """Per column, an integer code per work (-1 where the catalogue has no value)."""
    return [pd.Series(pd.factorize(rows[c])[0], dtype=int).to_numpy() for c in cols if c in rows]


def variety(S, codes) -> float:
    """Mean over columns of (distinct known values − 1) / (k − 1); 0 = all alike, 1 = all different.

    A missing value adds nothing, so a work with no recorded genre cannot look "different"."""
    S = list(S)
    if len(S) < 2 or not codes:
        return 0.0
    return float(np.mean([(len({c for c in v[S].tolist() if c >= 0}) - 1 if (v[S] >= 0).any() else 0) / (len(S) - 1)
                          for v in codes]))


def _select(lam, k, coh, cos_mat, rows, model, cab_q, work_fame, creators, cap=MAX_PER_ARTIST, codes=()):
    chosen: list[int] = []
    n = len(coh)
    beta = VARIETY_WEIGHT if codes else 0.0

    def score(S):
        S = list(S)
        c_anchor = coh[S].mean()
        c_inner = (cos_mat[np.ix_(S, S)].sum() - len(S)) / (len(S) * (len(S) - 1)) if len(S) > 1 else c_anchor
        C = 0.6 * c_anchor + 0.4 * c_inner
        cur = (1 - beta) * C + beta * variety(S, codes) if beta else C
        if lam == 0 or model is None:
            return cur, C, None
        f = payoff.features_from_works(rows.iloc[S], model)
        pr = payoff.predict(f, model)
        logc = np.log(max(pr["capture"], 1e-6))
        V = float(np.clip((logc - cab_q[0]) / (cab_q[1] - cab_q[0]), 0, 1))
        return (1 - lam) * cur + lam * V, C, V

    for _ in range(min(k, n)):
        best, best_s = None, -np.inf
        for i in range(n):
            if i in chosen or (creators[i] and sum(creators[j] == creators[i] for j in chosen) >= cap):
                continue
            s = score(chosen + [i])[0]
            if s > best_s:
                best, best_s = i, s
        if best is None:
            break
        chosen.append(best)

    def feasible(S):
        return all(sum(creators[j] == creators[i] for j in S) <= cap for i in S if creators[i])

    # local search: swap one work in/out while the score improves (greedy alone can miss
    # a better set, which would make the λ = 0 "curatorial only" reference look worse than it is)
    for _ in range(3):
        cur = score(chosen)[0]
        best_S, best_s = None, cur + 1e-9
        for pos in range(len(chosen)):
            for i in range(n):
                if i in chosen:
                    continue
                S = chosen[:pos] + [i] + chosen[pos + 1:]
                if feasible(S) and (s := score(S)[0]) > best_s:
                    best_S, best_s = S, s
        if best_S is None:
            break
        chosen = best_S
    # discovery guardrail: swap the weakest non-discovery work for the best discovery
    if chosen and not any(work_fame[i] == 0 for i in chosen):
        disc = [i for i in range(n) if i not in chosen and work_fame[i] == 0]
        if disc:
            best_swap, best_s = None, -np.inf
            for out in chosen:
                for d in disc:
                    S = [d if j == out else j for j in chosen]
                    s = score(S)[0]
                    if s > best_s:
                        best_swap, best_s = S, s
            chosen = best_swap
    total, C, V = score(chosen) if chosen else (np.nan, np.nan, None)
    return chosen, total, C, V


def build(q_emb, q_meas, q_motif_flags, context: dict, data=None, lam: float = DEFAULT_LAMBDA,
          k: int = DEFAULT_K, exclude_key: str | None = None) -> dict:
    data = data or tabular.load()
    model = payoff.load()
    lam = float(np.clip(lam, 0.0, MAX_LAMBDA))
    k = int(np.clip(k, 3, 8))

    idx, sims = tabular.candidates(q_emb, data, exclude_key, k=N_CANDIDATES)
    anchor_in_collection = bool(len(sims) and sims[0] >= SAME_IMAGE_COSINE)
    keep = sims < SAME_IMAGE_COSINE
    idx, sims = idx[keep], sims[keep]
    P = tabular.pair_features(q_emb, q_meas, q_motif_flags, idx, data)
    prob = data["models"]["link"].predict_proba(P[tabular.PAIR_COLS].to_numpy())[:, 1]
    coh_all = 0.5 * prob + 0.5 * _rescale_cos(sims)
    pool = np.argsort(-coh_all)[:POOL_SIZE]                       # curatorial floor
    idx, sims, prob, coh = idx[pool], sims[pool], prob[pool], coh_all[pool]
    return _assemble(idx, sims, prob, coh, data, model, lam, k, q_motif_flags, var_cols=VARIETY_COLS) | {
        "anchor_in_collection": anchor_in_collection}


def _assemble(idx, sims, prob, coh, data, model, lam, k, q_motif_flags, cap=MAX_PER_ARTIST,
              var_cols=VARIETY_COLS) -> dict:
    """Select k of the eligible works (idx, with their coherence) and describe the show."""
    rows = data["col"].iloc[idx]
    E = data["E"][idx]
    cos_mat = _rescale_cos(E @ E.T)
    np.fill_diagonal(cos_mat, 1.0)
    work_fame = np.array([(model or {}).get("work_fame_by_qid", {}).get(q, 0) for q in rows["qid"]])
    creators = [c if isinstance(c, str) and c.startswith("Q") else None for c in rows["creator_qid"]]
    cab_q = (model or {}).get("cabinet_logc_q10_q90", (-6.0, -3.0))

    codes = _variety_codes(rows, var_cols)
    chosen, total, C, V = _select(lam, k, coh, cos_mat, rows, model, cab_q, work_fame, creators, cap, codes)
    base, _, C0, _ = _select(0.0, k, coh, cos_mat, rows, model, cab_q, work_fame, creators, cap, codes)
    beta = VARIETY_WEIGHT if codes else 0.0
    cur, cur0 = ((1 - beta) * x + beta * variety(S, codes) for x, S in ((C, chosen), (C0, base)))
    if C is not None and C0 is not None and cur > cur0:  # both searches are heuristics: the reference
        base, C0 = list(chosen), C                       # is the best curatorial-only set found

    def summary(S):
        if not S or model is None:
            return None
        return payoff.predict(payoff.features_from_works(rows.iloc[S], model), model)

    names = np.array(data["motif_cols"])
    shared_all = []
    if q_motif_flags is not None and chosen:
        M = data["M"][idx[chosen]] == 1
        common = M.sum(0) >= max(2, len(chosen) // 2)
        shared_all = [n[2:] for n in names[common & (np.asarray(q_motif_flags) == 1)]]

    cards = []
    fame_by_qid = (model or {}).get("fame_by_qid", {})
    for i in chosen:
        r = rows.iloc[i]
        card = tabular._card(r, prob[i], sims[i], [])
        role = "discovery (no Wikipedia article)" if work_fame[i] == 0 else (
            "well-known" if work_fame[i] >= 5 or (fame_by_qid.get(creators[i]) or 0) >= 120 else "core")
        card |= {"coherence": round(float(coh[i]), 3), "role": role,
                 "work_wikipedia_articles": int(work_fame[i]),
                 "in_curatorial_only_set": bool(i in base)}
        cards.append(card)

    pay, pay0 = summary(chosen), summary(base)
    swapped_in = [rows.iloc[i]["key"] for i in chosen if i not in base]
    return {
        "version": VERSION, "lambda": lam, "k": len(chosen), "max_lambda": MAX_LAMBDA,
        "theme": _theme(rows.iloc[chosen], shared_all) if chosen else None,
        "works": cards,
        "coherence": None if C is None or np.isnan(C) else round(float(C), 3),
        "variety": round(variety(chosen, codes), 3) if chosen and codes else None,
        "payoff_score": None if V is None else round(float(V), 3),
        "payoff": pay,
        "curatorial_only": {"coherence": None if C0 is None or np.isnan(C0) else round(float(C0), 3),
                            "payoff": pay0, "keys": [rows.iloc[i]["key"] for i in base]},
        "changed_by_payoff": swapped_in,
    }


# --- Starting from an idea instead of a painting ----------------------------------------
#
# A brief (any mix of subject, school, genre, artist, motif and years) selects the works
# that fit it. With no painting to anchor the room, each work's coherence is how typical
# it is of the matching set (its mean similarity to the other eligible works), and the
# eligible pool is the POOL_SIZE works closest to the set's centre. Selection, the
# visitor payoff and every guardrail are the same as for a painting.

BRIEF_FIELDS = ("subject", "school", "genre", "artist", "motif", "year_from", "year_to")
MIN_MATCHES = 4   # the smallest room the website offers
# English words a curator may type, and the Spanish words the catalogue's titles and
# subjects use for them.
SUBJECT_SYNONYMS = {
    "skull": ["calavera", "craneo"], "dog": ["perro"], "dogs": ["perro"], "horse": ["caballo"],
    "flower": ["flor"], "flowers": ["flor"], "still life": ["bodegon"], "dwarf": ["enano"],
    "jester": ["bufon"], "virgin": ["virgen"], "saint": ["san ", "santa ", "santo "],
    "apostle": ["apostol"], "king": ["rey "], "queen": ["reina"], "child": ["nino", "nina"],
    "magdalene": ["magdalena"], "jerome": ["jeronimo"], "peter": ["pedro"], "paul": ["pablo"],
    "crucifixion": ["crucifixion", "crucificado"], "annunciation": ["anunciacion"],
    "sea": ["mar ", "marina"], "battle": ["batalla"], "fruit": ["fruta", "frutas"], "fish": ["pez", "peces"],
}


def _norm(s) -> str:
    return payoff.norm_name(s) if s else ""


def clean_brief(brief: dict | None) -> dict:
    """Only the known fields, trimmed; empty values dropped."""
    out = {}
    for f in BRIEF_FIELDS:
        v = (brief or {}).get(f)
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        if f.startswith("year_"):
            try:
                out[f] = int(float(v))
            except (TypeError, ValueError):
                continue
        else:
            out[f] = str(v).strip()[:80]
    if "year_from" in out and "year_to" in out and out["year_from"] > out["year_to"]:
        out["year_from"], out["year_to"] = out["year_to"], out["year_from"]
    return out


def _subject_text(data) -> pd.Series:
    if "_subject_text" not in data:
        col = data["col"]
        text = col["title_en"].fillna("") + " | " + col["title_es"].fillna("") + " | " + col["depicts"].fillna("")
        data["_subject_text"] = " " + text.map(_norm) + " "
    return data["_subject_text"]


def match_brief(brief: dict, data=None) -> np.ndarray:
    """Row positions in the collection of the works that fit the brief."""
    data = data or tabular.load()
    col, b = data["col"], clean_brief(brief)
    m = np.ones(len(col), dtype=bool)
    if b.get("school"):
        m &= (col["school"] == b["school"]).to_numpy()
    if b.get("genre"):
        m &= (col["genre"] == b["genre"]).to_numpy()
    if b.get("motif") and f"m_{b['motif']}" in col:
        m &= (col[f"m_{b['motif']}"] == 1).to_numpy()
    if b.get("artist"):
        a = _norm(b["artist"])
        m &= col["creator"].fillna("").map(_norm).str.contains(a, regex=False).to_numpy()
    if "year_from" in b:
        m &= (col["date_mid"] >= b["year_from"]).to_numpy()
    if "year_to" in b:
        m &= (col["date_mid"] <= b["year_to"]).to_numpy()
    if b.get("subject"):
        q = _norm(b["subject"])
        words = [q] + SUBJECT_SYNONYMS.get(q, [])
        text = _subject_text(data)
        hit = np.zeros(len(col), dtype=bool)
        for w in words:
            hit |= text.str.contains(w, regex=False).to_numpy()
        m &= hit
    return np.flatnonzero(m)


def brief_label(brief: dict) -> str:
    """The brief in words, e.g. 'Spanish · Still life · 1600–1700 · with a skull'."""
    b = clean_brief(brief)
    parts = []
    if b.get("subject"):
        parts.append(f"“{b['subject']}”")
    parts += [b[f] for f in ("school", "genre") if b.get(f)]
    if b.get("artist"):
        parts.append(f"by {b['artist']}")
    if b.get("motif"):
        parts.append("with " + b["motif"].replace("_", " "))
    if "year_from" in b and "year_to" in b:
        parts.append(f"{b['year_from']}–{b['year_to']}")
    elif "year_from" in b:
        parts.append(f"from {b['year_from']}")
    elif "year_to" in b:
        parts.append(f"up to {b['year_to']}")
    return " · ".join(parts) or "The whole collection"


def build_from_brief(brief: dict, data=None, lam: float = DEFAULT_LAMBDA, k: int = DEFAULT_K) -> dict:
    data = data or tabular.load()
    model = payoff.load()
    lam = float(np.clip(lam, 0.0, MAX_LAMBDA))
    k = int(np.clip(k, 3, 8))
    col = data["col"]
    idx = match_brief(brief, data)
    n_match = len(idx)
    out = {"brief": clean_brief(brief), "label": brief_label(brief), "matches": int(n_match)}
    if n_match < MIN_MATCHES:
        return out | {"status": "too_few"}
    # prefer works whose image can be shown, when there are enough of them
    shown = (col["public_domain"].to_numpy() & col["thumb_url"].notna().to_numpy())[idx]
    if shown.sum() >= max(k, MIN_MATCHES):
        idx = idx[shown]
    E = data["E"][idx]
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    centre = E.mean(0)
    centre /= np.linalg.norm(centre)
    sims = E @ centre
    pool = np.argsort(-sims)[:POOL_SIZE]
    idx, sims, E = idx[pool], sims[pool], E[pool]
    C = _rescale_cos(E @ E.T)
    np.fill_diagonal(C, 0.0)
    coh = C.sum(1) / max(len(idx) - 1, 1)          # how typical each work is of the set
    flags = np.ones(len(data["motif_cols"]), dtype=np.int8)   # report any motif the room shares
    cap = 8 if out["brief"].get("artist") else MAX_PER_ARTIST   # a brief naming an artist is a monographic show
    b = out["brief"]                                # variety only on what the idea leaves open
    var_cols = tuple(c for c in VARIETY_COLS
                     if not (c == "genre" and b.get("genre")) and not (c == "school" and (b.get("school") or b.get("artist")))
                     and not (c == "period" and b.get("year_from") and b.get("year_to")
                              and int(b["year_to"]) - int(b["year_from"]) < 100))
    return out | {"status": "ok"} | _assemble(idx, sims, coh, coh, data, model, lam, min(k, len(idx)), flags, cap,
                                              var_cols=var_cols)
