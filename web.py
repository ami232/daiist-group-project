"""
The website (Collection Scout): a custom front end in site/ and the JSON API it calls.

    GET  /                    site/index.html
    GET  /samples/<id>.jpg    the six sample paintings (eval/inputs, public domain)
    GET  /api/samples         sample list with catalogue facts
    POST /api/analyze         one painting (upload or sample id) -> app.serve() -> logged
    POST /api/exhibition      rebuild the exhibition for a served request (visitor weight, size)
    POST /api/brief           an exhibition from an idea (subject, school, genre, artist, motif, years)
    POST /api/pitch           Gemini-drafted title, wall text and one line per work for a proposal
    POST /api/feedback        useful / not useful -> logbook.log_feedback()
    GET  /api/monitoring      live log summary, alert rules, drift, bandit, evaluation

The Gradio app (app.demo) stays mounted under this one, so its `/run` endpoint keeps
working for check.py and gradio_client. Every analysis goes through app.serve(), so the
logging, the bandit and the review rule are exactly the ones the Gradio app used.
Exhibitions drafted from an idea do not go through it: they read no image, so they have
no input features to monitor and no related-works ranking to rate, and are not logged.
"""
from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from PIL import Image, UnidentifiedImageError

import curator
import logbook
import monitor
import pipeline
import pitch
import rl
import tabular

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"
INPUTS = ROOT / "eval" / "inputs"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
LAMBDAS = [round(0.1 * i, 1) for i in range(6)]

# Public-domain Prado works held out from training (eval/cases.csv), plus one non-painting.
SAMPLES = [
    {"id": "n02", "title": "El martirio de San Felipe", "creator": "José de Ribera", "date": "1639", "catno": "P001101"},
    {"id": "h04", "title": "La Virgen de los Reyes Católicos", "creator": "Anonymous (Hispano-Flemish)", "date": "c. 1492", "catno": "P001260"},
    {"id": "n19", "title": "La oración del Huerto", "creator": "Juan de Flandes", "date": "c. 1514", "catno": "P002936"},
    {"id": "n04", "title": "El aquelarre", "creator": "Francisco de Goya", "date": "c. 1820", "catno": "P000761"},
    {"id": "r03", "title": "Bodegón", "creator": "Pieter Claesz.", "date": "1637", "catno": "P002753"},
    {"id": "o01", "title": "Test image", "creator": "Not a painting", "date": "", "catno": ""},
]
SAMPLE_IDS = {s["id"] for s in SAMPLES}


@lru_cache(maxsize=1)
def _samples() -> list[dict]:
    expected = {}
    with (ROOT / "eval" / "cases.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            expected[r["id"]] = r["expected"]
    out = []
    for s in SAMPLES:
        with Image.open(INPUTS / f"{s['id']}.jpg") as im:
            w, h = im.size
        out.append(s | {"expected": expected.get(s["id"], ""), "img": {"src": f"samples/{s['id']}.jpg", "w": w, "h": h},
                        "thumb": f"samples/thumb/{s['id']}.jpg"})
    return out


@lru_cache(maxsize=1)
def _page() -> str:
    """index.html with the sample list and the saved example built in, so the first view
    renders at once, even while a sleeping server is still waking up."""
    html = (SITE / "index.html").read_text(encoding="utf-8")
    try:
        example = json.loads((SITE / "example.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        example = None
    boot = json.dumps({"samples": _samples(), "example": example, "options": _brief_options()}, ensure_ascii=False, separators=(",", ":"))
    boot = boot.replace("</", "<\\/")   # keep "</script>" inside the data from closing the tag
    return html.replace('<script id="boot" type="application/json"></script>',
                        '<script id="boot" type="application/json">' + boot + '</script>', 1)


@lru_cache(maxsize=1)
def _brief_options() -> dict:
    """What the 'start from an idea' form offers, from the collection itself."""
    col = tabular.load()["col"]
    creators = col["creator"][~col["creator"].isin(["<somevalue>"]) & col["creator"].notna()
                              & ~col["creator"].str.contains(" | ", regex=False, na=False)]
    vc = creators.value_counts()
    motifs = {m[2:]: int(col[m].sum()) for m in col.columns if m.startswith("m_")}
    return {"schools": [s for s in col["school"].value_counts().index if s != "Other"],
            "genres": list(col["genre"].value_counts().index),
            "artists": list(vc[vc >= 4].index),
            "motifs": dict(sorted(motifs.items(), key=lambda kv: -kv[1])),
            "years": [int(col["date_mid"].min()), int(col["date_mid"].max())],
            "total": int(len(col))}


@lru_cache(maxsize=1)
def _by_key() -> pd.DataFrame:
    return tabular.load()["col"].set_index("key", drop=False)


@lru_cache(maxsize=len(SAMPLES))
def _thumb(stem: str) -> bytes:
    import io
    with Image.open(INPUTS / f"{stem}.jpg") as im:
        im = im.convert("RGB")
        im.thumbnail((360, 360))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82, optimize=True, progressive=True)
    return buf.getvalue()


@lru_cache(maxsize=1)
def _reference() -> pd.DataFrame | None:
    return monitor.load_reference()


@lru_cache(maxsize=1)
def _index() -> dict:
    data = tabular.load()
    col = data["col"]
    E = data["E"] / np.linalg.norm(data["E"], axis=1, keepdims=True)
    return {"pos": {k: i for i, k in enumerate(col["key"])}, "E": E,
            "median_L": float(col["mean_L"].median())}


def _clean(v):
    if v is None or (isinstance(v, float) and not math.isfinite(v)) or v == "<somevalue>":
        return None
    return v


def _work(card: dict, works: dict) -> str:
    """Add a collection work's display facts to `works` (keyed), return its key."""
    k = card["key"]
    if k not in works:
        data, ix = tabular.load(), _index()
        row = data["col"].iloc[ix["pos"][k]]
        ar = float(row["aspect_w_over_h"]) if pd.notna(row["aspect_w_over_h"]) else 0.8
        creator = _clean(card.get("creator"))
        works[k] = {
            "title": _clean(card.get("title")), "creator": creator.replace(" | ", " and ") if creator else None,
            "date": _clean(card.get("date")), "school": _clean(card.get("school")), "genre": _clean(card.get("genre")),
            "catno": _clean(card.get("catalogue_number")), "page": card.get("page"),
            "img": {"src": card["thumb_url"], "w": round(ar * 100), "h": 100} if card.get("thumb_url") else None,
        }
    return k


def _exhibition(c: dict | None, works: dict) -> dict | None:
    """The curator's output in the site's shape, plus the facts the summary explains."""
    if not c or not c.get("works"):
        return None
    p, p0 = c.get("payoff") or {}, (c.get("curatorial_only") or {}).get("payoff") or {}
    keys = [_work(w, works) for w in c["works"]]
    ix, data = _index(), tabular.load()
    ii = [ix["pos"][k] for k in keys]
    S = ix["E"][ii] @ ix["E"][ii].T
    n = len(keys)
    pair = max(((float(S[a, b]), a, b) for a in range(n) for b in range(a + 1, n)), default=(0.0, 0, 0))
    mean = (S.sum(1) - 1) / max(n - 1, 1)
    rows = data["col"].iloc[ii]
    mcols = data["motif_cols"]
    motifs = {m[2:]: int(rows[m].sum()) for m in mcols if rows[m].sum() >= 2}
    return {
        "theme": c.get("theme") or "", "coherence": c.get("coherence"),
        "visitors": p.get("visitors"), "lo80": p.get("lo80"), "hi80": p.get("hi80"), "capture": p.get("capture"),
        "days": p.get("days", 90), "traffic": p.get("museum_traffic"), "past": p.get("similar_past_shows") or [],
        "coherence0": (c.get("curatorial_only") or {}).get("coherence"), "visitors0": p0.get("visitors"),
        "capture0": p0.get("capture"), "changed": c.get("changed_by_payoff") or [],
        "works": [{"key": k, "role": w["role"], "coh": w["coherence"], "cos": w["cosine"], "link": w["link_prob"],
                   "shared": w.get("shared_motifs", [])} for k, w in zip(keys, c["works"])],
        "pair": [keys[pair[1]], keys[pair[2]], round(pair[0], 3)] if n > 1 else None,
        "central": [keys[int(mean.argmax())], round(float(mean.max()), 3)],
        "outlier": [keys[int(mean.argmin())], round(float(mean.min()), 3)],
        "motifs": dict(sorted(motifs.items(), key=lambda kv: -kv[1])[:4]),
        "dark": int((rows["mean_L"] < ix["median_L"]).sum()),
        "role_counts": {"discovery": sum(w["role"].startswith("discovery") for w in c["works"]),
                        "well_known": sum(w["role"] == "well-known" for w in c["works"])},
        "percentile": p.get("percentile"),
    }


def _percentiles(features: dict) -> dict:
    ref = _reference()
    if ref is None:
        return {"light": .5, "colour": .5, "contrast": .5, "sharpness": .5}
    def pct(col):
        v = features.get(col)
        return round(float((ref[col] < v).mean()), 3) if v is not None and col in ref else .5
    return {"light": pct("mean_L"), "colour": pct("mean_chroma"), "contrast": pct("contrast_rms"),
            "sharpness": pct("log_sharpness")}


def result(record: dict, sample: dict | None, lam: float, k: int) -> dict:
    """A logged record (app.serve) in the shape the site renders."""
    out = record["outputs"]
    a, b, c = out["component_a"], out["component_b"], out.get("component_c") or {}
    works: dict = {}
    related = [{"key": _work(w, works), "cos": w["cosine"], "link": w["link_prob"], "shared": w["shared_motifs"]}
               for w in b.get("related") or []]
    hidden = [{"key": _work(w, works), "cos": w["cosine"], "link": w["link_prob"], "shared": w["shared_motifs"],
               "why": w.get("why")} for w in b.get("hidden_connections") or []]
    ex = _exhibition(c.get("collection"), works)
    base = sample or {"id": None, "title": "Your painting", "creator": "Uploaded photo", "date": "", "catno": "",
                      "expected": "", "img": None}
    return base | {
        "request_id": record["id"], "query_id": c.get("query_id"),
        "measures": a["measures"], "motifs": a["motifs"], "percentiles": _percentiles(record["features"]),
        "context": b["context"], "decision": out["decision"], "top_cos": b["top_cosine"], "style": b.get("style"),
        "related": related, "hidden": hidden,
        "variants": {f"{lam:.1f}_{k}": ex} if ex else {},
        "latency_s": record.get("latency_s"), "cost": record.get("cost_eur"), "works": works,
    }


def _snap(v) -> float:
    return min(LAMBDAS, key=lambda x: abs(x - float(v)))


def create(demo) -> FastAPI:
    import app as gradio_app   # app.serve(): the one place requests are run and logged
    import gradio as gr

    api = FastAPI(title="Collection Scout", docs_url=None, redoc_url=None)

    @api.get("/", include_in_schema=False)
    def index():
        return HTMLResponse(_page(), headers={"Cache-Control": "no-cache"})

    @api.get("/example.json", include_in_schema=False)
    def example():
        return FileResponse(SITE / "example.json", headers={"Cache-Control": "no-cache"})

    @api.get("/samples/thumb/{name}", include_in_schema=False)
    def sample_thumb(name: str):
        stem = name.removesuffix(".jpg")
        if stem not in SAMPLE_IDS:
            raise HTTPException(404)
        return Response(_thumb(stem), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

    @api.get("/samples/{name}", include_in_schema=False)
    def sample_image(name: str):
        stem = name.removesuffix(".jpg")
        if stem not in SAMPLE_IDS:
            raise HTTPException(404)
        return FileResponse(INPUTS / f"{stem}.jpg", headers={"Cache-Control": "public, max-age=86400"})

    @api.get("/api/samples")
    def samples():
        return _samples()

    @api.post("/api/analyze")
    def analyze(file: UploadFile | None = File(None), sample: str | None = Form(None),
                lam: float = Form(0.2), k: int = Form(curator.DEFAULT_K)):
        lam, k = _snap(lam), int(min(8, max(4, k)))
        meta = None
        if sample:
            if sample not in SAMPLE_IDS:
                raise HTTPException(400, "Unknown sample.")
            meta = next(s for s in _samples() if s["id"] == sample)
            path, tmp = INPUTS / f"{sample}.jpg", None
        elif file is not None:
            blob = file.file.read(MAX_UPLOAD_BYTES + 1)
            if len(blob) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "That photo is larger than 15 MB. Upload a smaller JPEG or PNG.")
            try:
                with Image.open(_bytes_io(blob)) as im:
                    im.verify()
            except (UnidentifiedImageError, OSError):
                raise HTTPException(400, "That file can't be read as a photo. Upload a JPEG or PNG of one painting.")
            fd, name = tempfile.mkstemp(suffix=".jpg")
            with os.fdopen(fd, "wb") as f:
                f.write(blob)
            path = tmp = Path(name)
        else:
            raise HTTPException(400, "Choose a sample painting or upload a photo.")
        try:
            record = gradio_app.serve(str(path), lam=lam, k=k)
        except ValueError as error:
            raise HTTPException(400, str(error))
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        return JSONResponse(result(record, meta, lam, k))

    @api.post("/api/exhibition")
    def exhibition(body: dict):
        lam, k = _snap(body.get("lam", 0.2)), int(min(8, max(4, int(body.get("k", 6)))))
        c = pipeline.rebuild_collection(str(body.get("query_id") or ""), lam, k)
        if c is None:
            raise HTTPException(410, "This result has expired on the server. Run the painting again.")
        works: dict = {}
        return {"key": f"{lam:.1f}_{k}", "exhibition": _exhibition(c, works), "works": works}

    @api.get("/api/brief/options")
    def brief_options():
        return _brief_options()

    @api.post("/api/brief")
    def brief(body: dict):
        b = curator.clean_brief(body.get("brief") or {})
        if body.get("count_only"):
            return {"matches": int(len(curator.match_brief(b))), "label": curator.brief_label(b)}
        lam, k = _snap(body.get("lam", 0.2)), int(min(8, max(4, int(body.get("k", 6)))))
        c = curator.build_from_brief(b, lam=lam, k=k)
        if c["status"] != "ok":
            n = c["matches"]
            raise HTTPException(422, (f"Only {n} work{'' if n == 1 else 's'} in the collection fit{'s' if n == 1 else ''} this idea, "
                                      f"and a room needs at least {curator.MIN_MATCHES}. Remove a filter or widen the years.")
                                if n else "No work in the collection fits this idea. Remove a filter or try other words.")
        works: dict = {}
        ex = _exhibition(pipeline._json_safe(c), works)
        return {"mode": "brief", "brief": c["brief"], "label": c["label"], "matches": c["matches"],
                "key": f"{lam:.1f}_{k}", "variants": {f"{lam:.1f}_{k}": ex}, "works": works}

    @api.post("/api/pitch")
    def write_pitch(body: dict):
        col = _by_key()
        keys = [k for k in (body.get("keys") or []) if isinstance(k, str) and k in col.index][:pitch.MAX_WORKS]
        if not keys:
            raise HTTPException(400, "No works to write about.")
        extras = {}
        for k, x in (body.get("extras") or {}).items():
            if k in keys and isinstance(x, dict):
                extras[k] = {str(a)[:40]: (str(v)[:120] if not isinstance(v, (int, float, bool)) else v)
                             for a, v in list(x.items())[:6]}
        anchor = body.get("anchor")
        anchor = {str(a)[:40]: str(v)[:160] for a, v in list(anchor.items())[:10]} if isinstance(anchor, dict) else None
        label = str(body.get("brief") or "")[:200] or None
        return pitch.write(col.loc[keys], keys, extras, anchor, label)

    @api.post("/api/feedback")
    def feedback(body: dict):
        rid, value = str(body.get("request_id") or ""), int(body.get("value") or 0)
        if not rid or value not in (1, -1):
            raise HTTPException(400, "Run a painting first, then rate it.")
        logbook.log_feedback(rid, value)
        return {"ok": True}

    @api.get("/api/monitoring")
    def monitoring():
        return monitoring_report()

    # Gradio stays underneath: its /run endpoint (check.py, gradio_client) and its UI at /gradio.
    gr.mount_gradio_app(api, demo, path="/gradio")
    gr.mount_gradio_app(api, demo, path="")
    return api


def _bytes_io(blob: bytes):
    import io
    return io.BytesIO(blob)


@lru_cache(maxsize=1)
def _eval_summary() -> dict:
    try:
        s = json.loads((ROOT / "eval" / "summary.json").read_text())
    except (OSError, ValueError):
        return {}
    e2e = s.get("end_to_end", {})
    kinds = e2e.get("by_kind", {})
    n = sum(v["cases"] for v in kinds.values()) or 1
    review = sum(v["cases"] * v["sent_to_review"] for v in kinds.values()) / n
    return {"cases": e2e.get("cases"), "engine": e2e.get("paintings_normal_hard", {}),
            "baseline": e2e.get("baseline_normal_hard", {}), "review_share": round(review, 3),
            "oos": kinds.get("out_of_scope", {}),
            "median_latency_s": kinds.get("normal", {}).get("median_latency_s")}


def monitoring_report() -> dict:
    logs = logbook.load()
    reference = _reference()
    n = len(logs)
    window = logs.tail(monitor.WINDOW) if n else logs
    rated = logs["feedback"].dropna().astype(float) if n else pd.Series(dtype=float)
    review = float(window["review"].astype(float).mean()) if n else None
    w_rated = window["feedback"].dropna().astype(float) if n else pd.Series(dtype=float)
    drift = None
    if reference is not None and len(window) >= monitor.MIN_WINDOW:
        t = monitor.drift(reference, monitor.live_features(window))
        drift = [{"feature": r.feature, "psi": r.psi, "threshold": r.threshold, "alert": bool(r.alert)}
                 for r in t.itertuples()]
    fired = monitor.alerts(logs, reference) if n else []
    real, prior = rl.real_counts(logs), rl.prior()
    post = rl._posterior(real)
    draws = np.stack([np.random.default_rng(0).beta(*post[a], size=4000) for a in rl.ARMS])
    best = np.bincount(draws.argmax(0), minlength=len(rl.ARMS)) / draws.shape[1]
    bandit = [{"arm": a, "shown": real[a]["shown"], "up": real[a]["s"], "down": real[a]["f"],
               "prior_s": prior[a]["s"], "prior_f": prior[a]["f"], "a": post[a][0], "b": post[a][1],
               "mean": round(post[a][0] / sum(post[a]), 3), "p_best": round(float(best[i]), 3)}
              for i, a in enumerate(rl.ARMS)]
    last = None
    if n:
        ts = pd.to_datetime(logs["timestamp"], utc=True, errors="coerce").max()
        last = None if pd.isna(ts) else ts.isoformat()
    return {
        "requests": n, "last_request": last, "window": len(window),
        "review_share": review, "rated": int(len(rated)),
        "thumbs_down_share": float((rated < 0).mean()) if len(rated) else None,
        "median_latency_s": float(logs["latency_s"].median()) if n else None,
        "mean_cost_eur": float(logs["cost_eur"].mean()) if n else None,
        "alerts": fired, "drift": drift,
        "rules": {"min_window": monitor.MIN_WINDOW, "psi_alert": monitor.PSI_ALERT,
                  "noise_multiple": monitor.NOISE_MULTIPLE, "review_alert": monitor.REVIEW_SHARE_ALERT,
                  "thumbs_down_alert": monitor.THUMBS_DOWN_ALERT, "window_rated": int(len(w_rated)),
                  "window_thumbs_down": float((w_rated < 0).mean()) if len(w_rated) else None,
                  "features": monitor.DRIFT_FEATURES},
        "bandit": bandit, "eval": _eval_summary(),
    }
