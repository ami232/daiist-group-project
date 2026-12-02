"""Build the collection index the app searches (assets/collection.parquet,
assets/embeddings.npy) from the Prado source data copied into data/source/ (git-ignored). Local only:

    uv run python build/make_collection.py

Every collection image is run through the SAME vision code the online app uses
(vision.py: crop, int8 ONNX embedding, measures), so an uploaded painting and
the collection are described identically. Gemini is not called here: the
collection's motifs come from Wikidata `depicts` (see vision.MOTIFS).

A holdout of public-domain paintings is set aside (holdout=True). They are
never used to train the tabular models and are not searchable in the app;
the evaluation cases, reference and shifted inputs are drawn from them.
"""
import hashlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import vision  # noqa: E402

SRC = ROOT / "data" / "source"          # local copy of the Prado data; see SETUP.md
WORK = SRC / "interim/work_1024_full"
N_HOLDOUT = 170
SEED = 7

PERIOD_BINS = [0, 1500, 1550, 1600, 1650, 1700, 1750, 1800, 1850, 3000]
PERIOD_LABELS = ["before 1500", "1500-1549", "1550-1599", "1600-1649", "1650-1699",
                 "1700-1749", "1750-1799", "1800-1849", "1850 and later"]
SCHOOLS = ["Spanish", "Flemish", "Italian", "French", "Dutch"]


def key_for(image_file: str) -> str:
    return "c" + hashlib.sha1(image_file.encode()).hexdigest()[:16]


def period_of(year):
    if pd.isna(year):
        return None
    return str(pd.cut([year], PERIOD_BINS, labels=PERIOD_LABELS, right=False)[0])


def motif_flags_from_depicts(depicts) -> dict:
    labels = set() if pd.isna(depicts) else {s.strip() for s in str(depicts).split(";")}
    return {f"m_{m}": int(bool(labels & set(v))) for m, v in vision.MOTIFS.items()}


def describe(key: str):
    path = WORK / f"{key}.jpg"
    from PIL import Image
    with Image.open(path) as im:
        size = im.size
    im = vision.load_image(path)
    crop, bg = vision.prepare(im)
    return key, vision.measures(crop, bg, size), vision.embed(crop, bg)


def main():
    t0 = time.time()
    cat = pd.read_parquet(SRC / "processed/catalogue.parquet")
    cat = cat[cat["has_image"]].copy()
    cat["image_first"] = cat["image_file"].str.split("|").str[0].str.strip()
    cat["key"] = cat["image_first"].map(key_for)
    cat = cat.drop_duplicates("key")

    creators = pd.read_csv(SRC / "processed/creators.csv")
    school_of = dict(zip(creators["creator_qid"], creators["school"]))
    first_qid = cat["creator_qids"].fillna("").str.split(r"[;|]").str[0].str.strip()
    cat["creator_qid"] = first_qid.replace("", None)
    cat["school_raw"] = first_qid.map(school_of)
    cat["school"] = np.where(cat["school_raw"].isin(SCHOOLS), cat["school_raw"],
                             np.where(cat["school_raw"].notna(), "Other", None))
    cat["period"] = cat["date_mid"].map(period_of)
    cat["genre"] = cat["genre_facet"]

    ci = pd.read_csv(SRC / "interim/commons_images.csv")[["image_file", "img_licence", "img_page"]]
    man = pd.read_csv(SRC / "interim/image_manifest.csv")[["key", "thumb_url"]]
    cat = cat.merge(ci, left_on="image_first", right_on="image_file", how="left",
                    suffixes=("", "_ci")).merge(man, on="key", how="left")
    cat["thumb_url"] = cat["thumb_url"].str.replace("/1280px-", "/330px-", regex=False)
    cat["public_domain"] = cat["img_licence"].isin(["Public domain", "CC0"]) & ~cat["in_copyright"].fillna(False) \
        & ~cat["copyright_uncertain"].fillna(False)
    cat = cat[[p.exists() for p in (WORK / f"{k}.jpg" for k in cat["key"])]]

    motifs = pd.DataFrame([motif_flags_from_depicts(d) for d in cat["depicts"]], index=cat.index)
    cat = pd.concat([cat, motifs], axis=1)
    cat["has_depicts"] = cat["depicts"].notna()

    # Holdout: public-domain, fully labelled, stratified by school; plus some
    # anonymous / workshop / copy works for the "hard" cases.
    rng = np.random.default_rng(SEED)
    full = cat[cat["public_domain"] & cat["school"].notna() & cat["period"].notna() & cat["genre"].notna()
               & (cat["attribution_status"] == "autograph_or_unqualified")]
    hold = []
    for school, g in full.groupby("school"):
        n = max(8, round(N_HOLDOUT * 0.85 * len(g) / len(full)))
        hold += list(rng.choice(g["key"].to_numpy(), size=min(n, len(g)), replace=False))
    hard_pool = cat[cat["public_domain"] & cat["attribution_status"].isin(["anonymous", "copy_after", "workshop", "attributed"])
                    & cat["genre"].notna() & cat["period"].notna()]
    hold += list(rng.choice(hard_pool["key"].to_numpy(), size=min(20, len(hard_pool)), replace=False))
    cat["holdout"] = cat["key"].isin(set(hold))
    print(f"{len(cat)} paintings, holdout {cat['holdout'].sum()}", flush=True)

    keys = cat["key"].tolist()
    cache = ROOT / "build" / ".vision_cache.pkl"      # git-ignored; avoids re-embedding
    feats, vecs = pd.read_pickle(cache) if cache.exists() else ({}, {})
    todo = [k for k in keys if k not in feats]
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, (k, m, v) in enumerate(ex.map(describe, todo, chunksize=16)):
            feats[k], vecs[k] = m, v
            if i % 500 == 0:
                print(f"{i}/{len(todo)} in {time.time() - t0:.0f} s", flush=True)
    pd.to_pickle((feats, vecs), cache)
    F = pd.DataFrame.from_dict({k: feats[k] for k in keys}, orient="index")
    cat = cat.drop(columns=[c for c in F.columns if c in cat.columns]).join(F, on="key")

    keep = ["key", "qid", "catalogue_number", "title_es", "title_en", "creator", "creator_qid",
            "date_mid", "period", "school", "genre", "attribution_status", "depicts", "has_depicts",
            "series_or_part_of", "based_on", "img_licence", "img_page", "thumb_url", "public_domain",
            "holdout"] + list(motifs.columns) + list(F.columns)
    out = cat[keep].reset_index(drop=True)
    (ROOT / "assets").mkdir(exist_ok=True)
    out.to_parquet(ROOT / "assets/collection.parquet", index=False)   # for inspection
    out.to_pickle(ROOT / "assets/collection.pkl")                      # what the app loads
    E = np.stack([vecs[k] for k in out["key"]]).astype(np.float16)
    np.save(ROOT / "assets/embeddings.npy", E)
    print(f"wrote {len(out)} rows, embeddings {E.shape} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
