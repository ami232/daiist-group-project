"""Compile the Prado exhibitions dataset (Dec 2020 – Dec 2026).

Input:  data/exhibitions/raw/*.json   one research file per opening year (sources: press
                                      releases, news coverage, Wikipedia, Wikidata;
                                      museodelprado.es itself blocks scripted access)
        data/exhibitions/catalogue_wikidata.csv, wikidata_sitelinks.csv   (CC0)
        assets/collection.pkl         the app's searchable collection
Output: data/exhibitions/exhibitions.json        full records (one per exhibition)
        data/exhibitions/exhibitions.csv         flat table (lists joined with "; ")
        data/exhibitions/exhibition_works.csv    one row per listed work, matched to the
                                                 Prado catalogue / app collection when possible
        data/exhibitions/artist_fame.csv         artist name -> Wikidata QID, sitelinks

    uv run python build/compile_exhibitions.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from payoff import norm_name  # noqa: E402

D = ROOT / "data" / "exhibitions"
WINDOW = (pd.Timestamp("2020-12-01"), pd.Timestamp("2026-12-02"))
UA = {"User-Agent": "daiist-student-project/0.1 (course project)"}
LIST_COLS = ["curators", "themes", "main_artists", "schools", "genres", "lenders", "sponsors", "sources"]


def load_raw() -> tuple[list[dict], dict]:
    recs, meta = [], {}
    for f in sorted((D / "raw").glob("research_*.json")):
        d = json.loads(f.read_text())
        meta[f.stem] = {k: v for k, v in d.items() if k != "exhibitions"}
        for e in d.get("exhibitions", []):
            e["research_file"] = f.name
            recs.append(e)
    return recs, meta


def _date(s):
    try:
        return pd.Timestamp(s) if s else pd.NaT
    except (ValueError, TypeError):
        return pd.NaT


def dedupe(recs: list[dict]) -> list[dict]:
    """Same exhibition found by two research files (e.g. opened late December)."""
    seen: dict[str, dict] = {}
    for e in recs:
        key = norm_name(e.get("title_es") or e.get("title_en") or e["id"])[:40] + "|" + str(e.get("start_date"))[:7]
        if key in seen:
            a = seen[key]
            for k, v in e.items():                    # keep the richer value field by field
                if a.get(k) in (None, [], "") and v not in (None, [], ""):
                    a[k] = v
            if len(e.get("works") or []) > len(a.get("works") or []):
                a["works"] = e["works"]
        else:
            seen[key] = dict(e)
    return list(seen.values())


def apply_memoria_counts(recs: list[dict]) -> None:
    """The Prado's own annual reports override press figures (raw/memoria_visitors.json)."""
    counts = json.loads((D / "raw" / "memoria_visitors.json").read_text())["counts"]
    for c in counts:
        hits = [e for e in recs if e["id"] == c["exhibition_id"]]
        if len(hits) != 1:
            print(f"WARNING: memoria count for '{c['exhibition_id']}' matched {len(hits)} exhibitions")
            continue
        e = hits[0]
        if e.get("reported_visitors") and int(e["reported_visitors"]) != c["visitors"]:
            e["notes"] = ((e.get("notes") or "") + f" Press figure {e['reported_visitors']} "
                          f"({e.get('visitors_source')}) replaced by the Memoria's {c['visitors']}.").strip()
        e.update(reported_visitors=c["visitors"], visitors_is_final=c["final"], visitors_as_of=c["as_of"],
                 visitors_source="https://content3.cdnprado.net/doclinks/pdf/museo/memorias/" + c["source"])
        if c.get("note"):
            e["notes"] = ((e.get("notes") or "") + " " + c["note"]).strip()


ROOMS_FROM_MEMORIA = {"anton-raphael-mengs-1728-1779": "Salas A y B",
                      "tan-lejos-tan-cerca-guadalupe": "Salas C y D"}


def normalise_rooms(recs: list[dict]) -> None:
    """In the Jerónimos building the room decides the show's scale: salas A-B (the large
    rooms) = "major", sala C and/or D = "medium". The researchers' own label is kept as
    format_research."""
    for e in recs:
        if e["id"] in ROOMS_FROM_MEMORIA and not e.get("room"):
            e["room"] = ROOMS_FROM_MEMORIA[e["id"]]
        if not str(e.get("building") or "").startswith("Jer"):
            continue
        room = str(e.get("room") or "")
        e["format_research"] = e.get("format")
        main = room.split("(")[0]
        if re.search(r"\bA\b|all temporary", main, re.I):
            e["format"] = "major"
        elif re.search(r"\b[CD]\b", main):
            e["format"] = "medium"


def in_window(e: dict) -> bool:
    s, t = _date(e.get("start_date")), _date(e.get("end_date") or e.get("planned_end_date"))
    if pd.isna(s):
        return False
    return s <= WINDOW[1] and (pd.isna(t) or t >= WINDOW[0])


# --- works -> catalogue ------------------------------------------------------------

def _catno(s) -> str | None:
    m = re.search(r"[Pp]\s*0*(\d{1,6})", str(s or ""))
    return f"P{int(m.group(1)):06d}" if m else None


def _tokens(s) -> set[str]:
    stop = {"the", "of", "and", "la", "el", "de", "del", "los", "las", "y", "en", "a", "with", "con", "un", "una", "san", "saint"}
    return {t for t in norm_name(s).split() if len(t) > 2 and t not in stop}


def match_works(works: pd.DataFrame, cat: pd.DataFrame, col: pd.DataFrame) -> pd.DataFrame:
    by_no = cat.dropna(subset=["catalogue_number"]).drop_duplicates("catalogue_number").set_index("catalogue_number")
    cat = cat.assign(_art=cat["creator"].map(norm_name),
                     _tok=[_tokens(a) | _tokens(b) for a, b in zip(cat["title_es"].fillna(""), cat["title_en"].fillna(""))])
    key_by_qid = col.set_index("qid")["key"].to_dict()
    out = []
    for _, w in works.iterrows():
        qid, how = None, None
        no = _catno(w.get("prado_catalogue"))
        if no and no in by_no.index:
            qid, how = by_no.at[no, "qid"], "catalogue_number"
        elif w.get("artist") and w.get("title"):
            art = norm_name(w["artist"]).split()
            surname = art[-1] if art else ""
            cand = cat[cat["_art"].str.contains(surname, regex=False)] if len(surname) > 2 else cat.iloc[0:0]
            wt = _tokens(w["title"])
            if len(cand) and wt:
                jac = cand["_tok"].map(lambda t: len(t & wt) / max(len(t | wt), 1))
                best = jac.idxmax()
                if jac[best] >= 0.5:
                    qid, how = cand.at[best, "qid"], f"title+artist (jaccard {jac[best]:.2f})"
        out.append({"matched_qid": qid, "match": how, "collection_key": key_by_qid.get(qid) if qid else None})
    return pd.concat([works.reset_index(drop=True), pd.DataFrame(out)], axis=1)


# --- artist fame -------------------------------------------------------------------

def _wd_batch(names: list[str]) -> dict[str, tuple[str, int]]:
    """Resolve artist names to Wikidata humans in one SPARQL query per 20 names (exact
    label or alias in es/en/it/fr); when several people share a name, keep the
    one with most sitelinks (the well-known artist)."""
    out: dict[str, tuple[str, int]] = {}
    for i in range(0, len(names), 20):
        chunk = names[i:i + 20]
        vals = " ".join(f'"{n}"@{l}' for n in (x.replace('"', "") for x in chunk)
                        for l in ("es", "en", "it", "fr"))
        q = f"""SELECT ?lab ?item ?n WHERE {{ VALUES ?lab {{ {vals} }}
                 ?item rdfs:label|skos:altLabel ?lab . ?item wdt:P31 wd:Q5 .
                 ?item wikibase:sitelinks ?n }}"""
        for attempt in range(4):
            r = requests.get("https://query.wikidata.org/sparql", params={"query": q}, timeout=120,
                             headers=UA | {"Accept": "application/sparql-results+json"})
            if r.ok:
                break
            time.sleep(10 * (attempt + 1))
        if not r.ok:
            continue
        for b in r.json()["results"]["bindings"]:
            name, qid, n = b["lab"]["value"], b["item"]["value"].rsplit("/", 1)[-1], int(b["n"]["value"])
            if name not in out or n > out[name][1]:
                out[name] = (qid, n)
        time.sleep(2)
    return out


# single names the label search cannot pin to one person
ALIASES = {"Velázquez": "Q297", "Albrecht Dürer": "Q5580", "Durero": "Q5580"}


def artist_fame(names: set[str], cat: pd.DataFrame, sitelinks: dict) -> pd.DataFrame:
    path = D / "artist_fame.csv"
    known = pd.read_csv(path).set_index("name").to_dict("index") if path.is_file() else {}
    # name -> creator QID from the catalogue (Spanish names, e.g. "Tiziano", "Pedro Pablo Rubens")
    local = {}
    for c, qs in zip(cat["creator"].fillna(""), cat["creator_qids"].fillna("")):
        q = str(qs).split(";")[0].strip()
        if c and q.startswith("Q"):
            local.setdefault(norm_name(c), q)
    todo = [n for n in sorted(names) if not (n in known and not pd.isna(known[n].get("qid")))
            and local.get(norm_name(n)) is None]
    remote = _wd_batch(todo)
    rows = []
    for n in sorted(names):
        if n in ALIASES:
            q = ALIASES[n]
            rows.append({"name": n, "qid": q, "sitelinks": sitelinks.get(q), "source": "alias"})
            continue
        if n in known and not pd.isna(known[n].get("qid")):
            rows.append({"name": n, **known[n]})
            continue
        q = local.get(norm_name(n))
        if q is not None:
            rows.append({"name": n, "qid": q, "sitelinks": sitelinks.get(q), "source": "catalogue"})
        elif n in remote:
            rows.append({"name": n, "qid": remote[n][0], "sitelinks": remote[n][1], "source": "wikidata_label"})
        else:
            rows.append({"name": n, "qid": None, "sitelinks": None, "source": "not_found"})
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def main():
    recs, meta = load_raw()
    recs = [e for e in dedupe(recs) if in_window(e)]
    apply_memoria_counts(recs)
    normalise_rooms(recs)
    recs.sort(key=lambda e: (str(e.get("start_date")), e["id"]))
    ids = pd.Series([e["id"] for e in recs])
    for i, dup in enumerate(ids.duplicated(keep=False)):
        if dup:
            recs[i]["id"] = f"{recs[i]['id']}-{str(recs[i].get('start_date'))[:4]}"

    cat = pd.read_csv(D / "catalogue_wikidata.csv", dtype={"catalogue_number": str})
    col = pd.read_pickle(ROOT / "assets" / "collection.pkl")
    sl = pd.read_csv(D / "wikidata_sitelinks.csv").set_index("qid")["sitelinks"].to_dict()

    works = pd.DataFrame([{"exhibition_id": e["id"], **w} for e in recs for w in (e.get("works") or [])])
    if not works.empty:
        works = match_works(works, cat, col)
        works["work_wikipedia_articles"] = works["matched_qid"].map(
            cat.set_index("qid")["n_wikipedia_articles"].to_dict())
    works.to_csv(D / "exhibition_works.csv", index=False)

    names = {a.strip() for e in recs for a in (e.get("main_artists") or []) if a and a.strip()}
    fame = artist_fame(names, cat, sl).set_index("name")

    for e in recs:
        w = works[works["exhibition_id"] == e["id"]] if not works.empty else works
        e["n_works_listed"] = int(len(w))
        e["n_works_matched_to_catalogue"] = int(w["matched_qid"].notna().sum()) if len(w) else 0
        e["n_works_in_app_collection"] = int(w["collection_key"].notna().sum()) if len(w) else 0
        e["artist_sitelinks"] = {a: (None if pd.isna(fame.at[a, "sitelinks"]) else int(fame.at[a, "sitelinks"]))
                                 for a in (e.get("main_artists") or []) if a in fame.index}
    (D / "exhibitions.json").write_text(json.dumps({"window": [str(WINDOW[0].date()), str(WINDOW[1].date())],
                                                    "research_notes": meta, "exhibitions": recs},
                                                   ensure_ascii=False, indent=1, default=str))
    flat = pd.DataFrame([{k: ("; ".join(map(str, v)) if isinstance(v, list) else v) for k, v in e.items()
                          if k not in ("works", "artist_sitelinks")} for e in recs])
    flat.to_csv(D / "exhibitions.csv", index=False)
    print(f"{len(recs)} exhibitions; {flat['reported_visitors'].notna().sum()} with reported visitors; "
          f"{len(works)} works listed, {works['matched_qid'].notna().sum() if len(works) else 0} matched "
          f"to the catalogue, {works['collection_key'].notna().sum() if len(works) else 0} in the app collection; "
          f"{fame['qid'].notna().sum()}/{len(fame)} artists resolved on Wikidata.")


if __name__ == "__main__":
    main()
