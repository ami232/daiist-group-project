"""Wall text for a proposed exhibition: a title, an opening text and one line per work.

Gemini drafts it from the catalogue records of the chosen works only (artist, title,
date, school, genre, catalogued subjects, motifs), plus what the room was built around:
the user's painting (its predicted school, period, genre and motifs) or the user's brief.
It is a draft for a curator to edit, and the website says so. The website shows its own
plain text first, so a missing key, an error or a slow answer never blocks the page.

Results are cached in memory per (works, anchor) so moving the controls back and forth,
or many visitors opening the saved example, costs one call per distinct room.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict

import pandas as pd

import vision

PROMPT_VERSION = "pitch-v1"
MAX_WORKS = 9
_cache: OrderedDict[str, dict] = OrderedDict()
_lock = threading.Lock()
_CACHE_SIZE = 256

INSTRUCTIONS = """You are a curator at the Museo Nacional del Prado drafting the texts for a
small exhibition: one room (Sala C or D of the Jerónimos building), open 90 days.

Write from the facts below. Rules:
- Do not invent facts about the works: no dates, provenance, patrons, techniques, sizes or
  stories that the record does not give. You may use widely known, uncontroversial context
  about the named artists, schools and subjects, kept general.
- Clear museum English for a general visitor. No hype ("stunning", "masterpiece",
  "breathtaking", "iconic"), no rhetorical questions, no em dashes.
- Refer to works by title (in English when given) and the artist's surname.

Return JSON with:
- "title": an evocative exhibition title, at most 8 words; a short subtitle after a colon
  is allowed. Not a list of facts ("Spanish Religious Painting 1600-1650" is wrong).
- "wall_text": the opening wall text, 110 to 150 words, two paragraphs separated by a
  blank line. First: the idea the room puts forward. Second: what to look for as you
  walk through it, naming two or three of the works.
- "why": one entry per work id, one sentence (max 25 words) on what that work adds to
  the room: what it shows, how it answers the others."""


def _clean(v):
    return None if v is None or (not isinstance(v, (list, dict)) and pd.isna(v)) or v == "<somevalue>" else v


def _work_facts(row, wid: str, extra: dict) -> dict:
    motifs = [c[2:].replace("_", " ") for c in row.index if c.startswith("m_") and row[c] == 1]
    f = {"id": wid, "artist": _clean(row["creator"]) or "Anonymous",
         "title_en": _clean(row["title_en"]), "title_es": _clean(row["title_es"]),
         "date": None if pd.isna(row["date_mid"]) else int(row["date_mid"]),
         "school": _clean(row["school"]), "genre": _clean(row["genre"]),
         "catalogued_subjects": (_clean(row["depicts"]) or "")[:160] or None,
         "motifs": motifs or None}
    return {k: v for k, v in (f | extra).items() if v not in (None, "", [])}


def write(rows: pd.DataFrame, keys: list[str], extras: dict[str, dict], anchor: dict | None,
          brief_label: str | None) -> dict:
    """{"status", "title", "wall_text", "why": {key: sentence}} — status 'ok'|'cached'|'no_key'|'error: …'."""
    ids = {k: f"w{i + 1}" for i, k in enumerate(keys)}
    works = [_work_facts(rows.loc[k], ids[k], extras.get(k, {})) for k in keys]
    if anchor:
        built = {"built_around": "a painting the user brought; it hangs at the centre of the room",
                 "that_painting": anchor}
    else:
        built = {"built_around": "a brief from the curator", "brief": brief_label or "",
                 "note": "w-ids are all collection works; the centrepiece is marked"}
    facts = {"room": built, "works": works}
    prompt = INSTRUCTIONS + "\n\nFACTS:\n" + json.dumps(facts, ensure_ascii=False, indent=1)
    key = hashlib.sha256(f"{vision.GEMINI_MODEL}|{PROMPT_VERSION}|{prompt}".encode()).hexdigest()
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key] | {"status": "cached"}
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"status": "no_key"}
    try:
        from google import genai
        from google.genai import types
        schema = {"type": "OBJECT", "properties": {
            "title": {"type": "STRING"}, "wall_text": {"type": "STRING"},
            "why": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
                "id": {"type": "STRING"}, "sentence": {"type": "STRING"}}, "required": ["id", "sentence"]}}},
            "required": ["title", "wall_text", "why"]}
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=vision.TIMEOUT_S * 1000))
        config = types.GenerateContentConfig(
            temperature=0.6, response_mime_type="application/json", response_schema=schema,
            thinking_config=types.ThinkingConfig(thinking_budget=0))
        for attempt in range(3):      # back off on rate limits (429) and overload (503)
            try:
                resp = client.models.generate_content(model=vision.GEMINI_MODEL, contents=[prompt], config=config)
                break
            except Exception as e:
                if not ("429" in str(e) or "503" in str(e)) or attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        parsed = json.loads(resp.text)
        back = {v: k for k, v in ids.items()}
        out = {"title": str(parsed.get("title", "")).strip()[:120],
               "wall_text": str(parsed.get("wall_text", "")).strip()[:2000],
               "why": {back[w["id"]]: str(w["sentence"]).strip()[:300]
                       for w in parsed.get("why", []) if w.get("id") in back}}
        if not out["title"] or not out["wall_text"]:
            return {"status": "error: empty answer"}
        with _lock:
            _cache[key] = out
            while len(_cache) > _CACHE_SIZE:
                _cache.popitem(last=False)
        return out | {"status": "ok"}
    except Exception as e:   # the page keeps its own plain text
        return {"status": f"error: {type(e).__name__}: {str(e)[:120]}"}
