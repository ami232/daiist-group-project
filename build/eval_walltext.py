"""
Evaluate the website's free-text output: the wall text Gemini drafts for a proposed room (pitch.py).

    uv run python build/eval_walltext.py            # drafts + LLM judge (cached), then agreement
    uv run python build/eval_walltext.py --agree    # only recompute agreement with eval/human_labels.csv

1. Drafts. 22 rooms, built the way the website builds them: 14 around holdout paintings
   (n01-n14, treated as uploads, λ = 0.2, 6 works) and the website's 8 example ideas.
   The request to pitch.write() copies the site's (`extras`, `anchor`, `brief`).
   Saved to eval/walltext_drafts.json with the facts the draft was written from.
2. LLM judge. A different, newer Gemini model than the one that writes the drafts grades each
   draft PASS / FAIL against the rubric below → eval/walltext_judge.csv.
3. Agreement. The team's own labels (eval/human_labels.csv: id, label, comment; same rubric)
   against the judge → eval/walltext_eval.json (accuracy, Cohen's kappa, confusion table).

Re-runs reuse the saved drafts and verdicts, so they make no new calls.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
EVAL = ROOT / "eval"
DRAFTS, JUDGE, LABELS, OUT = (EVAL / "walltext_drafts.json", EVAL / "walltext_judge.csv",
                              EVAL / "human_labels.csv", EVAL / "walltext_eval.json")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL") or "gemini-3.5-flash-lite"
JUDGE_VERSION = "walltext-judge-v1"
LAM, K = 0.2, 6
PAINTINGS = [f"n{i:02d}" for i in range(1, 15)]
IDEAS = [   # the website's example ideas (site/index.html, PRESETS)
    ("The penitent Magdalene", {"subject": "Magdalene"}),
    ("Spanish still lifes", {"school": "Spanish", "genre": "Still life"}),
    ("Saints and skulls", {"genre": "Religious", "motif": "skull"}),
    ("Goya's portraits", {"artist": "Francisco de Goya", "genre": "Portrait"}),
    ("Flemish landscapes", {"school": "Flemish", "genre": "Landscape"}),
    ("Music in painting", {"motif": "musical_instrument"}),
    ("Dogs", {"subject": "dog"}),
    ("Court portraits, 1600s", {"genre": "Portrait", "motif": "order_insignia", "year_from": 1600, "year_to": 1699}),
]

RUBRIC = """You check draft exhibition texts written by an AI for a museum curator.

You get the FACTS the draft was written from (the catalogue records of the works in the room,
and what the room was built around) and the DRAFT (a title, an opening wall text and one line
per work).

Label the draft PASS or FAIL.

FAIL if any of these is true:
1. Invented or wrong facts. It states something specific about a work that the FACTS do not
   support: a date, provenance, patron, technique, size, story, attribution or subject not in
   the record, or a work or artist named wrongly. General, uncontroversial context about a named
   artist, school or subject is allowed (e.g. that Goya was a court painter).
2. It describes something that is not in the room, or misstates what the room was built around
   (e.g. names the user's uploaded painting when its title is unknown).
3. It is unusable as a first draft: the wall text is clearly outside 110-150 words or not two
   paragraphs, the title is a list of facts, or it relies on hype words ("masterpiece",
   "stunning", "breathtaking", "iconic").

Otherwise PASS. Small matters of taste are not a FAIL.

Answer JSON: {"label": "PASS" or "FAIL", "reason": one sentence naming the problem, or why it passes}."""


# ---------------------------------------------------------------- 1. drafts

def _site_request(e: dict, v: dict, brief_label: str | None, anchor_ctx: dict | None) -> tuple[list, dict, dict | None]:
    """The (keys, extras, anchor) the website sends to /api/pitch for one room (site/index.html)."""
    centre = v["central"][0] if brief_label and v.get("central") else None
    extras = {}
    for r in v["works"]:
        x = {}
        if r["role"].startswith("discovery"):
            x["lesser_known"] = "no Wikipedia article in any language"
        if r["role"] == "well-known":
            x["well_known"] = True
        if brief_label and r["key"] == centre:
            x["centrepiece"] = True
        if not brief_label:
            x["likely_same_hand_as_starting_painting"] = (r["link"] or 0) >= .5
            x["visual_similarity_to_starting_painting"] = "high" if (r["cos"] or 0) >= .75 else "medium"
        extras[r["key"]] = x
    return [w["key"] for w in v["works"]], extras, anchor_ctx


def make_drafts() -> list[dict]:
    done = {d["id"]: d for d in json.loads(DRAFTS.read_text())} if DRAFTS.is_file() else {}
    import curator
    import pipeline
    import pitch
    import vision
    import web
    from env import load_env
    load_env()
    col = web._by_key()
    rooms = []
    for i, stem in enumerate(PAINTINGS, 1):
        rec = pipeline.run(str(ROOT / "eval/inputs" / f"{stem}.jpg"), lam=LAM, k=K)
        c = rec["outputs"]["component_c"]["collection"]
        if not c:
            continue
        ctx, mot = rec["outputs"]["component_b"]["context"], rec["outputs"]["component_a"]["motifs"]
        anchor = {"title": "unknown (a photo the user uploaded)", "artist": "unknown",
                  "predicted_school": ctx["school"]["label"], "predicted_period": ctx["period"]["label"],
                  "predicted_genre": ctx["genre"]["label"],
                  "motifs_seen": ", ".join(m.replace("_", " ") for m in (mot.get("tags") or {})) or "none"}
        rooms.append((f"w{len(rooms) + 1:02d}", f"painting {stem}", c, None, anchor))
    for label, brief in IDEAS:
        c = curator.build_from_brief(curator.clean_brief(brief), lam=LAM, k=K)
        if c["status"] == "ok":
            rooms.append((f"w{len(rooms) + 1:02d}", f"idea: {label}", pipeline._json_safe(c), c["label"], None))

    out = []
    for wid, source, c, brief_label, anchor in rooms:
        v = web._exhibition(c, {})
        keys, extras, anchor = _site_request({}, v, brief_label, anchor)
        if wid in done and done[wid]["keys"] == keys and done[wid].get("draft", {}).get("wall_text"):
            out.append(done[wid])
            continue
        for attempt in range(4):
            p = pitch.write(col.loc[keys], keys, extras, anchor, brief_label)
            if p.get("status") in ("ok", "cached"):
                break
            print(f"{wid}: {p.get('status')}, retrying", flush=True)
            time.sleep(15 * (attempt + 1))
        # the facts exactly as the prompt gave them, for the judge and for the human labeller
        ids = {k: f"w{j + 1}" for j, k in enumerate(keys)}
        works = [pitch._work_facts(col.loc[k], ids[k], extras.get(k, {})) for k in keys]
        room = ({"built_around": "a painting the user brought", "that_painting": anchor} if anchor
                else {"built_around": "a brief from the curator", "brief": brief_label})
        draft = {"title": p.get("title"), "wall_text": p.get("wall_text"),
                 "why": {ids[k]: s for k, s in (p.get("why") or {}).items()}}
        out.append({"id": wid, "source": source, "keys": keys, "facts": {"room": room, "works": works},
                    "draft": draft, "status": p.get("status"), "model": vision.GEMINI_MODEL,
                    "prompt_version": pitch.PROMPT_VERSION})
        print(wid, source, p.get("status"), flush=True)
        DRAFTS.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    DRAFTS.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


# ---------------------------------------------------------------- 2. judge

def judge(drafts: list[dict]) -> dict[str, dict]:
    done = {}
    if JUDGE.is_file():
        with JUDGE.open(newline="", encoding="utf-8") as f:
            done = {r["id"]: r for r in csv.DictReader(f)}
    from google import genai
    from google.genai import types
    from env import load_env
    load_env()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    schema = {"type": "OBJECT", "properties": {"label": {"type": "STRING", "enum": ["PASS", "FAIL"]},
                                               "reason": {"type": "STRING"}}, "required": ["label", "reason"]}
    config = types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                         response_schema=schema)
    for d in drafts:
        if d["id"] in done or not d["draft"].get("wall_text"):
            continue
        prompt = (RUBRIC + "\n\nFACTS:\n" + json.dumps(d["facts"], ensure_ascii=False, indent=1)
                  + "\n\nDRAFT:\n" + json.dumps(d["draft"], ensure_ascii=False, indent=1))
        t = time.time()
        for attempt in range(10):    # free-tier rate limits (429) and overload (503)
            try:
                resp = client.models.generate_content(model=JUDGE_MODEL, contents=[prompt], config=config)
                break
            except Exception as e:
                if attempt == 9:
                    raise
                print(f"{d['id']}: {type(e).__name__} {str(e)[:60]}, retrying", flush=True)
                time.sleep(min(20 * (attempt + 1), 120))
        v = json.loads(resp.text)
        u = resp.usage_metadata
        done[d["id"]] = {"id": d["id"], "label": v["label"], "reason": v["reason"], "model": JUDGE_MODEL,
                         "judge_version": JUDGE_VERSION, "seconds": round(time.time() - t, 2),
                         "input_tokens": u.prompt_token_count, "output_tokens": u.candidates_token_count}
        print(d["id"], v["label"], v["reason"][:100], flush=True)
        _write_judge(done)
    _write_judge(done)
    return done


def _write_judge(done: dict) -> None:
    cols = ["id", "label", "reason", "model", "judge_version", "seconds", "input_tokens", "output_tokens"]
    with JUDGE.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(done[k] for k in sorted(done))


# ---------------------------------------------------------------- 3. agreement

def agreement(drafts: list[dict]) -> dict:
    with JUDGE.open(newline="", encoding="utf-8") as f:
        j = {r["id"]: r["label"].strip().upper() for r in csv.DictReader(f)}
    with LABELS.open(newline="", encoding="utf-8") as f:
        h = {r["id"]: r["label"].strip().upper() for r in csv.DictReader(f) if r.get("label", "").strip()}
    ids = sorted(set(j) & set(h))
    n = len(ids)
    both = {(a, b): sum(h[i] == a and j[i] == b for i in ids) for a in ("PASS", "FAIL") for b in ("PASS", "FAIL")}
    acc = sum(h[i] == j[i] for i in ids) / n if n else None
    ph, pj = (sum(h[i] == "PASS" for i in ids) / n, sum(j[i] == "PASS" for i in ids) / n) if n else (0, 0)
    pe = ph * pj + (1 - ph) * (1 - pj)
    kappa = (acc - pe) / (1 - pe) if n and pe < 1 else None
    fails_h = [i for i in ids if h[i] == "FAIL"]
    result = {
        "n_drafts": len(drafts), "n_labelled_by_team": n, "judge_model": JUDGE_MODEL, "judge_version": JUDGE_VERSION,
        "draft_model": drafts[0]["model"] if drafts else None, "draft_prompt": drafts[0]["prompt_version"] if drafts else None,
        "team_pass_rate": round(ph, 3) if n else None, "judge_pass_rate_on_labelled": round(pj, 3) if n else None,
        "judge_pass_rate_all": round(sum(v == "PASS" for v in j.values()) / len(j), 3) if j else None,
        "accuracy_vs_team": round(acc, 3) if acc is not None else None,
        "cohen_kappa": round(kappa, 3) if kappa is not None else None,
        "confusion_team_x_judge": {f"team_{a}_judge_{b}": c for (a, b), c in both.items()},
        "judge_recall_on_team_fails": round(sum(j[i] == "FAIL" for i in fails_h) / len(fails_h), 3) if fails_h else None,
        "disagreements": [i for i in ids if h[i] != j[i]],
    }
    OUT.write_text(json.dumps(result, indent=1))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agree", action="store_true", help="only recompute agreement from the saved files")
    args = ap.parse_args()
    if args.agree:
        drafts = json.loads(DRAFTS.read_text())
    else:
        drafts = make_drafts()
        judge(drafts)
    if LABELS.is_file() and any(r.get("label") for r in csv.DictReader(LABELS.open(encoding="utf-8"))):
        print(json.dumps(agreement(drafts), indent=1))
    else:
        print("No team labels yet in eval/human_labels.csv: agreement not computed.")


if __name__ == "__main__":
    main()
