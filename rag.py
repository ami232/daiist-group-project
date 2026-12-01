"""
The corpus and the retriever of the RAG agent.

    uv run python rag.py build      # embed the corpus once -> data/corpus_index.npz (commit it)

The corpus (about 45,000 words; data/corpus/sources.csv lists every document):
- records: the Vauban-IMINT aircraft database (data/aircraft_specs.json), one structured record per aircraft;
- passages: official US government documents about the 20 detectable types (Air Force and Navy fact
  sheets, Congressional Research Service reports; scripts/build_corpus.py), cut into passages of
  about 180 words.

For one question the agent gets: the record of the aircraft the detector found (what "this aircraft"
means), the 2 records closest to the question alone (a second aircraft it mentions, e.g. "longer
than an F-16's?"), and the 4 passages closest to the question plus the detected type's name.

Two retrievers, compared in the evaluation:
- "embedding": Gemini embeddings (gemini-embedding-001), cosine similarity. The default.
- "tfidf": word TF-IDF, no API. The cheap alternative.
"""

import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

import llm

ROOT = Path(__file__).resolve().parent
SPECS = ROOT / "data" / "aircraft_specs.json"
CORPUS = ROOT / "data" / "corpus"
SOURCES = CORPUS / "sources.csv"
INDEX = ROOT / "data" / "corpus_index.npz"
RETRIEVER = os.environ.get("RETRIEVER") or "embedding"
OTHER_RECORDS = 2      # records found from the question alone (a second aircraft it names)
PASSAGES = 4           # document passages
PASSAGE_WORDS = 180    # target passage length
TOP_K = 1 + OTHER_RECORDS + PASSAGES

# Generic placeholder records in the database ("Unidentified Fighter", ...): no facts, left out.
PLACEHOLDERS = {"fighter", "bomber", "transport", "aircraft"}

_FIELDS = [
    ("crew", "Crew", ""), ("length_m", "Length", " m"), ("wingspan_m", "Wingspan", " m"),
    ("max_speed_kmh", "Maximum speed", " km/h"), ("combat_radius_km", "Combat radius", " km"),
    ("service_ceiling_m", "Service ceiling", " m"), ("max_payload_kg", "Maximum payload", " kg"),
]


# --- Records -----------------------------------------------------------------------

@lru_cache(maxsize=1)
def records() -> dict[str, dict]:
    data = json.loads(SPECS.read_text(encoding="utf-8"))
    return {key: value for key, value in data.items() if key not in PLACEHOLDERS}


def document(key: str) -> str:
    """One record as the text the agent reads. Missing values say so instead of being dropped."""
    r = records()[key]
    lines = [f"[{key}] {r['name']}"]
    if r.get("nato_name"):
        lines.append(f"NATO reporting name: {r['nato_name']}")
    lines += [f"Role: {r['role']}", f"Generation: {r['generation']}", f"Country of origin: {r['country']}"]
    specs = r.get("specs") or {}
    for field, label, unit in _FIELDS:
        value = specs.get(field)
        lines.append(f"{label}: {value}{unit}" if value not in (None, "") else f"{label}: not listed")
    lines.append("Weapons / equipment: " + (", ".join(r.get("weapons") or []) or "not listed"))
    lines.append(f"Description: {r.get('description', '')}")
    return "\n".join(lines)


# Names of the 20 types the detector knows (to tag passages and keep only paragraphs about them).
ALIASES = {
    "B-1B": r"\bB-1B?\b|\bLancer\b", "B-52": r"\bB-52H?\b|Stratofortress", "C-130": r"\bC-130[A-Z]?\b|\bHercules\b",
    "C-17": r"\bC-17\b|Globemaster", "C-5": r"\bC-5[AMB]?\b", "E-3": r"\bE-3[A-G]?\b|\bAWACS\b",
    "E-8": r"\bE-8C?\b|JSTARS|Joint STARS", "F-15": r"\bF-15[A-Z]{0,2}\b", "F-16": r"\bF-16[A-Z]?\b|Fighting Falcon",
    "F-22": r"\bF-22A?\b|\bRaptor\b", "FA-18": r"F/A-18|\bF-18\b|Hornet", "KC-10": r"\bKC-10A?\b|\bExtender\b",
    "KC-135": r"\bKC-135[A-Z]?\b|Stratotanker", "P-3C": r"\bP-3[A-C]?\b|\bOrion\b", "Su-24": r"\bSu-24M?\b|\bFencer\b",
    "Su-34": r"\bSu-34\b|\bFullback\b", "Su-35": r"\bSu-35S?\b", "Tu-160": r"\bTu-160M?\b|\bBlackjack\b",
    "Tu-22M": r"\bTu-22M?3?\b|\bBackfire\b", "Tu-95": r"\bTu-95(MS)?\b|\bBear[- ]H\b",
}
PATTERNS = {k: re.compile(v) for k, v in ALIASES.items()}


def aircraft_in(text: str) -> list[str]:
    return [k for k, p in PATTERNS.items() if p.search(text)]



# --- Passages from the official documents -----------------------------------------------

def sources() -> dict[str, dict]:
    if not SOURCES.is_file():
        return {}
    with SOURCES.open(newline="", encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f) if (ROOT / r["file"]).is_file()}


def _split(text: str) -> list[str]:
    """Paragraphs packed into passages of about PASSAGE_WORDS words; long paragraphs cut at sentences."""
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    pieces = []
    for p in paragraphs:
        if len(p.split()) <= PASSAGE_WORDS * 1.5:
            pieces.append(p)
            continue
        sentence_group = []
        for sentence in re.split(r"(?<=[.!?])\s+", p):
            sentence_group.append(sentence)
            if len(" ".join(sentence_group).split()) >= PASSAGE_WORDS:
                pieces.append(" ".join(sentence_group))
                sentence_group = []
        if sentence_group:
            pieces.append(" ".join(sentence_group))
    passages, current = [], []
    for piece in pieces:
        if current and len(" ".join(current + [piece]).split()) > PASSAGE_WORDS * 1.3:
            passages.append(" ".join(current))
            current = []
        current.append(piece)
    if current:
        passages.append(" ".join(current))
    return passages


@lru_cache(maxsize=1)
def passages() -> dict[str, dict]:
    """passage id ("usaf_b52#2") -> {"text", "source", "doc"}."""
    out = {}
    for doc_id, src in sources().items():
        text = (ROOT / src["file"]).read_text(encoding="utf-8")
        label = f"{src['publisher']}: {src['title']}"
        for n, chunk in enumerate(_split(text), 1):
            out[f"{doc_id}#{n}"] = {"text": chunk, "source": label, "doc": doc_id}
    return out


def item_text(item_id: str) -> str:
    """The text that is embedded for a record or a passage."""
    if item_id in records():
        return document(item_id)
    p = passages()[item_id]
    return f"{p['source']}\n{p['text']}"


def corpus_words() -> dict[str, int]:
    return {"records": sum(len(document(k).split()) for k in records()),
            "passages": sum(len(p["text"].split()) for p in passages().values())}


def corpus_hash() -> str:
    ids = list(records()) + list(passages())
    return hashlib.sha1("\n\n".join(item_text(i) for i in ids).encode()).hexdigest()[:12]


# --- Embedding retriever ---------------------------------------------------------

def build_index() -> None:
    ids = list(records()) + list(passages())
    vectors, tokens, _ = llm.embed([item_text(i) for i in ids], "RETRIEVAL_DOCUMENT")
    np.savez_compressed(INDEX, ids=np.array(ids), vectors=np.array(vectors, dtype=np.float32),
                        corpus=np.array(corpus_hash()), model=np.array(llm.EMBED_MODEL))
    words = corpus_words()
    print(f"Embedded {len(records())} records and {len(passages())} passages "
          f"({words['records'] + words['passages']:,} words, ~{tokens:,} tokens) -> data/{INDEX.name}. Commit it.")


@lru_cache(maxsize=1)
def _index() -> tuple[list[str], np.ndarray]:
    if INDEX.is_file():
        data = np.load(INDEX)
        if str(data["corpus"]) == corpus_hash() and str(data["model"]) == llm.EMBED_MODEL:
            vectors = data["vectors"]
            return [str(i) for i in data["ids"]], vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    build_index()  # missing or out of date: build it once
    _index.cache_clear()
    return _index()


_QUERY_VECTORS: dict[str, list[float]] = {}


def embed_queries(queries: list[str], attempts: int = 8) -> int:
    """Embed the queries not seen yet in this process, in batches (the evaluation sends all its
    questions up front, so it makes a few calls instead of one per question). Returns est. tokens."""
    missing = [q for q in dict.fromkeys(queries) if q not in _QUERY_VECTORS]
    if not missing:
        return 0
    vectors, tokens, _ = llm.embed(missing, "RETRIEVAL_QUERY", attempts=attempts)
    _QUERY_VECTORS.update(zip(missing, vectors))
    return tokens


def _embedding_scores(queries: list[str], attempts: int = 8) -> tuple[list[dict[str, float]], int]:
    ids, matrix = _index()
    tokens = embed_queries(queries, attempts)
    out = []
    for query in queries:
        q = np.asarray(_QUERY_VECTORS[query], dtype=np.float32)
        out.append(dict(zip(ids, (matrix @ (q / np.linalg.norm(q))).tolist())))
    return out, tokens


# --- TF-IDF retriever (no API) -----------------------------------------------------

def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


@lru_cache(maxsize=1)
def _tfidf() -> tuple[list[str], list[Counter], dict[str, float]]:
    ids = list(records()) + list(passages())
    docs = [Counter(_tokens(item_text(i))) for i in ids]
    df = Counter(t for d in docs for t in d)
    idf = {t: math.log((1 + len(docs)) / (1 + n)) + 1 for t, n in df.items()}
    return ids, docs, idf


def _tfidf_scores(query: str) -> dict[str, float]:
    ids, docs, idf = _tfidf()
    q = Counter(_tokens(query))
    norm_q = math.sqrt(sum((n * idf.get(t, 0)) ** 2 for t, n in q.items())) or 1
    scores = {}
    for item_id, d in zip(ids, docs):
        num = sum(q[t] * d[t] * idf.get(t, 0) ** 2 for t in q)
        norm_d = math.sqrt(sum((n * idf[t]) ** 2 for t, n in d.items())) or 1
        scores[item_id] = num / (norm_d * norm_q)
    return scores


def _scores(queries: list[str], method: str) -> tuple[list[dict[str, float]], int]:
    if method == "embedding":
        return _embedding_scores(queries)
    if method == "tfidf":
        return [_tfidf_scores(q) for q in queries], 0
    raise ValueError(f"Unknown retriever {method!r}")


def _top(scores: dict[str, float], pool, n: int, exclude=()) -> list[str]:
    candidates = [i for i in pool if i not in exclude]
    return sorted(candidates, key=scores.get, reverse=True)[:n]


def rank_records(query: str, n: int = 4, method: str | None = None) -> list[str]:
    """The n records closest to the query (for the evaluation and the baseline)."""
    scores, _ = _scores([query], method or RETRIEVER)
    return _top(scores[0], records(), n)


def rank_passages(query: str, n: int = PASSAGES, method: str | None = None) -> list[str]:
    scores, _ = _scores([query], method or RETRIEVER)
    return _top(scores[0], passages(), n)


# --- Retrieval for one request -------------------------------------------------------

def queries_for(question: str, aircraft: str | None) -> list[str]:
    """The two queries of one request: the question alone, and the question with the detected type's name."""
    return [question, question if not aircraft else f"{question} ({aircraft}, {records()[aircraft]['name']})"]


def retrieve(question: str, aircraft: str | None = None, method: str | None = None) -> dict:
    """Records and passages for one question about the detected `aircraft`.

    Returns {"keys": [...], "scores": [...], "top_score", "tokens", "method"}: keys are record keys
    ("C-17") and passage ids ("usaf_c17#2"), the detected record first.
    """
    method = method or RETRIEVER
    queries = queries_for(question, aircraft)
    if method == "embedding":
        try:
            (by_question, by_name), tokens = _embedding_scores(queries, attempts=3)
        except Exception as error:  # noqa: BLE001 - Gemini rate limit or outage: keep answering
            if getattr(error, "code", None) not in (429, 500, 502, 503, 504):
                raise
            (by_question, by_name), tokens = _scores(queries, "tfidf")
            method = "tfidf (fallback: embedding API unavailable)"
    else:
        (by_question, by_name), tokens = _scores(queries, method)
    keys = [aircraft] if aircraft in records() else []
    keys += _top(by_question, records(), OTHER_RECORDS, exclude=keys)   # e.g. the F-16 in "longer than an F-16's?"
    passage_keys = _top(by_name, passages(), PASSAGES)
    scores = [by_name[k] if k in passage_keys or k == aircraft else by_question[k] for k in keys] + \
             [by_name[k] for k in passage_keys]
    keys += passage_keys
    return {"keys": keys, "scores": [round(s, 4) for s in scores],
            "top_score": round(max(by_name.values()), 4) if by_name else 0.0, "tokens": tokens, "method": method}


def context(keys: list[str]) -> str:
    """The retrieved records and passages, as the agent reads them."""
    blocks = []
    for k in keys:
        if k in records():
            blocks.append(f'<record key="{k}">\n{document(k)}\n</record>')
        else:
            p = passages()[k]
            blocks.append(f'<document id="{k}" source="{p["source"]}">\n{p["text"]}\n</document>')
    return "\n\n".join(blocks)


if __name__ == "__main__":
    import env

    env.load_env()
    if sys.argv[1:] == ["build"]:
        build_index()
    else:
        print(__doc__)
