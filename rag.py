"""
The corpus and the retriever of the RAG agent: the Vauban-IMINT aircraft database
(data/aircraft_specs.json), one document per aircraft record.

    uv run python rag.py build      # embed the corpus once -> data/aircraft_index.npz (commit it)

Two retrievers, compared in the evaluation:
- "embedding": Gemini embeddings (gemini-embedding-001), cosine similarity. The default.
- "tfidf": word TF-IDF, no API. The cheap alternative.
"""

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
INDEX = ROOT / "data" / "aircraft_index.npz"
RETRIEVER = os.environ.get("RETRIEVER") or "embedding"
TOP_K = 4

# Generic placeholder records in the database ("Unidentified Fighter", ...): no facts, left out.
PLACEHOLDERS = {"fighter", "bomber", "transport", "aircraft"}

_FIELDS = [
    ("crew", "Crew", ""), ("length_m", "Length", " m"), ("wingspan_m", "Wingspan", " m"),
    ("max_speed_kmh", "Maximum speed", " km/h"), ("combat_radius_km", "Combat radius", " km"),
    ("service_ceiling_m", "Service ceiling", " m"), ("max_payload_kg", "Maximum payload", " kg"),
]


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


def corpus_hash() -> str:
    return hashlib.sha1("\n\n".join(document(k) for k in records()).encode()).hexdigest()[:12]


# --- Embedding retriever -------------------------------------------------------

def build_index() -> None:
    keys = list(records())
    vectors, tokens, _ = llm.embed([document(k) for k in keys], "RETRIEVAL_DOCUMENT")
    np.savez_compressed(INDEX, keys=np.array(keys), vectors=np.array(vectors, dtype=np.float32),
                        corpus=np.array(corpus_hash()), model=np.array(llm.EMBED_MODEL))
    print(f"Embedded {len(keys)} records (~{tokens} tokens) -> data/{INDEX.name}. Commit it.")


@lru_cache(maxsize=1)
def _index() -> tuple[list[str], np.ndarray]:
    if INDEX.is_file():
        data = np.load(INDEX)
        if str(data["corpus"]) == corpus_hash() and str(data["model"]) == llm.EMBED_MODEL:
            vectors = data["vectors"]
            return [str(k) for k in data["keys"]], vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    build_index()  # missing or out of date: build it once (one batched API call)
    _index.cache_clear()
    return _index()


def _embedding_scores(query: str) -> tuple[dict[str, float], int]:
    keys, matrix = _index()
    vectors, tokens, _ = llm.embed([query], "RETRIEVAL_QUERY")
    q = np.asarray(vectors[0], dtype=np.float32)
    scores = matrix @ (q / np.linalg.norm(q))
    return dict(zip(keys, scores.tolist())), tokens


# --- TF-IDF retriever (no API) --------------------------------------------------

def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


@lru_cache(maxsize=1)
def _tfidf() -> tuple[list[str], list[Counter], dict[str, float]]:
    keys = list(records())
    docs = [Counter(_tokens(document(k))) for k in keys]
    df = Counter(t for d in docs for t in d)
    idf = {t: math.log((1 + len(docs)) / (1 + n)) + 1 for t, n in df.items()}
    return keys, docs, idf


def _tfidf_scores(query: str) -> dict[str, float]:
    keys, docs, idf = _tfidf()
    q = Counter(_tokens(query))
    scores = {}
    for key, d in zip(keys, docs):
        num = sum(q[t] * idf.get(t, 0) * d[t] * idf.get(t, 0) for t in q)
        norm_d = math.sqrt(sum((n * idf[t]) ** 2 for t, n in d.items()))
        norm_q = math.sqrt(sum((n * idf.get(t, 0)) ** 2 for t, n in q.items())) or 1
        scores[key] = num / (norm_d * norm_q)
    return scores


# --- Retrieval -------------------------------------------------------------------

def retrieve(query: str, k: int = TOP_K, must_include: str | None = None, method: str | None = None) -> dict:
    """The k records most similar to `query`. The aircraft the vision component found
    (`must_include`) always comes first: it is what "this aircraft" refers to.

    Returns {"keys": [...], "scores": [...], "top_score": float, "tokens": int, "method": str}.
    """
    method = method or RETRIEVER
    tokens = 0
    if method == "embedding":
        scores, tokens = _embedding_scores(query)
    elif method == "tfidf":
        scores = _tfidf_scores(query)
    else:
        raise ValueError(f"Unknown retriever {method!r}")
    ranked = sorted(scores, key=scores.get, reverse=True)
    top_score = scores[ranked[0]] if ranked else 0.0
    if must_include in scores:
        ranked = [must_include] + [key for key in ranked if key != must_include]
    keys = ranked[:k]
    return {"keys": keys, "scores": [round(scores[x], 4) for x in keys], "top_score": round(top_score, 4),
            "tokens": tokens, "method": method}


if __name__ == "__main__":
    import env

    env.load_env()
    if sys.argv[1:] == ["build"]:
        build_index()
    else:
        print(__doc__)
