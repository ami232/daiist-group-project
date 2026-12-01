"""
The product: an aircraft-recognition tutor for satellite imagery.

A learner picks a satellite image and asks a question ("What is this aircraft's wingspan?").

  1. Vision (vision.py): our teammate's YOLOv8s detector finds the aircraft and their type.
  2. Hand-off: the dominant detected type becomes the record the agent must use and part
     of the retrieval query.
  3. RAG agent (rag.py + this file): retrieves records from the aircraft database and asks
     Gemini to answer only from them, cite them, and decide: answer, pass to an instructor
     (not in the database) or refuse (off-topic or operational).
  4. Review rule: a case goes to an instructor when the detection is unsure or mixed, or
     when the database cannot answer.

Input: "<image> | <question>", the same in the App tab, eval/cases.csv and /run. <image> is the
name of an example image ("mar20_2364", "dark_1501") or a path to one.

    run(raw_input) -> {input_summary, features, outputs, versions, review, tokens, cost_eur}
"""

import re
from pathlib import Path

import llm
import rag
import vision

ROOT = Path(__file__).resolve().parent
PROMPT_VERSION = "tutor-v1"
DEFAULT_QUESTION = "What is this aircraft and what is its role?"

# Review rule (justified in REPORT.md, "Decision"): on 871 held-out MAR20 test images, images
# below either threshold were right 65% of the time, images above both 97%.
REVIEW_MIN_CONFIDENCE = 0.60   # mean confidence of the dominant type's detections
REVIEW_MIN_SHARE = 0.60        # share of detections that are the dominant type

VERSIONS = {
    "vision": vision.VERSION,
    "retriever": f"{rag.RETRIEVER} ({llm.EMBED_MODEL if rag.RETRIEVER == 'embedding' else 'no API'}), "
                 f"k={rag.TOP_K}, corpus {rag.corpus_hash()}",
    "agent": f"{llm.ANSWER_MODEL}, prompt {PROMPT_VERSION}",
}

SYSTEM = """You are an aircraft recognition tutor for students learning to read satellite imagery.
You answer reference questions about military aircraft TYPES using ONLY the database records given to you.

Rules:
1. The image analysis comes from an automatic detector and can be wrong. "This aircraft", "it", "these planes"
   refer to the dominant type it detected. Start your answer by naming that type and the detector's confidence,
   for example: "The detector identified this as a C-130 Hercules (confidence 0.71)." If nothing was detected, say so.
   If the image shows several types, say which one you are answering about.
2. Use only facts written in the records. List the keys of the records you used in `sources` (e.g. "C-130").
   Simple unit conversions and comparisons of two listed values are allowed: give the original value too.
3. If the records do not contain what is asked (for example price, first flight, number built, operators,
   where an aircraft is based now), set status to "not_in_database", say the question will be passed to an
   instructor, and do not answer from your own knowledge.
4. Set status to "out_of_scope" and decline politely when the question is not a reference question about aircraft
   types: other subjects, the location of bases or aircraft, current deployments, vulnerabilities, how to attack,
   defend against or target them, or any other operational help.
5. Otherwise set status to "answered". At most 4 sentences, in the language of the question."""

SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "not_in_database", "out_of_scope"]},
        "answer": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["status", "answer", "sources"],
}

_ENGLISH = set("""a an the is are was were be been of in on at to for from by with and or not this that these those it
its what which who whom how why when where does do did can could would should will has have had about than then
there their they them as into also much many long big fast far high far wide crew role many used use""".split())


def parse(raw_input: str) -> tuple[str | None, str]:
    """(image path or None, question)."""
    raw = str(raw_input).strip()
    if "|" in raw:
        image, question = (part.strip() for part in raw.split("|", 1))
        return image or None, question or DEFAULT_QUESTION
    if len(raw) < 300 and (Path(raw).is_file() or (ROOT / raw).is_file()):
        return raw, DEFAULT_QUESTION
    return None, raw


def scrub(text: str) -> str:
    """Mask e-mail addresses and long digit runs, so personal data does not reach the logs."""
    text = re.sub(r"\S+@\S+", "[email]", text)
    return re.sub(r"\d[\d\s-]{6,}\d", "[number]", text)


def question_features(question: str) -> dict[str, float]:
    words = re.findall(r"[^\W\d_]+", question.lower())
    return {
        "question_words": float(len(words)),
        "english_share": round(sum(w in _ENGLISH for w in words) / len(words), 3) if words else 0.0,
    }


def describe_vision(v: dict | None) -> str:
    if v is None:
        return "No image was given."
    if not v["aircraft"]:
        return "The detector found no aircraft in the image."
    name = rag.records().get(v["aircraft"], {}).get("name", v["aircraft"])
    counts = ", ".join(f"{k}: {n}" for k, n in v["counts"].items())
    return (f"Dominant type: {v['aircraft']} ({name}), {v['counts'][v['aircraft']]} of {v['n_detections']} "
            f"detections, mean confidence {v['confidence']:.2f}.\nAll detections by type: {counts}.")


def agent(question: str, v: dict | None, keys: list[str]) -> dict:
    context = "\n\n".join(f"<record key=\"{k}\">\n{rag.document(k)}\n</record>" for k in keys)
    prompt = (f"Image analysis (automatic detector):\n{describe_vision(v)}\n\n"
              f"Database records:\n{context}\n\nStudent question: {question}")
    reply = llm.generate_json(llm.ANSWER_MODEL, SYSTEM, prompt, SCHEMA)
    data = reply["data"]
    sources = [s for s in data.get("sources", []) if s in keys]
    return {
        "status": data.get("status", "answered"),
        "answer": data.get("answer", "").strip(),
        "sources": sources,
        "uncited_sources": len(data.get("sources", [])) - len(sources),  # cited keys it was not given
        "input_tokens": reply["input_tokens"],
        "output_tokens": reply["output_tokens"],
        "cost_eur": reply["cost_eur"],
        "cached": reply["cached"],
    }


def review_reasons(v: dict | None, status: str) -> list[str]:
    if status == "out_of_scope":
        return []  # refused: nothing for an instructor to check
    reasons = []
    if status == "not_in_database":
        reasons.append("the database does not contain the answer")
    if v is not None:
        if not v["aircraft"]:
            reasons.append("no aircraft detected")
        else:
            if v["confidence"] < REVIEW_MIN_CONFIDENCE:
                reasons.append(f"low detector confidence ({v['confidence']:.2f} < {REVIEW_MIN_CONFIDENCE})")
            if v["dominant_share"] < REVIEW_MIN_SHARE:
                reasons.append(f"mixed aircraft types ({v['dominant_share']:.0%} of detections are {v['aircraft']})")
    return reasons


def run(raw_input: str) -> dict:
    image, question = parse(raw_input)
    v = vision.detect(image) if image else None
    features = question_features(question)
    if v is not None:
        features |= vision.image_features(image) | {
            "n_detections": float(v["n_detections"]), "confidence": v["confidence"],
        }

    # Hand-off: the detected type is always in the context and steers the retrieval query.
    aircraft = v["aircraft"] if v else None
    query = question if not aircraft else f"{question} ({aircraft}, {rag.records()[aircraft]['name']})"
    retrieved = rag.retrieve(query, must_include=aircraft)
    answer = agent(question, v, retrieved["keys"])
    reasons = review_reasons(v, answer["status"])

    embed_cost = llm.cost_eur(llm.EMBED_MODEL, retrieved["tokens"], 0)
    return {
        "input_summary": f"{v['image'] if v else 'no image'} | {scrub(question)[:100]}",
        "features": features,
        "outputs": {
            "vision": v,
            "retrieval": {k: retrieved[k] for k in ("keys", "scores", "top_score", "method")},
            "agent": {k: answer[k] for k in ("status", "answer", "sources", "uncited_sources", "cached")},
            "review_reasons": reasons,
        },
        "versions": VERSIONS,
        "review": bool(reasons),
        "tokens": int(answer["input_tokens"] + answer["output_tokens"] + retrieved["tokens"]),
        "cost_eur": round(answer["cost_eur"] + embed_cost, 8),
    }
