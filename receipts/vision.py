"""
Vision extractor (COMP-4): receipt photo → structured fields with a confidence for each.

    q = quality.check(path)
    v = vision.extract(q)
    v.fields.total, v.fields.confidence.total     # 23.5, 0.98   (v.fields is None on error)
    v.summary()                                   # outputs["vision"] in the log record

The response schema (design §7.1) is the Pydantic model below. Gemini is asked for it with
`response_schema`, and the answer is validated with the same model; an answer that doesn't
validate is a failed attempt, retried once by llm.call(). After that, `v.error` is set and the
guardrails send the receipt to review (TOOL_ERROR, REQ-3.4).

Two fields beyond the original §7.1, agreed 2026-11-28, because the agent never sees the image:
`document_type` (to spot pre-bills: NOT_AN_INVOICE) and `diners` (group meals under €100:
CLIENT_MEAL_SUSPECTED).

Cache key: the hash of the uploaded file + model + prompt version and text + schema + the size
and quality of the copy sent. Line endings are normalised first, so a Windows checkout (CRLF)
and a Mac one (LF) share the committed cache.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from receipts import llm, quality

PROMPT_VERSION = "vision_v2"  # v1 → v2 in task 2.4: diners, pre-bill signs, legal names (docs/tasks.md)
PROMPT_FILE = Path(__file__).resolve().parent.parent / "prompts" / f"{PROMPT_VERSION}.txt"
MODEL = llm.MODEL

Category = Literal[
    "meals", "supermarket", "fuel", "parking_tolls", "taxi_transport",
    "hotel", "train_flight", "personal", "unknown",
]
DocumentType = Literal["invoice", "pre_bill", "card_slip", "other"]

Probability = Field(ge=0.0, le=1.0)


class Confidence(BaseModel):
    is_receipt: float = Probability
    document_type: float = Probability
    merchant: float = Probability
    city: float = Probability
    category: float = Probability
    date: float = Probability
    time: float = Probability
    total: float = Probability
    currency: float = Probability
    vat: float = Probability
    diners: float = Probability


class VisionFields(BaseModel):
    """Design §7.1, plus document_type and diners. Every key is required; null = not on the document."""

    is_receipt: bool
    document_type: DocumentType
    merchant: str | None = Field(description="Trading name printed at the top")
    city: str | None = Field(description="Town or city of the merchant's address")
    category: Category
    date: str | None = Field(description="Purchase date, YYYY-MM-DD")
    time: str | None = Field(description="Purchase time, HH:MM, 24-hour")
    total: float | None = Field(description="Final total paid, without any tip")
    currency: str | None = Field(description="ISO 4217 code, e.g. EUR")
    vat: float | None = Field(description="Total VAT amount")
    diners: int | None = Field(description="Number of people the meal was for")
    confidence: Confidence

    @model_validator(mode="after")
    def tidy(self) -> "VisionFields":
        """Badly formatted values become null with confidence 0, rather than failing the whole answer."""
        self.merchant = _scrub(self.merchant)
        self.city = _scrub(self.city)
        if self.date is not None and not _is_date(self.date):
            self.date, self.confidence.date = None, 0.0
        if self.time is not None:
            self.time = _normalise_time(self.time)
            if self.time is None:
                self.confidence.time = 0.0
        if self.currency is not None:
            self.currency = self.currency.strip().upper().replace("€", "EUR")
            if not re.fullmatch(r"[A-Z]{3}", self.currency):
                self.currency, self.confidence.currency = None, 0.0
        if self.total is not None and self.total < 0:
            self.total, self.confidence.total = None, 0.0
        if self.vat is not None and self.vat < 0:
            self.vat, self.confidence.vat = None, 0.0
        if self.diners is not None and self.diners < 1:
            self.diners, self.confidence.diners = None, 0.0
        return self

    def min_confidence(self) -> float:
        """The lowest confidence over the values the decision uses (a drift feature).

        Null fields are left out: their confidence means "how sure it is missing", and the
        pipeline's n_missing feature already counts them.
        """
        names = ("is_receipt", "document_type", "category", "date", "total", "currency")
        return min(getattr(self.confidence, n) for n in names if getattr(self, n) is not None)


@dataclass
class Vision:
    fields: VisionFields | None
    usage: dict = field(default_factory=lambda: {"in": 0, "out": 0, "eur": 0.0})
    seconds: float = 0.0
    cache_hit: bool = False
    error: str | None = None

    def summary(self) -> dict:
        """What goes into outputs["vision"]: fields and confidences, cost, no image and no OCR text."""
        fields = self.fields.model_dump(exclude={"confidence"}) if self.fields else None
        confidence = self.fields.confidence.model_dump() if self.fields else None
        return {
            "fields": fields,
            "confidence": confidence,
            "tokens": self.usage["in"] + self.usage["out"],
            "tokens_in": self.usage["in"],
            "tokens_out": self.usage["out"],
            "eur": self.usage["eur"],
            "s": round(self.seconds, 3),
            "cache_hit": self.cache_hit,
            "live": self.usage.get("live"),
            "error": self.error,
        }


def extract(q: quality.Quality) -> Vision:
    """Send the quality gate's ≤1,600 px copy to Gemini and validate the answer."""
    if not q.jpeg:
        return Vision(fields=None, error="no image to read (the file is not an image)")
    from google.genai import types

    prompt = prompt_text()
    config = types.GenerateContentConfig(
        system_instruction=prompt,
        response_mime_type="application/json",
        response_schema=VisionFields,
        temperature=0.0,
    )
    contents = [types.Part.from_bytes(data=q.jpeg, mime_type="image/jpeg"), "Read this document."]
    try:
        response, usage, seconds, hit = llm.call(
            MODEL, contents, config, cache_key=cache_key(q.source_sha256, prompt),
            component="vision", check=parse,
        )
    except llm.LLMError as error:
        return Vision(fields=None, usage=error.usage, seconds=error.seconds, error=str(error))
    return Vision(fields=parse(response), usage=usage, seconds=seconds, cache_hit=hit)


def parse(response) -> VisionFields:
    """Validate Gemini's answer. Raises (pydantic.ValidationError or ValueError) if it is invalid."""
    text = getattr(response, "text", None)
    if not text:
        raise ValueError("empty response")
    return VisionFields.model_validate_json(text)


def prompt_text() -> str:
    return PROMPT_FILE.read_text(encoding="utf-8").replace("\r\n", "\n").strip()


def cache_key(source_sha256: str, prompt: str) -> str:
    schema = json.dumps(VisionFields.model_json_schema(), sort_keys=True)
    return llm.make_key(
        source_sha256, PROMPT_VERSION, prompt, schema, quality.MODEL_SIDE, quality.JPEG_QUALITY
    )


def prompt_sha() -> str:
    """Short hash of the prompt text, for `versions` in the log record."""
    return hashlib.sha256(prompt_text().encode("utf-8")).hexdigest()[:8]


# --- tidying ---------------------------------------------------------------------------

_CARD = re.compile(r"(?:\d[ -]?){12,19}|[*xX]{4,}[ -]?\d{2,4}")  # full or masked card numbers
_PERSONAL_ID = re.compile(r"\b[XYZxyz]?\d{7,8}[ -]?[A-Za-z]\b")  # DNI / NIE


def _scrub(text: str | None) -> str | None:
    """Strip anything that looks like a card number or a DNI/NIE (REQ-4), and blank values."""
    if text is None:
        return None
    text = _PERSONAL_ID.sub("", _CARD.sub("", text))
    text = re.sub(r"\s{2,}", " ", text).strip(" ,.-")
    return text or None


def _is_date(value: str) -> bool:
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def _normalise_time(value: str) -> str | None:
    match = re.fullmatch(r"\s*(\d{1,2})[:.h](\d{2})(?::\d{2})?\s*", value)
    if not match:
        return None
    hours, minutes = int(match.group(1)), int(match.group(2))
    if hours > 23 or minutes > 59:
        return None
    return f"{hours:02d}:{minutes:02d}"
