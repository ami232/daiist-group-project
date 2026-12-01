"""
Policy data and tools (COMP-7): the trip register, the expense policy and the paid ledger
(data/*.csv), the agent's three tools, and the cap lookup the guardrails use.

The agent (COMP-5) and the guardrails (COMP-6) read the same data through this module,
so a hard rule and the agent's view can never disagree about a trip or a cap.

    policy.get_trip("T-101")                       # agent tool
    policy.get_policy("meals")                     # agent tool
    policy.check_duplicate("Galp", "2026-10-09", 52.16)   # agent tool
    policy.run_tool("get_trip", {"trip_id": "T-101"})     # what the agent loop calls
    policy.cap("meals", policy.trip("T-101"))      # 53.34: the guardrails' cap

Tool results are plain JSON-ready dicts. A bad argument gives {"error": ...} rather than an
exception, so the agent can read what went wrong.

The trip register's employee IDs are pseudonymous (REQ-4.5) and never leave this module:
the agent doesn't need them.
"""

import csv
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

POLICY_VERSION = "policy-v1"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Rules for every receipt (design §8). The guardrails use these same constants.
AUTO_LIMIT_EUR = 150.0  # above this → review (OVER_AUTO_LIMIT)
ODD_HOURS = (0, 6)  # 00:00–05:59 → review (ODD_HOUR)
DATE_TOLERANCE_DAYS = 1  # ±1 day of the trip → review; further → rejected
BASE_CURRENCY = "EUR"
MONEY_TOLERANCE = 0.005  # two totals are the same if they differ by less than half a cent

_LEGAL_SUFFIXES = {"sl", "slu", "sa", "sau", "sll", "scp", "cb"}


@dataclass(frozen=True)
class Trip:
    trip_id: str
    employee_id: str
    origin: str
    destination: str
    start_date: date
    end_date: date
    overnight: bool
    transport: str  # company_car / train / plane

    @property
    def days(self) -> int:
        return (self.end_date - self.start_date).days + 1


@dataclass(frozen=True)
class Rule:
    category: str
    allowed: bool
    cap_day_trip: float | None
    cap_overnight: float | None
    review_above: float | None  # 0 = always review (category "unknown")
    needs_car: bool


@dataclass(frozen=True)
class PaidReceipt:
    merchant: str
    date: date
    total: float
    trip_id: str
    paid_on: date


# --- loading ---------------------------------------------------------------------------

def _rows(name: str) -> list[dict]:
    with (DATA_DIR / name).open(newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if any((v or "").strip() for v in r.values())]


def _number(value: str) -> float | None:
    value = (value or "").strip()
    return float(value) if value else None


def _bool(value: str) -> bool:
    return (value or "").strip().lower() in {"true", "1", "yes"}


@lru_cache(maxsize=1)
def _data() -> tuple[dict[str, Trip], dict[str, Rule], tuple[PaidReceipt, ...]]:
    trips = {
        r["trip_id"].strip().upper(): Trip(
            trip_id=r["trip_id"].strip().upper(),
            employee_id=r["employee_id"].strip(),
            origin=r["origin"].strip(),
            destination=r["destination"].strip(),
            start_date=date.fromisoformat(r["start_date"].strip()),
            end_date=date.fromisoformat(r["end_date"].strip()),
            overnight=_bool(r["overnight"]),
            transport=r["transport"].strip(),
        )
        for r in _rows("trips.csv")
    }
    rules = {
        r["category"].strip(): Rule(
            category=r["category"].strip(),
            allowed=_bool(r["allowed"]),
            cap_day_trip=_number(r["daily_cap_day_trip"]),
            cap_overnight=_number(r["daily_cap_overnight"]),
            review_above=_number(r["review_above"]),
            needs_car=_bool(r["needs_car"]),
        )
        for r in _rows("policy.csv")
    }
    ledger = tuple(
        PaidReceipt(
            merchant=r["merchant"].strip(),
            date=date.fromisoformat(r["date"].strip()),
            total=float(r["total"]),
            trip_id=r["trip_id"].strip().upper(),
            paid_on=date.fromisoformat(r["paid_on"].strip()),
        )
        for r in _rows("paid_receipts.csv")
    )
    return trips, rules, ledger


def reload() -> None:
    """Forget the loaded CSVs (after editing them, or in tests)."""
    _data.cache_clear()


# --- lookups for code (guardrails, pipeline) ------------------------------------------

def trip(trip_id: str | None) -> Trip | None:
    if not trip_id:
        return None
    return _data()[0].get(trip_id.strip().upper())


def rule(category: str | None) -> Rule | None:
    if not category:
        return None
    return _data()[1].get(category.strip())


def categories() -> list[str]:
    return list(_data()[1])


def trip_ids() -> list[str]:
    """For the App tab's trip dropdown."""
    return list(_data()[0])


def cap(category: str | None, t: Trip | None) -> float | None:
    """The most this category pays for one receipt on this trip; None = no cap."""
    r = rule(category)
    if r is None:
        return None
    if t is None:  # no trip: the stricter cap
        caps = [c for c in (r.cap_day_trip, r.cap_overnight) if c is not None]
        return min(caps) if caps else None
    return r.cap_overnight if t.overnight else r.cap_day_trip


def find_duplicates(merchant: str | None, day: date, total: float) -> tuple[list[PaidReceipt], list[PaidReceipt]]:
    """(exact, near): exact = same merchant, date and total; near = same merchant, other date or total.

    With no merchant, receipts with the same date and total are returned as near matches only.
    """
    exact, near = [], []
    for paid in _data()[2]:
        same_money = abs(paid.total - total) < MONEY_TOLERANCE
        if merchant and same_merchant(merchant, paid.merchant):
            (exact if paid.date == day and same_money else near).append(paid)
        elif not merchant and paid.date == day and same_money:
            near.append(paid)
    return exact, near


def normalise_merchant(name: str) -> str:
    """'GOIKO' / 'Goiko', 'Mediterranea S.L.' / 'mediterranea', 'Óptica' / 'optica'."""
    text = unicodedata.normalize("NFKD", name)
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold().replace(".", "")
    tokens = re.sub(r"[^a-z0-9]+", " ", text).split()
    while tokens and tokens[-1] in _LEGAL_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def same_merchant(a: str, b: str) -> bool:
    """Same name once normalised, or one name's words all inside the other's ("Galp" / "Galp Energia")."""
    ta, tb = normalise_merchant(a).split(), normalise_merchant(b).split()
    if not ta or not tb:
        return False
    return ta == tb or set(ta) <= set(tb) or set(tb) <= set(ta)


# --- the agent's tools (REQ-5.2) -------------------------------------------------------

def get_trip(trip_id: str) -> dict:
    """The trip the receipt was submitted for: destination, dates, overnight stay and transport."""
    t = trip(str(trip_id))
    if t is None:
        return {"found": False, "trip_id": str(trip_id), "error": "no trip with this ID in the register"}
    return {
        "found": True,
        "trip_id": t.trip_id,
        "origin": t.origin,
        "destination": t.destination,
        "start_date": t.start_date.isoformat(),
        "end_date": t.end_date.isoformat(),
        "days": t.days,
        "overnight": t.overnight,
        "transport": t.transport,
    }


def get_policy(category: str) -> dict:
    """The expense policy for one category: allowed or not, caps, review threshold, car needed."""
    r = rule(str(category))
    if r is None:
        return {"found": False, "category": str(category), "error": f"unknown category; known: {categories()}"}
    return {
        "found": True,
        "category": r.category,
        "allowed": r.allowed,
        "cap_per_receipt_day_trip_eur": r.cap_day_trip,
        "cap_per_receipt_overnight_eur": r.cap_overnight,
        "review_above_eur": r.review_above,
        "always_review": r.review_above == 0,
        "only_with_company_car": r.needs_car,
        "rules_for_every_receipt": {
            "review_above_eur": AUTO_LIMIT_EUR,
            "review_hours": "00:00-05:59",
            "date_inside_trip": "ok; 1 day before or after: review; further: rejected",
            "currency": f"{BASE_CURRENCY} only; any other: review",
            "tips": "never paid; the total is the amount before the tip",
        },
    }


def check_duplicate(merchant: str, date: str, total: float) -> dict:
    """Whether this receipt (merchant, date YYYY-MM-DD, total in €) is already in the paid ledger."""
    try:
        day = _parse_date(date)
        amount = float(total)
    except (TypeError, ValueError):
        return {"error": "date must be YYYY-MM-DD and total a number"}
    exact, near = find_duplicates(merchant or None, day, amount)
    return {
        "duplicate": bool(exact),
        "matches": [_paid(p) for p in exact],
        "same_merchant_other_date_or_total": [_paid(p) for p in near],
        "note": "only an exact match of merchant, date and total is a duplicate",
    }


TOOLS = {"get_trip": get_trip, "get_policy": get_policy, "check_duplicate": check_duplicate}


def run_tool(name: str, args: dict | None) -> dict:
    """Run one tool call from the agent. Never raises: problems come back as {"error": ...}."""
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"unknown tool {name!r}; tools: {list(TOOLS)}"}
    try:
        return tool(**(args or {}))
    except TypeError as error:  # missing or unexpected arguments
        return {"error": f"bad arguments for {name}: {error}"}


def _parse_date(value: str) -> date:
    return date.fromisoformat(str(value).strip())


def _paid(p: PaidReceipt) -> dict:
    return {"merchant": p.merchant, "date": p.date.isoformat(), "total": p.total, "trip_id": p.trip_id}
