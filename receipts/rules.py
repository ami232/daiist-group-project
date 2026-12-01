"""
Guardrails (COMP-6): the hard rules of the expense policy, enforced in code, and the final
decision (design §7.3, §7.4, §8; REQ-6). An LLM can never pay more than the policy allows:
the amount is min(total, cap), computed here, and the agent can't reject on its own.

    d = rules.apply(vision_fields, quality_failed=[], trip_id="T-101", agent=agent_dict)
    d.decision, d.amount_eur, d.reason_codes   # "to_pay", 26.67, ["OVER_CAP"]
    d.summary()                                # outputs["guardrails"] in the log record

Inputs:
- fields:         vision.VisionFields, or None if the vision step failed (→ TOOL_ERROR)
- quality_failed: names of the failed image statistics ([] = passed) (→ LOW_IMAGE_QUALITY)
- trip_id:        from the filename, or None (→ NO_TRIP)
- agent:          {"recommendation", "reason_codes", ...}, None or with "error" (→ TOOL_ERROR)

Precedence (§7.3):
1. a hard `rejected` rule whose fields all have confidence ≥ CONFIDENCE_T → rejected
2. a hard `rejected` rule resting on a less confident field → pending_review (LOW_CONFIDENCE)
3. any hard `review` rule, an agent review code, or an agent failure → pending_review
4. the agent recommends `rejected` → pending_review (AGENT_REQUESTED_REVIEW)
5. the agent recommends `pending_review` → pending_review; if no other code explains the review
   (e.g. strict's only code was OVER_CAP, which the code owns and drops), AGENT_REQUESTED_REVIEW,
   so the reviewer never sees "Pending review" with "OK"
6. else to_pay, amount = min(total, cap) (+ OVER_CAP)

Every rule that fired is listed in reason_codes (REQ-6.5). Codes that belong to the code
(DUPLICATE, DATE_OUTSIDE_TRIP...) are recomputed here; if the agent writes them, they are
ignored and recorded in `ignored_agent_codes`.
"""

from dataclasses import dataclass, field
from datetime import date

from receipts import policy

RULES_VERSION = "rules-v2"  # v2 (task 7.4): an agent-only review is named AGENT_REQUESTED_REVIEW

# Set in task 5.1 from the vision calibration (REQ-13.2, eval/vision_calibration.csv), agreed
# with the team: the [0.90, 0.95) band has 18 values, all right, and below 0.9 there are only
# 3 values, too few to trust. On the 43 labelled receipts, T = 0.9 sends 2 to review. The 3
# wrong values (photocopies r07a, r10a) were all read at 0.95: catching them needs T = 0.96,
# which sends 33 of 43 receipts to review, so they are documented in REPORT.md instead.
CONFIDENCE_T = 0.9

# The fields the hard rules and the amount rely on. city and document_type are the agent's
# to judge; merchant only matters for DUPLICATE, which lists it in its own fields.
DECISION_FIELDS = ("is_receipt", "category", "date", "total", "currency")
REQUIRED_FIELDS = ("date", "total", "currency")

REJECTED, REVIEW, CAP = "rejected", "review", "cap"
TO_PAY, PENDING, REJECT = "to_pay", "pending_review", "rejected"

# Codes the agent owns (§7.4), and which of them send a receipt to review whatever the
# agent's recommendation says.
AGENT_CODES = {"OK", "CITY_MISMATCH", "CLIENT_MEAL_SUSPECTED", "NOT_AN_INVOICE", "NOT_A_MEAL"}
AGENT_REVIEW_CODES = {"CLIENT_MEAL_SUSPECTED", "NOT_AN_INVOICE", "NOT_A_MEAL"}
RECOMMENDATIONS = {TO_PAY, PENDING, REJECT}


@dataclass(frozen=True)
class Hit:
    code: str
    outcome: str  # rejected / review / cap
    fields: tuple[str, ...] = ()  # the vision fields the rule relies on
    detail: str = ""

    def as_dict(self) -> dict:
        return {"code": self.code, "outcome": self.outcome, "fields": list(self.fields), "detail": self.detail}


@dataclass
class Decision:
    decision: str  # to_pay / pending_review / rejected
    amount_eur: float  # paid now: min(total, cap) if to_pay, else 0
    reason_codes: list[str]
    hits: list[Hit] = field(default_factory=list)
    proposed_eur: float | None = None  # what would be paid, for the reviewer
    ignored_agent_codes: list[str] = field(default_factory=list)

    @property
    def review(self) -> bool:
        return self.decision == PENDING

    def summary(self) -> dict:
        """outputs["guardrails"] in the log record (§7.5)."""
        return {
            "decision": self.decision,
            "amount_eur": self.amount_eur,
            "proposed_eur": self.proposed_eur,
            "reason_codes": self.reason_codes,
            "hits": [h.as_dict() for h in self.hits],
            "ignored_agent_codes": self.ignored_agent_codes,
            "confidence_threshold": CONFIDENCE_T,
            "version": RULES_VERSION,
        }


def apply(fields, quality_failed: list[str] | None, trip_id: str | None, agent: dict | None) -> Decision:
    """The final decision for one receipt."""
    trip = policy.trip(trip_id)
    hits = hard_rules(fields, quality_failed or [], trip_id, trip)

    # The agent's part: its failure, its review codes, its recommendation.
    agent_codes, ignored = [], []
    recommendation = None
    if agent is None or agent.get("error") or agent.get("recommendation") not in RECOMMENDATIONS:
        detail = (agent or {}).get("error") or "the agent gave no valid recommendation"
        hits.append(Hit("TOOL_ERROR", REVIEW, (), f"agent: {detail}"))
    else:
        recommendation = agent["recommendation"]
        for code in agent.get("reason_codes") or []:
            (agent_codes if code in AGENT_CODES else ignored).append(code)

    # 1-2. Hard rejections, unless they rest on a field read with low confidence.
    rejected = [h for h in hits if h.outcome == REJECTED]
    confident = [h for h in rejected if _confident(fields, h.fields)]
    codes = [h.code for h in hits]
    if confident:
        return _decision(REJECT, codes, agent_codes, hits, ignored, fields, trip)
    review = bool(rejected) or any(h.outcome == REVIEW for h in hits)
    if rejected:
        codes.append("LOW_CONFIDENCE")

    # 3-5. Review rules, and the agent.
    if any(c in AGENT_REVIEW_CODES for c in agent_codes):
        review = True
    if recommendation == REJECT:
        codes.append("AGENT_REQUESTED_REVIEW")
        review = True
    if recommendation == PENDING:
        if not codes and not [c for c in agent_codes if c != "OK"]:
            codes.append("AGENT_REQUESTED_REVIEW")  # nothing else says why
        review = True
    if review:
        return _decision(PENDING, codes, agent_codes, hits, ignored, fields, trip)

    # 6. Pay, up to the cap.
    return _decision(TO_PAY, codes, agent_codes, hits, ignored, fields, trip)


def hard_rules(fields, quality_failed: list[str], trip_id: str | None, trip) -> list[Hit]:
    """Every hard rule that fires, in §7.4 order. Pure: same inputs, same hits."""
    hits: list[Hit] = []
    if trip is None:
        hits.append(Hit("NO_TRIP", REVIEW, (), f"trip {trip_id!r} is not in the register"))
    if quality_failed:
        hits.append(Hit("LOW_IMAGE_QUALITY", REVIEW, (), "failed: " + ", ".join(quality_failed)))
    if fields is None:
        hits.append(Hit("TOOL_ERROR", REVIEW, (), "vision: no fields"))
        return hits

    if not fields.is_receipt:  # nothing else applies to a menu or a fine
        hits.append(Hit("NOT_A_RECEIPT", REJECTED, ("is_receipt",), "not a purchase receipt"))
        return hits

    rule = policy.rule(fields.category)
    day = date.fromisoformat(fields.date) if fields.date else None
    total = fields.total

    # Rejections
    if rule is not None and not rule.allowed:
        if fields.category == "personal":
            hits.append(Hit("CATEGORY_NOT_ALLOWED", REJECTED, ("category",), "personal expense"))
        else:
            hits.append(Hit("CATEGORY_OUT_OF_SCOPE", REJECTED, ("category",), f"{fields.category} is booked centrally"))
    if trip is not None and day is not None:
        gap = _days_outside(day, trip)
        if gap > policy.DATE_TOLERANCE_DAYS:
            hits.append(Hit("DATE_OUTSIDE_TRIP", REJECTED, ("date",), f"{gap} days outside {trip.trip_id}"))
        elif gap > 0:
            hits.append(Hit("DATE_NEAR_TRIP_EDGE", REVIEW, ("date",), f"{gap} day outside {trip.trip_id}"))
    if fields.merchant and day is not None and total is not None:
        exact, _ = policy.find_duplicates(fields.merchant, day, total)
        if exact:
            paid = exact[0]
            hits.append(Hit("DUPLICATE", REJECTED, ("merchant", "date", "total"),
                            f"already paid on {paid.paid_on.isoformat()} ({paid.trip_id})"))

    # Reviews
    missing = [f for f in REQUIRED_FIELDS if getattr(fields, f) is None]
    if missing:
        hits.append(Hit("MISSING_FIELD", REVIEW, (), "missing: " + ", ".join(missing)))
    hits.extend(_low_confidence(fields, DECISION_FIELDS))
    if fields.currency is not None and fields.currency != policy.BASE_CURRENCY:
        hits.append(Hit("NOT_EUR", REVIEW, ("currency",), fields.currency))
    if fields.time is not None and policy.ODD_HOURS[0] <= int(fields.time[:2]) < policy.ODD_HOURS[1]:
        hits.append(Hit("ODD_HOUR", REVIEW, ("time",), fields.time))
    if total is not None and total > policy.AUTO_LIMIT_EUR:
        hits.append(Hit("OVER_AUTO_LIMIT", REVIEW, ("total",), f"€{total:.2f} > €{policy.AUTO_LIMIT_EUR:.0f}"))
    if rule is not None and rule.review_above is not None:
        if rule.review_above == 0:
            hits.append(Hit("OVER_CATEGORY_THRESHOLD", REVIEW, ("category",), f"{fields.category}: always reviewed"))
        elif total is not None and total > rule.review_above:
            hits.append(Hit("OVER_CATEGORY_THRESHOLD", REVIEW, ("total", "category"),
                            f"{fields.category} €{total:.2f} > €{rule.review_above:.0f}"))
    if rule is not None and rule.needs_car and trip is not None and trip.transport != "company_car":
        hits.append(Hit("TRANSPORT_MISMATCH", REVIEW, ("category",), f"{fields.category} on a trip by {trip.transport}"))
    return hits


def _low_confidence(fields, names) -> list[Hit]:
    low = [n for n in names if getattr(fields, n) is not None and getattr(fields.confidence, n) < CONFIDENCE_T]
    return [Hit("LOW_CONFIDENCE", REVIEW, tuple(low), "below T: " + ", ".join(low))] if low else []


def _confident(fields, names: tuple[str, ...]) -> bool:
    return fields is not None and all(getattr(fields.confidence, n) >= CONFIDENCE_T for n in names)


def _days_outside(day: date, trip) -> int:
    if day < trip.start_date:
        return (trip.start_date - day).days
    if day > trip.end_date:
        return (day - trip.end_date).days
    return 0


def _decision(outcome, codes, agent_codes, hits, ignored, fields, trip) -> Decision:
    proposed = None
    capped = False
    if fields is not None and fields.total is not None:
        limit = policy.cap(fields.category, trip)
        proposed = round(fields.total if limit is None else min(fields.total, limit), 2)
        capped = limit is not None and fields.total > limit + policy.MONEY_TOLERANCE
    reason_codes = list(codes) + [c for c in agent_codes if c != "OK"]
    if outcome == TO_PAY and capped:
        reason_codes.append("OVER_CAP")
        hits = hits + [Hit("OVER_CAP", CAP, ("total", "category"), f"€{fields.total:.2f} capped at €{proposed:.2f}")]
    reason_codes = list(dict.fromkeys(reason_codes)) or ["OK"]
    amount = proposed if outcome == TO_PAY else 0.0
    return Decision(outcome, amount, reason_codes, hits, proposed, ignored)
