"""
Text features for component A. The SAME functions run at training (train.py)
and in the app (pipeline.py), so the model always sees the same kind of input.
"""

import math
import re

# Columns of the dataset that we glue together into one "pasted ad" text.
TEXT_COLUMNS = ["title", "company_profile", "description", "requirements", "benefits"]

# Simple keyword lists (lowercase regex). Each one is a possible red flag.
PATTERNS = {
    "salary_mentioned": r"salary|\$|€|£|per hour|per week|/hr|\d+k\b",
    "money_upfront": r"\bfee\b|fees|deposit|pay for (your|the)|purchase|western union|money order|wire transfer|cheque|check deposit",
    "personal_contact": r"whatsapp|telegram|signal app|gmail|yahoo|hotmail|text me|skype|kik",
    "no_experience": r"no (prior )?experience|experience (is )?not (required|needed|necessary)|anyone can",
    "work_from_home": r"work from home|work at home|home[- ]based|from home|remote",
    "urgency": r"urgent|immediate(ly)?|asap|start today|limited (spots|places)|hurry|right away",
    "easy_money": r"earn up to|easy money|weekly pay|daily pay|guaranteed|unlimited (income|earning)|extra cash|per day",
    "asks_personal_data": r"bank account|social security|\bssn\b|passport|credit card|id card|date of birth",
    "company_info": r"founded|our mission|about us|our team|our clients|headquarter|we are a|established in",
    "requirements_listed": r"requirements|qualifications|degree|years of experience|skills",
    "benefits_listed": r"benefits|health insurance|401k|pension|paid time off|vacation|holiday",
}

# Plain-English name of each feature when it pushes the probability UP:
# (name if the value is HIGH/present, name if it is LOW/missing).
RED_FLAG_NAMES = {
    "salary_mentioned": ("Talks about pay", "No pay information"),
    "money_upfront": ("Asks for money or a fee up front", "-"),
    "personal_contact": ("Contact via WhatsApp/Telegram/personal email", "-"),
    "no_experience": ("'No experience needed'", "Asks for experience"),
    "work_from_home": ("Work from home / remote", "On-site job"),
    "urgency": ("Pressure to act fast", "-"),
    "easy_money": ("Promises easy or guaranteed money", "-"),
    "asks_personal_data": ("Asks for bank or ID details", "-"),
    "company_info": ("Generic company text", "Little information about the company"),
    "requirements_listed": ("Vague requirements", "No clear requirements"),
    "benefits_listed": ("Benefits sound too good", "No benefits listed"),
    "log_words": ("Very long ad", "Very short ad"),
    "share_uppercase": ("Lots of CAPITAL LETTERS", "-"),
    "n_exclamations": ("Many exclamation marks", "-"),
}

# Strip personal data: emails, phone numbers and URLs (also the dataset's #EMAIL_..# tokens).
_EMAIL = re.compile(r"[\w.+-]+@([\w-]+\.[\w.]+)")  # keep only the domain (e.g. gmail.com is a red flag)
_EMAIL_TOKEN = re.compile(r"#EMAIL_\w+#")  # the dataset's own masked emails
_URL = re.compile(r"https?://\S+|www\.\S+|#URL_\w+#")
_PHONE = re.compile(r"\+?\d[\d\s().-]{7,}\d|#PHONE_\w+#")
# Amounts like "50.000", "1,200" or "50.000 - 60.000" look like phone numbers to _PHONE: keep them (salary info).
_AMOUNT = re.compile(r"\d{1,3}(?:[.,]\d{3})+(?:\s*[-–]\s*\d{1,3}(?:[.,]\d{3})+)?")
_HANDLE = re.compile(r"(?<![\w.])@\w[\w.]*")  # @username on Instagram/X etc. (not the @ inside an email)

def _phone(match: re.Match) -> str:
    return match.group(0) if _AMOUNT.fullmatch(match.group(0).strip()) else "[phone]"


def scrub(text: str) -> str:
    """Remove emails, URLs, phone numbers and @handles (used before logging and in eval files).
    Names, ID numbers and dates of birth are NOT detected: the app asks users not to paste their own data."""
    text = _HANDLE.sub("[handle]", str(text))   # first, so it doesn't touch the "@domain" of emails
    text = _EMAIL.sub(r"[email @\1]", text)
    text = _EMAIL_TOKEN.sub("[email]", text)
    text = _URL.sub("[url]", text)
    return _PHONE.sub(_phone, text)


def posting_text(row) -> str:
    """One text per dataset row = what a user would paste (title + company + description...)."""
    parts = [str(row[c]) for c in TEXT_COLUMNS if isinstance(row[c], str) and row[c].strip()]
    return scrub("\n".join(parts))


def text_features(text: str) -> dict[str, float]:
    """Explainable numbers computed from the text only."""
    lower = text.lower()
    words = text.split()
    letters = [c for c in text if c.isalpha()]
    feats = {
        "n_words": float(len(words)),
        "log_words": math.log1p(len(words)),  # length on a log scale (long ads don't dominate)
        "share_uppercase": sum(c.isupper() for c in letters) / len(letters) if letters else 0.0,
        "n_exclamations": float(text.count("!")),
    }
    for name, pattern in PATTERNS.items():
        feats[name] = float(bool(re.search(pattern, lower)))  # 1 if the pattern is present
    return feats


# Features the model uses (n_words is only for monitoring; the model uses log_words).
MODEL_FEATURES = ["log_words", "share_uppercase", "n_exclamations"] + list(PATTERNS)
