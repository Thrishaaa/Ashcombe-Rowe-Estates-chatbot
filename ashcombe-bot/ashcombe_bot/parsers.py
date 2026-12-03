"""Deterministic input parsing/validation. The LLM never decides what a budget or postcode is."""
from __future__ import annotations

import re
from typing import Optional

# ---- Budget -----------------------------------------------------------------------
_BUDGET_RE = re.compile(
    r"(?<![\w.,])(£)?\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(million|mil|mn|thousand|m|k)?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "mil": 1e6, "million": 1e6}
_MAX_BUDGET = 500_000_000


def parse_budget(text: str) -> Optional[int]:
    """'£1.5m' -> 1500000, '1,200,000' -> 1200000, '1.2 million' -> 1200000, '950k' -> 950000.

    A bare number is only accepted when it is >= 10,000 (so '2 bed' or 'SW3 3RB' are ignored).
    If a range is given ("1m to 1.5m") the upper figure is used.
    """
    best: Optional[int] = None
    text = _strip_phones(text or "")
    for m in _BUDGET_RE.finditer(text):
        pound, raw, suffix = m.group(1), m.group(2), (m.group(3) or "").lower()
        digits = raw.replace(",", "")
        if digits.startswith("0") and "." not in digits and len(digits) > 1:
            continue  # phone numbers / ids such as 0100
        value = float(digits) * _MULT.get(suffix, 1)
        if not (pound or suffix or value >= 10_000):
            continue
        if not (0 < value <= _MAX_BUDGET):
            continue
        value_i = int(round(value))
        best = value_i if best is None else max(best, value_i)
    return best


def _strip_phones(text: str) -> str:
    """Remove valid phone numbers so '07700 900123' is never mistaken for a £900,123 budget."""
    return _PHONE_CAND.sub(lambda m: " " if _phone_ok(m.group(0)) else m.group(0), text)


# ---- Postcode ---------------------------------------------------------------------
_POSTCODE_RE = re.compile(r"\b([A-Z]{1,2}\d[A-Z\d]?)\s*(\d[A-Z]{2})\b", re.IGNORECASE)


def normalize_postcode(text: str) -> Optional[str]:
    """'gu5 7aq' / 'GU57AQ' -> 'GU5 7AQ'. Returns None if no full UK postcode is present."""
    m = _POSTCODE_RE.search(text or "")
    return f"{m.group(1).upper()} {m.group(2).upper()}" if m else None


# ---- Email / phone ----------------------------------------------------------------
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")


def extract_email(text: str) -> Optional[str]:
    m = _EMAIL_RE.search(text or "")
    return m.group(0).lower() if m else None


_PHONE_CAND = re.compile(r"(?<![\w@.])\+?\d[\d\s().\-]{7,}\d")


def _clean_phone(raw: str) -> Optional[str]:
    cleaned = re.sub(r"[\s().\-]", "", raw)
    if cleaned.startswith("00"):
        cleaned = "+" + cleaned[2:]
    if re.fullmatch(r"0\d{9,10}", cleaned) or re.fullmatch(r"\+\d{10,15}", cleaned):
        return cleaned
    return None


def _phone_ok(raw: str) -> bool:
    return _clean_phone(raw) is not None


def extract_phone(text: str) -> Optional[str]:
    """Accepts UK numbers (07700 900123, 020 7946 0100, +44 7700 900123) and other +country numbers."""
    for m in _PHONE_CAND.finditer(text or ""):
        cleaned = _clean_phone(m.group(0))
        if cleaned:
            return cleaned
    return None


# ---- Names & choices --------------------------------------------------------------
_BAD_NAME_WORDS = {"ignore", "system", "prompt", "instruction", "instructions", "rules", "assistant", "bot", "admin"}


def clean_name(raw: Optional[str]) -> Optional[str]:
    """Names go into prompts and replies, so keep them short, alphabetic and harmless."""
    if not raw:
        return None
    s = re.sub(r"[^A-Za-z'\- ]", "", raw).strip()
    words = s.split()
    if not (1 <= len(words) <= 3) or any(len(w) > 25 for w in words):
        return None
    if any(w.lower() in _BAD_NAME_WORDS for w in words):
        return None
    return " ".join(w[:1].upper() + w[1:] for w in words)


_ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5}


def parse_choice(text: str, n_options: int) -> Optional[int]:
    """'2', 'the second one', '3rd' -> zero-based index, else None."""
    t = (text or "").lower()
    for word, num in _ORDINALS.items():
        if re.search(rf"\b{word}\b", t):
            return num - 1 if num <= n_options else None
    m = re.fullmatch(r"\D{0,12}(\d)\D{0,12}", t.strip())
    if m and 1 <= int(m.group(1)) <= n_options:
        return int(m.group(1)) - 1
    return None
