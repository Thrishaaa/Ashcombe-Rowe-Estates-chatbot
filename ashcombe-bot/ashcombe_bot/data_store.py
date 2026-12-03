"""Deterministic data access + qualification rules.

Design decision (see README): the CSVs are small, structured and exact-match problems
(postcodes, price thresholds, status flags). They are queried with pandas + rapidfuzz, NOT
embedded - a vector search could return a "similar" postcode and wrongly qualify a lead.
Only faq.csv (free-text Q&A) goes through RAG.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pandas as pd
from rapidfuzz import fuzz

from .config import MAX_MATCHES, MIN_NEW_BUILD_BUDGET
from .parsers import normalize_postcode

Listing = dict  # one row of properties_for_buyers.csv

_STOPWORDS = {
    "the", "a", "an", "at", "in", "about", "is", "it", "its", "called", "named", "property", "please",
    "for", "me", "i", "my", "interested", "looking", "tell", "with", "this", "that", "one", "flat",
}


def norm_text(s: str) -> str:
    s = (s or "").lower().replace("&", " and ")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def canon_postcode(s: str) -> str:
    return normalize_postcode(s) or (s or "").strip().upper()


class PropertyRepository:
    def __init__(self, df: pd.DataFrame):
        df = df.copy()
        df["postcode"] = df["postcode"].map(canon_postcode)
        df["_name_n"] = df["property_name"].map(norm_text)
        df["_addr_n"] = df["address"].map(norm_text)
        df["_hay"] = (df["property_name"] + " " + df["address"] + " " + df["town"]).map(norm_text)
        self.df = df

    @classmethod
    def from_csv(cls, path: Path | str) -> "PropertyRepository":
        return cls(pd.read_csv(path))

    # ---- helpers ----
    @staticmethod
    def _records(df: pd.DataFrame) -> list[Listing]:
        return [{k: v for k, v in r.items() if not k.startswith("_")} for r in df.to_dict("records")]

    # ---- qualification primitives (all deterministic) ----
    def listed_at(self, postcode: str, category: str) -> list[Listing]:
        """Any listing (any status) in this category at this postcode -> used for the M2 check."""
        d = self.df
        return self._records(d[(d.postcode == canon_postcode(postcode)) & (d.listing_category == category)])

    def available_at(self, postcode: str, category: str, max_price: Optional[int] = None) -> list[Listing]:
        """Only status == available (under_offer and sold never count). Cheapest first."""
        d = self.df
        m = (d.postcode == canon_postcode(postcode)) & (d.listing_category == category) & (d.status == "available")
        if max_price is not None:
            m &= d.price_gbp <= max_price
        return self._records(d[m].sort_values(["price_gbp", "property_id"]))

    # ---- lookups by name / address ----
    def by_ids(self, ids: list[str]) -> list[Listing]:
        order = {i: n for n, i in enumerate(ids)}
        d = self.df[self.df.property_id.isin(ids)].copy()
        d["_o"] = d.property_id.map(order)
        return self._records(d.sort_values("_o").drop(columns="_o"))

    def find(self, query: str) -> list[Listing]:
        """Resolve free text ("apt 3 aldermoor place", "141 redington road") to listings."""
        raw = query or ""
        m = re.search(r"\bAR\s*-?\s*(\d{4})\b", raw, re.IGNORECASE)
        if m:
            hit = self.df[self.df.property_id == f"AR-{m.group(1)}"]
            if len(hit):
                return self._records(hit)
        q = " ".join(t for t in norm_text(raw).split() if t not in _STOPWORDS)
        if len(q) < 3:
            return []
        d = self.df
        exact = d[(d._name_n == q) | (d._addr_n == q)]
        if len(exact):
            return self._records(exact)
        qt = set(q.split())
        contained = d[d._hay.map(lambda h: qt <= set(h.split()))]
        if len(contained):
            return self._records(contained)
        score = d.apply(
            lambda r: max(
                fuzz.token_sort_ratio(q, r._name_n), fuzz.token_sort_ratio(q, r._addr_n),
                fuzz.partial_ratio(q, r._name_n), fuzz.partial_ratio(q, r._addr_n),
            ),
            axis=1,
        )
        best = score.max()
        if best < 88:
            return []
        return self._records(d[score >= best - 3].head(MAX_MATCHES + 1))

    def find_in_text(self, text: str) -> list[Listing]:
        """Which listings does a whole sentence mention? (offline fallback for the NLU step)"""
        t = f" {norm_text(text)} "
        m = re.search(r"\bAR\s*-?\s*(\d{4})\b", text or "", re.IGNORECASE)
        if m:
            hit = self.df[self.df.property_id == f"AR-{m.group(1)}"]
            if len(hit):
                return self._records(hit)
        mask = self.df.apply(lambda r: f" {r._name_n} " in t or f" {r._addr_n} " in t, axis=1)
        return self._records(self.df[mask])

    def search_available(self, postcode: str = "", town: str = "", category: str = "",
                         max_price: int = 0, min_bedrooms: int = 0, limit: int = 20) -> list[Listing]:
        d = self.df[self.df.status == "available"]
        if postcode:
            full = normalize_postcode(postcode)
            d = d[d.postcode == full] if full else d[d.postcode.str.startswith(postcode.strip().upper())]
        if town:
            d = d[d.town.str.lower() == town.strip().lower()]
        if category in ("new_build", "resale"):
            d = d[d.listing_category == category]
        if max_price:
            d = d[d.price_gbp <= max_price]
        if min_bedrooms:
            d = d[d.bedrooms >= min_bedrooms]
        return self._records(d.sort_values(["price_gbp", "property_id"]).head(limit))


class SellerCoverage:
    def __init__(self, postcodes: list[str]):
        self.postcodes = {canon_postcode(p) for p in postcodes}

    @classmethod
    def from_csv(cls, path: Path | str) -> "SellerCoverage":
        return cls(pd.read_csv(path)["postcode"].astype(str).tolist())

    def covers(self, postcode: str) -> bool:
        return canon_postcode(postcode) in self.postcodes


# ---- Pure business rules (unit-tested in tests/test_qualification.py) ----------------
def new_build_budget_ok(budget: int) -> bool:
    return budget >= MIN_NEW_BUILD_BUDGET
