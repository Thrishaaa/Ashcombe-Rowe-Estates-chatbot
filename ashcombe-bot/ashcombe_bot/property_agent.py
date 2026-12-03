"""Tool-calling agent for questions about specific properties.

The LLM decides WHICH tool to call and phrases the answer; the tools do the exact lookups on
properties_for_buyers.csv, so prices / bedrooms / status are never invented.
"""
from __future__ import annotations

import json
import logging
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from .config import MAX_MATCHES
from .data_store import PropertyRepository
from .messages import NOT_IN_DATA, gbp
from .prompts import PROPERTY_SYSTEM

log = logging.getLogger(__name__)
MAX_TOOL_ROUNDS = 3
_FIELDS = ["property_id", "property_name", "address", "town", "postcode", "listing_category", "property_type",
           "bedrooms", "bathrooms", "price_gbp", "status", "description", "branch"]


def _slim(rows: list[dict]) -> list[dict]:
    return [{k: (int(r[k]) if k in ("bedrooms", "bathrooms", "price_gbp") else r[k]) for k in _FIELDS} for r in rows]


def make_property_tools(repo: PropertyRepository):
    @tool
    def lookup_property(query: str) -> str:
        """Find a specific property by name, address or id (e.g. 'Apartment 3, Aldermoor Place').
        Returns matching listings of ANY status (available, under_offer, sold)."""
        rows = repo.find(query)
        if not rows:
            return json.dumps({"matches": [], "note": "No property found."})
        return json.dumps({"matches": _slim(rows[:MAX_MATCHES]), "total_matches": len(rows)})

    @tool
    def search_available_listings(postcode: str = "", town: str = "", category: str = "",
                                  max_price: int = 0, min_bedrooms: int = 0) -> str:
        """Search homes that are currently AVAILABLE. All arguments are optional filters.
        postcode may be full ('GU1 3AD') or an outward prefix ('GU1'); category is 'new_build' or 'resale';
        max_price is in pounds; min_bedrooms is a whole number."""
        rows = repo.search_available(postcode=postcode, town=town, category=category,
                                     max_price=max_price, min_bedrooms=min_bedrooms, limit=20)
        return json.dumps({"total_available": len(rows), "matches": _slim(rows[:MAX_MATCHES])})

    return [lookup_property, search_available_listings]


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # some providers return content blocks
        return " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content or "")


def describe(p: dict) -> str:
    status = {"available": "available", "under_offer": "under offer (not available)", "sold": "sold (not available)"}[p["status"]]
    return (f"{p['property_name']} ({p['town']}, {p['postcode']}): {p['property_type']}, {p['bedrooms']} bed, "
            f"{p['bathrooms']} bath, {gbp(p['price_gbp'])} - {status}.")


class PropertyAnswerer:
    def __init__(self, repo: PropertyRepository, llm=None, retries: int = 3):
        self.repo = repo
        self.tools = make_property_tools(repo)
        self._tool_map = {t.name: t for t in self.tools}
        self._model = None
        if llm is not None:
            self._model = llm.bind_tools(self.tools).with_retry(
                stop_after_attempt=retries, wait_exponential_jitter=retries > 1
            )

    def answer(self, question: str) -> str:
        if self._model is not None:
            try:
                return self._agent_loop(question)
            except Exception as exc:
                log.warning("Property agent failed (%s); using deterministic fallback", exc)
        return self._fallback(question)

    def _agent_loop(self, question: str) -> str:
        messages = [SystemMessage(content=PROPERTY_SYSTEM), HumanMessage(content=question)]
        for _ in range(MAX_TOOL_ROUNDS):
            ai = self._model.invoke(messages)
            messages.append(ai)
            if not ai.tool_calls:
                return _text(ai.content).strip() or NOT_IN_DATA
            for call in ai.tool_calls:
                tool_fn = self._tool_map.get(call["name"])
                try:
                    result = tool_fn.invoke(call["args"]) if tool_fn else json.dumps({"error": "unknown tool"})
                except Exception as exc:  # bad arguments from the model
                    result = json.dumps({"error": str(exc)})
                messages.append(ToolMessage(content=result, tool_call_id=call["id"]))
        messages.append(HumanMessage(content="Answer now using only the tool results above."))
        return _text(self._model.invoke(messages).content).strip() or NOT_IN_DATA

    def _fallback(self, question: str) -> str:
        rows = self.repo.find_in_text(question) or self.repo.find(question)
        if not rows:
            return NOT_IN_DATA
        return " ".join(describe(r) for r in rows[:3])
