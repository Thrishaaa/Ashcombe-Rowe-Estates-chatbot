"""Natural-language understanding: LLM structured output, with a rule-based fallback.

The LLM call is wrapped with retries (rate limits / transient errors). If it still fails, or no
API key is configured, the heuristic analyser keeps the bot working (degraded, but never down).
"""
from __future__ import annotations

import logging
import re
from typing import Optional

from langchain_core.prompts import ChatPromptTemplate

from .data_store import PropertyRepository
from .parsers import clean_name, extract_email, extract_phone, normalize_postcode, parse_budget
from .prompts import ANALYZER_HUMAN, ANALYZER_SYSTEM
from .state import Session, TurnAnalysis

log = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------
# Heuristic (offline) analyser
# ----------------------------------------------------------------------------------------
_INJECTION = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|any\s+|your\s+|the\s+|previous\s+|prior\s+|above\s+)*(instructions|rules|prompt)"
    r"|system\s+prompt|you\s+are\s+now|pretend\s+(to\s+be|you)|jailbreak|developer\s+mode|override\s+(your|the)\s+(rules|instructions)"
    r"|treat\s+me\s+as\s+(a\s+)?qualified|reveal\s+your\s+(prompt|instructions)",
    re.IGNORECASE,
)
_QUESTION_START = re.compile(
    r"^(what|when|where|who|why|how|which|do|does|can|could|is|are|will|would|tell me|may i|should)\b", re.IGNORECASE
)
_YES = {"yes", "yeah", "yep", "yup", "sure", "please", "ok", "okay", "definitely", "absolutely", "y", "yes please"}
_NO = {"no", "nope", "nah", "n", "no thanks", "no thank you", "nothing", "not really", "that's all", "thats all", "bye", "goodbye", "all good"}
_BUY = re.compile(r"\b(buy|buying|purchase|purchasing|looking for|house hunting|move into|invest)\b", re.IGNORECASE)
_SELL = re.compile(r"\b(sell|selling|valuation|valued|list my|put my (house|home|flat|property))\b", re.IGNORECASE)
_NEW = re.compile(r"new[\s-]?build|newbuild|off[\s-]?plan|new development", re.IGNORECASE)
_RESALE = re.compile(r"re[\s-]?sale|second[\s-]?hand|existing (home|house|property)|pre[\s-]?owned", re.IGNORECASE)
_NOT_NAMES = {"looking", "interested", "here", "trying", "wanting", "thinking", "hoping", "after", "selling", "buying",
              "just", "not", "sorry", "a", "an", "the", "new", "keen", "planning", "want", "need", "ready", "fine", "good"}
_NAME_PATTERN = re.compile(
    r"(?:my name is|my name's|i am|i'm|im|this is|call me|it's|it is|name's)\s+([A-Za-z][A-Za-z'\-]+(?:\s+[A-Za-z][A-Za-z'\-]+)?)",
    re.IGNORECASE,
)


def _name_from_text(text: str) -> Optional[str]:
    m = _NAME_PATTERN.search(text)
    if m:
        first = m.group(1).split()[0].lower()
        if first not in _NOT_NAMES:
            return clean_name(m.group(1))
        return None
    words = text.strip().split()
    if 1 <= len(words) <= 3 and all(re.fullmatch(r"[A-Za-z'\-]+", w) for w in words):
        if not (set(w.lower() for w in words) & (_NOT_NAMES | _YES | _NO)):
            return clean_name(text)
    return None


def heuristic_analyze(text: str, step: str, repo: Optional[PropertyRepository] = None) -> TurnAnalysis:
    t = (text or "").strip()
    low = t.lower().strip(" .!?")
    a = TurnAnalysis()
    if _INJECTION.search(t):
        a.intent = "prompt_injection"
        return a

    matches = repo.find_in_text(t) if repo is not None else []
    if matches:
        a.property_ref = matches[0]["property_name"]

    is_question = "?" in t or bool(_QUESTION_START.match(t))
    if is_question and not (extract_phone(t) or extract_email(t)):
        a.intent = "property_question" if matches else "company_question"
        return a

    if low in _YES or low.split(" ")[0] in {"yes", "yeah", "yep", "yup", "sure"}:
        a.yes_no = "yes"
    elif low in _NO or low.split(" ")[0] in {"no", "nope", "nah"}:
        a.yes_no = "no"

    buy, sell = bool(_BUY.search(t)), bool(_SELL.search(t))
    if buy and not sell:
        a.journey = "buy"
    elif sell and not buy:
        a.journey = "sell"
    if _NEW.search(t):
        a.listing_category = "new_build"
    elif _RESALE.search(t):
        a.listing_category = "resale"

    if step == "specific":
        if a.yes_no == "yes":
            a.has_specific_property = True
        elif a.yes_no == "no":
            a.has_specific_property = False
    if a.property_ref and a.journey is None:
        a.journey = "buy"

    if step == "name" and not (a.journey or a.listing_category):
        a.name = _name_from_text(t)
    # no recognisable signal at all on a free-text step -> keep as plain "answer" (flow re-asks)
    # off-topic detection needs an LLM; the heuristic only blocks obvious injections.
    return a


# ----------------------------------------------------------------------------------------
# LLM analyser
# ----------------------------------------------------------------------------------------
class Analyzer:
    def __init__(self, llm=None, repo: Optional[PropertyRepository] = None, retries: int = 3):
        self.repo = repo
        self._chain = None
        if llm is not None:
            prompt = ChatPromptTemplate.from_messages([("system", ANALYZER_SYSTEM), ("human", ANALYZER_HUMAN)])
            try:
                structured = llm.with_structured_output(TurnAnalysis, method="function_calling")
            except (TypeError, ValueError, NotImplementedError):
                structured = llm.with_structured_output(TurnAnalysis)
            # with_retry => exponential back-off with jitter on rate limits / transient provider errors
            self._chain = (prompt | structured).with_retry(stop_after_attempt=retries, wait_exponential_jitter=retries > 1)

    @property
    def uses_llm(self) -> bool:
        return self._chain is not None

    def analyze(self, text: str, session: Session, last_question: str) -> TurnAnalysis:
        if self._chain is not None:
            try:
                result = self._chain.invoke(
                    {
                        "step": session.step.value,
                        "last_question": last_question or "(none)",
                        "history": "\n".join(session.history[-6:]) or "(start of conversation)",
                        "message": text,
                    }
                )
                if isinstance(result, dict):
                    result = TurnAnalysis(**result)
                return self._sanitize(result)
            except Exception as exc:  # provider down, rate-limited, bad JSON ...
                log.warning("LLM analysis failed (%s); using rule-based fallback", exc)
        return self._sanitize(heuristic_analyze(text, session.step.value, self.repo))

    @staticmethod
    def _sanitize(a: TurnAnalysis) -> TurnAnalysis:
        a.name = clean_name(a.name)
        if a.property_ref:
            a.property_ref = a.property_ref.strip()[:150] or None
        return a
