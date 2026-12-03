"""Deterministic implementation of flowchart.png.

Every question, check, branch and closing message is code here - the LLM never decides whether
someone is qualified. The LLM only supplies a `TurnAnalysis` (what did the visitor mean?).

Naming: _step_<step> handles the visitor's reply while the bot is at that step.
"""
from __future__ import annotations

from typing import Callable, Optional

from . import messages as m
from .config import MAX_INVALID_RETRIES, MAX_MATCHES, MIN_NEW_BUILD_BUDGET
from .data_store import PropertyRepository, SellerCoverage, new_build_budget_ok
from .parsers import extract_email, extract_phone, normalize_postcode, parse_budget, parse_choice
from .state import Session, Step, TurnAnalysis

LeadSink = Callable[[dict], None]


class FlowEngine:
    def __init__(self, repo: PropertyRepository, sellers: SellerCoverage, lead_sink: Optional[LeadSink] = None):
        self.repo = repo
        self.sellers = sellers
        self.lead_sink = lead_sink

    # ====================================================================================
    # Public API
    # ====================================================================================
    def handle(self, s: Session, a: TurnAnalysis, text: str) -> str:
        """Process one visitor message at the current step and return the bot's reply."""
        if s.step == Step.DONE:  # visitor came back after a goodbye: start a fresh request
            s.reset_journey()
            s.go(Step.ROUTE)
        if a.name and not s.name:
            s.name = a.name

        # Change of mind: buying <-> selling at any point after the opening questions.
        if (s.step not in (Step.ROUTE, Step.NAME, Step.BUY_OR_SELL, Step.E_MORE)
                and a.journey and s.journey and a.journey != s.journey):
            s.reset_journey()
            self._absorb(s, a, text)
            word = "selling" if s.journey == "sell" else "buying"
            return f"No problem, let's switch to {word}. " + self._proceed(s)

        return getattr(self, f"_step_{s.step.value}")(s, a, text)

    def current_question(self, s: Session) -> str:
        """The question the visitor is currently expected to answer (used to resume after side questions)."""
        step = s.step
        if step == Step.ROUTE:
            return m.HOME if s.name_asked or s.name else m.ASK_NAME
        table = {
            Step.NAME: m.ASK_NAME,
            Step.BUY_OR_SELL: m.ASK_BUY_OR_SELL,
            Step.SPECIFIC: m.ASK_SPECIFIC,
            Step.CATEGORY: m.ASK_CATEGORY,
            Step.A_BUDGET: m.ASK_BUDGET,
            Step.B_BUDGET: m.ASK_BUDGET,
            Step.C_BUDGET: m.ASK_BUDGET,
            Step.A_POSTCODE: m.ASK_POSTCODE_INTEREST,
            Step.B_POSTCODE: m.ASK_POSTCODE_INTEREST,
            Step.D_POSTCODE: m.ASK_POSTCODE_SELLER,
            Step.C_WHICH: m.ASK_WHICH,
            Step.E_PHONE: m.ASK_PHONE,
            Step.E_EMAIL: m.ASK_EMAIL,
            Step.E_MORE: m.ASK_MORE,
            Step.DONE: "",
        }
        if step == Step.C_PICK:
            return self._pick_question(s)
        return table[step]

    def after_side_question(self, s: Session) -> str:
        """Text appended after an FAQ / property / refusal reply so the flow carries on."""
        if s.step == Step.ROUTE and not s.name and not s.name_asked:
            s.name_asked = True  # the very first reply must still ask for the name (flowchart)
            s.go(Step.NAME)
            return m.ASK_NAME
        return self.current_question(s)

    # ====================================================================================
    # Shared helpers
    # ====================================================================================
    def _addr(self, s: Session) -> str:
        return f", {s.name}" if s.name else ""

    def _invalid(self, s: Session, msg: str) -> str:
        """Polite re-ask; after MAX_INVALID_RETRIES in a row hand over to the office instead of looping."""
        s.retries += 1
        if s.retries >= MAX_INVALID_RETRIES:
            s.go(Step.DONE)
            return m.GIVE_UP
        return msg

    def _close(self, s: Session, code: str) -> str:
        s.go(Step.DONE)
        return m.closing(code)

    def _absorb(self, s: Session, a: TurnAnalysis, text: str) -> None:
        """Opportunistically take whatever the visitor already told us (flow then skips those questions)."""
        if a.journey:
            s.journey = a.journey
        if a.property_ref and s.journey in (None, "buy"):
            s.journey, s.has_specific, s.property_ref = "buy", True, a.property_ref
        if a.has_specific_property is True and not s.property_ref:
            s.journey, s.has_specific = s.journey or "buy", True
        elif a.has_specific_property is False:
            s.has_specific = False
        if a.listing_category and s.journey != "sell":
            s.category = a.listing_category
            s.journey = s.journey or "buy"
            if s.has_specific is None:
                s.has_specific = False
        if s.journey != "sell":
            budget = parse_budget(text)
            if budget is not None:
                s.budget = budget
        postcode = normalize_postcode(text)
        if postcode:
            s.postcode = postcode

    # ====================================================================================
    # Start of the flow
    # ====================================================================================
    def _step_route(self, s: Session, a: TurnAnalysis, text: str) -> str:
        self._absorb(s, a, text)
        if not s.name and not s.name_asked:
            s.name_asked = True
            s.go(Step.NAME)
            return m.ASK_NAME
        return self._proceed(s)

    def _step_name(self, s: Session, a: TurnAnalysis, text: str) -> str:
        self._absorb(s, a, text)  # name is asked only once; carry on even if they skipped it
        greet = f"Nice to meet you, {s.name}. " if s.name else ""
        return greet + self._proceed(s)

    def _proceed(self, s: Session) -> str:
        """Decide the next question from what is already known. Mirrors the flowchart order."""
        if s.journey is None:
            s.go(Step.BUY_OR_SELL)
            return m.ASK_BUY_OR_SELL
        if s.journey == "sell":
            return self._seller(s)
        if s.property_ref:
            return self._lane_c_lookup(s)
        if s.has_specific is None and s.category is None:
            s.go(Step.SPECIFIC)
            return m.ASK_SPECIFIC
        if s.has_specific is True:
            s.go(Step.C_WHICH)
            return m.ASK_WHICH
        if s.category is None:
            s.go(Step.CATEGORY)
            return m.ASK_CATEGORY
        return self._buyer_lane(s)

    def _step_buy_or_sell(self, s: Session, a: TurnAnalysis, text: str) -> str:
        self._absorb(s, a, text)
        if s.journey is None:
            return self._invalid(s, f"{m.HINT_BUY_OR_SELL} {m.ASK_BUY_OR_SELL}")
        return self._proceed(s)

    def _step_specific(self, s: Session, a: TurnAnalysis, text: str) -> str:
        self._absorb(s, a, text)
        if a.yes_no == "yes" and s.has_specific is None:
            s.has_specific = True
        elif a.yes_no == "no":
            s.has_specific = False
        if s.has_specific is None and s.category is None and not s.property_ref:
            return self._invalid(s, f"{m.HINT_YES_NO} {m.ASK_SPECIFIC}")
        return self._proceed(s)

    def _step_category(self, s: Session, a: TurnAnalysis, text: str) -> str:
        self._absorb(s, a, text)
        if s.category is None:
            return self._invalid(s, m.HINT_CATEGORY + " " + m.ASK_CATEGORY)
        return self._proceed(s)

    # ====================================================================================
    # Lanes A and B: buyers
    # ====================================================================================
    def _maybe_switch_category(self, s: Session, a: TurnAnalysis) -> Optional[str]:
        if a.listing_category and a.listing_category != s.category:
            s.category = a.listing_category
            label = "new-build" if s.category == "new_build" else "resale"
            return f"No problem, let's look at {label} homes. " + self._buyer_lane(s)
        return None

    def _buyer_lane(self, s: Session) -> str:
        """A1-A6 / B1-B5, skipping questions whose answers we already hold."""
        new_build = s.category == "new_build"
        if s.budget is None:
            s.go(Step.A_BUDGET if new_build else Step.B_BUDGET)
            return m.ASK_BUDGET
        if new_build and not new_build_budget_ok(s.budget):  # A2
            return self._close(s, "M1")
        if s.postcode is None:
            s.go(Step.A_POSTCODE if new_build else Step.B_POSTCODE)
            return m.ASK_POSTCODE_INTEREST
        category = "new_build" if new_build else "resale"
        if not self.repo.listed_at(s.postcode, category):  # A4 / B3
            return self._close(s, "M2")
        matches = self.repo.available_at(s.postcode, category, max_price=s.budget if new_build else None)  # A5 / B4
        if not matches:
            return self._close(s, "M3")
        return self._show_matches(s, matches[:MAX_MATCHES], new_build)  # A6 / B5

    def _show_matches(self, s: Session, matches: list[dict], new_build: bool) -> str:
        s.shown_ids = [x["property_id"] for x in matches]
        label = "new-build" if new_build else "resale"
        where = f"at {s.postcode}" + (f" within your budget of {m.gbp(s.budget)}" if new_build else "")
        lines = [f"{i}. {x['property_name']} - {x['bedrooms']} bed - {m.gbp(x['price_gbp'])}" for i, x in enumerate(matches, 1)]
        head = f"Great news{self._addr(s)}! Here are the available {label} homes {where}:"
        return head + "\n" + "\n".join(lines) + "\n\n" + self._enter_contact(s)

    def _budget_step(self, s: Session, a: TurnAnalysis, text: str) -> str:
        switched = self._maybe_switch_category(s, a)
        if switched:
            return switched
        budget = parse_budget(text)
        if budget is None:
            return self._invalid(s, m.HINT_BUDGET)
        s.budget = budget
        s.retries = 0
        return self._buyer_lane(s)

    def _postcode_step(self, s: Session, a: TurnAnalysis, text: str) -> str:
        switched = self._maybe_switch_category(s, a)
        if switched:
            return switched
        pc = normalize_postcode(text)
        if pc is None:
            return self._invalid(s, m.HINT_POSTCODE)
        s.postcode = pc
        s.retries = 0
        return self._buyer_lane(s)

    _step_a_budget = _step_b_budget = _budget_step
    _step_a_postcode = _step_b_postcode = _postcode_step

    # ====================================================================================
    # Lane C: buyer with a specific property
    # ====================================================================================
    def _step_c_which(self, s: Session, a: TurnAnalysis, text: str) -> str:
        if a.yes_no == "no" and not a.property_ref:  # "no, I don't actually have one"
            s.has_specific = False
            return self._proceed(s)
        if a.yes_no == "yes" and not a.property_ref:
            return self._invalid(s, m.ASK_WHICH)
        s.property_ref = (a.property_ref or text).strip()[:150]
        return self._lane_c_lookup(s)

    def _lane_c_lookup(self, s: Session) -> str:
        ref, s.property_ref = s.property_ref or "", None
        matches = self.repo.find(ref)
        if not matches:  # C2 "not found": ask once more, then continue as a general buyer
            s.c_not_found += 1
            if s.c_not_found == 1:
                s.has_specific = True
                s.go(Step.C_WHICH)
                return "Sorry, I couldn't find that property. Could you give me its name or full address once more?"
            s.c_not_found, s.has_specific = 0, False
            return "I'm sorry, I still couldn't find that property, so let's find you a home another way. " + self._proceed(s)
        if len(matches) > MAX_MATCHES:
            s.has_specific = True
            s.go(Step.C_WHICH)
            return self._invalid(s, "That matches several properties. Could you give me the full name or address?")
        if len(matches) > 1:  # C2 "several matches -> ask which one"
            s.candidates = [x["property_id"] for x in matches]
            s.go(Step.C_PICK)
            return self._pick_question(s)
        return self._lane_c_found(s, matches[0])

    def _pick_question(self, s: Session) -> str:
        rows = self.repo.by_ids(s.candidates)
        lines = [f"{i}. {r['address']}" for i, r in enumerate(rows, 1)]
        return "I found a few matches. Which one do you mean?\n" + "\n".join(lines)

    def _step_c_pick(self, s: Session, a: TurnAnalysis, text: str) -> str:
        rows = self.repo.by_ids(s.candidates)
        idx = parse_choice(text, len(rows))
        if idx is not None:
            s.candidates = []
            return self._lane_c_found(s, rows[idx])
        narrowed = [r for r in self.repo.find(a.property_ref or text) if r["property_id"] in s.candidates]
        if len(narrowed) == 1:
            s.candidates = []
            return self._lane_c_found(s, narrowed[0])
        s.candidates = []
        s.property_ref = (a.property_ref or text).strip()[:150]  # maybe they named a different property
        return self._lane_c_lookup(s)

    def _lane_c_found(self, s: Session, p: dict) -> str:
        s.property_id, s.c_not_found, s.category = p["property_id"], 0, p["listing_category"]
        if p["status"] == "available":  # C3 yes -> C4
            kind = p["property_type"].lower()
            beds = f"{p['bedrooms']} bedroom" + ("" if p["bedrooms"] == 1 else "s")
            return (f"{p['property_name']} is available: a {kind} with {beds}, priced at {m.gbp(p['price_gbp'])}.\n\n"
                    + self._enter_contact(s))
        # C5: sold / under offer -> offer a similar home and ask the budget (never asked twice)
        status = "under offer" if p["status"] == "under_offer" else "sold"
        s.has_specific = False
        intro = f"Sorry, {p['property_name']} is {status}, so it's no longer available. I can help you find a similar home."
        if s.budget is None:
            s.go(Step.C_BUDGET)
            return f"{intro} What's your budget?"
        return intro + " " + self._buyer_lane(s)

    def _step_c_budget(self, s: Session, a: TurnAnalysis, text: str) -> str:
        budget = parse_budget(text)  # C6: new-build + < 1M -> M1 (inside _buyer_lane); else A3 / B2
        if budget is None:
            return self._invalid(s, m.HINT_BUDGET)
        s.budget = budget
        return self._buyer_lane(s)

    # ====================================================================================
    # Lane D: sellers
    # ====================================================================================
    def _seller(self, s: Session) -> str:
        if s.postcode is None:
            s.go(Step.D_POSTCODE)
            return m.ASK_POSTCODE_SELLER
        if not self.sellers.covers(s.postcode):  # D2
            return self._close(s, "M2")
        return f"Good news{self._addr(s)}, we cover {s.postcode} and can help you sell.\n\n" + self._enter_contact(s)

    def _step_d_postcode(self, s: Session, a: TurnAnalysis, text: str) -> str:
        pc = normalize_postcode(text)
        if pc is None:
            return self._invalid(s, m.HINT_POSTCODE)
        s.postcode = pc
        return self._seller(s)

    # ====================================================================================
    # Lane E: contact details and close
    # ====================================================================================
    def _enter_contact(self, s: Session) -> str:
        if not s.phone:
            s.go(Step.E_PHONE)
            return m.ASK_PHONE
        if not s.email:  # details already collected earlier in the chat are kept
            s.go(Step.E_EMAIL)
            return m.ASK_EMAIL
        return self._confirm(s)

    def _step_e_phone(self, s: Session, a: TurnAnalysis, text: str) -> str:
        phone = extract_phone(text)
        if phone is None:
            return self._invalid(s, m.HINT_PHONE)
        s.phone, s.retries = phone, 0
        return self._enter_contact(s)

    def _step_e_email(self, s: Session, a: TurnAnalysis, text: str) -> str:
        email = extract_email(text)
        if email is None:
            return self._invalid(s, m.HINT_EMAIL)
        s.email, s.retries = email, 0
        return self._confirm(s)

    def _confirm(self, s: Session) -> str:  # E3
        self._save_lead(s)
        s.go(Step.E_MORE)
        return f"Thank you{self._addr(s)}. {m.CALLBACK} {m.ASK_MORE}"

    def _step_e_more(self, s: Session, a: TurnAnalysis, text: str) -> str:
        actionable = bool(a.journey or a.listing_category or a.property_ref)
        if a.yes_no == "no" and not actionable:
            s.go(Step.DONE)
            return m.GOODBYE
        if actionable or a.yes_no == "yes":  # Reassist: new request, keep name + contact details
            s.reset_journey()
            s.go(Step.ROUTE)
            return self._step_route(s, a, text) if actionable else m.REASSIST
        return self._invalid(s, f"{m.HINT_YES_NO} {m.ASK_MORE}")

    def _step_done(self, s: Session, a: TurnAnalysis, text: str) -> str:  # pragma: no cover - handle() resets first
        return m.GOODBYE

    def _save_lead(self, s: Session) -> None:
        if self.lead_sink is None:
            return
        self.lead_sink(
            {
                "name": s.name,
                "journey": s.journey,
                "listing_category": s.category,
                "budget_gbp": s.budget,
                "postcode": s.postcode,
                "property_id": s.property_id,
                "matched_property_ids": s.shown_ids,
                "phone": s.phone,
                "email": s.email,
            }
        )
