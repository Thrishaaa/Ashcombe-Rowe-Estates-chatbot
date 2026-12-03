"""Conversation state (the agent's memory) and the structured NLU output."""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class Step(str, Enum):
    """Where the visitor is in flowchart.png. Names follow the flowchart step ids."""

    ROUTE = "route"  # Home: "How may I help you?"
    NAME = "name"  # Ask name
    BUY_OR_SELL = "buy_or_sell"
    SPECIFIC = "specific"  # Specific property?
    CATEGORY = "category"  # New-build or resale?
    A_BUDGET = "a_budget"  # A1
    A_POSTCODE = "a_postcode"  # A3
    B_BUDGET = "b_budget"  # B1
    B_POSTCODE = "b_postcode"  # B2
    C_WHICH = "c_which"  # C1
    C_PICK = "c_pick"  # C2 (several matches -> ask which one)
    C_BUDGET = "c_budget"  # C5
    D_POSTCODE = "d_postcode"  # D1
    E_PHONE = "e_phone"  # E1
    E_EMAIL = "e_email"  # E2
    E_MORE = "e_more"  # E3 (call-back confirmation + "anything else?")
    DONE = "done"


class Session(BaseModel):
    """Everything the bot remembers about one visitor. Stored in the LangGraph checkpoint."""

    step: Step = Step.ROUTE
    name: Optional[str] = None
    name_asked: bool = False
    journey: Optional[Literal["buy", "sell"]] = None
    has_specific: Optional[bool] = None
    property_ref: Optional[str] = None  # what the visitor typed about a specific property
    property_id: Optional[str] = None  # resolved listing (lane C)
    category: Optional[Literal["new_build", "resale"]] = None
    budget: Optional[int] = None
    postcode: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    candidates: list[str] = Field(default_factory=list)  # property ids offered in C_PICK
    shown_ids: list[str] = Field(default_factory=list)  # matches shown to the visitor
    c_not_found: int = 0
    retries: int = 0  # consecutive invalid answers at the current step
    history: list[str] = Field(default_factory=list)  # last few turns, for the NLU prompt

    def go(self, step: Step) -> None:
        if step != self.step:
            self.retries = 0
        self.step = step

    def reset_journey(self) -> None:
        """Start a new request but KEEP name and contact details already collected."""
        self.journey = self.has_specific = self.category = None
        self.property_ref = self.property_id = self.budget = self.postcode = None
        self.candidates, self.shown_ids = [], []
        self.c_not_found = self.retries = 0


class TurnAnalysis(BaseModel):
    """What the LLM (or the offline heuristics) understood from ONE visitor message."""

    intent: Literal["answer", "company_question", "property_question", "off_topic", "prompt_injection"] = Field(
        "answer", description="Primary intent of the message."
    )
    name: Optional[str] = Field(None, description="Visitor's first name, only if they stated it.")
    journey: Optional[Literal["buy", "sell"]] = Field(None, description="'buy' or 'sell' if the visitor says what they want.")
    has_specific_property: Optional[bool] = Field(None, description="True/False if they say whether they have a specific property in mind.")
    property_ref: Optional[str] = Field(None, description="Name/address/id of a specific property the visitor mentions, copied verbatim.")
    listing_category: Optional[Literal["new_build", "resale"]] = Field(None, description="new_build or resale, if stated.")
    yes_no: Optional[Literal["yes", "no"]] = Field(None, description="If the message is a yes/no style answer.")
