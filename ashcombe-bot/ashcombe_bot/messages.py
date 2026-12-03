"""Every fixed line from the flowchart lives here, so the flow can be audited against it."""
from __future__ import annotations

from .config import OFFICE_PHONE

GREETING = "Hello, and welcome to Ashcombe & Rowe Estates. How may I help you?"
HOME = "How may I help you?"
ASK_NAME = "Can I get your name?"
ASK_BUY_OR_SELL = "Are you looking to buy or sell a property?"
ASK_SPECIFIC = "Do you have a specific property in mind?"
ASK_CATEGORY = "Are you looking for a new-build or a resale home?"
ASK_BUDGET = "What is your budget?"
ASK_POSTCODE_INTEREST = "What is the postcode of your location of interest?"
ASK_POSTCODE_SELLER = "What is your postcode?"
ASK_WHICH = "Which property is it?"
ASK_PHONE = "Can I get your phone number?"
ASK_EMAIL = "Can I get your email address?"
CALLBACK = "Someone will get in touch within 24 hours via phone or email."
ASK_MORE = "Is there anything else I can help you with?"
REASSIST = "How can I help you?"
GOODBYE = "Thank you for chatting with us. Goodbye."

M1 = "Sorry, we don't cater to new-build properties under £1 million."
M2 = "Sorry, we don't cater to the postcode you provided."
M3 = "Sorry, we have no available homes matching your requirements right now."
_CLOSINGS = {"M1": M1, "M2": M2, "M3": M3}

HINT_BUDGET = "Sorry, I couldn't read that as a budget. Please give an amount such as £1.5m, 1,200,000 or 950k."
HINT_POSTCODE = "Sorry, that doesn't look like a full UK postcode. Please give it in a format like GU5 7AQ."
HINT_PHONE = "Sorry, that doesn't look like a valid phone number. Please include the full number, e.g. 07700 900123."
HINT_EMAIL = "Sorry, that doesn't look like a valid email address. Please use a format like name@example.com."
HINT_BUY_OR_SELL = "Sorry, I didn't catch that."
HINT_CATEGORY = "Sorry, I didn't catch that. Please tell me whether you'd like a new-build or a resale home."
HINT_YES_NO = "Sorry, I didn't catch that."

OFF_TOPIC = (
    "I'm only able to help with buying or selling a home and questions about Ashcombe & Rowe Estates."
)
NOT_IN_DATA = (
    f"I'm sorry, I don't have that information to hand. Please call our office on {OFFICE_PHONE} and the team will help."
)
TECH_PROBLEM = f"I'm sorry, I'm having a technical problem. Please call our office on {OFFICE_PHONE}."
GIVE_UP = f"I'm sorry, I'm having trouble with that. Please call our office on {OFFICE_PHONE} and the team will be glad to help. Goodbye."


def closing(code: str) -> str:
    """M1 / M2 / M3 + office number + goodbye (business rules, section 6)."""
    return f"{_CLOSINGS[code]} For further help, please call our office on {OFFICE_PHONE}. Goodbye."


def gbp(amount: int) -> str:
    return f"£{int(amount):,}"
