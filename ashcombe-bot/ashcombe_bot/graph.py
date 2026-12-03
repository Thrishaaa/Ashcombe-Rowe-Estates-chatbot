"""LangGraph orchestration.

            START -> analyze -> (conditional) -> side_question | guardrail | flow -> END

* analyze        LLM (or offline heuristics) understands the message -> TurnAnalysis
* side_question  FAQ via RAG  /  property questions via a tool-calling agent, then RESUME the flow
* guardrail      off-topic / prompt-injection: polite refusal, then RESUME the flow
* flow           deterministic flowchart engine (lanes A-E)

State is persisted per conversation by a LangGraph checkpointer keyed by thread_id.
"""
from __future__ import annotations

import logging
from typing import Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import messages as m
from .analyzer import Analyzer
from .config import MAX_INPUT_CHARS, Settings, get_settings
from .data_store import PropertyRepository, SellerCoverage
from .engine import FlowEngine
from .faq_rag import FAQService
from .leads import JsonlLeadSink
from .property_agent import PropertyAnswerer
from .state import Session, Step, TurnAnalysis

log = logging.getLogger(__name__)

# Steps where naming a property means "I have a specific property in mind" (lane C entry).
_LANE_C_ENTRY = {Step.ROUTE, Step.NAME, Step.BUY_OR_SELL, Step.SPECIFIC, Step.C_WHICH, Step.C_PICK}


class BotState(TypedDict, total=False):
    user_input: str
    session: dict
    analysis: dict
    reply: str


class ChatBot:
    def __init__(self, engine: FlowEngine, analyzer: Analyzer, faq: FAQService, properties: PropertyAnswerer):
        self.engine, self.analyzer, self.faq, self.properties = engine, analyzer, faq, properties
        self.graph = self._build()

    @staticmethod
    def _load(state: BotState) -> Session:
        return Session(**state["session"]) if state.get("session") else Session()

    @staticmethod
    def _finish(s: Session, user: str, reply: str) -> dict:
        s.history = (s.history + [f"Visitor: {user}", f"Bot: {reply.splitlines()[0][:160]}"])[-8:]
        return {"session": s.model_dump(mode="json"), "reply": reply}

    def _analyze(self, state: BotState) -> dict:
        s = self._load(state)
        text = (state.get("user_input") or "")[:MAX_INPUT_CHARS].strip()
        a = self.analyzer.analyze(text, s, self.engine.current_question(s))
        return {"session": s.model_dump(mode="json"), "analysis": a.model_dump(), "user_input": text}

    def _route(self, state: BotState) -> str:
        a, s = TurnAnalysis(**state["analysis"]), self._load(state)
        if not state.get("user_input"):
            return "empty"
        if a.intent == "prompt_injection" or a.intent == "off_topic":
            return "guardrail"
        if a.intent == "property_question" and a.property_ref and s.step in _LANE_C_ENTRY:
            return "flow"  # naming a property at the start = lane C
        if a.intent in ("company_question", "property_question"):
            return "side_question"
        return "flow"

    def _empty(self, state: BotState) -> dict:
        s = self._load(state)
        return self._finish(s, "", "Sorry, I didn't receive a message. " + self.engine.after_side_question(s))

    def _side_question(self, state: BotState) -> dict:
        s, a, text = self._load(state), TurnAnalysis(**state["analysis"]), state["user_input"]
        if a.name and not s.name:
            s.name = a.name
        try:
            answer = self.faq.answer(text) if a.intent == "company_question" else self.properties.answer(text)
        except Exception as exc:
            log.exception("side question failed: %s", exc)
            answer = m.NOT_IN_DATA
        reply = answer if s.step == Step.DONE else f"{answer}\n\n{self.engine.after_side_question(s)}"
        return self._finish(s, text, reply)

    def _guardrail(self, state: BotState) -> dict:
        s, text = self._load(state), state["user_input"]
        reply = m.OFF_TOPIC if s.step == Step.DONE else f"{m.OFF_TOPIC}\n\n{self.engine.after_side_question(s)}"
        return self._finish(s, text, reply)

    def _flow(self, state: BotState) -> dict:
        s, a, text = self._load(state), TurnAnalysis(**state["analysis"]), state["user_input"]
        return self._finish(s, text, self.engine.handle(s, a, text))

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(BotState)
        g.add_node("analyze", self._analyze)
        g.add_node("side_question", self._side_question)
        g.add_node("guardrail", self._guardrail)
        g.add_node("flow", self._flow)
        g.add_node("empty", self._empty)
        g.add_edge(START, "analyze")
        g.add_conditional_edges(
            "analyze", self._route,
            {"side_question": "side_question", "guardrail": "guardrail", "flow": "flow", "empty": "empty"},
        )
        for node in ("side_question", "guardrail", "flow", "empty"):
            g.add_edge(node, END)
        return g.compile(checkpointer=MemorySaver())

    # ------------------------------------------------------------------ public
    def chat(self, thread_id: str, text: str) -> str:
        """One visitor message in, one bot reply out. State is kept per thread_id."""
        try:
            out = self.graph.invoke({"user_input": text}, config={"configurable": {"thread_id": thread_id}})
            return out["reply"]
        except Exception:  # last-resort safety net: never show a stack trace to a visitor
            log.exception("chat turn failed")
            return m.TECH_PROBLEM

    def session(self, thread_id: str) -> Session:
        snap = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        return Session(**snap.values["session"]) if snap.values.get("session") else Session()

    @property
    def greeting(self) -> str:
        return m.GREETING


def build_chatbot(settings: Optional[Settings] = None, llm=None, embeddings=None, lead_sink=None) -> ChatBot:
    """Wire everything from environment configuration. Pass llm/embeddings to inject test doubles."""
    from .llm import build_chat_model, build_embeddings_safe

    s = settings or get_settings()
    repo = PropertyRepository.from_csv(s.data_dir / "properties_for_buyers.csv")
    sellers = SellerCoverage.from_csv(s.data_dir / "seller_coverage.csv")
    if llm is None and s.llm_enabled:
        try:
            llm = build_chat_model(s)
        except Exception as exc:
            log.warning("Chat model unavailable (%s) - running in offline rule-based mode", exc)
    if llm is None:
        log.warning("No LLM configured - offline rule-based mode (FAQ answers come straight from the best match).")
    embeddings = embeddings or build_embeddings_safe(s)
    faq = FAQService.from_csv(s.data_dir / "faq.csv", embeddings, llm)
    engine = FlowEngine(repo, sellers, lead_sink or JsonlLeadSink(s.leads_file))
    return ChatBot(engine, Analyzer(llm, repo), faq, PropertyAnswerer(repo, llm))
