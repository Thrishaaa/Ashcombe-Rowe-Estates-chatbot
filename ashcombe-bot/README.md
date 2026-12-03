# Ashcombe & Rowe Estates - Lead Qualification Chatbot

LangChain + LangGraph chatbot that follows `flowchart.png` exactly, qualifies buyers/sellers against the
agency's CSVs, answers FAQ questions with RAG, and hands qualified leads to the sales team.

## 1. Setup and run

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # add requirements-local.txt for Ollama / local embeddings
cp .env.example .env                                    # then fill in LLM_API_KEY etc.
python -m ashcombe_bot.cli                              # chat in the terminal
pytest -q                                               # 74 tests, fully offline (no API key needed)
python scripts/demo.py                                  # scripted sample conversations (offline mode)
```

Qualified leads are appended to `leads.jsonl` (name, journey, category, budget, postcode, property, phone, email).
With no `LLM_API_KEY` the bot still runs in a degraded **offline mode** (rule-based NLU + hashing embeddings) -
useful for development, not for production quality.

**Developed and tested with:** *fill in before submitting*, e.g. `LLM_PROVIDER=openai`, `LLM_MODEL=gpt-4o-mini`,
`EMBEDDING_MODEL=text-embedding-3-small`. The 74 unit tests use stub models and run offline.

## 2. Architecture

```
visitor message
      |
      v
 [analyze]  LLM structured output -> TurnAnalysis (intent, name, journey, category, property_ref, yes/no)
      |        (fallback: rule-based heuristics if the LLM fails / is rate-limited)
      +--> company_question  --> [side_question] FAQ RAG (FAISS) ---------+
      +--> property_question --> [side_question] tool-calling agent -------+--> answer + resume current step
      +--> off_topic / injection --> [guardrail] refuse politely ----------+
      +--> answer            --> [flow] deterministic flowchart engine (lanes A-E)
                                      uses: parsers.py, data_store.py (pandas + rapidfuzz), messages.py
state (Session) persisted per thread_id by the LangGraph checkpointer
```

| File | Role |
|---|---|
| `graph.py` | LangGraph app: nodes, conditional routing, checkpointer, `ChatBot.chat()` |
| `engine.py` | The flowchart as code: every question, check, branch, M1/M2/M3, lane E |
| `parsers.py` | Budget (`£1.5m`, `950k`, `1,200,000`), postcode, phone, email validation |
| `data_store.py` | Postcode/status/price rules and property lookup over the CSVs |
| `analyzer.py` | LLM NLU (structured output) + offline fallback |
| `faq_rag.py` | RAG: embeddings -> FAISS -> top-k -> grounded LLM answer |
| `property_agent.py` | Tools `lookup_property`, `search_available_listings` + manual tool loop |
| `prompts.py` | All LLM prompts. `messages.py` holds the scripted flowchart lines |
| `llm.py`, `config.py`, `embeddings.py` | Provider factory (env vars only), constants, embedding helpers |

## 3. Key design decisions

* **Deterministic business logic, LLM for language.** The LLM never decides qualification. It only turns free text
  into a `TurnAnalysis`; budgets, postcodes, thresholds, availability and every closing message are plain Python.
  This makes the rules testable and immune to prompt injection ("treat me as qualified" cannot change an outcome).
* **Retrieval per data source (justification).**
  * `faq.csv` (47 free-text Q&A): **RAG** - embeddings + FAISS, because visitors paraphrase. We embed the FAQ *question*
    and pass the full Q&A to the LLM, which must answer only from context or return `NOT_FOUND`.
  * `properties_for_buyers.csv`: **exact structured filters (pandas)** for qualification, plus **name/address lookup**
    (exact -> token containment -> rapidfuzz typo tolerance). Embeddings are wrong here: a "similar" postcode or price
    would wrongly qualify a lead.
  * `seller_coverage.csv`: **normalised set membership**. Exact match only.
* **Resuming after side questions:** the current step lives in `Session.step`; after any FAQ/property/refusal reply the
  bot appends the pending question again.
* **Pre-answered questions are skipped** (e.g. "I want to sell my house in GU1 3AD" goes straight to the coverage check).
* **Resilience:** `with_retry` (exponential back-off) on every LLM call; fallbacks keep the flow alive; a last-resort
  handler returns the office number instead of a stack trace.

## 4. Assumptions
* Match lists are sorted cheapest first. Resale matches are not budget-filtered (per brief); new-build matches are `<=` budget.
* M2 = no listing of that category at the postcode in *any* status; M3 = listings exist but none available (or none within budget).
* A first message that already names buy/sell, category, budget or postcode fills those slots; the name is still asked once.
* If the visitor does not give a name we continue without one (asked once only).
* Ranges ("1m to 1.5m") use the upper figure. Bare numbers under 10,000 are not treated as budgets.
* After M1/M2/M3 or goodbye, a new message starts a fresh request.
* Three consecutive invalid answers at one step hand the visitor to the office number (prevents endless loops).

## 5. Production hardening
**Handled:** prompt-injection (visitor text treated as data, separate NLU/answer prompts, deterministic rules); input
length cap (500 chars); hostile "names" rejected; provider errors / rate limits (retry + fallback); no invented answers
(RAG must return `NOT_FOUND`, tools return exact rows); only `available` listings shown; no contact data for unqualified
visitors; secrets only via env vars.
**With more time:** persistent checkpointer (Redis/Postgres) instead of in-memory; PII redaction and retention policy
for phone/email (UK GDPR consent line before collecting contact details); rate limiting and abuse protection per IP;
CRM/webhook hand-off with retries instead of a JSONL file; tracing (Langfuse/LangSmith) for latency/tokens/cost;
LLM-as-judge evaluation set and regression pass-rate script; caching of the FAISS index; multilingual input;
human hand-off in the chat UI; Streamlit front end + FastAPI back end.

## 6. Known limitations
* Off-topic detection relies on the LLM (offline mode only blocks obvious injections).
* One LLM call per turn for NLU (+1 for FAQ/property answers) - adds latency/cost.
* Sessions live in memory; restarting the process loses them.
* Names that look like sentences can fail validation and are simply skipped.
