"""Provider factory: chat model + embeddings chosen purely from environment variables."""
from __future__ import annotations

import logging

from langchain_core.embeddings import Embeddings

from .config import Settings
from .embeddings import HashingEmbeddings

log = logging.getLogger(__name__)

_OPENAI_COMPATIBLE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1",
    "cerebras": "https://api.cerebras.ai/v1",
}


def build_chat_model(s: Settings):
    """Return a tool-calling LangChain chat model for the configured provider."""
    p = s.llm_provider
    if p in ("openai", "openrouter", "cerebras"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=s.llm_model,
            api_key=s.llm_api_key,
            base_url=s.llm_base_url or _OPENAI_COMPATIBLE_URLS.get(p),
            temperature=0,
            timeout=30,
            max_retries=2,
        )
    if p == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=s.llm_model, google_api_key=s.llm_api_key, temperature=0)
    if p == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=s.llm_model, api_key=s.llm_api_key, temperature=0)
    if p == "mistral":
        from langchain_mistralai import ChatMistralAI

        return ChatMistralAI(model=s.llm_model, api_key=s.llm_api_key, temperature=0)
    if p == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=s.llm_model, base_url=s.llm_base_url, temperature=0)
    raise ValueError(f"Unsupported LLM_PROVIDER: {p!r}")


def build_embeddings(s: Settings) -> Embeddings:
    p = s.embedding_provider
    if p == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=s.embedding_model, api_key=s.embedding_api_key)
    if p == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=s.embedding_model, google_api_key=s.embedding_api_key)
    if p in ("huggingface", "local"):
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=s.embedding_model, encode_kwargs={"normalize_embeddings": True})
    if p == "hash":
        return HashingEmbeddings()
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {p!r}")


def build_embeddings_safe(s: Settings) -> Embeddings:
    """Like build_embeddings, but degrades to the offline hashing embedder instead of crashing."""
    try:
        return build_embeddings(s)
    except Exception as exc:  # missing package / key / model download blocked
        log.warning("Embeddings %r unavailable (%s). Falling back to offline hashing embeddings.", s.embedding_provider, exc)
        return HashingEmbeddings()
