"""All configuration comes from environment variables (see .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---- Business constants (single source of truth) ------------------------------
OFFICE_PHONE = "020 7946 0100"
MIN_NEW_BUILD_BUDGET = 1_000_000
MAX_MATCHES = 5
MAX_INVALID_RETRIES = 3  # consecutive invalid answers before we hand over to the office
MAX_INPUT_CHARS = 500  # visitor messages are truncated (cost + injection hardening)

ROOT = Path(__file__).resolve().parent.parent

_DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.0-flash",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "meta-llama/llama-3.3-70b-instruct:free",
    "cerebras": "llama-3.3-70b",
    "mistral": "mistral-small-latest",
    "ollama": "llama3.1",
}
_DEFAULT_EMBEDDINGS = {
    "openai": "text-embedding-3-small",
    "gemini": "models/text-embedding-004",
    "huggingface": "sentence-transformers/all-MiniLM-L6-v2",
    "hash": "hashing",
}


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    llm_model: str
    llm_api_key: str | None
    llm_base_url: str | None
    embedding_provider: str
    embedding_model: str
    embedding_api_key: str | None
    data_dir: Path
    leads_file: Path

    @property
    def llm_enabled(self) -> bool:
        """True when we have what is needed to call the chat model."""
        return self.llm_provider == "ollama" or bool(self.llm_api_key)


def get_settings() -> Settings:
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    emb_provider = os.getenv("EMBEDDING_PROVIDER", "huggingface").strip().lower()
    llm_key = os.getenv("LLM_API_KEY") or None
    return Settings(
        llm_provider=provider,
        llm_model=os.getenv("LLM_MODEL") or _DEFAULT_MODELS.get(provider, ""),
        llm_api_key=llm_key,
        llm_base_url=os.getenv("LLM_BASE_URL") or None,
        embedding_provider=emb_provider,
        embedding_model=os.getenv("EMBEDDING_MODEL") or _DEFAULT_EMBEDDINGS.get(emb_provider, ""),
        # If the embedding provider equals the chat provider, reuse the same key by default.
        embedding_api_key=os.getenv("EMBEDDING_API_KEY") or (llm_key if emb_provider == provider else None),
        data_dir=Path(os.getenv("DATA_DIR", ROOT / "data")),
        leads_file=Path(os.getenv("LEADS_FILE", ROOT / "leads.jsonl")),
    )
