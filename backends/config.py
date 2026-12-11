"""Environment the backends read. Names match docs/contracts.md §6 where they exist."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


@dataclass(frozen=True)
class Settings:
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://ollama:11434"))
    slm_model: str = field(default_factory=lambda: _env("SLM_MODEL", "qwen2.5:3b"))
    vision_model: str = field(default_factory=lambda: _env("VISION_MODEL", "qwen2.5vl:3b"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "nomic-embed-text:v1.5"))
    ollama_timeout: float = field(
        default_factory=lambda: float(_env("OLLAMA_TIMEOUT_SECONDS", "120"))
    )

    corebank_url: str = field(default_factory=lambda: _env("COREBANK_URL", "http://corebank:8100"))
    corebank_api_key: str = field(default_factory=lambda: os.getenv("COREBANK_API_KEY", ""))

    chroma_url: str = field(default_factory=lambda: _env("CHROMA_URL", "http://chromadb:8000"))
    rag_collection: str = field(default_factory=lambda: _env("RAG_COLLECTION", "rahbar_docs"))
    rag_top_k: int = field(default_factory=lambda: int(_env("RAG_TOP_K", "4")))
    # Cosine distance above this means "nothing relevant": answer "I don't know".
    rag_max_distance: float = field(default_factory=lambda: float(_env("RAG_MAX_DISTANCE", "0.6")))

    # Cloud LLM. Provider picks the default base URL and model; LLM_BASE_URL always wins
    # (the red-team capture server relies on it).
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "groq"))
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", ""))
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    llm_timeout: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT_SECONDS", "20")))


PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    # Gemini's OpenAI-compatible endpoint, so one adapter serves both.
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini-2.5-flash",
    ),
}
