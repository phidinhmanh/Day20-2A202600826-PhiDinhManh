"""Service clients factory."""

from __future__ import annotations

from multi_agent_research_lab.core.config import Settings
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.ollama_client import OllamaClient


def create_llm_client(settings: Settings) -> LLMClient:
    """Factory: instantiate the correct LLM client based on settings."""
    if settings.llm_provider == "ollama":
        return OllamaClient(settings)
    if settings.llm_provider == "openai":
        # Placeholder for future OpenAI integration
        raise NotImplementedError("OpenAI client not yet implemented")
    raise ValueError(f"Unknown LLM provider: {settings.llm_provider}")