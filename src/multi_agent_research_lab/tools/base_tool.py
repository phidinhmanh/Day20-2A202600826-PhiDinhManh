"""Abstract base class for all agent tools."""

from __future__ import annotations

from abc import ABC, abstractmethod

from multi_agent_research_lab.core.schemas import SourceDocument


class BaseTool(ABC):
    """Provider-agnostic tool interface.

    Each tool represents one external capability the researcher can invoke
    (web search, database lookup, calculator, etc.).  Tools are stateless —
    all context comes in through ``run`` and results come back as
    ``SourceDocument`` objects that are directly stored on ``ResearchState``.
    """

    #: Human-readable name used in OTel spans and log messages.
    name: str = "base_tool"

    @abstractmethod
    def run(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        """Execute the tool and return relevant source documents.

        Args:
            query: The search/lookup query string.
            max_results: Maximum number of documents to return.

        Returns:
            A (possibly empty) list of ``SourceDocument`` instances.
        """
