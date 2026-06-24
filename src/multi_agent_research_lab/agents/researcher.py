"""Researcher agent — gathers information via tools and produces research notes."""

from __future__ import annotations

import functools
import logging
from pathlib import Path

from jinja2 import Template
from opentelemetry import trace

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.tools.base_tool import BaseTool
from multi_agent_research_lab.tools.mock_search import MockSearchTool

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_PROMPTS_DIR = _HERE.parent / "prompts"


class ResearcherAgent(BaseAgent):
    """Gathers information via tools and produces structured research notes.

    Tools are called **before** the LLM so that retrieved documents are
    injected directly into the prompt as grounding context.  This implements
    the classic Tool-Use → Summarise pattern.

    Args:
        llm_client: Provider-agnostic LLM client.
        tools: List of ``BaseTool`` instances to invoke before the LLM call.
            Defaults to ``[MockSearchTool()]`` so the agent works out of the
            box without any external dependencies.
        tracer: Optional OTel tracer.  Falls back to the module tracer.

    Example — swap in a real search tool::

        from multi_agent_research_lab.tools import WebSearchTool
        from multi_agent_research_lab.services.search_client import SearchClient

        agent = ResearcherAgent(
            llm_client=my_llm,
            tools=[WebSearchTool(SearchClient())],
        )
    """

    name = "researcher"

    def __init__(
        self,
        llm_client: LLMClient,
        tools: list[BaseTool] | None = None,
        tracer: trace.Tracer | None = None,
    ) -> None:
        super().__init__(llm_client, tracer)
        # Default to the mock search tool so the agent works without network
        self._tools: list[BaseTool] = tools if tools is not None else [MockSearchTool()]

    @functools.cached_property
    def _template(self) -> Template:
        """Load and cache the Jinja2 template once per instance."""
        return Template((_PROMPTS_DIR / "researcher.jinja2").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, state: ResearchState) -> ResearchState:
        """Run all tools then call the LLM to synthesise research notes.

        Steps:
        1. Invoke each tool in sequence, collect ``SourceDocument`` results.
        2. Deduplicate results by URL and store them on ``state.sources``.
        3. Render the Jinja2 template with query + retrieved sources.
        4. Call the LLM to produce research notes.
        """
        # -- Step 1: Run tools --
        retrieved = self._run_tools(state.request.query, state.request.max_sources)

        # -- Step 2: Deduplicate & persist sources on state --
        existing_urls = {s.url for s in state.sources}
        new_sources = [s for s in retrieved if s.url not in existing_urls]
        state.sources.extend(new_sources)
        logger.info(
            "ResearcherAgent: retrieved %d sources (%d new) for query=%r",
            len(retrieved),
            len(new_sources),
            state.request.query,
        )

        # -- Step 3 & 4: Prompt + LLM call --
        user_prompt = self._template.render(
            query=state.request.query,
            sources=state.sources,
        )
        system_prompt = (
            "You are a thorough research assistant. Produce well-structured "
            "research notes with citations drawn from the provided sources."
        )

        try:
            response = self._call_llm(system_prompt, user_prompt)
            state.research_notes = response.content
            state.record_route("analyst")  # default next step
        except Exception as exc:
            raise AgentExecutionError(
                f"Researcher agent failed: {exc}"
            ) from exc

        return state

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_tools(self, query: str, max_results: int) -> list:
        """Invoke every tool and merge results into a flat list."""
        all_docs = []
        for tool in self._tools:
            with self._tracer.start_as_current_span(
                f"tool.{tool.name}",
                attributes={"tool.name": tool.name, "tool.query": query},
            ) as span:
                try:
                    docs = tool.run(query, max_results=max_results)
                    span.set_attribute("tool.results_count", len(docs))
                    all_docs.extend(docs)
                    logger.debug("Tool %r returned %d docs", tool.name, len(docs))
                except Exception as exc:
                    # Tool failure is non-fatal: log and continue with other tools
                    span.record_exception(exc)
                    logger.warning("Tool %r failed: %s", tool.name, exc)
        return all_docs