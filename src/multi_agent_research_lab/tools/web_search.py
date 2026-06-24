"""Real web-search tool wrapping the existing SearchClient abstraction.

This thin adapter implements ``BaseTool`` on top of ``SearchClient`` so the
researcher agent can treat it identically to ``MockSearchTool``.
"""

from __future__ import annotations

from multi_agent_research_lab.core.schemas import SourceDocument
from multi_agent_research_lab.services.search_client import SearchClient
from multi_agent_research_lab.tools.base_tool import BaseTool


class WebSearchTool(BaseTool):
    """Tool wrapper around the existing ``SearchClient`` interface.

    The underlying ``SearchClient.search`` is a ``StudentTodoError`` stub —
    replace it with Tavily, SerpAPI, or any other provider implementation.

    Example::

        tool = WebSearchTool(SearchClient())
        docs = tool.run("LangGraph stateful agents", max_results=5)
    """

    name = "web_search"

    def __init__(self, search_client: SearchClient) -> None:
        self._client = search_client

    def run(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        """Delegate to the underlying search client."""
        return self._client.search(query, max_results=max_results)
