"""Tools available to agents.

Each tool follows the ``BaseTool`` interface: a synchronous ``run(query)``
that returns a list of ``SourceDocument``.  Agents can hold a list of tools
and call them in sequence or in parallel.
"""

from multi_agent_research_lab.tools.base_tool import BaseTool
from multi_agent_research_lab.tools.mock_search import MockSearchTool
from multi_agent_research_lab.tools.web_search import WebSearchTool

__all__ = [
    "BaseTool",
    "MockSearchTool",
    "WebSearchTool",
]
