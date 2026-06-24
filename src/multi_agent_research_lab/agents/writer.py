"""Writer agent — produces the final report from analysis."""

from __future__ import annotations

import functools
from pathlib import Path

from jinja2 import Template

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.state import ResearchState

_HERE = Path(__file__).resolve().parent
_PROMPTS_DIR = _HERE.parent / "prompts"


class WriterAgent(BaseAgent):
    """Produces a polished final report from the analysis."""

    name = "writer"

    @functools.cached_property
    def _template(self) -> Template:
        """Load and cache the Jinja2 template once per instance."""
        return Template((_PROMPTS_DIR / "writer.jinja2").read_text(encoding="utf-8"))

    def run(self, state: ResearchState) -> ResearchState:
        """Produce the final answer from analysis notes."""
        if not state.analysis_notes:
            state.errors.append("Writer: no analysis notes available")
            state.record_route("analyst")
            return state

        user_prompt = self._template.render(
            query=state.request.query,
            analysis_notes=state.analysis_notes,
            research_notes=state.research_notes or "N/A",
            audience=state.request.audience,
        )

        system_prompt = (
            "You are a professional writer. Synthesize the analysis into a "
            "clear, engaging, well-structured report. Use Markdown formatting."
        )

        try:
            response = self._call_llm(system_prompt, user_prompt)
            state.final_answer = response.content
            state.record_route("done")
        except Exception as exc:
            raise AgentExecutionError(
                f"Writer agent failed: {exc}"
            ) from exc

        return state