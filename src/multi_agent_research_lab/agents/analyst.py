"""Analyst agent — critically analyzes research notes."""

from __future__ import annotations

import functools
from pathlib import Path

from jinja2 import Template

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.state import ResearchState

_HERE = Path(__file__).resolve().parent
_PROMPTS_DIR = _HERE.parent / "prompts"


class AnalystAgent(BaseAgent):
    """Analyzes research notes and produces structured analysis."""

    name = "analyst"

    @functools.cached_property
    def _template(self) -> Template:
        """Load and cache the Jinja2 template once per instance."""
        return Template((_PROMPTS_DIR / "analyst.jinja2").read_text(encoding="utf-8"))

    def run(self, state: ResearchState) -> ResearchState:
        """Produce analysis from the research notes."""
        if not state.research_notes:
            state.errors.append("Analyst: no research notes available")
            state.record_route("researcher")
            return state

        user_prompt = self._template.render(
            query=state.request.query,
            research_notes=state.research_notes,
        )

        system_prompt = (
            "You are a critical analyst. Evaluate evidence, identify patterns, "
            "and provide actionable insights. Be objective and thorough."
        )

        try:
            response = self._call_llm(system_prompt, user_prompt)
            state.analysis_notes = response.content
            state.record_route("writer")  # default next step
        except Exception as exc:
            raise AgentExecutionError(
                f"Analyst agent failed: {exc}"
            ) from exc

        return state