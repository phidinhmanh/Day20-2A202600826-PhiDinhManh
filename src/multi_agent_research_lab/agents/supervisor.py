"""Supervisor / router agent.

Uses a two-tier routing strategy:
1. Rule-based (zero LLM calls) for the standard researcher → analyst → writer flow.
2. LLM-based fallback using structured JSON output for complex routing decisions
   (e.g., loop detection, error recovery).
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import Template

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.state import ResearchState

_HERE = Path(__file__).resolve().parent
_PROMPTS_DIR = _HERE.parent / "prompts"

# Standard routing order — no LLM needed for the happy path
_STANDARD_ORDER: list[str | None] = [
    "researcher",  # step 1: gather info
    "analyst",     # step 2: analyze info
    "writer",      # step 3: produce report
    None,          # step 4: done
]


class SupervisorAgent(BaseAgent):
    """Decides which worker should run next and when to stop."""

    name = "supervisor"

    def run(self, state: ResearchState) -> ResearchState:
        """Update ``state.route_history`` with the next route.

        Routing priority:
        1. Max iterations reached → done.
        2. Rule-based linear flow (researcher → analyst → writer → done).
        3. Cycle detection → force next unvisited agent.
        4. Fallback: LLM-structured routing.
        """
        _check_iterations(state)

        # -- Rule-based routing --
        if _apply_rule_based_routing(state):
            return state

        # -- Cycle detection --
        if _detect_cycle(state):
            _route_to_missing_agent(state)
            return state

        # -- LLM fallback --
        _apply_llm_routing(self, state)
        return state


# ------------------------------------------------------------------
# Routing helpers
# ------------------------------------------------------------------

def _check_iterations(state: ResearchState) -> None:
    """Enforce max iterations."""
    if state.iteration >= state.request.max_iterations:
        state.record_route("done")
        state.errors.append("Max iterations reached")


def _apply_rule_based_routing(state: ResearchState) -> bool:
    """Apply the standard linear flow.

    Returns True if a route was assigned, False if the flow is exhausted.
    """
    # Determine position in the standard order
    idx = 0
    if state.research_notes:
        idx = 1
    if state.analysis_notes:
        idx = 2
    if state.final_answer:
        idx = 3

    next_agent = _STANDARD_ORDER[idx] if idx < len(_STANDARD_ORDER) else None
    if next_agent is None:
        state.record_route("done")
        return True

    # Skip if already executed (cycle guard)
    if next_agent in state.route_history:
        return False  # fall through to LLM or cycle detection

    state.record_route(next_agent)
    return True


def _detect_cycle(state: ResearchState) -> bool:
    """Detect if the same agent has been called 3+ times in a row."""
    if len(state.route_history) < 3:
        return False
    recent = state.route_history[-3:]
    if len(set(recent)) == 1:
        return True
    return False


def _route_to_missing_agent(state: ResearchState) -> None:
    """Route to an agent that hasn't run yet."""
    ran = set(state.route_history)
    for candidate in _STANDARD_ORDER:
        if candidate and candidate not in ran:
            state.record_route(candidate)
            return
    state.record_route("done")


def _apply_llm_routing(agent: SupervisorAgent, state: ResearchState) -> None:
    """Fallback: use LLM to decide the next route."""
    tmpl = Template(
        (_PROMPTS_DIR / "supervisor.jinja2").read_text(encoding="utf-8")
    )
    user_prompt = tmpl.render(
        query=state.request.query,
        iteration=state.iteration,
        max_iterations=state.request.max_iterations,
        route_history=state.route_history,
        research_notes=state.research_notes,
        analysis_notes=state.analysis_notes,
        final_answer=state.final_answer,
        errors=state.errors,
    )

    system_prompt = "You are a research supervisor. Route work to the correct agent."

    try:
        result = agent._call_structured(system_prompt, user_prompt)
        next_agent = result.get("next", "done")
        if next_agent not in ("researcher", "analyst", "writer", "done"):
            next_agent = "done"
        state.record_route(next_agent)
    except Exception as exc:
        raise AgentExecutionError(f"Supervisor LLM routing failed: {exc}") from exc