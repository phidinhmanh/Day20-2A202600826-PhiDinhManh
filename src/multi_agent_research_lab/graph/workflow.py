"""LangGraph workflow for multi-agent research.

Builds a ``StateGraph`` with 5 nodes:
  - supervisor (router decision)
  - researcher
  - analyst
  - writer
  - critic (optional quality gate)

Each agent is wrapped in an OTel span via the base class.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from langgraph.graph import END, StateGraph
from opentelemetry import trace

from multi_agent_research_lab.agents import (
    AnalystAgent,
    CriticAgent,
    ResearcherAgent,
    SupervisorAgent,
    WriterAgent,
)
from multi_agent_research_lab.core.errors import AgentExecutionError, WorkflowError
from multi_agent_research_lab.core.schemas import AgentName
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient

logger = logging.getLogger(__name__)


class MultiAgentWorkflow:
    """Builds and runs the multi-agent LangGraph workflow."""

    def __init__(
        self,
        llm_client: LLMClient,
        tracer: trace.Tracer | None = None,
        enable_critic: bool = True,
    ) -> None:
        self._llm = llm_client
        self._tracer = tracer or trace.get_tracer(__name__)
        self._enable_critic = enable_critic

        # Instantiate agents once
        self._agents = {
            AgentName.SUPERVISOR: SupervisorAgent(llm_client, tracer),
            AgentName.RESEARCHER: ResearcherAgent(llm_client, tracer),
            AgentName.ANALYST: AnalystAgent(llm_client, tracer),
            AgentName.WRITER: WriterAgent(llm_client, tracer),
        }
        if enable_critic:
            self._agents[AgentName.CRITIC] = CriticAgent(llm_client, tracer)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, state: ResearchState) -> ResearchState:
        """Build (if needed), compile, and run the graph."""
        graph = self._build_graph()
        compiled = graph.compile()
        return compiled.invoke(state)

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build_graph(self) -> StateGraph:
        """Construct the LangGraph state graph."""
        builder = StateGraph(ResearchState)

        # -- Add nodes --
        builder.add_node(AgentName.SUPERVISOR, self._node_supervisor)
        builder.add_node(AgentName.RESEARCHER, self._node_researcher)
        builder.add_node(AgentName.ANALYST, self._node_analyst)
        builder.add_node(AgentName.WRITER, self._node_writer)

        if self._enable_critic:
            builder.add_node(AgentName.CRITIC, self._node_critic)

        # -- Edges: start → supervisor --
        builder.set_entry_point(AgentName.SUPERVISOR)

        # -- Conditional routing from supervisor --
        builder.add_conditional_edges(
            AgentName.SUPERVISOR,
            self._router,
            {
                AgentName.RESEARCHER: AgentName.RESEARCHER,
                AgentName.ANALYST: AgentName.ANALYST,
                AgentName.WRITER: AgentName.WRITER,
                AgentName.CRITIC: AgentName.CRITIC,
                END: END,
            },
        )

        # -- Worker nodes return to supervisor --
        for worker in [AgentName.RESEARCHER, AgentName.ANALYST, AgentName.WRITER]:
            builder.add_edge(worker, AgentName.SUPERVISOR)

        if self._enable_critic:
            builder.add_edge(AgentName.CRITIC, END)

        return builder

    # ------------------------------------------------------------------
    # Node implementations
    # ------------------------------------------------------------------

    def _node_supervisor(self, state: ResearchState) -> ResearchState:
        logger.info("Supervisor — iteration %d", state.iteration)
        with self._tracer.start_as_current_span("supervisor.route") as span:
            try:
                result = self._agents[AgentName.SUPERVISOR].run(state)
                span.set_attribute("next_route", state.route_history[-1] if state.route_history else "unknown")
                return result
            except AgentExecutionError as exc:
                span.record_exception(exc)
                state.errors.append(f"Supervisor error: {exc}")
                state.record_route("done")
                return state

    def _node_researcher(self, state: ResearchState) -> ResearchState:
        logger.info("Researcher — generating research notes")
        with self._tracer.start_as_current_span("researcher.run") as span:
            try:
                return self._agents[AgentName.RESEARCHER].run(state)
            except AgentExecutionError as exc:
                span.record_exception(exc)
                state.errors.append(f"Researcher error: {exc}")
                state.record_route("supervisor")
                return state

    def _node_analyst(self, state: ResearchState) -> ResearchState:
        logger.info("Analyst — analyzing research notes")
        with self._tracer.start_as_current_span("analyst.run") as span:
            try:
                return self._agents[AgentName.ANALYST].run(state)
            except AgentExecutionError as exc:
                span.record_exception(exc)
                state.errors.append(f"Analyst error: {exc}")
                state.record_route("supervisor")
                return state

    def _node_writer(self, state: ResearchState) -> ResearchState:
        logger.info("Writer — producing final report")
        with self._tracer.start_as_current_span("writer.run") as span:
            try:
                return self._agents[AgentName.WRITER].run(state)
            except AgentExecutionError as exc:
                span.record_exception(exc)
                state.errors.append(f"Writer error: {exc}")
                state.record_route("supervisor")
                return state

    def _node_critic(self, state: ResearchState) -> ResearchState:
        logger.info("Critic — reviewing final report")
        with self._tracer.start_as_current_span("critic.run") as span:
            try:
                return self._agents[AgentName.CRITIC].run(state)
            except AgentExecutionError as exc:
                span.record_exception(exc)
                state.errors.append(f"Critic error: {exc}")
                return state

    # ------------------------------------------------------------------
    # Router
    # ------------------------------------------------------------------

    @staticmethod
    def _router(state: ResearchState) -> str:
        """Return the next node based on the supervisor's last route."""
        if not state.route_history:
            return END
        last_route = state.route_history[-1]
        # Map route strings to agent names
        route_map: dict[str, str] = {
            "researcher": AgentName.RESEARCHER,
            "analyst": AgentName.ANALYST,
            "writer": AgentName.WRITER,
            "critic": AgentName.CRITIC,
            "done": END,
        }
        return route_map.get(last_route, END)