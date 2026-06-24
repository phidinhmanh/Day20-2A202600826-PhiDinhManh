import pytest

from multi_agent_research_lab.agents import SupervisorAgent
from multi_agent_research_lab.core.errors import StudentTodoError
from multi_agent_research_lab.core.schemas import ResearchQuery
from multi_agent_research_lab.core.state import ResearchState


class FakeLLMClient:
    """Minimal fake LLM client for testing."""

    def complete(self, system_prompt: str, user_prompt: str):
        from multi_agent_research_lab.services.llm_client import LLMResponse

        return LLMResponse(content="Fake response")

    def complete_structured(self, system_prompt: str, user_prompt: str) -> dict:
        return {"next": "done", "reason": "test"}

    def get_model_name(self) -> str:
        return "fake-model"


def test_supervisor_with_fake_llm() -> None:
    """Supervisor should run without StudentTodoError when given an LLM client."""
    state = ResearchState(request=ResearchQuery(query="Explain multi-agent systems"))
    agent = SupervisorAgent(llm_client=FakeLLMClient())
    result = agent.run(state)
    # First call with no notes should route to researcher
    assert "researcher" in result.route_history
