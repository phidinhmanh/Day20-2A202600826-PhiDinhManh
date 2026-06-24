"""Critic agent — optional quality check on the final answer."""

from __future__ import annotations

from pydantic import BaseModel, Field

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.state import ResearchState


class _CriticResult(BaseModel):
    """Validated schema for the LLM critic response."""

    score: int = Field(default=5, ge=1, le=10)
    issues: list[str] = Field(default_factory=list)
    needs_revision: bool = False
    feedback: str = ""


class CriticAgent(BaseAgent):
    """Reviews the final answer for quality, clarity, and completeness.

    This is an *optional* pass — it runs after the writer and can request
    revisions if the quality is below a threshold.
    """

    name = "critic"

    CRITIC_SYSTEM_PROMPT = (
        "You are a quality reviewer. Evaluate the final report for:\n"
        "1. Does it directly answer the original query?\n"
        "2. Is it well-structured with clear sections?\n"
        "3. Are claims supported by evidence/citations?\n"
        "4. Is the writing clear and professional?\n"
        "5. Are there any factual errors or omissions?\n\n"
        "Respond with a JSON object:\n"
        '{"score": <1-10>, "issues": ["list", "of", "issues"], '
        '"needs_revision": <true|false>, "feedback": "summary"}'
    )

    def run(self, state: ResearchState) -> ResearchState:
        """Evaluate final answer quality and optionally request revision."""
        if not state.final_answer:
            state.errors.append("Critic: no final answer to review")
            return state

        user_prompt = (
            f"Original query: {state.request.query}\n\n"
            f"Final report:\n{state.final_answer}"
        )

        try:
            raw = self._call_structured(
                self.CRITIC_SYSTEM_PROMPT,
                user_prompt,
            )
            # Validate and coerce LLM output — guards against bad types/values
            result = _CriticResult.model_validate(raw)
            state.add_trace_event(
                "critic_review",
                {
                    "score": result.score,
                    "issues": result.issues,
                    "needs_revision": result.needs_revision,
                    "feedback": result.feedback,
                },
            )

            if result.needs_revision and state.iteration < state.request.max_iterations:
                # Reset both the final answer and analysis so the full
                # writer → (optionally analyst) loop can produce a better result
                state.record_route("writer")
                state.final_answer = None
                state.analysis_notes = None  # force analyst to re-run if needed
                state.errors.append(
                    f"Critic rejected (score={result.score}/10): "
                    f"{result.feedback[:200]}"
                )
            else:
                state.record_route("done")

        except Exception as exc:
            raise AgentExecutionError(f"Critic agent failed: {exc}") from exc

        return state