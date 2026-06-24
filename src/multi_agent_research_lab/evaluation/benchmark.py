"""Benchmark skeleton for single-agent vs multi-agent comparison.

Collects latency, token usage, estimated cost, quality score, and error rate.
"""

from __future__ import annotations

from time import perf_counter
from typing import Callable

from multi_agent_research_lab.core.schemas import BenchmarkMetrics
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMResponse

Runner = Callable[[str], ResearchState]


def run_benchmark(
    run_name: str,
    query: str,
    runner: Runner,
    total_prompt_tokens: int | None = None,
    total_completion_tokens: int | None = None,
) -> tuple[ResearchState, BenchmarkMetrics]:
    """Measure latency and compute quality/token metrics."""
    started = perf_counter()
    state = runner(query)
    latency = perf_counter() - started

    # -- Quality estimate (simple heuristic based on final answer length & errors) --
    quality = _estimate_quality(state)

    # -- Token cost estimate (Ollama is free, but track for benchmark) --
    cost = _estimate_cost(total_prompt_tokens, total_completion_tokens)

    metrics = BenchmarkMetrics(
        run_name=run_name,
        latency_seconds=round(latency, 2),
        estimated_cost_usd=cost,
        quality_score=quality,
        notes=_build_notes(state),
    )
    return state, metrics


def _estimate_quality(state: ResearchState) -> float:
    """Heuristic quality score 0-10 based on output and errors."""
    score = 5.0  # baseline

    if state.final_answer:
        words = len(state.final_answer.split())
        if words >= 100:
            score += 1.0
        if words >= 300:
            score += 1.0
        if words >= 500:
            score += 0.5

    if state.research_notes:
        score += 1.0
    if state.analysis_notes:
        score += 1.0

    error_penalty = min(len(state.errors) * 1.0, 3.0)
    score -= error_penalty

    return max(0.0, min(10.0, round(score, 1)))


def _estimate_cost(
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> float | None:
    """Estimate cost in USD (Ollama is free, returns 0.0)."""
    if prompt_tokens is None and completion_tokens is None:
        return None
    return 0.0  # Ollama is local → no API cost


def _build_notes(state: ResearchState) -> str:
    """Build human-readable notes about the run."""
    parts = []
    parts.append(f"Iterations: {state.iteration}")
    parts.append(f"Route: {' → '.join(state.route_history)}")
    if state.errors:
        parts.append(f"Errors: {'; '.join(state.errors)}")
    return " | ".join(parts)


# Mock data for agent research
mock_data = {
    "agent_performance": {
        "supervisor": {
            "success_rate": 0.85,
            "decision_quality": "high"
        },
        "researcher": {
            "data_collected": 1200,
            "sources_evaluated": 45
        },
        "analyst": {
            "insights_generated": 3,
            "recommendations": "prioritize RAG optimization"
        },
        "writer": {
            "docs_generated": 7,
            "formats": ["markdown", "pdf", "csv"]
        }
    },
    "benchmark_results": {
        "baseline_latency": "2.3s",
        "mock_accuracy": 0.78
    }
}