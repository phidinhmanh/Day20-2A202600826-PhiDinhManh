"""CLI entrypoint for the multi-agent research lab.

Usage:
    python -m multi_agent_research_lab.cli multi-agent --query "your query"
    python -m multi_agent_research_lab.cli baseline --query "your query"
"""

from __future__ import annotations

import logging
import signal
import sys
from typing import Optional

import typer
from opentelemetry.sdk.trace import TracerProvider
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table

from multi_agent_research_lab.core.config import Settings, get_settings
from multi_agent_research_lab.core.schemas import ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import run_benchmark
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability import init_observability, shutdown_tracing
from multi_agent_research_lab.services import create_llm_client

app = typer.Typer(
    name="malab",
    help="Multi-Agent Research Lab — Ollama + OpenTelemetry demo",
)
console = Console()

logger = logging.getLogger(__name__)

# Global reference for graceful shutdown
_tracer_provider: TracerProvider | None = None


# ------------------------------------------------------------------
# CLI commands
# ------------------------------------------------------------------

@app.command()
def multi_agent(
    query: str = typer.Option(..., "--query", "-q", help="Research query"),
    model: str = typer.Option(None, "--model", "-m", help="Override Ollama model"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate config without running"),
    enable_critic: bool = typer.Option(True, "--critic/--no-critic", help="Enable critic agent"),
) -> None:
    """Run the multi-agent research workflow."""
    _setup(verbose)
    settings = _override_model(model)
    if dry_run:
        console.print("[green]Dry-run: configuration is valid[/green]")
        raise typer.Exit()

    try:
        _run_multi_agent(settings, query, enable_critic)
    except Exception as exc:
        console.print(f"[red]Workflow failed: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    finally:
        _shutdown()


@app.command()
def baseline(
    query: str = typer.Option(..., "--query", "-q", help="Research query"),
    model: str = typer.Option(None, "--model", "-m", help="Override Ollama model"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate config without running"),
) -> None:
    """Run a single-agent (baseline) research workflow."""
    _setup(verbose)
    settings = _override_model(model)
    if dry_run:
        console.print("[green]Dry-run: configuration is valid[/green]")
        raise typer.Exit()

    try:
        _run_baseline(settings, query)
    except Exception as exc:
        console.print(f"[red]Baseline failed: {exc}[/red]")
        raise typer.Exit(code=1) from exc
    finally:
        _shutdown()


# ------------------------------------------------------------------
# Internals
# ------------------------------------------------------------------

def _setup(verbose: bool) -> None:
    """Initialize observability and signal handlers."""
    settings = get_settings()
    if verbose:
        settings.log_level = "DEBUG"

    global _tracer_provider
    _tracer_provider = init_observability(settings)

    # Graceful shutdown on SIGINT/SIGTERM
    signal.signal(signal.SIGINT, lambda *_: (_shutdown(), sys.exit(0)))
    signal.signal(signal.SIGTERM, lambda *_: (_shutdown(), sys.exit(0)))


def _override_model(model: str | None) -> Settings:
    if model is None:
        return get_settings()
    settings = get_settings()
    settings.ollama_model = model
    return settings


def _shutdown() -> None:
    """Flush and shutdown the OTel tracer provider."""
    global _tracer_provider
    if _tracer_provider is not None:
        shutdown_tracing(_tracer_provider)
        _tracer_provider = None


def _run_multi_agent(settings: Settings, query_text: str, enable_critic: bool) -> None:
    """Build and run the multi-agent workflow."""
    llm = create_llm_client(settings)
    workflow = MultiAgentWorkflow(llm_client=llm, enable_critic=enable_critic)

    state = ResearchState(
        request=ResearchQuery(query=query_text, max_sources=5, audience="technical learners"),
    )

    with console.status("[bold blue]Running multi-agent research workflow...") as status:
        result = workflow.run(state)

    _print_results(result, "Multi-Agent")


def _run_baseline(settings: Settings, query_text: str) -> None:
    """Run a single-agent baseline using just the writer agent."""
    llm = create_llm_client(settings)

    state = ResearchState(
        request=ResearchQuery(query=query_text, max_sources=1, audience="technical learners"),
    )

    with console.status("[bold blue]Running single-agent baseline...") as status:
        # Simple single-agent: just call Ollama directly once
        response = llm.complete(
            "You are a research assistant. Produce a comprehensive report.",
            f"Research the following topic and write a 500-word report:\n\n{query_text}",
        )
        state.final_answer = response.content

    _print_results(state, "Single-Agent (Baseline)")


def _print_results(state: ResearchState, mode: str) -> None:
    """Pretty-print the workflow results."""
    console.print(Panel(f"[bold]{mode} Research Results[/bold]", border_style="green"))

    # -- Summary table --
    table = Table(title="Workflow Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="yellow")
    table.add_row("Iterations", str(state.iteration))
    table.add_row("Route history", " → ".join(state.route_history) if state.route_history else "N/A")
    table.add_row("Research notes length", f"{len(state.research_notes or '')} chars")
    table.add_row("Analysis notes length", f"{len(state.analysis_notes or '')} chars")
    table.add_row("Final answer length", f"{len(state.final_answer or '')} chars")
    table.add_row("Errors", str(len(state.errors)))
    console.print(table)

    if state.errors:
        console.print("\n[red]Errors:[/red]")
        for err in state.errors:
            console.print(f"  - {err}")

    if state.final_answer:
        console.print("\n[bold]Final Report:[/bold]")
        md = Markdown(state.final_answer)
        console.print(md)


# ------------------------------------------------------------------
# Entrypoint
# ------------------------------------------------------------------

if __name__ == "__main__":
    app()