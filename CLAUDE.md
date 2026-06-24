# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Multi-agent research lab starter (VinUniversity Lab 20). Production-grade skeleton where learners fill in `TODO(student)` markers to build a Supervisor + Researcher + Analyst + (+ optional Critic) + Writer pipeline, benchmark vs a single-agent baseline, and trace via OpenTelemetry. Default LLM is local Ollama; OpenAI provider is stubbed.

## Commands (Makefile wrappers)

```bash
make install          # pip install -e ".[dev,llm]"
make test             # pytest (src on path, quiet)
make lint             # ruff check src tests
make format           # ruff format src tests
make typecheck        # mypy src (strict)

# Single test
pytest tests/test_state.py -q
pytest tests/test_config.py::test_settings_defaults -q

# Run
make run-baseline     # python -m multi_agent_research_lab.cli baseline --query "..."
make run-multi        # python -m multi_agent_research_lab.cli multi-agent --query "..."

# Dry-run (validate config without invoking LLM)
python -m multi_agent_research_lab.cli multi-agent --query "..." --dry-run
```

Script `scripts/check_todos.sh` greps for remaining `TODO(student)` markers.

## Architecture

Layered, dependency-injected. Strict top-down: `cli → graph → agents → services`. No agent imports another agent. All cross-layer contracts are Pydantic models in `core/schemas.py`; mutable workflow state lives in `core/state.py`.

```
cli.py (typer)
  └── graph/workflow.py        # LangGraph StateGraph, conditional routing
       └── agents/{supervisor, researcher, analyst, writer, critic}
            ├── core/state.py  # ResearchState (single source of truth)
            ├── core/config.py # Settings (env, cached)
            ├── core/errors.py # LabError hierarchy
            └── services/llm_client.py  # LLMClient ABC → OllamaClient
                 └── observability/otel_setup.py  # OTel TracerProvider
                      └── observability/trace_helpers.py  # GenAI spans, PII redaction
```

### State machine (`graph/workflow.py`)

LangGraph `StateGraph(ResearchState)` with nodes = agents. Supervisor node → conditional edge → researcher/analyst/writer/critic/END. Worker nodes always return to supervisor. Critic → END (when enabled). Node wrappers (`_node_*`) catch `AgentExecutionError`, append to `state.errors`, force-reroute to supervisor so a single bad agent doesn't kill the run.

### Shared state (`core/state.py`)

`ResearchState` is a Pydantic model passed by value through the graph. Mutated in place via `record_route` / `add_trace_event` / direct field assignment. Fields: `request`, `iteration`, `route_history`, `sources`, `research_notes`, `analysis_notes`, `final_answer`, `agent_results`, `trace`, `errors`. Agents use the field-presence pattern (`if not state.research_notes: ...`) to decide if a prerequisite ran.

### Supervisor routing (`agents/supervisor.py`)

Two-tier strategy, applied in order:

1. `_check_iterations` — stop if `iteration >= request.max_sources + 3`.
2. `_apply_rule_based_routing` — pure field-presence → next of `researcher → analyst → writer → done`. No LLM call on happy path. Skips if agent already in `route_history`.
3. `_detect_cycle` — 3+ identical consecutive routes → force a missing agent.
4. `_apply_llm_routing` — fallback uses `_call_structured` with `prompts/supervisor.jinja2`, JSON parsed; anything not in the allow-list becomes `"done"`.

### Agents

All inherit `BaseAgent` (`agents/base.py`). Constructor takes `LLMClient` + optional `Tracer`. Two helpers: `_call_llm` (text, OTel span `agent.llm_call`) and `_call_structured` (JSON, OTel span `agent.llm_structured`). Each agent loads its Jinja2 prompt from `src/multi_agent_research_lab/prompts/<name>.jinja2` (no inline prompts). Agents own no state besides what they write to `ResearchState`.

### LLM client (`services/`)

`LLMClient` is an ABC (`complete`, `complete_structured`, `get_model_name`). `OllamaClient` is the only concrete impl; uses `ollama` SDK with tenacity retry (3 attempts, exp backoff 1–10s) on `ResponseError | ConnectionError | TimeoutError`, JSON mode for structured, `_health_check` at init. `create_llm_client(settings)` in `services/__init__.py` is the factory; add new providers there. `LLMResponse` is `@dataclass(frozen=True)` with token counts.

### Observability (`observability/`)

- `otel_setup.py` — `init_tracing(settings)` builds a `TracerProvider` with `BatchSpanProcessor` + `ConsoleSpanExporter` (always, for local dev) + optional `OTLPSpanExporter` if `OTEL_EXPORTER_OTLP_ENDPOINT` set. Returns the provider so the CLI can flush on shutdown.
- `trace_helpers.py` — `trace_agent_span` (gen_ai.system="ollama", gen_ai.request.model), `add_llm_events` (prompts/completions as span **events**, not attributes, so they pass through PII redaction), `record_span_error`, `redact_pii` (email/phone/card regexes).
- `tracing.py` is a re-export shim — import from `otel_setup` / `trace_helpers` directly in new code.
- `init_observability(settings)` in `observability/__init__.py` is the single entrypoint called from CLI startup.

### Evaluation (`evaluation/`)

- `benchmark.py` — `run_benchmark(run_name, query, runner, ...)` returns `(ResearchState, BenchmarkMetrics)`. Quality heuristic: +0.5–2.0 for answer length, +1.0 per non-empty notes field, −1.0 per error (cap −3.0), clamped 0–10.
- `report.py` — `render_markdown_report(metrics)` builds a markdown table. Has a hardcoded `mock_data` dict at the bottom — ignore unless you're working on it.
- `BenchmarkMetrics` (in `core/schemas.py`): `latency_seconds`, `estimated_cost_usd` (None for Ollama), `quality_score`, `notes`.

## Config & env (`.env.example`)

`Settings` is `pydantic_settings.BaseSettings`, cached via `get_settings()`. Cross-field validator: `LLM_PROVIDER=openai` requires `OPENAI_API_KEY`; `LLM_PROVIDER=ollama` requires `OLLAMA_BASE_URL`. Note: factory still raises `NotImplementedError` for openai provider — implement `OpenAIClient` in `services/` if needed.

Key vars: `LLM_PROVIDER`, `OLLAMA_BASE_URL` (default `http://localhost:11434`), `OLLAMA_MODEL` (default `llama3.2`), `OLLAMA_TIMEOUT` (10–600s), `OLLAMA_MAX_TOKENS` (64–32768), `OLLAMA_NUM_CTX` (2048–128000), `OLLAMA_TEMPERATURE` (0–2), `OLLAMA_SEED`, `OPENAI_API_KEY`, `TAVILY_API_KEY`, `OTEL_*`, `MAX_ITERATIONS` (1–50), `TIMEOUT_SECONDS` (5–600), `LOG_LEVEL`.

Ollama health check warns (not fails) if `OLLAMA_MODEL` is not in `ollama list` output.

## Tests (`tests/`)

Pytest, src on path (`pyproject.toml [tool.pytest.ini_options]`). Existing tests are scaffolding-level (state, config defaults, report render, supervisor with `FakeLLMClient`). When adding tests, inject `LLMClient` via a fake — never call Ollama in unit tests.

## Production conventions baked in

- Pydantic models for all I/O contracts.
- OTel spans wrap every LLM call with GenAI semantic attributes; prompts stored as events, not attributes.
- PII redaction on prompts/completions before they hit span storage.
- Graceful shutdown: SIGINT/SIGTERM → `_shutdown()` → `force_flush` + `shutdown` on TracerProvider.
- `max_iterations` + `timeout_seconds` enforced in config; supervisor enforces a per-run budget (`max_sources + 3`).
- `tenacity` retry on transient LLM errors; non-retryable errors raise `LLMServiceError`.
- Errors never silently swallowed — agents append to `state.errors` and the workflow continues.
- Typed exceptions: `LabError` → `AgentExecutionError` | `LLMServiceError` | `WorkflowError` | `ValidationError` | `StudentTodoError`.

## Containers

`Dockerfile` builds `python:3.11-slim`, installs `[llm]` extra, sets entrypoint to `python -m multi_agent_research_lab.cli`. `pre-commit` runs ruff (lint+format only — no mypy hook yet).

## Deliverables (per `README.md` / `docs/lab_guide.md`)

Students ship: GitHub repo, trace screenshot, `reports/benchmark_report.md` comparing single vs multi, and a failure-mode writeup. 2-hour milestone split is in `docs/lab_guide.md`; peer-review rubric is in `docs/peer_review_rubric.md`.