"""
Benchmark runner: Single-Agent vs Multi-Agent Research Lab
==========================================================
- Gọi LiteLLM proxy (OpenAI-compatible) tại OLLAMA_BASE_URL
- Chạy 3 query cho cả baseline (single-agent) và multi-agent
- Đo latency, token usage, quality heuristic
- Sinh báo cáo HTML đẹp với tracing timeline, so sánh prompt, kết quả
"""

from __future__ import annotations

import html
import json
import os
import sys
import time
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Thêm src vào path
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from openai import OpenAI  # noqa: E402  (installed via pyproject.toml extras)
from jinja2 import Template  # noqa: E402

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:20128/v1").rstrip("/v1")
if not BASE_URL.endswith("/v1"):
    BASE_URL = BASE_URL + "/v1"
MODEL = os.environ.get("OLLAMA_MODEL", "gemini/gemini-3.1-flash-lite-preview")
PROMPTS_DIR = SRC / "multi_agent_research_lab" / "prompts"

BENCHMARK_QUERIES = [
    "What are the key architectural differences between single-agent and multi-agent LLM systems?",
    "How does Retrieval-Augmented Generation (RAG) improve LLM accuracy and reduce hallucinations?",
    "What are best practices for prompt engineering in chain-of-thought reasoning?",
]

client = OpenAI(base_url=BASE_URL, api_key="dummy")

# ---------------------------------------------------------------------------
# Mock search data (same corpus as MockSearchTool)
# ---------------------------------------------------------------------------
from multi_agent_research_lab.tools.mock_search import MockSearchTool  # noqa: E402

_mock_tool = MockSearchTool()

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class StepTrace:
    agent: str
    system_prompt: str
    user_prompt: str
    response: str
    input_tokens: int
    output_tokens: int
    latency_s: float

@dataclass
class RunResult:
    mode: str           # "single-agent" | "multi-agent"
    query: str
    final_answer: str
    steps: list[StepTrace] = field(default_factory=list)
    total_latency_s: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    quality_score: float = 0.0
    errors: list[str] = field(default_factory=list)

# ---------------------------------------------------------------------------
# LLM helper
# ---------------------------------------------------------------------------

def call_llm(system: str, user: str, agent_name: str = "llm") -> StepTrace:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0.3,
        max_tokens=2048,
    )
    latency = time.perf_counter() - t0
    content = resp.choices[0].message.content or ""
    usage = resp.usage
    return StepTrace(
        agent=agent_name,
        system_prompt=system,
        user_prompt=user,
        response=content,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        latency_s=round(latency, 2),
    )

# ---------------------------------------------------------------------------
# Single-agent baseline
# ---------------------------------------------------------------------------

def run_single_agent(query: str) -> RunResult:
    result = RunResult(mode="single-agent", query=query, final_answer="")
    system = "You are a research assistant. Produce a comprehensive, well-structured research report in Markdown."
    user = f"Research the following topic and write a 500-800 word report:\n\n{query}"

    step = call_llm(system, user, agent_name="single-agent")
    result.steps.append(step)
    result.final_answer = step.response
    result.total_latency_s = step.latency_s
    result.total_input_tokens = step.input_tokens
    result.total_output_tokens = step.output_tokens
    result.quality_score = _quality(result)
    return result

# ---------------------------------------------------------------------------
# Multi-agent pipeline
# ---------------------------------------------------------------------------

def run_multi_agent(query: str) -> RunResult:
    result = RunResult(mode="multi-agent", query=query, final_answer="")
    sources = _mock_tool.run(query, max_results=5)

    # ── Step 1: Researcher ────────────────────────────────────────────────
    researcher_tmpl = Template((PROMPTS_DIR / "researcher.jinja2").read_text(encoding="utf-8"))
    r_user = researcher_tmpl.render(query=query, sources=sources)
    r_system = (
        "You are a thorough research assistant. "
        "Produce well-structured research notes with citations drawn from the provided sources."
    )
    r_step = call_llm(r_system, r_user, agent_name="researcher")
    result.steps.append(r_step)
    research_notes = r_step.response

    # ── Step 2: Analyst ───────────────────────────────────────────────────
    analyst_tmpl = Template((PROMPTS_DIR / "analyst.jinja2").read_text(encoding="utf-8"))
    a_user = analyst_tmpl.render(query=query, research_notes=research_notes)
    a_system = (
        "You are a critical analyst. Evaluate evidence, identify patterns, "
        "and provide actionable insights. Be objective and thorough."
    )
    a_step = call_llm(a_system, a_user, agent_name="analyst")
    result.steps.append(a_step)
    analysis_notes = a_step.response

    # ── Step 3: Writer ────────────────────────────────────────────────────
    writer_tmpl = Template((PROMPTS_DIR / "writer.jinja2").read_text(encoding="utf-8"))
    w_user = writer_tmpl.render(
        query=query,
        analysis_notes=analysis_notes,
        research_notes=research_notes,
        audience="technical learners",
    )
    w_system = (
        "You are a professional writer. Synthesize the analysis into a "
        "clear, engaging, well-structured report. Use Markdown formatting."
    )
    w_step = call_llm(w_system, w_user, agent_name="writer")
    result.steps.append(w_step)
    result.final_answer = w_step.response

    result.total_latency_s  = round(sum(s.latency_s for s in result.steps), 2)
    result.total_input_tokens  = sum(s.input_tokens  for s in result.steps)
    result.total_output_tokens = sum(s.output_tokens for s in result.steps)
    result.quality_score = _quality(result)
    return result

# ---------------------------------------------------------------------------
# Quality heuristic
# ---------------------------------------------------------------------------

def _quality(r: RunResult) -> float:
    score = 5.0
    words = len(r.final_answer.split())
    if words >= 100: score += 1.0
    if words >= 300: score += 1.0
    if words >= 500: score += 0.5
    # Multi-agent bonus: has intermediate steps
    if len(r.steps) >= 3: score += 1.5
    score -= min(len(r.errors) * 1.0, 3.0)
    return max(0.0, min(10.0, round(score, 1)))

# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------

AGENT_COLORS = {
    "single-agent": "#6366f1",
    "researcher":   "#0ea5e9",
    "analyst":      "#f59e0b",
    "writer":       "#10b981",
    "critic":       "#ef4444",
}

def _color(agent: str) -> str:
    return AGENT_COLORS.get(agent, "#94a3b8")

def _bar(value: float, max_val: float, color: str) -> str:
    pct = min(100, int(value / max_val * 100)) if max_val else 0
    return f'<div class="bar" style="width:{pct}%;background:{color}"></div>'

def _escape(text: str) -> str:
    return html.escape(text or "")

def _short(text: str, n: int = 300) -> str:
    return textwrap.shorten(text, width=n, placeholder="…")

def build_html(all_results: list[RunResult]) -> str:
    # Group by query
    queries = list(dict.fromkeys(r.query for r in all_results))
    single = {r.query: r for r in all_results if r.mode == "single-agent"}
    multi  = {r.query: r for r in all_results if r.mode == "multi-agent"}

    max_latency = max((r.total_latency_s for r in all_results), default=1)
    max_tokens  = max((r.total_input_tokens + r.total_output_tokens for r in all_results), default=1)

    # ── Summary rows ──
    summary_rows = ""
    for q in queries:
        s = single.get(q)
        m = multi.get(q)
        for r in [s, m]:
            if not r: continue
            badge_color = "#6366f1" if r.mode == "single-agent" else "#10b981"
            tok = r.total_input_tokens + r.total_output_tokens
            summary_rows += f"""
            <tr>
              <td><span class="badge" style="background:{badge_color}">{r.mode}</span></td>
              <td class="query-cell" title="{_escape(r.query)}">{_escape(_short(r.query, 70))}</td>
              <td>{r.total_latency_s:.1f}s
                  {_bar(r.total_latency_s, max_latency, _color(r.mode))}</td>
              <td>{tok:,}
                  {_bar(tok, max_tokens, _color(r.mode))}</td>
              <td>{r.total_input_tokens:,} / {r.total_output_tokens:,}</td>
              <td><span class="score" style="--s:{r.quality_score*10:.0f}%">{r.quality_score}/10</span></td>
              <td>{len(r.steps)}</td>
              <td>{'<span class="err">'+str(len(r.errors))+'</span>' if r.errors else '<span class="ok">0</span>'}</td>
            </tr>"""

    # ── Per-query detail cards ──
    detail_cards = ""
    for qi, q in enumerate(queries):
        s = single.get(q)
        m = multi.get(q)
        detail_cards += f"""
        <section class="query-section" id="q{qi}">
          <h2 class="query-title">
            <span class="qnum">Q{qi+1}</span>
            {_escape(q)}
          </h2>
          <div class="compare-grid">
            {_result_card(s, "single-agent") if s else ""}
            {_result_card(m, "multi-agent") if m else ""}
          </div>
          {_trace_timeline(m, qi) if m else ""}
        </section>"""

    # ── Agent role table (from design_template) ──
    agent_roles_html = """
    <table class="agent-table">
      <thead><tr><th>Agent</th><th>Responsibility</th><th>Input</th><th>Output</th><th>Failure Mode</th></tr></thead>
      <tbody>
        <tr>
          <td><span class="agent-chip" style="background:#6366f1">Supervisor</span></td>
          <td>Route work to the correct agent; detect cycles; enforce max_iterations</td>
          <td>ResearchState</td>
          <td>Updated route_history</td>
          <td>LLM routing fallback loops → forced "done"</td>
        </tr>
        <tr>
          <td><span class="agent-chip" style="background:#0ea5e9">Researcher</span></td>
          <td>Invoke search tools, gather sources, synthesise research notes</td>
          <td>query + tools</td>
          <td>research_notes, sources</td>
          <td>Tool failure → non-fatal, continues with partial results</td>
        </tr>
        <tr>
          <td><span class="agent-chip" style="background:#f59e0b">Analyst</span></td>
          <td>Critically analyse research notes, identify patterns & gaps</td>
          <td>research_notes</td>
          <td>analysis_notes</td>
          <td>Missing research_notes → re-routes to researcher</td>
        </tr>
        <tr>
          <td><span class="agent-chip" style="background:#10b981">Writer</span></td>
          <td>Synthesise analysis into a polished Markdown report</td>
          <td>analysis_notes + research_notes</td>
          <td>final_answer</td>
          <td>Missing analysis_notes → re-routes to analyst</td>
        </tr>
        <tr>
          <td><span class="agent-chip" style="background:#ef4444">Critic</span></td>
          <td>Score final report quality (1-10); request revision if score &lt; threshold</td>
          <td>final_answer</td>
          <td>score, feedback, needs_revision</td>
          <td>Score always low → max_iterations cap prevents infinite loop</td>
        </tr>
      </tbody>
    </table>"""

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Multi-Agent Research Lab — Benchmark Report</title>
<style>
  :root {{
    --bg: #0f172a; --surface: #1e293b; --surface2: #273549;
    --border: #334155; --text: #e2e8f0; --muted: #94a3b8;
    --accent: #6366f1; --green: #10b981; --yellow: #f59e0b;
    --red: #ef4444; --blue: #0ea5e9;
    --font: 'Inter', system-ui, sans-serif;
    --mono: 'JetBrains Mono', 'Fira Code', monospace;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    background: var(--bg); color: var(--text); font-family: var(--font);
    font-size: 14px; line-height: 1.6;
  }}

  /* ── Header ── */
  .header {{
    background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 50%, #042f2e 100%);
    padding: 48px 32px 32px; border-bottom: 1px solid var(--border);
  }}
  .header h1 {{ font-size: 2.2rem; font-weight: 800; letter-spacing: -0.5px; }}
  .header h1 span {{ color: var(--accent); }}
  .header .subtitle {{ color: var(--muted); margin-top: 6px; font-size: 0.95rem; }}
  .meta-chips {{ display: flex; gap: 10px; margin-top: 18px; flex-wrap: wrap; }}
  .meta-chip {{
    background: rgba(99,102,241,.15); border: 1px solid rgba(99,102,241,.3);
    border-radius: 20px; padding: 4px 14px; font-size: 0.82rem; color: #a5b4fc;
  }}

  /* ── Nav ── */
  .nav {{
    position: sticky; top: 0; z-index: 100;
    background: rgba(15,23,42,.9); backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
    padding: 10px 32px; display: flex; gap: 24px; align-items: center;
  }}
  .nav a {{ color: var(--muted); text-decoration: none; font-size: 0.85rem; transition: color .2s; }}
  .nav a:hover {{ color: var(--text); }}

  /* ── Layout ── */
  .container {{ max-width: 1280px; margin: 0 auto; padding: 32px; }}
  section.query-section {{ margin-bottom: 64px; }}

  /* ── Typography ── */
  h2 {{ font-size: 1.3rem; font-weight: 700; margin-bottom: 20px; }}
  h3 {{ font-size: 1rem; font-weight: 600; color: var(--muted); margin-bottom: 12px; }}
  .section-title {{
    font-size: 1.5rem; font-weight: 700; margin-bottom: 24px;
    padding-bottom: 12px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; gap: 12px;
  }}
  .section-title .icon {{ font-size: 1.4rem; }}

  /* ── Summary table ── */
  .table-wrap {{ overflow-x: auto; border-radius: 12px; border: 1px solid var(--border); }}
  table {{ width: 100%; border-collapse: collapse; }}
  thead tr {{ background: var(--surface2); }}
  th {{ padding: 12px 16px; text-align: left; font-size: 0.8rem; text-transform: uppercase;
        letter-spacing: .05em; color: var(--muted); white-space: nowrap; }}
  td {{ padding: 12px 16px; border-top: 1px solid var(--border); vertical-align: middle; }}
  tr:hover td {{ background: rgba(255,255,255,.03); }}
  .query-cell {{ max-width: 280px; color: var(--muted); font-size: 0.82rem; }}
  .bar {{ height: 4px; border-radius: 2px; margin-top: 5px; min-width: 2px; transition: width .3s; }}
  .badge {{
    display: inline-block; padding: 2px 10px; border-radius: 12px;
    font-size: 0.75rem; font-weight: 600; color: #fff; white-space: nowrap;
  }}
  .score {{
    font-weight: 700; font-size: 1rem;
    background: linear-gradient(90deg, var(--red), var(--yellow), var(--green));
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
  }}
  .ok {{ color: var(--green); font-weight: 600; }}
  .err {{ color: var(--red); font-weight: 600; }}

  /* ── Compare grid ── */
  .compare-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 28px; }}
  @media(max-width:900px) {{ .compare-grid {{ grid-template-columns: 1fr; }} }}
  .result-card {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; padding: 24px; position: relative; overflow: hidden;
  }}
  .result-card::before {{
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
  }}
  .result-card.single::before {{ background: var(--accent); }}
  .result-card.multi::before  {{ background: var(--green); }}
  .card-header {{
    display: flex; align-items: center; justify-content: space-between; margin-bottom: 16px;
  }}
  .card-mode {{ font-weight: 700; font-size: 0.95rem; }}
  .card-stats {{ display: flex; gap: 16px; font-size: 0.8rem; color: var(--muted); }}
  .card-stat span {{ font-weight: 600; color: var(--text); }}
  .answer-box {{
    background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
    padding: 16px; font-size: 0.82rem; color: #cbd5e1; line-height: 1.7;
    max-height: 360px; overflow-y: auto; white-space: pre-wrap; font-family: var(--mono);
  }}
  .answer-box::-webkit-scrollbar {{ width: 6px; }}
  .answer-box::-webkit-scrollbar-track {{ background: transparent; }}
  .answer-box::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 3px; }}

  /* ── Query title ── */
  .query-title {{
    display: flex; align-items: flex-start; gap: 14px;
    font-size: 1.15rem; font-weight: 700; margin-bottom: 24px; line-height: 1.4;
  }}
  .qnum {{
    background: var(--accent); color: #fff; border-radius: 8px;
    padding: 2px 10px; font-size: 0.85rem; white-space: nowrap; flex-shrink: 0;
    margin-top: 2px;
  }}

  /* ── Timeline ── */
  .timeline-title {{ font-size: 1rem; font-weight: 700; margin-bottom: 16px; color: var(--muted); }}
  .timeline {{ position: relative; padding-left: 32px; }}
  .timeline::before {{
    content: ''; position: absolute; left: 10px; top: 0; bottom: 0;
    width: 2px; background: var(--border);
  }}
  .tl-step {{ position: relative; margin-bottom: 20px; }}
  .tl-dot {{
    position: absolute; left: -28px; top: 12px; width: 12px; height: 12px;
    border-radius: 50%; border: 2px solid var(--bg);
  }}
  .tl-card {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; overflow: hidden;
  }}
  .tl-header {{
    padding: 12px 16px; display: flex; align-items: center; gap: 10px;
    border-bottom: 1px solid var(--border);
  }}
  .tl-agent {{ font-weight: 700; font-size: 0.9rem; }}
  .tl-meta {{ margin-left: auto; display: flex; gap: 12px; font-size: 0.78rem; color: var(--muted); }}
  .tl-meta span {{ color: var(--text); font-weight: 600; }}
  .tl-body {{ padding: 0; }}
  .tl-section {{ border-top: 1px solid var(--border); }}
  .tl-section-head {{
    padding: 8px 16px; font-size: 0.75rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: .05em; color: var(--muted);
    cursor: pointer; display: flex; align-items: center; gap: 6px; user-select: none;
    background: rgba(255,255,255,.02);
  }}
  .tl-section-head:hover {{ background: rgba(255,255,255,.05); }}
  .tl-section-content {{
    padding: 12px 16px; font-size: 0.78rem; color: #94a3b8;
    line-height: 1.65; white-space: pre-wrap; font-family: var(--mono);
    background: var(--bg); display: none; max-height: 300px; overflow-y: auto;
  }}
  .tl-section-content.open {{ display: block; }}
  .toggle-icon {{ transition: transform .2s; }}
  .tl-section-head.active .toggle-icon {{ transform: rotate(90deg); }}

  /* ── Agent roles ── */
  .agent-table {{ width: 100%; border-collapse: collapse; }}
  .agent-table th, .agent-table td {{ padding: 12px 14px; border: 1px solid var(--border); text-align: left; }}
  .agent-table thead tr {{ background: var(--surface2); }}
  .agent-table td {{ background: var(--surface); font-size: 0.82rem; }}
  .agent-chip {{
    display: inline-block; padding: 2px 12px; border-radius: 12px;
    color: #fff; font-weight: 600; font-size: 0.8rem;
  }}

  /* ── Routing diagram ── */
  .routing-diagram {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; padding: 32px; margin-bottom: 32px;
    display: flex; flex-direction: column; align-items: center; gap: 8px;
  }}
  .flow-row {{ display: flex; align-items: center; gap: 12px; }}
  .flow-node {{
    padding: 10px 20px; border-radius: 10px; font-weight: 700;
    font-size: 0.85rem; color: #fff; min-width: 110px; text-align: center;
  }}
  .flow-arrow {{ color: var(--muted); font-size: 1.4rem; }}
  .flow-branch {{ font-size: 0.72rem; color: var(--muted); font-style: italic; }}

  /* ── Scrollbar ── */
  ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
  ::-webkit-scrollbar-track {{ background: var(--bg); }}
  ::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 4px; }}

  /* ── Guardrails ── */
  .guardrail-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px,1fr)); gap: 16px; }}
  .guardrail-card {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 20px;
  }}
  .guardrail-card h4 {{ font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; }}
  .guardrail-card p {{ font-size: 0.9rem; font-weight: 600; }}
</style>
</head>
<body>

<div class="header">
  <h1>Multi-Agent Research Lab<br><span>Benchmark Report</span></h1>
  <p class="subtitle">Single-Agent Baseline vs Multi-Agent Pipeline — với OTel Tracing & Prompt Inspector</p>
  <div class="meta-chips">
    <span class="meta-chip">🤖 Model: {MODEL}</span>
    <span class="meta-chip">📊 {len(BENCHMARK_QUERIES)} Queries</span>
    <span class="meta-chip">🔁 2 Modes</span>
    <span class="meta-chip">📅 {{TIMESTAMP}}</span>
  </div>
</div>

<nav class="nav">
  <a href="#design">📐 Design</a>
  <a href="#summary">📊 Summary</a>
  <a href="#details">🔍 Details & Tracing</a>
  <a href="#routing">🗺 Routing</a>
  <a href="#guardrails">🛡 Guardrails</a>
</nav>

<div class="container">

<!-- ══════════════════════════════════════════════════════
     SECTION 1: DESIGN TEMPLATE
════════════════════════════════════════════════════════ -->
<section id="design">
  <h2 class="section-title"><span class="icon">📐</span> System Design</h2>

  <div style="background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:28px;margin-bottom:28px">
    <h3 style="margin-bottom:10px;font-size:1rem;color:var(--text)">Problem Statement</h3>
    <p style="color:var(--muted);line-height:1.8">
      Trả lời các câu hỏi nghiên cứu phức tạp đòi hỏi <strong style="color:var(--text)">thu thập thông tin</strong>,
      <strong style="color:var(--text)">phân tích đa chiều</strong>, và <strong style="color:var(--text)">tổng hợp báo cáo</strong>.
      Một agent đơn lẻ bị giới hạn context window, thiếu khả năng kiểm tra chéo, và dễ bị hallucination.
    </p>
    <h3 style="margin-top:20px;margin-bottom:10px;font-size:1rem;color:var(--text)">Why Multi-Agent?</h3>
    <ul style="color:var(--muted);padding-left:20px;line-height:2">
      <li><strong style="color:var(--text)">Separation of concerns</strong> — Mỗi agent chuyên biệt 1 nhiệm vụ → chất lượng cao hơn</li>
      <li><strong style="color:var(--text)">Tool augmentation</strong> — Researcher gọi search tools, lấy grounding context từ nguồn thực</li>
      <li><strong style="color:var(--text)">Quality gate</strong> — Critic agent có thể reject và yêu cầu revision</li>
      <li><strong style="color:var(--text)">Cycle detection</strong> — Supervisor phát hiện vòng lặp, enforce max_iterations</li>
      <li><strong style="color:var(--text)">Observability</strong> — Mỗi bước đều có OTel span → dễ debug và monitor</li>
    </ul>
  </div>

  <h3 class="section-title" style="font-size:1.1rem"><span class="icon">🤝</span> Agent Roles</h3>
  {agent_roles_html}
</section>

<!-- ══════════════════════════════════════════════════════
     SECTION 2: SUMMARY TABLE
════════════════════════════════════════════════════════ -->
<section id="summary" style="margin-top:64px">
  <h2 class="section-title"><span class="icon">📊</span> Benchmark Summary</h2>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Mode</th><th>Query</th><th>Latency</th>
          <th>Total Tokens</th><th>In / Out</th>
          <th>Quality</th><th>Steps</th><th>Errors</th>
        </tr>
      </thead>
      <tbody>
        {summary_rows}
      </tbody>
    </table>
  </div>
</section>

<!-- ══════════════════════════════════════════════════════
     SECTION 3: DETAILED RESULTS + TRACING
════════════════════════════════════════════════════════ -->
<section id="details" style="margin-top:64px">
  <h2 class="section-title"><span class="icon">🔍</span> Per-Query Details & Agent Tracing</h2>
  {detail_cards}
</section>

<!-- ══════════════════════════════════════════════════════
     SECTION 4: ROUTING DIAGRAM
════════════════════════════════════════════════════════ -->
<section id="routing" style="margin-top:64px">
  <h2 class="section-title"><span class="icon">🗺</span> Routing Policy</h2>
  <div class="routing-diagram">
    <div class="flow-row">
      <div class="flow-node" style="background:#1e293b;border:2px dashed #475569">START</div>
      <span class="flow-arrow">→</span>
      <div class="flow-node" style="background:#6366f1">Supervisor</div>
    </div>
    <div class="flow-branch" style="margin-left:170px">Rule-based (priority 1) → LLM fallback (priority 4)</div>
    <div class="flow-row" style="gap:8px;flex-wrap:wrap;justify-content:center">
      <div class="flow-node" style="background:#0ea5e9">Researcher</div>
      <span class="flow-arrow">→</span>
      <div class="flow-node" style="background:#6366f1">Supervisor</div>
      <span class="flow-arrow">→</span>
      <div class="flow-node" style="background:#f59e0b">Analyst</div>
      <span class="flow-arrow">→</span>
      <div class="flow-node" style="background:#6366f1">Supervisor</div>
      <span class="flow-arrow">→</span>
      <div class="flow-node" style="background:#10b981">Writer</div>
      <span class="flow-arrow">→</span>
      <div class="flow-node" style="background:#6366f1">Supervisor</div>
    </div>
    <div class="flow-row">
      <div class="flow-node" style="background:#ef4444">Critic (optional)</div>
      <span class="flow-arrow">→</span>
      <div class="flow-node" style="background:#1e293b;border:2px dashed #475569">END</div>
    </div>
    <p style="color:var(--muted);font-size:0.8rem;margin-top:16px;text-align:center">
      Cycle detected (same agent 3× in a row) → force route to next unvisited agent<br>
      Max iterations reached → force "done"
    </p>
  </div>
</section>

<!-- ══════════════════════════════════════════════════════
     SECTION 5: GUARDRAILS
════════════════════════════════════════════════════════ -->
<section id="guardrails" style="margin-top:64px;margin-bottom:64px">
  <h2 class="section-title"><span class="icon">🛡</span> Guardrails & Reliability</h2>
  <div class="guardrail-grid">
    <div class="guardrail-card">
      <h4>Max Iterations</h4>
      <p style="color:var(--blue)">10 (configurable)</p>
      <p style="color:var(--muted);font-size:0.78rem;margin-top:6px">Prevents infinite routing loops; triggers "done" with error log</p>
    </div>
    <div class="guardrail-card">
      <h4>Timeout</h4>
      <p style="color:var(--yellow)">120s per LLM call</p>
      <p style="color:var(--muted);font-size:0.78rem;margin-top:6px">Tenacity retry (3×, exp backoff 1-10s) on transient errors</p>
    </div>
    <div class="guardrail-card">
      <h4>Cycle Detection</h4>
      <p style="color:var(--green)">3 consecutive repeats</p>
      <p style="color:var(--muted);font-size:0.78rem;margin-top:6px">Supervisor detects stall, routes to next unvisited agent</p>
    </div>
    <div class="guardrail-card">
      <h4>Tool Failure Fallback</h4>
      <p style="color:var(--accent)">Non-fatal</p>
      <p style="color:var(--muted);font-size:0.78rem;margin-top:6px">Search tool errors are logged; LLM continues with partial/no context</p>
    </div>
    <div class="guardrail-card">
      <h4>LLM Output Validation</h4>
      <p style="color:var(--red)">Pydantic schema</p>
      <p style="color:var(--muted);font-size:0.78rem;margin-top:6px">Critic output validated: score ∈ [1,10], needs_revision: bool</p>
    </div>
    <div class="guardrail-card">
      <h4>PII Redaction</h4>
      <p style="color:var(--muted)">Email, Phone, Card</p>
      <p style="color:var(--muted);font-size:0.78rem;margin-top:6px">OTel span events auto-redact PII patterns before recording</p>
    </div>
  </div>
</section>

</div><!-- /container -->

<script>
// Toggle prompt sections
document.querySelectorAll('.tl-section-head').forEach(btn => {{
  btn.addEventListener('click', () => {{
    const content = btn.nextElementSibling;
    const isOpen = content.classList.toggle('open');
    btn.classList.toggle('active', isOpen);
  }});
}});
</script>
</body>
</html>"""


def _result_card(r: RunResult, css_class: str) -> str:
    badge_color = "#6366f1" if r.mode == "single-agent" else "#10b981"
    tok = r.total_input_tokens + r.total_output_tokens
    return f"""
    <div class="result-card {css_class}">
      <div class="card-header">
        <span class="card-mode" style="color:{'#a5b4fc' if css_class=='single' else '#6ee7b7'}">
          {'🤖' if css_class=='single' else '🤝'} {r.mode.title()}
        </span>
        <span class="badge" style="background:{badge_color}">{r.quality_score}/10</span>
      </div>
      <div class="card-stats">
        <div>⏱ <span>{r.total_latency_s:.1f}s</span></div>
        <div>🪙 <span>{tok:,}</span> tokens</div>
        <div>📋 <span>{len(r.steps)}</span> steps</div>
      </div>
      <h3 style="margin-top:16px;margin-bottom:8px">Final Answer</h3>
      <div class="answer-box">{_escape(r.final_answer)}</div>
    </div>"""


def _trace_timeline(r: RunResult, qi: int) -> str:
    if not r.steps:
        return ""
    items = ""
    for si, step in enumerate(r.steps):
        dot_color = _color(step.agent)
        items += f"""
        <div class="tl-step">
          <div class="tl-dot" style="background:{dot_color}"></div>
          <div class="tl-card">
            <div class="tl-header">
              <div class="tl-dot" style="background:{dot_color};position:static;width:10px;height:10px;flex-shrink:0"></div>
              <span class="tl-agent" style="color:{dot_color}">{step.agent.upper()}</span>
              <div class="tl-meta">
                <div>⏱ <span>{step.latency_s}s</span></div>
                <div>↑ <span>{step.input_tokens}</span></div>
                <div>↓ <span>{step.output_tokens}</span></div>
              </div>
            </div>
            <div class="tl-body">
              <div class="tl-section">
                <div class="tl-section-head" id="s{qi}-{si}-sys">
                  <span class="toggle-icon">▶</span> SYSTEM PROMPT
                  <span style="margin-left:auto;font-weight:400;font-size:0.7rem">{len(step.system_prompt)} chars</span>
                </div>
                <div class="tl-section-content">{_escape(step.system_prompt)}</div>
              </div>
              <div class="tl-section">
                <div class="tl-section-head" id="s{qi}-{si}-usr">
                  <span class="toggle-icon">▶</span> USER PROMPT
                  <span style="margin-left:auto;font-weight:400;font-size:0.7rem">{len(step.user_prompt)} chars</span>
                </div>
                <div class="tl-section-content">{_escape(step.user_prompt)}</div>
              </div>
              <div class="tl-section">
                <div class="tl-section-head" id="s{qi}-{si}-res">
                  <span class="toggle-icon">▶</span> RESPONSE
                  <span style="margin-left:auto;font-weight:400;font-size:0.7rem">{len(step.response)} chars · {step.output_tokens} tokens</span>
                </div>
                <div class="tl-section-content">{_escape(step.response)}</div>
              </div>
            </div>
          </div>
        </div>"""

    return f"""
    <div>
      <div class="timeline-title">🔍 Agent Execution Trace — Multi-Agent</div>
      <div class="timeline">{items}</div>
    </div>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"\n{'='*60}")
    print(f"  Multi-Agent Research Lab — Benchmark Runner")
    print(f"  Model: {MODEL}")
    print(f"  Endpoint: {BASE_URL}")
    print(f"  Queries: {len(BENCHMARK_QUERIES)}")
    print(f"{'='*60}\n")

    all_results: list[RunResult] = []

    for qi, query in enumerate(BENCHMARK_QUERIES):
        print(f"\n[Query {qi+1}/{len(BENCHMARK_QUERIES)}] {query[:70]}...")

        # Single-agent
        print(f"  >> Single-agent... ", end="", flush=True)
        try:
            sr = run_single_agent(query)
            print(f"OK {sr.total_latency_s:.1f}s | quality={sr.quality_score}")
            all_results.append(sr)
        except Exception as e:
            print(f"FAILED: {e}")

        # Multi-agent
        print(f"  >> Multi-agent...  ", end="", flush=True)
        try:
            mr = run_multi_agent(query)
            steps_info = " -> ".join(s.agent for s in mr.steps)
            print(f"OK {mr.total_latency_s:.1f}s | {steps_info} | quality={mr.quality_score}")
            all_results.append(mr)
        except Exception as e:
            print(f"FAILED: {e}")

    # Build HTML
    print(f"\n\n{'─'*60}")
    print("  Building HTML report...")

    html_content = build_html(all_results)
    html_content = html_content.replace("{TIMESTAMP}", timestamp)
    html_content = html_content.replace("{MODEL}", MODEL)

    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "benchmark_report.html"
    out_path.write_text(html_content, encoding="utf-8")

    print(f"  ✓ Report saved: {out_path}")
    print(f"\n{'='*60}")
    print(f"  DONE — open: file:///{out_path.as_posix()}")
    print(f"{'='*60}\n")

    # Print quick summary
    print(f"{'Mode':<20} {'Query':>3} {'Latency':>10} {'Tokens':>10} {'Quality':>8}")
    print("─"*60)
    for r in all_results:
        q_idx = BENCHMARK_QUERIES.index(r.query) + 1
        tok = r.total_input_tokens + r.total_output_tokens
        print(f"{r.mode:<20} Q{q_idx:>2}  {r.total_latency_s:>8.1f}s {tok:>10,} {r.quality_score:>8.1f}")


if __name__ == "__main__":
    main()
