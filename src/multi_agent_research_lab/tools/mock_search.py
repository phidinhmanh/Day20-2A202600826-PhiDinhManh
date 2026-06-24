"""Mock search tool with realistic, topic-keyed fixture data.

Useful for:
- Unit / integration tests (no network required)
- Demos and lab exercises
- Local development when Ollama is running but internet is unavailable

The mock corpus covers several AI / ML topics that are likely to appear in a
research-lab demo.  Queries are matched by keyword overlap (case-insensitive),
so partial matches work fine.  If no keyword matches, a generic fallback set
is returned.
"""

from __future__ import annotations

import re

from multi_agent_research_lab.core.schemas import SourceDocument
from multi_agent_research_lab.tools.base_tool import BaseTool

# ---------------------------------------------------------------------------
# Fixture data
# ---------------------------------------------------------------------------

_CORPUS: dict[str, list[dict]] = {
    "multi-agent": [
        {
            "title": "Multi-Agent Systems: A Survey",
            "url": "https://arxiv.org/abs/2312.00001",
            "snippet": (
                "Multi-agent systems (MAS) consist of multiple interacting agents "
                "that collaborate or compete to achieve individual or collective goals. "
                "Recent advances in large language models (LLMs) have led to a new "
                "generation of LLM-based multi-agent frameworks such as AutoGen, "
                "CrewAI, and LangGraph."
            ),
            "metadata": {"year": 2023, "citations": 412, "type": "survey"},
        },
        {
            "title": "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation",
            "url": "https://arxiv.org/abs/2308.08155",
            "snippet": (
                "AutoGen is an open-source framework for building multi-agent "
                "conversation systems. It provides customizable and conversable agents "
                "that leverage the strongest capabilities of the most advanced LLMs. "
                "Agents can autonomously perform tasks or involve human input as needed."
            ),
            "metadata": {"year": 2023, "citations": 1823, "type": "paper"},
        },
        {
            "title": "CrewAI: Role-Based AI Agents for Complex Tasks",
            "url": "https://docs.crewai.com",
            "snippet": (
                "CrewAI is a framework for orchestrating role-playing, autonomous AI "
                "agents.  Each 'crew' consists of agents with defined roles, goals, "
                "and backstories. Agents collaborate through structured tasks and can "
                "use external tools such as web search, code execution, and APIs."
            ),
            "metadata": {"year": 2024, "type": "documentation"},
        },
    ],
    "langgraph": [
        {
            "title": "LangGraph: Building Stateful, Multi-Actor Applications with LLMs",
            "url": "https://langchain-ai.github.io/langgraph/",
            "snippet": (
                "LangGraph is a library for building stateful multi-actor applications "
                "using LLMs. It models agent workflows as directed graphs where nodes "
                "are functions and edges carry typed state. Cycles are first-class "
                "citizens, enabling retry loops and human-in-the-loop patterns."
            ),
            "metadata": {"year": 2024, "type": "documentation"},
        },
        {
            "title": "LangGraph vs LangChain: When to Use Each",
            "url": "https://blog.langchain.dev/langgraph-vs-langchain",
            "snippet": (
                "LangChain is best suited for linear, sequential pipelines. LangGraph "
                "extends LangChain with explicit state management and cyclic execution, "
                "making it ideal for agentic workflows that require feedback loops, "
                "parallel branches, or conditional routing."
            ),
            "metadata": {"year": 2024, "type": "blog"},
        },
    ],
    "llm": [
        {
            "title": "GPT-4 Technical Report",
            "url": "https://arxiv.org/abs/2303.08774",
            "snippet": (
                "GPT-4 is a large multimodal model that accepts image and text inputs "
                "and produces text outputs. It exhibits human-level performance on "
                "many professional benchmarks including the bar exam and AP exams. "
                "It was trained using RLHF and constitutional AI methods."
            ),
            "metadata": {"year": 2023, "citations": 8200, "type": "technical_report"},
        },
        {
            "title": "Llama 3: Open Foundation and Fine-Tuned Chat Models",
            "url": "https://arxiv.org/abs/2407.21783",
            "snippet": (
                "Meta released Llama 3 with context window of 128K tokens. The 70B "
                "model rivals GPT-4 on several benchmarks. Key improvements include "
                "grouped query attention, improved tokenizer (128K vocabulary), and "
                "better instruction following through iterative RLHF."
            ),
            "metadata": {"year": 2024, "citations": 1140, "type": "paper"},
        },
        {
            "title": "Ollama: Run LLMs Locally",
            "url": "https://ollama.com",
            "snippet": (
                "Ollama is an open-source tool for running large language models locally. "
                "Supported models include Llama 3, Mistral, Gemma, Phi-3, and many more. "
                "Ollama provides a REST API compatible with the OpenAI Chat Completions "
                "format, enabling easy integration into existing applications."
            ),
            "metadata": {"year": 2023, "type": "tool"},
        },
    ],
    "opentelemetry": [
        {
            "title": "OpenTelemetry GenAI Semantic Conventions",
            "url": "https://opentelemetry.io/docs/specs/semconv/gen-ai/",
            "snippet": (
                "The OpenTelemetry GenAI semantic conventions define standard attribute "
                "names for tracing LLM calls: gen_ai.system, gen_ai.request.model, "
                "gen_ai.usage.prompt_tokens, gen_ai.usage.completion_tokens. Prompts "
                "and completions are recorded as span events to enable PII redaction."
            ),
            "metadata": {"year": 2024, "type": "specification"},
        },
        {
            "title": "Observability for LLM Applications with OpenTelemetry",
            "url": "https://signoz.io/blog/llm-observability-opentelemetry",
            "snippet": (
                "Effective LLM observability requires tracking latency, token usage, "
                "cost, and failure rates per model call. OpenTelemetry traces can be "
                "exported to backends like Jaeger, Tempo, or SigNoz. Metrics and logs "
                "complement traces by capturing aggregate trends and structured errors."
            ),
            "metadata": {"year": 2024, "type": "blog"},
        },
    ],
    "rag": [
        {
            "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            "url": "https://arxiv.org/abs/2005.11401",
            "snippet": (
                "RAG combines parametric memory (LLM weights) with non-parametric "
                "memory (retrieved documents) for open-domain QA. The retriever uses "
                "dense passage retrieval (DPR); the generator is a seq2seq model. "
                "RAG outperforms closed-book models on TriviaQA, Natural Questions, "
                "and WebQuestions."
            ),
            "metadata": {"year": 2020, "citations": 5100, "type": "paper"},
        },
        {
            "title": "Advanced RAG Techniques: Beyond Naive Retrieval",
            "url": "https://medium.com/@advanced-rag",
            "snippet": (
                "Advanced RAG techniques include HyDE (hypothetical document embedding), "
                "query rewriting, multi-vector retrieval, re-ranking with cross-encoders, "
                "and self-RAG (the model decides when to retrieve). Hybrid search "
                "combining BM25 and dense retrieval often outperforms either alone."
            ),
            "metadata": {"year": 2024, "type": "blog"},
        },
    ],
    "prompt engineering": [
        {
            "title": "Chain-of-Thought Prompting Elicits Reasoning in LLMs",
            "url": "https://arxiv.org/abs/2201.11903",
            "snippet": (
                "Chain-of-thought (CoT) prompting improves reasoning in LLMs by "
                "including step-by-step reasoning examples in the prompt. Few-shot CoT "
                "outperforms standard few-shot prompting on arithmetic, commonsense, and "
                "symbolic reasoning tasks. Zero-shot CoT with 'Let's think step by step' "
                "also significantly improves performance."
            ),
            "metadata": {"year": 2022, "citations": 7300, "type": "paper"},
        },
        {
            "title": "Prompt Engineering Guide",
            "url": "https://www.promptingguide.ai",
            "snippet": (
                "The Prompt Engineering Guide covers techniques including few-shot "
                "prompting, chain-of-thought, ReAct (reasoning + acting), tree of "
                "thoughts, and structured output prompting. Best practices: be specific, "
                "use delimiters, specify output format, and provide examples."
            ),
            "metadata": {"year": 2023, "type": "guide"},
        },
    ],
    "ai agent": [
        {
            "title": "ReAct: Synergizing Reasoning and Acting in Language Models",
            "url": "https://arxiv.org/abs/2210.03629",
            "snippet": (
                "ReAct is a prompting paradigm that interleaves reasoning (Thought) "
                "and acting (Action/Observation) steps. The agent reasons about what "
                "to do, takes an action (e.g., search), observes the result, then "
                "reasons again. ReAct outperforms chain-of-thought on interactive "
                "decision-making tasks."
            ),
            "metadata": {"year": 2022, "citations": 2900, "type": "paper"},
        },
        {
            "title": "Toolformer: Language Models Can Teach Themselves to Use Tools",
            "url": "https://arxiv.org/abs/2302.04761",
            "snippet": (
                "Toolformer trains LLMs to decide which APIs to call, when to call "
                "them, and how to incorporate results. Tools include a calculator, "
                "calendar, Wikipedia search, and translation API. The model learns "
                "tool use in a self-supervised manner from a small set of examples."
            ),
            "metadata": {"year": 2023, "citations": 1650, "type": "paper"},
        },
    ],
}

# Flat fallback documents returned when no keyword matches
_FALLBACK: list[dict] = [
    {
        "title": "Artificial Intelligence: A Modern Approach (4th ed.)",
        "url": "https://aima.cs.berkeley.edu",
        "snippet": (
            "The definitive textbook on AI covering search, logic, planning, "
            "learning, perception, and robotics. Chapter 27 covers AI ethics and "
            "safety; Chapter 28 covers the philosophy of AI."
        ),
        "metadata": {"year": 2020, "type": "textbook"},
    },
    {
        "title": "Papers With Code — Machine Learning Trends",
        "url": "https://paperswithcode.com/trends",
        "snippet": (
            "Papers With Code tracks state-of-the-art results across ML benchmarks. "
            "Current trends include LLM-based agents, diffusion models for generation, "
            "and scalable self-supervised learning for robotics."
        ),
        "metadata": {"year": 2024, "type": "resource"},
    },
]


class MockSearchTool(BaseTool):
    """Deterministic mock search tool backed by an in-memory fixture corpus.

    Keyword matching is case-insensitive and uses word-boundary regex so
    'langgraph' matches 'LangGraph', etc.

    Example::

        tool = MockSearchTool()
        docs = tool.run("multi-agent LLM systems", max_results=3)
        for doc in docs:
            print(doc.title, doc.url)
    """

    name = "mock_search"

    def run(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        """Return fixture documents whose topic keywords appear in *query*.

        Multiple topics can match; results are deduplicated and capped at
        ``max_results``.
        """
        query_lower = query.lower()
        matched: list[dict] = []
        seen_urls: set[str] = set()

        for keyword, docs in _CORPUS.items():
            # Word/phrase boundary check — avoids 'rag' matching 'paragraph'
            pattern = re.compile(re.escape(keyword), re.IGNORECASE)
            if pattern.search(query_lower):
                for doc in docs:
                    url = doc.get("url", "")
                    if url not in seen_urls:
                        matched.append(doc)
                        seen_urls.add(url)

        # Fall back to generic documents if nothing matched
        if not matched:
            matched = _FALLBACK

        return [
            SourceDocument(
                title=d["title"],
                url=d.get("url"),
                snippet=d["snippet"],
                metadata=d.get("metadata", {}),
            )
            for d in matched[:max_results]
        ]
