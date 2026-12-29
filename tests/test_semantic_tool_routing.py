"""Test semantic tool routing (model-agnostic tool execution)."""

import json

import pytest
from types import SimpleNamespace
from datetime import datetime, timezone
from unittest.mock import Mock, patch, MagicMock
import numpy as np

from universal_agentic_framework.orchestration.graph_builder import (
    node_prefilter_tools,
    node_call_tools_native,
    node_call_tools_structured,
    node_call_tools_react,
    node_generate_response,
    _recent_history_for_tool_calling,
)
from universal_agentic_framework.orchestration.helpers.embedding_provider import (
    clear_embedding_cache as _clear_embedding_cache,
)
from universal_agentic_framework.orchestration.helpers.intent_detection import (
    detect_tool_routing_intents as _detect_tool_routing_intents,
)
from universal_agentic_framework.orchestration.helpers.tool_preparation import (
    apply_top_k_scored_tools as _apply_top_k_scored_tools,
)
from universal_agentic_framework.orchestration.helpers.tool_scoring import _tool_embedding_cache
from universal_agentic_framework.orchestration.helpers.text_processing import today_label
from universal_agentic_framework.tools.datetime.tool import DateTimeTool


@pytest.fixture(autouse=True)
def clear_embedding_cache():
    """Clear embedding model cache before each test to ensure mocks work."""
    _tool_embedding_cache.clear()
    _clear_embedding_cache()
    yield
    _tool_embedding_cache.clear()
    _clear_embedding_cache()


class FakeTool:
    """Fake tool for testing."""
    
    def __init__(self, name: str, description: str, return_value: str = "tool output"):
        self.name = name
        self.description = description
        self.return_value = return_value
    
    def _run(self, **kwargs) -> str:
        """Execute fake tool."""
        return self.return_value


class DummyModel:
    """Capture invocations for response node tests."""

    def __init__(self, output: str = "model output"):
        self.output = output
        self.invocations = []

    def invoke(self, messages, **_):
        self.invocations.append(messages)
        return SimpleNamespace(content=self.output)


class SequencedDummyModel:
    """Return predefined outputs in order for successive invoke calls."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.invocations = []

    def invoke(self, messages, **_):
        self.invocations.append(messages)
        if self.outputs:
            return SimpleNamespace(content=self.outputs.pop(0))
        return SimpleNamespace(content="")


class ListContentStructuredModel:
    """Return structured JSON tool call embedded in list content blocks."""

    def __init__(self):
        self.invocations = []

    def invoke(self, messages, **_):
        self.invocations.append(messages)
        return SimpleNamespace(
            content=[
                {"type": "text", "text": '{"tool": "datetime_tool", "args": {}}'},
            ]
        )


class DictContentStructuredModel:
    """Return structured JSON tool call in dict-shaped content."""

    def __init__(self):
        self.invocations = []

    def invoke(self, messages, **_):
        self.invocations.append(messages)
        return SimpleNamespace(
            content={"type": "text", "text": '{"tool": "datetime_tool", "args": {}}'}
        )


class MixedContentStructuredModel:
    """Return mixed blocks where only one block contains valid JSON call text."""

    def __init__(self):
        self.invocations = []

    def invoke(self, messages, **_):
        self.invocations.append(messages)
        return SimpleNamespace(
            content=[
                {"type": "reasoning", "content": [{"summary": "planning"}]},
                {"type": "text", "text": '{"tool": "datetime_tool", "args": {}}'},
            ]
        )


class DummyNativeModel:
    """Minimal native tool-calling model stub."""

    def __init__(self, tool_calls):
        self.tool_calls = tool_calls
        self.bound_tools = []

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, messages, **_):
        return SimpleNamespace(content="", tool_calls=self.tool_calls)


class SequencedNativeModel:
    """Native model stub returning a different tool_calls list per invoke (one per attempt)."""

    def __init__(self, tool_calls_per_attempt):
        self.sequence = list(tool_calls_per_attempt)
        self.invocations = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages, **_):
        self.invocations += 1
        tc = self.sequence.pop(0) if self.sequence else []
        return SimpleNamespace(content="", tool_calls=tc)


def set_mock_config(
    mock_config,
    *,
    timezone: str = "UTC",
    similarity_threshold: float = 0.3,
    top_k: int | None = 10,
    embedding_model: str | None = None,
    language: str = "en",
    profile_name: str = "test-fork",
):
    """Helper to configure core settings for tool routing tests."""

    provider = SimpleNamespace(
        type="ollama",
        api_base="http://localhost:11434/v1",
        models=SimpleNamespace(
            en="ollama/llama",
            model_dump=lambda: {language: "ollama/llama"},
        ),
        tool_calling="structured",
        get_tool_calling_mode=lambda _model_name: provider.tool_calling,
    )

    config = SimpleNamespace(
        profile=SimpleNamespace(name=profile_name, timezone=timezone, language=language),
        memory=SimpleNamespace(
            embeddings=SimpleNamespace(
                dimension=768,
            )
        ),
        tool_routing=SimpleNamespace(
            similarity_threshold=similarity_threshold,
            embedding_model=embedding_model,
            top_k=top_k,
            min_top_score=0.7,
            min_spread=0.10,
        ),
        tokens=SimpleNamespace(default_budget=1000, per_node_budgets={"response_node": 1000}),
        llm=SimpleNamespace(
            roles=SimpleNamespace(
                chat=SimpleNamespace(provider_id="ollama", model="ollama/llama", api_base="http://localhost:11434/v1")
            ),
            get_role_provider=lambda _role: provider,
            get_role_model_name=lambda _role, _lang: "ollama/llama",
            get_role_provider_chain_with_models=lambda role_name, _lang: [
                ("ollama", provider, "ollama/llama")
            ] if role_name in {"chat", "vision", "auxiliary"} else [],
            get_embedding_provider_type=lambda: "remote",
            get_embedding_remote_endpoint=lambda: "http://localhost:11434/v1",
            get_embedding_api_key=lambda: None,
        ),
    )

    mock_config.return_value = config
    return config


class TestToolResultInjection:
    """Tests for tool result and knowledge injection into the response node."""

    @patch("universal_agentic_framework.orchestration.graph_builder.get_model")
    @patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
    def test_response_injects_tool_results_and_knowledge(self, mock_config, mock_model_factory):
        """Response node should inject both tool results and knowledge context."""
        config = SimpleNamespace(
            profile=SimpleNamespace(language="en", name="test-fork", timezone="UTC"),
            tokens=SimpleNamespace(default_budget=1000, per_node_budgets={"response_node": 1000}),
            llm=SimpleNamespace(providers=SimpleNamespace(primary=SimpleNamespace(type="ollama", models={"en": "llama"}))),
        )
        mock_config.return_value = config

        fake_model = DummyModel()
        mock_model_factory.return_value = fake_model

        state = {
            "messages": [{"role": "user", "content": "frage"}],
            "tool_results": {"datetime_tool": "UTC 2024-01-22 12:00"},
            "knowledge_context": [{"text": "Doc text", "file_name": "doc1.md", "score": 0.9}],
        }

        result = node_generate_response(state)

        system_prompt = fake_model.invocations[0][0].content
        assert "=== TOOL RESULTS ===" in system_prompt
        assert "datetime_tool" in system_prompt
        assert "=== KNOWLEDGE BASE ===" in system_prompt
        assert "Doc text" in system_prompt
        assert result["messages"][-1]["content"] == "model output"

    @patch("universal_agentic_framework.orchestration.graph_builder.get_model")
    @patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
    def test_response_skips_tool_section_when_empty(self, mock_config, mock_model_factory):
        """Response node should not add tool section if no tool results are present."""
        config = SimpleNamespace(
            profile=SimpleNamespace(language="en", name="test-fork", timezone="UTC"),
            tokens=SimpleNamespace(default_budget=1000, per_node_budgets={"response_node": 1000}),
            llm=SimpleNamespace(providers=SimpleNamespace(primary=SimpleNamespace(type="ollama", models={"en": "llama"}))),
        )
        mock_config.return_value = config

        fake_model = DummyModel()
        mock_model_factory.return_value = fake_model

        state = {
            "messages": [{"role": "user", "content": "frage"}],
            "tool_results": {},
            "knowledge_context": [{"text": "Doc text", "file_name": "doc1.md", "score": 0.8}],
        }

        node_generate_response(state)

        system_prompt = fake_model.invocations[0][0].content
        assert "=== TOOL RESULTS ===" not in system_prompt
        assert "=== KNOWLEDGE BASE ===" in system_prompt
        assert "Doc text" in system_prompt

    @patch("universal_agentic_framework.orchestration.graph_builder.get_model")
    @patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
    def test_response_keeps_low_priority_memory_when_web_tool_results_present(self, mock_config, mock_model_factory):
        """Past memory should be retained as background while tool results remain primary."""
        config = SimpleNamespace(
            profile=SimpleNamespace(language="en", name="test-fork", timezone="UTC"),
            tokens=SimpleNamespace(default_budget=1000, per_node_budgets={"response_node": 1000}),
            llm=SimpleNamespace(providers=SimpleNamespace(primary=SimpleNamespace(type="ollama", models={"en": "llama"}))),
        )
        mock_config.return_value = config

        fake_model = DummyModel()
        mock_model_factory.return_value = fake_model

        state = {
            "messages": [{"role": "user", "content": "summarize https://www.mediaworkbench.com"}],
            "tool_results": {"extract_webpage_mcp": "Fresh extracted content"},
            "loaded_memory": [{"text": "Old unrelated memory about The Shamen"}],
            "knowledge_context": [],
        }

        node_generate_response(state)

        system_prompt = fake_model.invocations[0][0].content
        assert "=== TOOL RESULTS ===" in system_prompt
        assert "Fresh extracted content" in system_prompt
        assert "=== PAST CONTEXT (LOW PRIORITY) ===" in system_prompt
        assert "Old unrelated memory about The Shamen" in system_prompt
        assert "=== CONTEXT PRIORITY ===" in system_prompt

    @patch("universal_agentic_framework.orchestration.graph_builder.get_model")
    @patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
    def test_response_retries_when_extract_succeeded_but_model_claims_access_error(self, mock_config, mock_model_factory):
        """Response node should correct contradictory access-error claims after successful extraction."""
        config = SimpleNamespace(
            profile=SimpleNamespace(language="en", name="test-fork", timezone="UTC"),
            tokens=SimpleNamespace(default_budget=1000, per_node_budgets={"response_node": 1000}),
            llm=SimpleNamespace(providers=SimpleNamespace(primary=SimpleNamespace(type="ollama", models={"en": "llama"}))),
        )
        mock_config.return_value = config

        fake_model = SequencedDummyModel(
            outputs=[
                "The headline is not directly retrievable due to a connection error.",
                "The headline is: Die Wahrheit ist eine Waffe.",
            ]
        )
        mock_model_factory.return_value = fake_model

        state = {
            "messages": [{"role": "user", "content": "What is the headline on https://www.tagesschau.de?"}],
            "tool_results": {
                "extract_webpage_mcp": "tagesschau.de ... Die Wahrheit ist eine Waffe ...",
            },
            "knowledge_context": [],
            "routing_metadata": {"extract_webpage_mcp": "url detected"},
            "tool_execution_results": {
                "extract_webpage_mcp": {"status": "success", "summary": None}
            },
        }

        result = node_generate_response(state)

        assert result["messages"][-1]["content"] == "The headline is: Die Wahrheit ist eine Waffe."
        assert len(fake_model.invocations) >= 2

    @patch("universal_agentic_framework.orchestration.graph_builder.get_model")
    @patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
    def test_response_retries_for_german_access_refusal_after_successful_extract(self, mock_config, mock_model_factory):
        """German refusal wording should trigger correction retry when extraction succeeded."""
        config = SimpleNamespace(
            profile=SimpleNamespace(language="de", name="test-fork", timezone="UTC"),
            tokens=SimpleNamespace(default_budget=1000, per_node_budgets={"response_node": 1000}),
            llm=SimpleNamespace(providers=SimpleNamespace(primary=SimpleNamespace(type="ollama", models={"de": "llama"}))),
        )
        mock_config.return_value = config

        fake_model = SequencedDummyModel(
            outputs=[
                "Die Schlagzeile ist aktuell wegen eines Verbindungsproblems nicht abrufbar.",
                "Die Schlagzeile lautet: Die Wahrheit ist eine Waffe.",
            ]
        )
        mock_model_factory.return_value = fake_model

        state = {
            "messages": [{"role": "user", "content": "Was ist die Schlagzeile auf https://www.tagesschau.de?"}],
            "tool_results": {
                "extract_webpage_mcp": "tagesschau.de ... Die Wahrheit ist eine Waffe ...",
            },
            "knowledge_context": [],
            "routing_metadata": {"extract_webpage_mcp": "url detected"},
            "tool_execution_results": {
                "extract_webpage_mcp": {"status": "success", "summary": None}
            },
        }

        result = node_generate_response(state)

        assert result["messages"][-1]["content"] == "Die Schlagzeile lautet: Die Wahrheit ist eine Waffe."
        assert len(fake_model.invocations) >= 2


class TestRoutingIntentDetection:
    """Focused tests for intent helper used by semantic routing."""

    def test_detects_datetime_and_save_intents(self):
        intents = _detect_tool_routing_intents(
            user_msg="Welcher Wochentag ist heute? Save this result please",
        )

        assert intents["mentions_datetime"] is True
        assert intents["wants_save_to_rag"] is True

    def test_detects_url(self):
        intents = _detect_tool_routing_intents(
            user_msg="Check sentiment for BTC at www.example.com/news",
        )

        assert intents["url_in_query"] == "https://www.example.com/news"

    def test_infers_web_result_count(self):
        intents = _detect_tool_routing_intents(
            user_msg="can you search the web for the 3 latest recent news in spain?",
        )

        assert intents["requested_web_results"] == 3

    def test_detects_explicit_web_search_intent(self):
        intents = _detect_tool_routing_intents(
            user_msg="search the web for rosuvastatin",
        )

        assert intents["mentions_web_search"] is True


@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_native_extract_injects_request_url_when_missing(mock_config, mock_model_factory):
    """Native mode should inject request_url from user message when model omits URL args."""
    set_mock_config(mock_config)

    captured_kwargs = {}

    class CaptureExtractTool:
        name = "extract_webpage_mcp"
        description = "Extract webpage content"
        args_schema = None

        def _run(self, **kwargs):
            captured_kwargs.update(kwargs)
            return "extracted content"

    fake_tool = CaptureExtractTool()
    mock_model_factory.return_value = DummyNativeModel(
        tool_calls=[
            {
                "name": "extract_webpage_mcp",
                "args": {"query": "headline", "args": [], "kwargs": {"selector": "#teaser"}},
            }
        ]
    )

    state = {
        "messages": [{"role": "user", "content": "extract from https://www.tagesschau.de/ the headline"}],
        "candidate_tools": [{"tool": fake_tool}],
        "tool_results": {},
        "tool_execution_results": {},
        "routing_metadata": {},
        "language": "en",
        "prefilter_intents": {"url_in_query": "https://www.tagesschau.de/", "wants_save_to_rag": False},
    }

    result = node_call_tools_native(state)

    assert captured_kwargs["request_url"] == "https://www.tagesschau.de/"
    assert result["tool_results"]["extract_webpage_mcp"] == "extracted content"


class _CaptureExtractTool:
    """Records the kwargs the extract tool is run with."""

    name = "extract_webpage_mcp"
    description = "Extract webpage content"
    args_schema = None

    def __init__(self):
        self.captured = {}

    def _run(self, **kwargs):
        self.captured.update(kwargs)
        return "extracted content"


@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_structured_extract_injects_request_url_when_missing(mock_config, mock_model_factory):
    """Structured mode should backfill request_url from the message, like native mode."""
    set_mock_config(mock_config)
    fake_tool = _CaptureExtractTool()

    class StructuredNoUrlModel:
        def invoke(self, messages, **_):
            return SimpleNamespace(
                content='{"tool": "extract_webpage_mcp", "args": {"selector": "#teaser"}}'
            )

    mock_model_factory.return_value = StructuredNoUrlModel()

    state = {
        "messages": [{"role": "user", "content": "extract from https://www.tagesschau.de/ the headline"}],
        "candidate_tools": [{"tool": fake_tool, "name": "extract_webpage_mcp", "score": 0.8}],
        "tool_results": {},
        "tool_execution_results": {},
        "routing_metadata": {},
        "language": "en",
        "prefilter_intents": {"url_in_query": "https://www.tagesschau.de/"},
    }

    result = node_call_tools_structured(state)

    assert fake_tool.captured.get("request_url") == "https://www.tagesschau.de/"
    assert result["tool_results"]["extract_webpage_mcp"] == "extracted content"


@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_react_extract_injects_request_url_when_missing(mock_config, mock_model_factory):
    """ReAct mode should backfill request_url from the message, like native mode."""
    set_mock_config(mock_config)
    fake_tool = _CaptureExtractTool()

    # First invoke issues the Action without a URL; the second ends the loop.
    mock_model_factory.return_value = SequencedDummyModel(
        outputs=[
            'Thought: I should read the page.\nAction: {"tool": "extract_webpage_mcp", "args": {"selector": "#teaser"}}',
            "Final Answer: done.",
        ]
    )

    state = {
        "messages": [{"role": "user", "content": "extract from https://www.tagesschau.de/ the headline"}],
        "candidate_tools": [{"tool": fake_tool, "name": "extract_webpage_mcp", "score": 0.8}],
        "tool_results": {},
        "tool_execution_results": {},
        "routing_metadata": {},
        "language": "en",
        "prefilter_intents": {"url_in_query": "https://www.tagesschau.de/"},
    }

    result = node_call_tools_react(state)

    assert fake_tool.captured.get("request_url") == "https://www.tagesschau.de/"
    assert result["tool_results"]["extract_webpage_mcp"] == "extracted content"


@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_native_retry_does_not_reexecute_successful_tool(mock_config, mock_model_factory):
    """W1.5: a tool that already ran must not be re-executed when the retry loop fires.

    Each attempt requests a valid tool (calculator_tool) plus an unknown tool (ghost_tool)
    that forces a parse error and a retry. The valid tool must execute exactly once across
    all attempts, not once per attempt.
    """
    set_mock_config(mock_config)

    class CountingTool:
        name = "calculator_tool"
        description = "Calculate things"
        args_schema = None

        def __init__(self):
            self.calls = 0

        def _run(self, **kwargs):
            self.calls += 1
            return "42"

    counting_tool = CountingTool()
    one_round = [
        {"name": "calculator_tool", "args": {}},
        {"name": "ghost_tool", "args": {}},  # unknown -> parse_error -> retry
    ]
    # max_retries defaults to 2, so up to 3 attempts; same calls each time.
    mock_model_factory.return_value = SequencedNativeModel([one_round, one_round, one_round])

    state = {
        "messages": [{"role": "user", "content": "what is 6 times 7"}],
        "candidate_tools": [{"tool": counting_tool}],
        "tool_results": {},
        "tool_execution_results": {},
        "routing_metadata": {},
        "language": "en",
        "prefilter_intents": {},
    }

    result = node_call_tools_native(state)

    assert counting_tool.calls == 1  # executed once, not re-run on each retry
    assert result["tool_results"]["calculator_tool"] == "42"


@patch("universal_agentic_framework.orchestration.graph_builder.score_tool_similarity")
@patch("universal_agentic_framework.orchestration.graph_builder._get_routing_embedding_provider")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_prefilter_keeps_web_search_candidate_for_explicit_web_intent(
    mock_config,
    mock_embedding_provider,
    mock_score_similarity,
):
    """Explicit web-search requests should keep web_search_mcp through strict prefilter gates."""
    set_mock_config(mock_config, similarity_threshold=0.55, top_k=5)

    fake_provider = Mock()
    fake_provider.encode.return_value = np.array([0.1, 0.2, 0.3])
    mock_embedding_provider.return_value = (fake_provider, "fake-embedding")

    # Keep all similarities intentionally low to verify intent override behavior.
    mock_score_similarity.return_value = 0.05

    loaded_tools = [
        FakeTool("datetime_tool", "Get date and time"),
        FakeTool("calculator_tool", "Perform calculations"),
        FakeTool("file_ops_tool", "Read and write files"),
        FakeTool("web_search_mcp", "Search the web for current information"),
        FakeTool("extract_webpage_mcp", "Extract webpage content"),
    ]

    state = {
        "messages": [{"role": "user", "content": "please search the web for current EV battery breakthroughs"}],
        "loaded_tools": loaded_tools,
        "language": "en",
    }

    result = node_prefilter_tools(state)
    candidate_names = [c["name"] for c in result.get("candidate_tools", [])]
    assert "web_search_mcp" in candidate_names


@patch("universal_agentic_framework.orchestration.graph_builder.score_tool_similarity")
@patch("universal_agentic_framework.orchestration.graph_builder._get_routing_embedding_provider")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_prefilter_spread_gate_keeps_clear_winner_over_bunched_runners_up(
    mock_config,
    mock_embedding_provider,
    mock_score_similarity,
):
    """A standout top tool must survive the spread gate even when the runners-up are bunched.

    Scores [0.92, 0.8, 0.8, 0.8]: max-minus-mean = 0.09 (< 0.10, the old gate would clear all),
    but max-minus-second-highest = 0.12 (>= 0.10), so the winner is correctly kept.
    """
    set_mock_config(mock_config, similarity_threshold=0.55, top_k=5)

    fake_provider = Mock()
    fake_provider.encode.return_value = np.array([0.1, 0.2, 0.3])
    mock_embedding_provider.return_value = (fake_provider, "fake-embedding")

    # Neutral tool names so no intent boost or override floor interferes.
    scores = {"alpha_tool": 0.92, "beta_tool": 0.8, "gamma_tool": 0.8, "delta_tool": 0.8}
    mock_score_similarity.side_effect = lambda **kw: scores[kw["tool_name"]]

    loaded_tools = [FakeTool(name, f"description for {name}") for name in scores]

    state = {
        "messages": [{"role": "user", "content": "tell me something interesting about this"}],
        "loaded_tools": loaded_tools,
        "language": "en",
    }

    result = node_prefilter_tools(state)
    candidate_names = [c["name"] for c in result.get("candidate_tools", [])]
    assert "alpha_tool" in candidate_names, "clear winner should survive the spread gate"


def test_recent_history_for_tool_calling_excludes_current_turn_and_summaries():
    """The helper returns prior user/assistant turns, dropping the latest turn and summaries."""
    messages = [
        {"role": "user", "content": "where is Schwerin?"},
        {"role": "assistant", "content": "Schwerin is in Mecklenburg-Vorpommern."},
        {"role": "system", "type": "summary", "content": "earlier digest"},
        {"role": "user", "content": "and the weather there?"},  # current turn — must be dropped
    ]
    out = _recent_history_for_tool_calling(messages)
    contents = [m.content for m in out]
    assert contents == [
        "where is Schwerin?",
        "Schwerin is in Mecklenburg-Vorpommern.",
    ]
    # Latest turn and the summary digest are excluded.
    assert "and the weather there?" not in contents
    assert "earlier digest" not in contents


def test_recent_history_for_tool_calling_is_bounded_and_truncated():
    """The window is capped to 6 messages and each message is truncated."""
    long = "x" * 5000
    messages = [{"role": "user", "content": f"m{i}"} for i in range(10)]
    messages.append({"role": "user", "content": long})
    messages.append({"role": "user", "content": "current"})  # dropped as current turn
    out = _recent_history_for_tool_calling(messages)
    assert len(out) == 6
    assert all(len(m.content) <= 1500 for m in out)


@patch("universal_agentic_framework.orchestration.graph_builder.score_tool_similarity")
@patch("universal_agentic_framework.orchestration.graph_builder._get_routing_embedding_provider")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_prefilter_spread_gate_keeps_override_tool_in_near_tie(
    mock_config,
    mock_embedding_provider,
    mock_score_similarity,
):
    """An override-protected tool (weather) must survive the spread gate in a boosted near-tie.

    A second tool can score within min_spread of the boosted one (0.882 vs 0.872). The spread gate would clear *all* candidates, leaving the model with no live tool,
    so it answered "I don't have real-time weather data". weather_tool's explicit intent now
    protects it through the gate so Layer 2 can call it.
    """
    set_mock_config(mock_config, similarity_threshold=0.55, top_k=5)

    fake_provider = Mock()
    fake_provider.encode.return_value = np.array([0.1, 0.2, 0.3])
    mock_embedding_provider.return_value = (fake_provider, "fake-embedding")

    # Base scores; weather gets +0.2 → 0.882 against 0.872 (spread 0.01).
    scores = {
        "weather_tool": 0.682,
        "datetime_tool": 0.872,
        "calculator_tool": 0.50,
        "file_ops_tool": 0.50,
        "map_tool": 0.50,
    }
    mock_score_similarity.side_effect = lambda **kw: scores[kw["tool_name"]]

    loaded_tools = [FakeTool(name, f"description for {name}") for name in scores]

    state = {
        "messages": [{"role": "user", "content": "how warm is it today in germany"}],
        "loaded_tools": loaded_tools,
        "language": "en",
    }

    result = node_prefilter_tools(state)
    candidate_names = [c["name"] for c in result.get("candidate_tools", [])]
    assert "weather_tool" in candidate_names, "weather intent must survive the spread-gate near-tie"
    # The bunched, unprotected runner-up is still correctly dropped.
    assert "datetime_tool" not in candidate_names


@patch("universal_agentic_framework.orchestration.graph_builder.score_tool_similarity")
@patch("universal_agentic_framework.orchestration.graph_builder._get_routing_embedding_provider")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_prefilter_downgrades_native_mode_when_probe_signals_mismatch(
    mock_config,
    mock_embedding_provider,
    mock_score_similarity,
):
    set_mock_config(mock_config, similarity_threshold=0.10, top_k=5)
    mock_config.return_value.llm.get_role_provider("chat").tool_calling = "native"

    fake_provider = Mock()
    fake_provider.encode.return_value = np.array([0.2, 0.3, 0.4])
    mock_embedding_provider.return_value = (fake_provider, "fake-embedding")
    mock_score_similarity.return_value = 0.95

    state = {
        "messages": [{"role": "user", "content": "what time is it"}],
        "loaded_tools": [FakeTool("datetime_tool", "Get date and time")],
        "language": "en",
        "llm_capability_probes": [
            {
                "provider_id": "ollama",
                "model_name": "ollama/llama",
                "supports_bind_tools": False,
                "supports_tool_schema": False,
                "capability_mismatch": True,
                "status": "warning",
                "probed_at": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }

    result = node_prefilter_tools(state)

    assert result["tool_calling_mode"] == "structured"
    assert result["tool_calling_mode_reason"] == "probe_capability_mismatch_downgrade"


@patch("universal_agentic_framework.orchestration.graph_builder._get_routing_embedding_provider")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_prefilter_greeting_sets_skip_rag(mock_config, mock_embedding_provider):
    """W2.5: a greeting short-circuits the prefilter AND signals the RAG node to skip Qdrant.

    Without this, the greeting path left prefilter_intents={} so node_retrieve_knowledge
    would still query Qdrant for "hello".
    """
    set_mock_config(mock_config)
    # The embedding provider must never be reached for a greeting; fail loudly if it is.
    mock_embedding_provider.side_effect = AssertionError("embedding provider called for greeting")

    state = {
        "messages": [{"role": "user", "content": "Hello!"}],
        "loaded_tools": [FakeTool("datetime_tool", "Get date and time")],
        "language": "en",
    }

    result = node_prefilter_tools(state)

    assert result["candidate_tools"] == []
    assert result["prefilter_intents"].get("skip_rag") is True


@patch("universal_agentic_framework.orchestration.graph_builder.score_tool_similarity")
@patch("universal_agentic_framework.orchestration.graph_builder._get_routing_embedding_provider")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_prefilter_keeps_native_mode_when_probe_is_ok(
    mock_config,
    mock_embedding_provider,
    mock_score_similarity,
):
    set_mock_config(mock_config, similarity_threshold=0.10, top_k=5)
    mock_config.return_value.llm.get_role_provider("chat").tool_calling = "native"

    fake_provider = Mock()
    fake_provider.encode.return_value = np.array([0.2, 0.3, 0.4])
    mock_embedding_provider.return_value = (fake_provider, "fake-embedding")
    mock_score_similarity.return_value = 0.95

    state = {
        "messages": [{"role": "user", "content": "what time is it"}],
        "loaded_tools": [FakeTool("datetime_tool", "Get date and time")],
        "language": "en",
        "llm_capability_probes": [
            {
                "provider_id": "ollama",
                "model_name": "ollama/llama",
                "supports_bind_tools": True,
                "supports_tool_schema": True,
                "capability_mismatch": False,
                "status": "ok",
                "probed_at": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }

    result = node_prefilter_tools(state)

    assert result["tool_calling_mode"] == "native"
    assert result["tool_calling_mode_reason"] == "probe_confirmed_native"


@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_native_extract_fallback_runs_when_model_skips_tool_calls(mock_config, mock_model_factory):
    """Native mode should still execute extract tool for URL prompts when model emits no tool calls."""
    set_mock_config(mock_config)

    captured_kwargs = {}

    class CaptureExtractTool:
        name = "extract_webpage_mcp"
        description = "Extract webpage content"
        args_schema = None

        def _run(self, **kwargs):
            captured_kwargs.update(kwargs)
            return "extracted via fallback"

    fake_tool = CaptureExtractTool()
    mock_model_factory.return_value = DummyNativeModel(tool_calls=[])

    state = {
        "messages": [{"role": "user", "content": "can you summarize https://www.mediaworkbench.com ?"}],
        "candidate_tools": [{"tool": fake_tool}],
        "tool_results": {},
        "tool_execution_results": {},
        "routing_metadata": {},
        "language": "en",
        "prefilter_intents": {"url_in_query": "https://www.mediaworkbench.com", "wants_save_to_rag": False},
    }

    result = node_call_tools_native(state)

    assert captured_kwargs["request_url"] == "https://www.mediaworkbench.com"
    assert result["tool_results"]["extract_webpage_mcp"] == "extracted via fallback"


@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_native_extract_retries_with_inferred_url_after_protocol_error(mock_config, mock_model_factory):
    """Native mode should retry extract with inferred URL when first call returns protocol-missing error."""
    set_mock_config(mock_config)

    seen_calls = []

    class RetryExtractTool:
        name = "extract_webpage_mcp"
        description = "Extract webpage content"
        args_schema = None

        def _run(self, **kwargs):
            seen_calls.append(kwargs)
            if len(seen_calls) == 1:
                return "Error: Could not access the webpage (Request URL is missing an 'http://' or 'https://' protocol.)"
            return "retry success content"

    fake_tool = RetryExtractTool()
    mock_model_factory.return_value = DummyNativeModel(
        tool_calls=[
            {
                "name": "extract_webpage_mcp",
                "args": {"query": "summary", "args": [], "kwargs": {}},
            }
        ]
    )

    state = {
        "messages": [{"role": "user", "content": "summarize https://www.mediaworkbench.com"}],
        "candidate_tools": [{"tool": fake_tool}],
        "tool_results": {},
        "tool_execution_results": {},
        "routing_metadata": {},
        "language": "en",
        "prefilter_intents": {"url_in_query": "https://www.mediaworkbench.com", "wants_save_to_rag": False},
    }

    result = node_call_tools_native(state)

    assert len(seen_calls) == 2
    assert seen_calls[1]["request_url"] == "https://www.mediaworkbench.com"
    assert result["tool_results"]["extract_webpage_mcp"] == "retry success content"


@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_structured_tool_call_parses_list_content_blocks(mock_config, mock_model_factory):
    """Structured mode should parse JSON tool call from list-based content blocks."""
    set_mock_config(mock_config)
    mock_model_factory.return_value = ListContentStructuredModel()

    dt_tool = DateTimeTool()
    state = {
        "messages": [{"role": "user", "content": "what time is it"}],
        "candidate_tools": [{"tool": dt_tool, "name": "datetime_tool", "score": 0.9}],
        "tool_results": {},
        "tool_execution_results": {},
        "routing_metadata": {},
        "tool_calling_mode": "structured",
        "tool_calling_mode_reason": "model_config_non_native_mode",
        "language": "en",
    }

    result = node_call_tools_structured(state)

    assert "datetime_tool" in result["tool_results"]


@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_structured_tool_call_parses_dict_content_blocks(mock_config, mock_model_factory):
    """Structured mode should parse JSON tool call from dict-shaped content."""
    set_mock_config(mock_config)
    mock_model_factory.return_value = DictContentStructuredModel()

    dt_tool = DateTimeTool()
    state = {
        "messages": [{"role": "user", "content": "what time is it"}],
        "candidate_tools": [{"tool": dt_tool, "name": "datetime_tool", "score": 0.9}],
        "tool_results": {},
        "tool_execution_results": {},
        "routing_metadata": {},
        "tool_calling_mode": "structured",
        "tool_calling_mode_reason": "model_config_non_native_mode",
        "language": "en",
    }

    result = node_call_tools_structured(state)

    assert "datetime_tool" in result["tool_results"]


@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_structured_tool_call_parses_mixed_content_blocks(mock_config, mock_model_factory):
    """Structured mode should tolerate mixed content blocks and still parse JSON call."""
    set_mock_config(mock_config)
    mock_model_factory.return_value = MixedContentStructuredModel()

    dt_tool = DateTimeTool()
    state = {
        "messages": [{"role": "user", "content": "what time is it"}],
        "candidate_tools": [{"tool": dt_tool, "name": "datetime_tool", "score": 0.9}],
        "tool_results": {},
        "tool_execution_results": {},
        "routing_metadata": {},
        "tool_calling_mode": "structured",
        "tool_calling_mode_reason": "model_config_non_native_mode",
        "language": "en",
    }

    result = node_call_tools_structured(state)

    assert "datetime_tool" in result["tool_results"]


class TestTopKScoredToolsHelper:
    """Focused tests for top-k scored-tools selection helper."""

    def test_applies_top_k_in_descending_order(self):
        tools = [("a", 0.2), ("b", 0.9), ("c", 0.6)]
        selected = _apply_top_k_scored_tools(tools, 2)
        assert selected == [("b", 0.9), ("c", 0.6)]

    def test_returns_original_when_top_k_not_set_or_invalid(self):
        tools = [("a", 0.2), ("b", 0.9)]
        assert _apply_top_k_scored_tools(tools, None) == tools
        assert _apply_top_k_scored_tools(tools, 0) == tools
        assert _apply_top_k_scored_tools(tools, -1) == tools


# ── CSV tool routing ───────────────────────────────────────────────────────────

@patch("universal_agentic_framework.orchestration.graph_builder.score_tool_similarity")
@patch("universal_agentic_framework.orchestration.graph_builder._get_routing_embedding_provider")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_prefilter_csv_boost_requires_workspace_doc(
    mock_config,
    mock_embedding_provider,
    mock_score_similarity,
):
    """csv_analyze_tool boost must NOT fire unless a text/csv workspace doc is present."""
    # Base score 0.50: fails threshold (0.50 < 0.55) without boost.
    # With boost: 0.50 + 0.20 = 0.70 — passes both threshold and min_top_score gate.
    set_mock_config(mock_config, similarity_threshold=0.55, top_k=5)

    fake_provider = Mock()
    fake_provider.encode.return_value = np.array([0.1, 0.2, 0.3])
    mock_embedding_provider.return_value = (fake_provider, "fake-embedding")
    mock_score_similarity.return_value = 0.50

    csv_tool = FakeTool("csv_analyze_tool", "Analyze a CSV spreadsheet sum average count")

    # Without a CSV workspace doc — boost must not fire, tool must not be a candidate.
    state_no_doc = {
        "messages": [{"role": "user", "content": "sum the amount column"}],
        "loaded_tools": [csv_tool],
        "language": "en",
        "workspace_documents": [],
    }
    result = node_prefilter_tools(state_no_doc)
    candidate_names = [c["name"] for c in result.get("candidate_tools", [])]
    assert "csv_analyze_tool" not in candidate_names

    # With a CSV workspace doc — boost fires, tool becomes a candidate.
    state_with_doc = {
        "messages": [{"role": "user", "content": "sum the amount column"}],
        "loaded_tools": [csv_tool],
        "language": "en",
        "workspace_documents": [
            {"filename": "data.csv", "mime_type": "text/csv", "stored_path": "/tmp/ws/data.csv"}
        ],
    }
    result2 = node_prefilter_tools(state_with_doc)
    candidate_names2 = [c["name"] for c in result2.get("candidate_tools", [])]
    assert "csv_analyze_tool" in candidate_names2


@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_structured_node_injects_csv_stored_path(mock_config, mock_model_factory):
    """node_call_tools_structured must inject the CSV stored_path into the system prompt (C0)."""
    set_mock_config(mock_config)

    captured_messages: list = []

    class CapturingModel:
        def invoke(self, messages, **_):
            captured_messages.extend(messages)
            return SimpleNamespace(content='{"tool": "csv_analyze_tool", "args": {"file_path": "/tmp/ws/sales.csv", "operation": "aggregate", "column": "amount", "aggregation": "sum"}}')

    mock_model_factory.return_value = CapturingModel()

    csv_tool = FakeTool("csv_analyze_tool", "Analyze CSV")
    state = {
        "messages": [{"role": "user", "content": "sum the amount column"}],
        "candidate_tools": [{"tool": csv_tool, "name": "csv_analyze_tool", "score": 0.85}],
        "tool_results": {},
        "tool_execution_results": {},
        "routing_metadata": {},
        "tool_calling_mode": "structured",
        "tool_calling_mode_reason": "model_config_non_native_mode",
        "language": "en",
        "workspace_documents": [
            {"filename": "sales.csv", "mime_type": "text/csv", "stored_path": "/tmp/ws/sales.csv"}
        ],
    }

    node_call_tools_structured(state)

    system_content = next(
        (m.content for m in captured_messages if hasattr(m, "content") and "/tmp/ws/sales.csv" in str(m.content)),
        None,
    )
    assert system_content is not None, "CSV stored_path not found in structured node system prompt"
    assert f"Today is {today_label()}" in system_content
    assert "sales.csv" in system_content
    assert "csv_analyze_tool" in system_content


@pytest.mark.parametrize("node", [node_call_tools_native, node_call_tools_react])
@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_tool_prompts_state_today(mock_config, mock_model_factory, node):
    """Without the date the model can't turn "tomorrow" or "on Wednesday" into arguments."""
    set_mock_config(mock_config)
    model = MagicMock()
    model.bind_tools.return_value = model
    model.invoke.return_value = SimpleNamespace(content="Final Answer: done.", tool_calls=[])
    mock_model_factory.return_value = model

    node({
        "messages": [{"role": "user", "content": "weather tomorrow?"}],
        "candidate_tools": [{"tool": FakeTool("weather_tool", "Weather"), "name": "weather_tool", "score": 0.9}],
        "tool_results": {}, "tool_execution_results": {}, "routing_metadata": {}, "language": "en",
    })

    assert f"Today is {today_label()}" in str(model.invoke.call_args_list[0].args[0][0].content)


@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_respond_writeback_prompt_includes_raw_csv_instruction(mock_config, mock_model_factory):
    """node_generate_response must append the raw-CSV-only instruction when writeback target is a CSV."""
    config = SimpleNamespace(
        profile=SimpleNamespace(language="en", name="test-fork", timezone="UTC"),
        tokens=SimpleNamespace(default_budget=1000, per_node_budgets={"response_node": 1000}),
        llm=SimpleNamespace(providers=SimpleNamespace(primary=SimpleNamespace(type="ollama", models={"en": "llama"}))),
    )
    mock_config.return_value = config

    fake_model = DummyModel()
    mock_model_factory.return_value = fake_model

    state = {
        "messages": [{"role": "user", "content": "rewrite this spreadsheet"}],
        "tool_results": {},
        "knowledge_context": [],
        "workspace_writeback_requested": True,
        "workspace_writeback_document": {
            "id": "doc-1",
            "filename": "budget.csv",
            "mime_type": "text/csv",
            "content_text": "name,amount\nAlice,100\nBob,200",
            "version": 1,
        },
    }

    node_generate_response(state)

    system_prompt = fake_model.invocations[0][0].content
    assert "WORKSPACE WRITEBACK MODE" in system_prompt
    assert "raw CSV only" in system_prompt
    assert "header row" in system_prompt

    # Non-CSV writeback must NOT include the CSV instruction.
    fake_model2 = DummyModel()
    mock_model_factory.return_value = fake_model2

    state_md = {
        "messages": [{"role": "user", "content": "rewrite this doc"}],
        "tool_results": {},
        "knowledge_context": [],
        "workspace_writeback_requested": True,
        "workspace_writeback_document": {
            "id": "doc-2",
            "filename": "notes.md",
            "mime_type": "text/markdown",
            "content_text": "# Notes",
            "version": 1,
        },
    }

    node_generate_response(state_md)

    system_prompt_md = fake_model2.invocations[0][0].content
    assert "WORKSPACE WRITEBACK MODE" in system_prompt_md
    assert "raw CSV only" not in system_prompt_md


@pytest.mark.parametrize(
    "node", [node_call_tools_native, node_call_tools_structured, node_call_tools_react]
)
@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_every_tool_mode_tells_the_model_where_the_files_are(mock_config, mock_model_factory, node):
    set_mock_config(mock_config)
    prompts = []

    class RecordingModel:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages, **_):
            prompts.append(messages[0].content)
            return SimpleNamespace(content="Final Answer: done.", tool_calls=[])

    mock_model_factory.return_value = RecordingModel()

    node({
        "messages": [{"role": "user", "content": "sum the amounts"}],
        "candidate_tools": [{"tool": _CaptureExtractTool(), "name": "extract_webpage_mcp", "score": 0.5}],
        "attachments": [
            {"original_name": "photo.png", "mime_type": "image/png", "stored_path": "/ws/u1/photo.png"}
        ],
        "workspace_documents": [
            {"filename": "sales.csv", "mime_type": "text/csv", "stored_path": "/ws/u1/sales.csv"}
        ],
        "language": "en",
    })

    assert "Path: /ws/u1/photo.png" in prompts[0]
    assert "Path: /ws/u1/sales.csv" in prompts[0]


@pytest.mark.parametrize("node", [node_call_tools_structured, node_call_tools_react])
@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_prompt_based_modes_list_tool_arguments(mock_config, mock_model_factory, node):
    """A guessed argument name is stripped, so the tool would silently run with defaults."""
    from universal_agentic_framework.tools.csv_analyze.tool import CsvAnalyzeTool

    set_mock_config(mock_config)
    prompts = []

    class RecordingModel:
        def invoke(self, messages, **_):
            prompts.append(messages[0].content)
            return SimpleNamespace(content="Final Answer: done.")

    mock_model_factory.return_value = RecordingModel()

    node({
        "messages": [{"role": "user", "content": "average amount"}],
        "candidate_tools": [{"tool": CsvAnalyzeTool(), "name": "csv_analyze_tool", "score": 0.5}],
        "language": "en",
    })

    assert '"aggregation"' in prompts[0]


def _prefilter_with_scores(mock_config, mock_embedding_provider, mock_score_similarity, scores, question, docs):
    set_mock_config(mock_config, similarity_threshold=0.55, top_k=5)
    fake_provider = Mock()
    fake_provider.encode.return_value = np.array([0.1, 0.2, 0.3])
    mock_embedding_provider.return_value = (fake_provider, "fake-embedding")
    mock_score_similarity.side_effect = lambda **kw: scores[kw["tool_name"]]
    result = node_prefilter_tools({
        "messages": [{"role": "user", "content": question}],
        "loaded_tools": [FakeTool(name, f"description for {name}") for name in scores],
        "workspace_documents": docs,
        "language": "en",
    })
    return [c["name"] for c in result.get("candidate_tools", [])]


_SALES_CSV = [{"filename": "sales.csv", "mime_type": "text/csv", "stored_path": "/ws/u1/sales.csv"}]


@pytest.mark.parametrize(
    "question",
    [
        "What is the average of amount in sales.csv?",  # near-tie with calculator_tool
        "What is the highest amount in sales.csv?",
        "How many orders are in sales.csv?",
        "Was ist der höchste Betrag in sales.csv?",
        "Welche Region hat den niedrigsten Betrag?",
        "Wie hoch ist der Gesamtumsatz?",
        "Welcher Kunde hat am meisten gekauft?",  # no word list covers all such questions
        "Zähl die Zeilen mit Region Süd",
    ],
)
@patch("universal_agentic_framework.orchestration.graph_builder.score_tool_similarity")
@patch("universal_agentic_framework.orchestration.graph_builder.get_routing_embedding_provider")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_prefilter_offers_csv_tool_for_calculations_over_a_data_file(
    mock_config, mock_embedding_provider, mock_score_similarity, question
):
    """Without the tool the model estimates from the document text and answers wrong."""
    # calculator 0.585 + boost vs csv 0.639 + boost: 0.054 apart, below min_spread.
    scores = {"calculator_tool": 0.585, "csv_analyze_tool": 0.639, "weather_tool": 0.5, "map_tool": 0.5}

    assert "csv_analyze_tool" in _prefilter_with_scores(
        mock_config, mock_embedding_provider, mock_score_similarity, scores, question, _SALES_CSV
    )


@patch("universal_agentic_framework.orchestration.graph_builder.score_tool_similarity")
@patch("universal_agentic_framework.orchestration.graph_builder.get_routing_embedding_provider")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_prefilter_does_not_protect_csv_tool_without_a_data_file(
    mock_config, mock_embedding_provider, mock_score_similarity
):
    scores = {"calculator_tool": 0.56, "csv_analyze_tool": 0.639, "weather_tool": 0.5, "map_tool": 0.5}

    assert _prefilter_with_scores(
        mock_config, mock_embedding_provider, mock_score_similarity, scores, "What is the highest mountain?", []
    ) == []


@pytest.mark.parametrize("question, offered", [
    ("Which twin towns does Graz have according to https://en.wikipedia.org/wiki/Graz ?", True),
    ("Fasse https://de.wikipedia.org/wiki/Graz zusammen", True),
    ("What is on https://example.com/cat.jpg ?", False),
    ("Which twin towns does Graz have?", False),
])
@patch("universal_agentic_framework.orchestration.graph_builder.score_tool_similarity")
@patch("universal_agentic_framework.orchestration.graph_builder.get_routing_embedding_provider")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_prefilter_offers_page_tool_for_every_web_address(
    mock_config, mock_embedding_provider, mock_score_similarity, question, offered
):
    """Without the tool the model makes up what the page says."""
    scores = {"extract_webpage_mcp": 0.42, "web_search_mcp": 0.6, "map_tool": 0.58, "calculator_tool": 0.4}

    assert ("extract_webpage_mcp" in _prefilter_with_scores(
        mock_config, mock_embedding_provider, mock_score_similarity, scores, question, []
    )) is offered


_IMAGE = {"id": "i1", "mime_type": "image/png", "stored_path": "/data/i.png"}


@pytest.mark.parametrize("files, expected", [
    ({"attachments": [{**_IMAGE, "original_name": "i.png"}]}, {"ocr_tool", "analyze_image_tool"}),
    ({"workspace_documents": [{**_IMAGE, "filename": "i.png"}]}, {"ocr_tool", "analyze_image_tool"}),
    ({}, set()),
])
@patch("universal_agentic_framework.orchestration.graph_builder.score_tool_similarity")
@patch("universal_agentic_framework.orchestration.graph_builder._get_routing_embedding_provider")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_prefilter_offers_image_tools_in_near_tie_only_with_an_image(
    mock_config, mock_embedding_provider, mock_score_similarity, files, expected,
):
    """"Read the text in this image" fits two image tools; their near-tie must not drop both."""
    set_mock_config(mock_config, similarity_threshold=0.55, top_k=5)
    fake_provider = Mock()
    fake_provider.encode.return_value = np.array([0.1, 0.2, 0.3])
    mock_embedding_provider.return_value = (fake_provider, "fake-embedding")
    scores = {"ocr_tool": 0.72, "analyze_image_tool": 0.66, "read_barcodes_tool": 0.6, "calculator_tool": 0.6}
    mock_score_similarity.side_effect = lambda **kw: scores[kw["tool_name"]]

    result = node_prefilter_tools({
        "messages": [{"role": "user", "content": "Read the text in this image"}],
        "loaded_tools": [FakeTool(name, f"description for {name}") for name in scores],
        "language": "en",
        **files,
    })

    assert {c["name"] for c in result["candidate_tools"]} == expected


@pytest.mark.parametrize("node", [node_call_tools_structured, node_call_tools_native])
@patch("universal_agentic_framework.orchestration.graph_builder.get_model")
@patch("universal_agentic_framework.orchestration.graph_builder.load_core_config")
def test_model_corrects_a_rejected_data_file_call(mock_config, mock_model_factory, node, tmp_path):
    """"Top 10 customers by revenue" first added up the name column and ended in an error."""
    from universal_agentic_framework.tools.csv_analyze.tool import CsvAnalyzeTool

    set_mock_config(mock_config)
    path = tmp_path / "s.csv"
    path.write_text("who,amount\nAnn,5\nBen,9\n")
    prompts = []

    class CorrectingModel:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages, **_):
            prompts.append(str(messages[-1].content))
            args = {"file_path": str(path), "operation": "sum", "column": "who" if len(prompts) == 1 else "amount"}
            return SimpleNamespace(
                content=json.dumps({"tool": "csv_analyze_tool", "args": args}),
                tool_calls=[{"name": "csv_analyze_tool", "args": args, "id": "1"}],
            )

    mock_model_factory.return_value = CorrectingModel()
    state = node({
        "messages": [{"role": "user", "content": "top customers"}],
        "candidate_tools": [
            {"tool": CsvAnalyzeTool(workspace_base_dir=str(tmp_path)), "name": "csv_analyze_tool", "score": 0.8}
        ],
        "workspace_documents": [{"filename": "s.csv", "mime_type": "text/csv", "stored_path": str(path)}],
        "tool_calling_mode": "native" if node is node_call_tools_native else "structured",
        "language": "en",
    })

    assert len(prompts) == 2
    assert "Columns with numbers: amount" in prompts[1]
    assert state["tool_results"]["csv_analyze_tool"] == "sum(amount): 14"
