"""
tests/test_single.py – Unit tests for the Single-Agent Architecture

Tests the complete SAS pipeline end-to-end using mocked HTTP and LLM calls.
Verifies:
    - The Thought → Action → Observation loop executes correctly.
    - Zero agent-to-agent communication (Coordination Tax = 0).
    - Tool calls are recorded for the science module.
    - Reasoning trace is populated.
    - Error path when browse returns empty content.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from agent_lab.architectures.single import SingleAgent
from agent_lab.core.base import AgentRole
from agent_lab.core.llm import LLMProvider, LLMResponse
from agent_lab.utils.science import compute_all, compute_coordination_tax
from agent_lab.utils.telemetry import TelemetryReport


# ======================================================================
# Fixtures / helpers
# ======================================================================

def _mock_llm() -> LLMProvider:
    """Return an LLMProvider with a mocked chat method."""
    llm = LLMProvider.__new__(LLMProvider)
    llm.provider = "openai"
    llm.model = "test-model"
    llm._api_key = "fake"
    return llm


def _patch_browse(html: str = "<p>Article content here.</p>"):
    """Patch httpx to return a mock HTML response."""
    mock_response = AsyncMock()
    mock_response.text = html
    mock_response.raise_for_status = lambda: None

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    return patch("agent_lab.core.tools.httpx.AsyncClient", return_value=mock_client)


def _patch_llm_chat(summary_text: str = "This is the summary.", total_tokens: int = 200):
    """Patch the LLMProvider.chat to return a canned response."""
    mock_resp = LLMResponse(
        content=summary_text,
        prompt_tokens=100,
        completion_tokens=100,
        total_tokens=total_tokens,
        model="test-model",
    )
    return patch.object(LLMProvider, "chat", new_callable=AsyncMock, return_value=mock_resp)


# ======================================================================
# SingleAgent core tests
# ======================================================================

class TestSingleAgent:
    @pytest.mark.asyncio
    async def test_run_returns_summary(self):
        """Full pipeline: browse → summarize → summary returned."""
        llm = _mock_llm()
        agent = SingleAgent(llm=llm)

        with _patch_browse("<p>Some article.</p>"), _patch_llm_chat("Short summary."):
            result = await agent.run("https://example.com/article")

        assert result == "Short summary."
        assert agent.state.result == "Short summary."

    @pytest.mark.asyncio
    async def test_role_is_single(self):
        llm = _mock_llm()
        agent = SingleAgent(llm=llm)
        assert agent.state.role == AgentRole.SINGLE

    @pytest.mark.asyncio
    async def test_reasoning_trace_has_two_steps(self):
        """SAS pipeline should produce exactly 2 trace steps (browse + summarize)."""
        llm = _mock_llm()
        agent = SingleAgent(llm=llm)

        with _patch_browse(), _patch_llm_chat():
            await agent.run("https://example.com")

        assert len(agent.state.trace) == 2
        assert "browse" in agent.state.trace[0].action
        assert "summarize" in agent.state.trace[1].action

    @pytest.mark.asyncio
    async def test_trace_thoughts_are_meaningful(self):
        llm = _mock_llm()
        agent = SingleAgent(llm=llm)

        with _patch_browse(), _patch_llm_chat():
            await agent.run("https://example.com")

        assert "fetch" in agent.state.trace[0].thought.lower()
        assert "summarize" in agent.state.trace[1].thought.lower()

    @pytest.mark.asyncio
    async def test_tool_calls_are_recorded(self):
        """Both browse and summarize tool calls should be tracked."""
        llm = _mock_llm()
        agent = SingleAgent(llm=llm)

        with _patch_browse(), _patch_llm_chat():
            await agent.run("https://example.com")

        assert len(agent.state.tool_calls) == 2
        assert agent.state.tool_calls[0]["tool"] == "browse"
        assert agent.state.tool_calls[1]["tool"] == "summarize"

    @pytest.mark.asyncio
    async def test_llm_calls_counted(self):
        """Only the summarize step calls the LLM (browse is HTTP-only)."""
        llm = _mock_llm()
        agent = SingleAgent(llm=llm)

        with _patch_browse(), _patch_llm_chat(total_tokens=300):
            await agent.run("https://example.com")

        # 2 trace steps recorded = 2 llm_calls counter bumps
        assert agent.state.total_llm_calls == 2

    @pytest.mark.asyncio
    async def test_token_accounting(self):
        """Tool tokens should be accumulated from the summarize step."""
        llm = _mock_llm()
        agent = SingleAgent(llm=llm)

        with _patch_browse(), _patch_llm_chat(total_tokens=250):
            await agent.run("https://example.com")

        # browse tool_tokens = 0, summarize tool_tokens = 250
        assert agent.state.total_tool_tokens == 250

    @pytest.mark.asyncio
    async def test_empty_browse_returns_error(self):
        """If the web page is empty, the agent should return an error message."""
        llm = _mock_llm()
        agent = SingleAgent(llm=llm)

        with _patch_browse(""), _patch_llm_chat():
            result = await agent.run("https://empty.example.com")

        assert "error" in result.lower() or "Error" in result
        assert agent.state.error is not None


# ======================================================================
# SAS Science Metrics
# ======================================================================

class TestSingleScienceMetrics:
    @pytest.mark.asyncio
    async def test_coordination_tax_is_zero(self):
        """SAS must have zero Coordination Tax (no agent-to-agent tokens)."""
        llm = _mock_llm()
        agent = SingleAgent(llm=llm)

        with _patch_browse(), _patch_llm_chat(total_tokens=500):
            await agent.run("https://example.com")

        report = TelemetryReport(architecture="single", agent_states=[agent.state])
        c = compute_coordination_tax(report)
        assert c == 0.0

    @pytest.mark.asyncio
    async def test_agent_tokens_always_zero(self):
        """SAS agents should never accumulate agent-to-agent tokens."""
        llm = _mock_llm()
        agent = SingleAgent(llm=llm)

        with _patch_browse(), _patch_llm_chat():
            await agent.run("https://example.com")

        assert agent.state.total_agent_tokens == 0

    @pytest.mark.asyncio
    async def test_full_science_metrics(self):
        """compute_all on a SAS run should yield expected baseline values."""
        llm = _mock_llm()
        agent = SingleAgent(llm=llm)

        with _patch_browse(), _patch_llm_chat(total_tokens=400):
            await agent.run("https://example.com")

        report = TelemetryReport(architecture="single", agent_states=[agent.state])
        metrics = compute_all(
            report=report,
            pre_traces=[],
            post_traces=agent.trace_texts,
            baseline_errors=0,
            architecture_errors=0,
            architecture_score=1.0,
            baseline_score=1.0,
        )
        assert metrics.coordination_tax == 0.0
        assert metrics.error_amplification == 1.0
        assert metrics.intelligence_index == 1.0
        assert metrics.redundancy == 0.0

    @pytest.mark.asyncio
    async def test_no_redundancy_in_sas(self):
        """SAS should have R = 0 (browse and summarize are different tools)."""
        llm = _mock_llm()
        agent = SingleAgent(llm=llm)

        with _patch_browse(), _patch_llm_chat():
            await agent.run("https://example.com")

        report = TelemetryReport(architecture="single", agent_states=[agent.state])
        metrics = compute_all(report=report)
        assert metrics.redundancy == 0.0
