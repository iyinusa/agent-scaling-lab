"""
tests/test_base.py – Unit tests for core/base.py

Validates State Representation, Reasoning Trace recording, and cumulative
counter tracking on the BaseAgent / AgentState data structures.
"""

from __future__ import annotations

import pytest

from agent_lab.core.base import AgentRole, AgentState, BaseAgent, TraceStep


# ======================================================================
# TraceStep
# ======================================================================

class TestTraceStep:
    def test_default_values(self):
        step = TraceStep(thought="T", action="A", observation="O")
        assert step.thought == "T"
        assert step.action == "A"
        assert step.observation == "O"
        assert step.tool_tokens == 0
        assert step.agent_tokens == 0
        assert step.timestamp > 0

    def test_custom_tokens(self):
        step = TraceStep(thought="T", action="A", observation="O", tool_tokens=50, agent_tokens=10)
        assert step.tool_tokens == 50
        assert step.agent_tokens == 10


# ======================================================================
# AgentState
# ======================================================================

class TestAgentState:
    def test_defaults(self):
        state = AgentState()
        assert len(state.agent_id) == 8
        assert state.role == AgentRole.SINGLE
        assert state.trace == []
        assert state.result is None
        assert state.error is None
        assert state.total_tool_tokens == 0
        assert state.total_agent_tokens == 0
        assert state.total_llm_calls == 0

    def test_record_step_updates_counters(self):
        state = AgentState()
        step = TraceStep(thought="T", action="A", observation="O", tool_tokens=100, agent_tokens=20)
        state.record_step(step)

        assert len(state.trace) == 1
        assert state.total_tool_tokens == 100
        assert state.total_agent_tokens == 20
        assert state.total_llm_calls == 1

    def test_multiple_steps_accumulate(self):
        state = AgentState()
        for i in range(3):
            state.record_step(
                TraceStep(thought=f"T{i}", action=f"A{i}", observation=f"O{i}", tool_tokens=10)
            )
        assert state.total_tool_tokens == 30
        assert state.total_llm_calls == 3

    def test_record_tool_call(self):
        state = AgentState()
        state.record_tool_call("browse", "https://example.com", "content...")
        assert len(state.tool_calls) == 1
        assert state.tool_calls[0]["tool"] == "browse"


# ======================================================================
# BaseAgent
# ======================================================================

class TestBaseAgent:
    def test_init_defaults(self):
        agent = BaseAgent()
        assert agent.state.role == AgentRole.SINGLE
        assert len(agent.state.agent_id) == 8

    def test_init_custom(self):
        agent = BaseAgent(role=AgentRole.WORKER, agent_id="test1234")
        assert agent.state.role == AgentRole.WORKER
        assert agent.state.agent_id == "test1234"

    def test_add_trace(self):
        agent = BaseAgent()
        step = agent.add_trace("thinking", "acting", "observing", tool_tokens=42)
        assert step.thought == "thinking"
        assert agent.state.total_tool_tokens == 42
        assert len(agent.state.trace) == 1

    def test_trace_texts(self):
        agent = BaseAgent()
        agent.add_trace("T1", "A1", "Observation One")
        agent.add_trace("T2", "A2", "Observation Two")
        assert agent.trace_texts == ["Observation One", "Observation Two"]

    @pytest.mark.asyncio
    async def test_run_not_implemented(self):
        agent = BaseAgent()
        with pytest.raises(NotImplementedError):
            await agent.run("some task")
