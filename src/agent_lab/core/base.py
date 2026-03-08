"""
core/base.py – Base Agent Class

Implements the foundational "State Representation" (s) and "Reasoning Trace"
from the paper's Information Gain formula.  Every architecture-specific agent
inherits from BaseAgent so that telemetry and the science module can inspect
a uniform interface.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AgentRole(str, Enum):
    """Roles an agent can assume (varies by architecture)."""
    SINGLE = "single"
    WORKER = "worker"
    ORCHESTRATOR = "orchestrator"
    PEER = "peer"
    LEAD = "lead"


@dataclass
class TraceStep:
    """A single step in the reasoning trace: Thought → Action → Observation."""
    thought: str
    action: str
    observation: str
    tool_tokens: int = 0          # tokens consumed by tool interaction
    agent_tokens: int = 0         # tokens consumed by agent-to-agent comm
    timestamp: float = field(default_factory=time.time)


@dataclass
class AgentState:
    """
    State Representation *s* for an agent at any point in time.

    Tracks the full reasoning trace plus cumulative token counters used by
    the telemetry / science modules.
    """
    agent_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    role: AgentRole = AgentRole.SINGLE
    trace: list[TraceStep] = field(default_factory=list)
    result: str | None = None
    error: str | None = None

    # ------ Cumulative counters for science metrics ------
    total_tool_tokens: int = 0
    total_agent_tokens: int = 0
    total_llm_calls: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def record_step(self, step: TraceStep) -> None:
        """Append a trace step and update cumulative counters."""
        self.trace.append(step)
        self.total_tool_tokens += step.tool_tokens
        self.total_agent_tokens += step.agent_tokens
        self.total_llm_calls += 1

    def record_tool_call(self, tool_name: str, tool_input: Any, tool_output: Any) -> None:
        """Record a tool invocation for redundancy analysis."""
        self.tool_calls.append({
            "tool": tool_name,
            "input": tool_input,
            "output": tool_output,
            "timestamp": time.time(),
        })


class BaseAgent:
    """
    Abstract base for every agent in the scaling lab.

    Subclasses (per architecture) override `run()` to define their
    communication topology.  The base class provides state management,
    trace recording, and hooks for telemetry.
    """

    def __init__(self, role: AgentRole = AgentRole.SINGLE, agent_id: str | None = None) -> None:
        self.state = AgentState(
            agent_id=agent_id or uuid.uuid4().hex[:8],
            role=role,
        )

    # ---- Public API every architecture must implement ----

    async def run(self, task: str, **kwargs: Any) -> str:
        """Execute the agent's task.  Must be overridden by subclasses."""
        raise NotImplementedError("Subclasses must implement run()")

    # ---- Helpers ----

    def add_trace(
        self,
        thought: str,
        action: str,
        observation: str,
        tool_tokens: int = 0,
        agent_tokens: int = 0,
    ) -> TraceStep:
        """Convenience: create a TraceStep and record it in state."""
        step = TraceStep(
            thought=thought,
            action=action,
            observation=observation,
            tool_tokens=tool_tokens,
            agent_tokens=agent_tokens,
        )
        self.state.record_step(step)
        return step

    @property
    def trace_texts(self) -> list[str]:
        """Return a flat list of observation texts (used by science module for ΔI)."""
        return [s.observation for s in self.state.trace]
