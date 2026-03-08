"""
utils/telemetry.py – Per-Run Telemetry Tracker

Collects raw counters from every agent state at the end of a run and
packages them for the science module.  Each CLI command creates a
TelemetryReport and prints a summary via Rich tables.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from rich.console import Console
from rich.table import Table

from agent_lab.core.base import AgentState

console = Console()


@dataclass
class TelemetryReport:
    """
    Aggregated telemetry for one CLI run.

    Attributes
    ----------
    architecture : str
        Name of the architecture (single / independent / centralized / …).
    agent_states : list[AgentState]
        Final state snapshots from every agent involved.
    wall_time_s : float
        Elapsed wall-clock seconds for the run.
    """
    architecture: str
    agent_states: list[AgentState] = field(default_factory=list)
    wall_time_s: float = 0.0

    # --- derived helpers ---

    @property
    def total_tool_tokens(self) -> int:
        return sum(s.total_tool_tokens for s in self.agent_states)

    @property
    def total_agent_tokens(self) -> int:
        return sum(s.total_agent_tokens for s in self.agent_states)

    @property
    def total_tokens(self) -> int:
        return self.total_tool_tokens + self.total_agent_tokens

    @property
    def total_llm_calls(self) -> int:
        return sum(s.total_llm_calls for s in self.agent_states)

    @property
    def num_agents(self) -> int:
        return len(self.agent_states)

    @property
    def all_tool_calls(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in self.agent_states:
            out.extend(s.tool_calls)
        return out

    def print_summary(self) -> None:
        """Pretty-print the telemetry summary using Rich."""
        table = Table(title=f"Telemetry – {self.architecture.upper()}", show_lines=True)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Architecture", self.architecture)
        table.add_row("Agents", str(self.num_agents))
        table.add_row("LLM Calls", str(self.total_llm_calls))
        table.add_row("Tool Tokens", f"{self.total_tool_tokens:,}")
        table.add_row("Agent-to-Agent Tokens", f"{self.total_agent_tokens:,}")
        table.add_row("Total Tokens", f"{self.total_tokens:,}")
        table.add_row("Wall Time", f"{self.wall_time_s:.2f}s")

        console.print(table)


class TelemetryTimer:
    """Context manager that measures wall-clock time."""

    def __init__(self) -> None:
        self.start: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self) -> "TelemetryTimer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.elapsed = time.perf_counter() - self.start
