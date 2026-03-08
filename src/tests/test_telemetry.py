"""
tests/test_telemetry.py – Unit tests for utils/telemetry.py
"""

from __future__ import annotations

from agent_lab.core.base import AgentState, TraceStep
from agent_lab.utils.telemetry import TelemetryReport, TelemetryTimer


class TestTelemetryReport:
    def _make_state(self, tool_tokens: int = 0, agent_tokens: int = 0) -> AgentState:
        state = AgentState()
        state.record_step(
            TraceStep(
                thought="T", action="A", observation="O",
                tool_tokens=tool_tokens, agent_tokens=agent_tokens,
            )
        )
        return state

    def test_empty_report(self):
        report = TelemetryReport(architecture="single")
        assert report.num_agents == 0
        assert report.total_tokens == 0
        assert report.total_llm_calls == 0

    def test_single_agent_report(self):
        state = self._make_state(tool_tokens=200)
        report = TelemetryReport(architecture="single", agent_states=[state])
        assert report.num_agents == 1
        assert report.total_tool_tokens == 200
        assert report.total_agent_tokens == 0
        assert report.total_tokens == 200
        assert report.total_llm_calls == 1

    def test_multi_agent_aggregation(self):
        s1 = self._make_state(tool_tokens=100, agent_tokens=50)
        s2 = self._make_state(tool_tokens=200, agent_tokens=25)
        report = TelemetryReport(architecture="centralized", agent_states=[s1, s2])
        assert report.num_agents == 2
        assert report.total_tool_tokens == 300
        assert report.total_agent_tokens == 75
        assert report.total_tokens == 375
        assert report.total_llm_calls == 2

    def test_all_tool_calls(self):
        state = AgentState()
        state.record_tool_call("browse", "https://x.com", "html")
        state.record_tool_call("summarize", "text", "summary")
        report = TelemetryReport(architecture="single", agent_states=[state])
        assert len(report.all_tool_calls) == 2

    def test_print_summary_runs(self, capsys):
        """Ensure print_summary does not crash (smoke test)."""
        state = self._make_state(tool_tokens=100)
        report = TelemetryReport(architecture="single", agent_states=[state], wall_time_s=1.23)
        report.print_summary()  # should not raise


class TestTelemetryTimer:
    def test_timer_measures_time(self):
        import time

        with TelemetryTimer() as timer:
            time.sleep(0.05)
        assert timer.elapsed >= 0.04  # allow small margin
