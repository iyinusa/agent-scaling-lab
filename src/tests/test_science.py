"""
tests/test_science.py – Unit tests for utils/science.py

Validates each of the paper's core metrics:
    ΔI, C, A_e, R, II
"""

from __future__ import annotations

import pytest

from agent_lab.core.base import AgentState, TraceStep
from agent_lab.utils.science import (
    ScienceMetrics,
    compute_all,
    compute_coordination_tax,
    compute_error_amplification,
    compute_information_gain,
    compute_intelligence_index,
    compute_redundancy,
    _variance,
)
from agent_lab.utils.telemetry import TelemetryReport


# ======================================================================
# _variance (internal helper)
# ======================================================================

class TestVariance:
    def test_empty(self):
        assert _variance([]) == 0.0

    def test_single_value(self):
        assert _variance([5.0]) == 0.0

    def test_uniform(self):
        assert _variance([3.0, 3.0, 3.0]) == 0.0

    def test_known_variance(self):
        # Population variance of [2, 4, 4, 4, 5, 5, 7, 9] = 4.0
        assert _variance([2, 4, 4, 4, 5, 5, 7, 9]) == pytest.approx(4.0)


# ======================================================================
# Information Gain (ΔI)
# ======================================================================

class TestInformationGain:
    def test_sas_baseline_zero(self):
        """For SAS, pre/post traces are the same → ΔI ≈ 0."""
        traces = ["short", "short", "short"]
        assert compute_information_gain(traces, traces) == 0.0

    def test_positive_gain(self):
        """Variance decreases after coordination → positive ΔI."""
        pre = ["a", "long observation text here", "xx"]     # high variance in lengths
        post = ["medium text", "medium text", "medium txt"]   # low variance
        delta = compute_information_gain(pre, post)
        assert delta > 0

    def test_no_gain_is_floored_to_zero(self):
        """If post has higher variance, ΔI floors at 0."""
        pre = ["abc", "abc", "abc"]
        post = ["a", "abcdefghij", "x"]
        assert compute_information_gain(pre, post) == 0.0

    def test_empty_traces(self):
        assert compute_information_gain([], []) == 0.0


# ======================================================================
# Coordination Tax (C)
# ======================================================================

class TestCoordinationTax:
    def _report(self, tool_tokens: int, agent_tokens: int) -> TelemetryReport:
        state = AgentState()
        state.record_step(
            TraceStep(thought="T", action="A", observation="O",
                      tool_tokens=tool_tokens, agent_tokens=agent_tokens)
        )
        return TelemetryReport(architecture="test", agent_states=[state])

    def test_sas_zero_tax(self):
        """SAS has no agent-to-agent tokens → C = 0."""
        report = self._report(tool_tokens=500, agent_tokens=0)
        assert compute_coordination_tax(report) == 0.0

    def test_nonzero_tax(self):
        report = self._report(tool_tokens=300, agent_tokens=200)
        assert compute_coordination_tax(report) == pytest.approx(0.4)

    def test_empty_report(self):
        report = TelemetryReport(architecture="test")
        assert compute_coordination_tax(report) == 0.0


# ======================================================================
# Error Amplification (A_e)
# ======================================================================

class TestErrorAmplification:
    def test_sas_baseline(self):
        """SAS: A_e = 1.0 (baseline_errors == architecture_errors == 0 or equal)."""
        assert compute_error_amplification(0, 0) == 1.0

    def test_amplification(self):
        assert compute_error_amplification(2, 10) == 5.0

    def test_no_baseline_errors(self):
        assert compute_error_amplification(0, 5) == 1.0


# ======================================================================
# Redundancy (R)
# ======================================================================

class TestRedundancy:
    def test_no_tool_calls(self):
        assert compute_redundancy([]) == 0.0

    def test_no_duplicates(self):
        calls = [
            {"tool": "browse", "input": "url1"},
            {"tool": "summarize", "input": "text1"},
        ]
        assert compute_redundancy(calls) == 0.0

    def test_all_duplicates(self):
        calls = [
            {"tool": "browse", "input": "url1"},
            {"tool": "browse", "input": "url1"},
        ]
        assert compute_redundancy(calls) == 0.5   # 1 duplicate out of 2

    def test_partial_duplicates(self):
        calls = [
            {"tool": "browse", "input": "url1"},
            {"tool": "browse", "input": "url1"},
            {"tool": "summarize", "input": "text"},
        ]
        assert compute_redundancy(calls) == pytest.approx(1 / 3)


# ======================================================================
# Intelligence Index (II)
# ======================================================================

class TestIntelligenceIndex:
    def test_sas_is_one(self):
        assert compute_intelligence_index(1.0, 1.0) == 1.0

    def test_improvement(self):
        assert compute_intelligence_index(1.8, 1.0) == 1.8

    def test_degradation(self):
        assert compute_intelligence_index(0.5, 1.0) == 0.5

    def test_zero_baseline(self):
        assert compute_intelligence_index(5.0, 0.0) == 0.0


# ======================================================================
# compute_all
# ======================================================================

class TestComputeAll:
    def test_returns_science_metrics(self):
        state = AgentState()
        state.record_step(
            TraceStep(thought="T", action="A", observation="O", tool_tokens=100)
        )
        report = TelemetryReport(architecture="single", agent_states=[state])
        metrics = compute_all(report)
        assert isinstance(metrics, ScienceMetrics)

    def test_sas_defaults(self):
        """SAS with defaults should yield C=0, A_e=1, R=0, II=1."""
        state = AgentState()
        state.record_step(
            TraceStep(thought="T", action="A", observation="O", tool_tokens=100)
        )
        report = TelemetryReport(architecture="single", agent_states=[state])
        metrics = compute_all(report)
        assert metrics.coordination_tax == 0.0
        assert metrics.error_amplification == 1.0
        assert metrics.redundancy == 0.0
        assert metrics.intelligence_index == 1.0

    def test_summary_dict(self):
        state = AgentState()
        state.record_step(
            TraceStep(thought="T", action="A", observation="O", tool_tokens=50)
        )
        report = TelemetryReport(architecture="single", agent_states=[state])
        metrics = compute_all(report)
        summary = metrics.summary()
        assert "Information Gain (ΔI)" in summary
        assert "Coordination Tax (C)" in summary
        assert "Error Amplification (Aₑ)" in summary
        assert "Redundancy (R)" in summary
        assert "Intelligence Index (II)" in summary
