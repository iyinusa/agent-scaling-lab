"""
utils/science.py – Science Metrics from the Paper

Implements the quantitative scaling metrics defined in
"Towards a Science of Scaling Agent Systems":

    ΔI    — Information Gain
    C     — Coordination Tax
    A_e   — Error Amplification
    R     — Redundancy
    II    — Intelligence Index (normalised vs. SAS baseline)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from agent_lab.utils.telemetry import TelemetryReport


# ---------------------------------------------------------------------------
# Public data structure
# ---------------------------------------------------------------------------

@dataclass
class ScienceMetrics:
    """Container for all computed science metrics for a single run."""
    information_gain: float       # ΔI
    coordination_tax: float       # C  (ratio)
    error_amplification: float    # A_e
    redundancy: float             # R  (0-1)
    intelligence_index: float     # II (normalised score)

    def summary(self) -> dict[str, float]:
        return {
            "Information Gain (ΔI)": round(self.information_gain, 4),
            "Coordination Tax (C)": round(self.coordination_tax, 4),
            "Error Amplification (Aₑ)": round(self.error_amplification, 4),
            "Redundancy (R)": round(self.redundancy, 4),
            "Intelligence Index (II)": round(self.intelligence_index, 4),
        }


# ---------------------------------------------------------------------------
# Metric computations
# ---------------------------------------------------------------------------

def compute_information_gain(
    pre_traces: list[str],
    post_traces: list[str],
) -> float:
    """
    ΔI – Information Gain.

    Computed as the reduction in variance of trace observation lengths
    (a proxy for reasoning-state entropy) before vs. after coordination.
    For a Single-Agent, pre == post so ΔI ≈ 0.
    """
    if not pre_traces and not post_traces:
        return 0.0
    var_pre = _variance([len(t) for t in pre_traces]) if pre_traces else 0.0
    var_post = _variance([len(t) for t in post_traces]) if post_traces else 0.0
    return max(var_pre - var_post, 0.0)


def compute_coordination_tax(report: TelemetryReport) -> float:
    """
    C – Coordination Tax.

    Ratio of agent-to-agent tokens to total tokens.
    For SAS this is 0.0 (no peer communication).
    """
    total = report.total_tokens
    if total == 0:
        return 0.0
    return report.total_agent_tokens / total


def compute_error_amplification(
    baseline_errors: int,
    architecture_errors: int,
) -> float:
    """
    A_e – Error Amplification factor.

    `architecture_errors / baseline_errors`.  A_e = 1.0 for SAS (baseline).
    """
    if baseline_errors == 0:
        return 1.0
    return architecture_errors / baseline_errors


def compute_redundancy(tool_calls: list[dict[str, Any]]) -> float:
    """
    R – Redundancy.

    Fraction of duplicate tool calls (same tool + same input) in the run.
    """
    if not tool_calls:
        return 0.0
    seen: set[str] = set()
    duplicates = 0
    for tc in tool_calls:
        key = f"{tc.get('tool', '')}::{tc.get('input', '')}"
        if key in seen:
            duplicates += 1
        seen.add(key)
    return duplicates / len(tool_calls)


def compute_intelligence_index(
    architecture_score: float,
    baseline_score: float,
) -> float:
    """
    II – Intelligence Index.

    Normalised performance of the chosen architecture vs. the SAS baseline.
    II = architecture_score / baseline_score.
    For SAS itself, II = 1.0.
    """
    if baseline_score == 0:
        return 0.0
    return architecture_score / baseline_score


# ---------------------------------------------------------------------------
# Convenience: compute all metrics in one call
# ---------------------------------------------------------------------------

def compute_all(
    report: TelemetryReport,
    pre_traces: list[str] | None = None,
    post_traces: list[str] | None = None,
    baseline_errors: int = 0,
    architecture_errors: int = 0,
    architecture_score: float = 1.0,
    baseline_score: float = 1.0,
) -> ScienceMetrics:
    """Compute the full suite of science metrics for a run."""
    return ScienceMetrics(
        information_gain=compute_information_gain(
            pre_traces or [], post_traces or [],
        ),
        coordination_tax=compute_coordination_tax(report),
        error_amplification=compute_error_amplification(
            baseline_errors, architecture_errors,
        ),
        redundancy=compute_redundancy(report.all_tool_calls),
        intelligence_index=compute_intelligence_index(
            architecture_score, baseline_score,
        ),
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _variance(values: list[float]) -> float:
    """Population variance."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)
