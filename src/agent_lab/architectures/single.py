"""
architectures/single.py – Single-Agent System (SAS): "The Solo Researcher"

Research Basis
--------------
Features a solitary reasoning locus where all perception, planning,
and action occur in a **single sequential loop** (Thought → Action →
Observation).  It has **zero communication overhead** and serves as the
baseline control for calculating the Intelligence Index.

CLI Application – Web Article Summarizer
-----------------------------------------
    agent-scale single --url <URL>

A user provides a URL.  The single agent:
    1. **Thinks** – decides to browse the URL.
    2. **Acts**  – invokes the `browse` tool to fetch content.
    3. **Observes** – receives the raw page text.
    4. **Thinks** – decides to summarize the text.
    5. **Acts**  – invokes the `summarize` tool via the LLM.
    6. **Observes** – receives the summary.
    7. **Returns** the final summary.

Zero agent-to-agent communication; Coordination Tax = 0.
"""

from __future__ import annotations

import asyncio
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent_lab.core.base import AgentRole, BaseAgent
from agent_lab.core.llm import LLMProvider
from agent_lab.core.tools import ToolResult, browse, summarize
from agent_lab.utils.science import compute_all
from agent_lab.utils.telemetry import TelemetryReport, TelemetryTimer

console = Console()
single_app = typer.Typer(no_args_is_help=True)


# ======================================================================
# SingleAgent – the core agent class
# ======================================================================

class SingleAgent(BaseAgent):
    """
    A single-agent system executing a sequential Thought → Action →
    Observation loop.  No inter-agent communication.
    """

    def __init__(self, llm: LLMProvider) -> None:
        super().__init__(role=AgentRole.SINGLE)
        self.llm = llm

    async def run(self, url: str, **kwargs) -> str:  # type: ignore[override]
        """
        Execute the Web Article Summarizer pipeline.

        Steps
        -----
        1. Browse the URL (tool call).
        2. Summarize the fetched content (LLM tool call).
        3. Return the final summary.
        """
        # ---- Step 1: Thought → Action (browse) → Observation ----
        self.add_trace(
            thought="I need to fetch the content of the web page.",
            action=f"browse({url})",
            observation="(pending)",
        )

        browse_result: ToolResult = await browse(url)
        # Update the last trace step with the real observation
        self.state.trace[-1].observation = (
            f"Fetched {len(browse_result.output)} chars from {url}"
        )
        self.state.trace[-1].tool_tokens = browse_result.tokens_used
        self.state.total_tool_tokens += browse_result.tokens_used
        self.state.record_tool_call("browse", url, browse_result.output[:200])

        if not browse_result.output.strip():
            self.state.error = "browse returned empty content"
            return "Error: could not fetch any content from the URL."

        # ---- Step 2: Thought → Action (summarize) → Observation ----
        self.add_trace(
            thought="I have the page content. Now I will summarize it.",
            action="summarize(page_content)",
            observation="(pending)",
        )

        summary_result: ToolResult = await summarize(
            text=browse_result.output,
            llm=self.llm,
        )
        self.state.trace[-1].observation = summary_result.output
        self.state.trace[-1].tool_tokens = summary_result.tokens_used
        self.state.total_tool_tokens += summary_result.tokens_used
        self.state.record_tool_call(
            "summarize",
            browse_result.output[:100],
            summary_result.output[:200],
        )

        # ---- Step 3: Done ----
        self.state.result = summary_result.output
        return summary_result.output


# ======================================================================
# CLI command
# ======================================================================

@single_app.command("run")
def run_single(
    url: str = typer.Option(..., "--url", "-u", help="URL of the article to summarize."),
    provider: Optional[str] = typer.Option(None, "--provider", "-p", help="LLM provider (openai/gemini/anthropic)."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model name override."),
) -> None:
    """Run the Single-Agent Web Article Summarizer."""
    asyncio.run(_run_single(url, provider, model))


async def _run_single(
    url: str,
    provider: str | None,
    model: str | None,
) -> None:
    """Async entry point for the single-agent pipeline."""
    console.print(Panel(f"[bold cyan]Single-Agent Summarizer[/bold cyan]\nURL: {url}"))

    llm = LLMProvider(provider=provider, model=model)
    agent = SingleAgent(llm=llm)

    with TelemetryTimer() as timer:
        result = await agent.run(url)

    # ---- Build telemetry report ----
    report = TelemetryReport(
        architecture="single",
        agent_states=[agent.state],
        wall_time_s=timer.elapsed,
    )

    # ---- Compute science metrics (SAS is its own baseline) ----
    metrics = compute_all(
        report=report,
        pre_traces=[],                   # no pre-coordination traces for SAS
        post_traces=agent.trace_texts,
        baseline_errors=0,
        architecture_errors=0,
        architecture_score=1.0,
        baseline_score=1.0,              # SAS normalises to 1.0
    )

    # ---- Display results ----
    console.print(Panel(result, title="Summary", border_style="green"))
    report.print_summary()

    # Science metrics table
    sci_table = Table(title="Science Metrics (SAS Baseline)", show_lines=True)
    sci_table.add_column("Metric", style="cyan")
    sci_table.add_column("Value", style="magenta")
    for k, v in metrics.summary().items():
        sci_table.add_row(k, str(v))
    console.print(sci_table)

    # ---- Reasoning trace ----
    trace_table = Table(title="Reasoning Trace", show_lines=True)
    trace_table.add_column("#", style="dim")
    trace_table.add_column("Thought", style="yellow", max_width=40)
    trace_table.add_column("Action", style="cyan", max_width=30)
    trace_table.add_column("Observation", style="green", max_width=50)
    for i, step in enumerate(agent.state.trace, 1):
        trace_table.add_row(
            str(i),
            step.thought,
            step.action,
            step.observation[:120] + ("…" if len(step.observation) > 120 else ""),
        )
    console.print(trace_table)
