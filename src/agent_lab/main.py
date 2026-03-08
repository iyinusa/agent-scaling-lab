"""
Agent Scaling Lab – CLI Entry Point (Router)

Exposes subcommands for each of the 5 scaling architectures:
    agent-scale single        → Single-Agent System (Web Article Summarizer)
    agent-scale independent   → Independent Multi-Agent (Sentiment Ensemble)
    agent-scale centralized   → Centralized Multi-Agent (Financial Report)
    agent-scale decentralized → Decentralized Multi-Agent (Debate Club)
    agent-scale hybrid        → Hybrid Multi-Agent (Bug-Fixing Suite)
"""

from __future__ import annotations

import typer
from rich.console import Console

from agent_lab.architectures.single import single_app

console = Console()
app = typer.Typer(
    name="agent-scale",
    help="Agent Scaling Lab – Demonstrate 5 agent scaling architectures.",
    no_args_is_help=True,
)

# Register architecture sub-commands
app.add_typer(single_app, name="single", help="Single-Agent System: Web Article Summarizer")

# Placeholder registrations for future architectures:
# app.add_typer(independent_app, name="independent", ...)
# app.add_typer(centralized_app, name="centralized", ...)
# app.add_typer(decentralized_app, name="decentralized", ...)
# app.add_typer(hybrid_app, name="hybrid", ...)


if __name__ == "__main__":
    app()
