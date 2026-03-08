# Agent Scaling Lab (ASL) – Copilot Instructions

## Project Overview
You are working on the **Agent Scaling Lab (ASL)**, an open-source Python CLI tool designed to demonstrate the 5 architectural scaling strategies defined in the research paper *"Towards a Science of Scaling Agent Systems"* (by Google Research & DeepMind). 

Your primary goal is to map the theories from the paper accurately into modular, decoupled Python code.

## Technology Stack & Formatting
- **Language**: Modern Python (Type hinting, `asyncio`, `threading`)
- **CLI Framework**: `typer` (preferred) or `click`.
- **Formatting & Style**: Follow PEP 8 guidelines. Write clean, modular, and heavily documented code reflecting scientific terms.

## Structural & Architectural Constraints

### 1. Separation of Communication Topologies
You MUST maintain strict separation of the five scaling architectures in the `src/agent_lab/architectures/` directory. Each should have its own distinct mechanism of communication (or lack thereof):
1. **Single-Agent System (`single.py`)**: 
   - No communication overhead. Pure sequential loop (Thought → Action → Observation). 
   - Used as the baseline ("Intelligence Index" control).
2. **Independent Multi-Agent (`independent.py`)**: 
   - Uses `asyncio` or `threading` to run *N* isolated agents. 
   - Zero peer-to-peer communication. Synthesis relies on majority vote or simple concatenation.
3. **Centralized Multi-Agent (`centralized.py`)**: 
   - Hub-and-spoke. Strict Orchestrator bottleneck. 
   - Sub-agents (Workers) route all task completion or errors through the single Manager agent. Workers DO NOT talk to each other.
4. **Decentralized Multi-Agent (`decentralized.py`)**: 
   - All-to-all peer-to-peer communication. 
   - Agents must exchange "reasoning traces" in debate rounds/broadcast to reach consensus.
5. **Hybrid Multi-Agent (`hybrid.py`)**: 
   - Nested structure combining hierarchy and lateral messaging.
   - Sub-agents can communicate peer-to-peer but report unifying states up to a Lead/Orchestrator.

### 2. The Core State & Tracking
Code representing baseline setups belongs in `src/agent_lab/core/` (e.g., `base.py`, `llm.py`, `tools.py`).
- Every agent class must implement **State Representation** and **Reasoning Trace**, as per the paper, to allow telemetry.

### 3. Science & Telemetry Module Requirements
Every multi-agent run must interact with `src/agent_lab/utils/science.py` and `telemetry.py` to evaluate the scientific bounds:
- **Information Gain ($\Delta I$)**: Compute variance of trace states before and after coordination.
- **Coordination Tax ($C$)**: Explicitly track totals for *agent-to-agent tokens* vs. *agent-to-tool tokens*.
- **Error Amplification ($A_e$)**: Measure the factor by which specific errors propagate, contrasting Independent vs. Centralized topologies.
- **Redundancy ($R$)**: Track overlap in tool execution and agent efforts.
- **Intelligence Index**: You must allow each architecture metric to be normalized against the Single-Agent baseline (SAS).

## Code Generation Guidelines
- When generating command logic, group actions by subcommands (e.g. `agent-scale centralized`, `agent-scale decentralized`).
- Whenever generating LLM or execution layers, hook explicitly into telemetry tracking for cost, performance, and token taxes.
- **Do not mix topologies**: e.g., if writing the Independent topology, do not accidentally allow passing variables laterally between agents. Strict constraints enforce the architectural research mapping.
