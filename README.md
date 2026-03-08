# Agent Scaling Lab

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Agent Scaling Lab (ASL)** is an open-source Python CLI tool that demonstrates the **5 architectural scaling strategies** defined in the research paper [*"Towards a Science of Scaling Agent Systems"*](https://arxiv.org/abs/2512.08296) by Google Research & Google DeepMind.

## Architectures

| # | Architecture | CLI Demo | Communication |
|---|---|---|---|
| 1 | **Single-Agent (SAS)** | Web Article Summarizer | None (baseline) |
| 2 | **Independent Multi-Agent** | Sentiment Analysis Ensemble | Zero peer-to-peer |
| 3 | **Centralized Multi-Agent** | Financial Report Generator | Hub-and-spoke |
| 4 | **Decentralized Multi-Agent** | Creative Writing Peer-Reviewer | All-to-all |
| 5 | **Hybrid Multi-Agent** | Software Bug-Fixing Suite | Hierarchy + lateral |

## Quick Start

```bash
# Clone & install
git clone https://github.com/iyinusa/agent-scaling-lab.git
cd agent-scaling-lab
python -m venv venv && source venv/bin/activate
pip install -e ".[all]"

# Set your API keys
cp .env.example .env
# Edit .env with your keys

# Run the Single-Agent Web Summarizer
agent-scale single --url "https://example.com/article"
```

## Science Module

Every run tracks the paper's core metrics:

- **Information Gain (ΔI)** – variance reduction in reasoning traces
- **Coordination Tax (C)** – agent-to-agent vs. agent-to-tool tokens
- **Error Amplification (Aₑ)** – error propagation factor per architecture
- **Redundancy (R)** – tool-call and action overlap
- **Intelligence Index** – normalized score vs. single-agent baseline

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
