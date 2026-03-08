# Single-Agent System – Example Prompts

## Web Article Summarizer

```bash
# Summarize a Wikipedia article
agent-scale single run --url "https://en.wikipedia.org/wiki/Large_language_model"

# Summarize a blog post with a specific provider
agent-scale single run --url "https://example.com/blog/ai-agents" --provider openai --model gpt-4o-mini

# Summarize a news article using Anthropic
agent-scale single run --url "https://example.com/news/tech" --provider anthropic --model claude-sonnet-4-20250514
```

## What to Observe

- **Reasoning Trace**: Exactly 2 steps (browse → summarize).
- **Coordination Tax (C)**: Always 0 — no inter-agent communication.
- **Error Amplification (Aₑ)**: 1.0 — this is the baseline.
- **Intelligence Index (II)**: 1.0 — SAS is its own reference.
