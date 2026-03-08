"""
core/tools.py – Common Tool Implementations

Provides the tool primitives that agents can invoke as part of the
Thought → **Action** → Observation loop:

    browse(url)      – Fetch the text content of a web page.
    summarize(text)  – Condense long text into a concise summary via LLM.

Each tool returns a (result_text, token_count) tuple so the agent can
record token usage in its state for the science module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class ToolResult:
    """Standardized return value from every tool invocation."""
    name: str
    output: str
    tokens_used: int = 0          # tokens consumed by this tool (LLM tools only)
    raw: Any = None


# ---------------------------------------------------------------------------
# browse – fetch web content
# ---------------------------------------------------------------------------

async def browse(url: str, timeout: float = 30.0) -> ToolResult:
    """
    Fetch the text content of a web page.

    Strips HTML tags and returns plain text (best-effort).  Used by the
    Single-Agent Summarizer to obtain article content.
    """
    async with httpx.AsyncClient(follow_redirects=True, timeout=timeout) as client:
        resp = await client.get(url, headers={"User-Agent": "AgentScalingLab/0.1"})
        resp.raise_for_status()
        html = resp.text

    # Crude HTML → plain-text extraction (no heavy dependency required)
    text = _strip_html(html)
    return ToolResult(name="browse", output=text)


# ---------------------------------------------------------------------------
# summarize – condense text via LLM
# ---------------------------------------------------------------------------

async def summarize(text: str, llm: Any, max_length: int = 300) -> ToolResult:
    """
    Use an LLM to summarize *text* into ≤ *max_length* words.

    Parameters
    ----------
    text : str
        The long-form text to summarize.
    llm : LLMProvider
        An initialised LLM wrapper from core/llm.py.
    max_length : int
        Target word count for the summary.

    Returns
    -------
    ToolResult with the summary and token count.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise summarizer. Summarize the following text "
                f"in at most {max_length} words. Return only the summary."
            ),
        },
        {"role": "user", "content": text[:15_000]},   # truncate to stay within context
    ]
    resp = await llm.chat(messages, temperature=0.3)
    return ToolResult(
        name="summarize",
        output=resp.content,
        tokens_used=resp.total_tokens,
        raw=resp,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _strip_html(html: str) -> str:
    """Remove HTML tags and collapse whitespace (best-effort)."""
    # Remove script/style blocks entirely
    html = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.DOTALL | re.IGNORECASE)
    # Remove all remaining tags
    text = re.sub(r"<[^>]+>", " ", html)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text
