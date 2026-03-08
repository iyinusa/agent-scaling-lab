"""
tests/test_tools.py – Unit tests for core/tools.py

Tests the browse and summarize tools, including HTML stripping.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from agent_lab.core.tools import ToolResult, _strip_html, browse, summarize


# ======================================================================
# _strip_html
# ======================================================================

class TestStripHtml:
    def test_removes_tags(self):
        assert _strip_html("<p>Hello</p>") == "Hello"

    def test_removes_scripts(self):
        html = '<script type="text/javascript">alert("x")</script><p>Safe</p>'
        assert "alert" not in _strip_html(html)
        assert "Safe" in _strip_html(html)

    def test_removes_style(self):
        html = "<style>body{color:red;}</style><p>Visible</p>"
        result = _strip_html(html)
        assert "body" not in result
        assert "Visible" in result

    def test_collapses_whitespace(self):
        html = "<p>Line    one</p>  <p>Line   two</p>"
        result = _strip_html(html)
        assert "  " not in result

    def test_empty_input(self):
        assert _strip_html("") == ""


# ======================================================================
# browse
# ======================================================================

class TestBrowse:
    @pytest.mark.asyncio
    async def test_browse_success(self):
        """Test browse with a mocked HTTP response."""
        mock_response = AsyncMock()
        mock_response.text = "<html><body><p>Hello World</p></body></html>"
        mock_response.raise_for_status = lambda: None

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("agent_lab.core.tools.httpx.AsyncClient", return_value=mock_client):
            result = await browse("https://example.com")

        assert isinstance(result, ToolResult)
        assert result.name == "browse"
        assert "Hello World" in result.output

    @pytest.mark.asyncio
    async def test_browse_strips_html(self):
        """Verify HTML is stripped from browse output."""
        mock_response = AsyncMock()
        mock_response.text = "<div class='x'><b>Bold text</b></div>"
        mock_response.raise_for_status = lambda: None

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("agent_lab.core.tools.httpx.AsyncClient", return_value=mock_client):
            result = await browse("https://example.com")

        assert "<div" not in result.output
        assert "Bold text" in result.output


# ======================================================================
# summarize
# ======================================================================

class TestSummarize:
    @pytest.mark.asyncio
    async def test_summarize_calls_llm(self):
        """Summarize should call the LLM and return a ToolResult."""
        mock_llm = AsyncMock()
        mock_resp = AsyncMock()
        mock_resp.content = "This is a short summary."
        mock_resp.total_tokens = 150
        mock_llm.chat = AsyncMock(return_value=mock_resp)

        result = await summarize("A very long article text...", llm=mock_llm)

        assert isinstance(result, ToolResult)
        assert result.name == "summarize"
        assert result.output == "This is a short summary."
        assert result.tokens_used == 150
        mock_llm.chat.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_summarize_truncates_input(self):
        """Text longer than 15k chars should be truncated before sending to LLM."""
        long_text = "x" * 20_000
        mock_llm = AsyncMock()
        mock_resp = AsyncMock()
        mock_resp.content = "summary"
        mock_resp.total_tokens = 50
        mock_llm.chat = AsyncMock(return_value=mock_resp)

        await summarize(long_text, llm=mock_llm)

        # Verify the user message content was truncated
        call_args = mock_llm.chat.call_args[0][0]  # first positional arg: messages
        user_msg = [m for m in call_args if m["role"] == "user"][0]
        assert len(user_msg["content"]) == 15_000
