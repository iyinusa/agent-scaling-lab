"""
core/llm.py – LLM Provider Wrapper

Thin abstraction over OpenAI / Gemini / Anthropic so every architecture
file can call `llm.chat(...)` without caring about the provider.

Environment variables (set in .env):
    DEFAULT_LLM_PROVIDER  – "openai" | "gemini" | "anthropic"
    DEFAULT_MODEL_NAME    – model identifier
    OPENAI_API_KEY / GOOGLE_API_KEY / ANTHROPIC_API_KEY
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv

load_dotenv()


@dataclass
class LLMResponse:
    """Unified response from any LLM provider."""
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str
    raw: Any = None              # provider-specific raw response


class LLMProvider:
    """
    Unified LLM interface.

    Usage:
        llm = LLMProvider()                       # uses defaults from .env
        llm = LLMProvider(provider="openai", model="gpt-4o-mini")
        resp = await llm.chat([{"role": "user", "content": "Hello"}])
    """

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.provider = (provider or os.getenv("DEFAULT_LLM_PROVIDER", "openai")).lower()
        self.model = model or os.getenv("DEFAULT_MODEL_NAME", "gpt-4o-mini")
        self._api_key = api_key  # explicit override; otherwise read from env per-provider

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Route to the correct provider."""
        if self.provider == "openai":
            return await self._chat_openai(messages, temperature, max_tokens)
        elif self.provider == "gemini":
            return await self._chat_gemini(messages, temperature, max_tokens)
        elif self.provider == "anthropic":
            return await self._chat_anthropic(messages, temperature, max_tokens)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

    # ------------------------------------------------------------------
    # Provider implementations
    # ------------------------------------------------------------------

    async def _chat_openai(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self._api_key or os.getenv("OPENAI_API_KEY"))
        resp = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = resp.choices[0]
        usage = resp.usage
        return LLMResponse(
            content=choice.message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
            model=resp.model,
            raw=resp,
        )

    async def _chat_gemini(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self._api_key or os.getenv("GOOGLE_API_KEY"))

        # Convert chat format to Gemini Content parts
        contents: list[types.Content] = []
        system_text = ""
        for msg in messages:
            if msg["role"] == "system":
                system_text += msg["content"] + "\n"
            else:
                role = "user" if msg["role"] == "user" else "model"
                contents.append(types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg["content"])],
                ))

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            system_instruction=system_text.strip() if system_text else None,
        )

        resp = await client.aio.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        text = resp.text or ""
        usage = resp.usage_metadata
        prompt_tok = usage.prompt_token_count if usage else 0
        completion_tok = usage.candidates_token_count if usage else 0
        return LLMResponse(
            content=text,
            prompt_tokens=prompt_tok,
            completion_tokens=completion_tok,
            total_tokens=prompt_tok + completion_tok,
            model=self.model,
            raw=resp,
        )

    async def _chat_anthropic(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=self._api_key or os.getenv("ANTHROPIC_API_KEY"))

        # Anthropic requires system prompt separated from messages
        system_text = ""
        chat_msgs = []
        for msg in messages:
            if msg["role"] == "system":
                system_text += msg["content"] + "\n"
            else:
                chat_msgs.append(msg)

        resp = await client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_text.strip() if system_text else None,
            messages=chat_msgs,
        )
        text = resp.content[0].text if resp.content else ""
        return LLMResponse(
            content=text,
            prompt_tokens=resp.usage.input_tokens if resp.usage else 0,
            completion_tokens=resp.usage.output_tokens if resp.usage else 0,
            total_tokens=(
                (resp.usage.input_tokens + resp.usage.output_tokens) if resp.usage else 0
            ),
            model=resp.model,
            raw=resp,
        )
