"""Normalize Anthropic and OpenAI API responses into a common envelope.

Example::

    from llm_response_envelope import ResponseEnvelopeParser

    parser = ResponseEnvelopeParser()

    # Anthropic response dict
    env = parser.parse(anthropic_response)
    print(env.content)        # extracted text
    print(env.model)          # "claude-sonnet-4-6"
    print(env.stop_reason)    # "end_turn"
    print(env.input_tokens)   # 42
    print(env.output_tokens)  # 128
    print(env.total_tokens()) # 170

    # OpenAI response dict
    env = parser.parse(openai_response)
    print(env.content)        # extracted text
    print(env.stop_reason)    # "stop"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Provider(str, Enum):
    """Detected LLM provider."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    UNKNOWN = "unknown"


@dataclass
class ResponseEnvelope:
    """Normalised representation of an LLM API response.

    Attributes:
        provider:           Detected provider.
        model:              Model identifier string, or empty string.
        content:            Extracted text content from the response.
        stop_reason:        Stop/finish reason, or empty string.
        input_tokens:       Prompt/input token count, or ``None``.
        output_tokens:      Completion/output token count, or ``None``.
        cache_read_tokens:  Anthropic cache-read token count, or ``None``.
        cache_write_tokens: Anthropic cache-creation token count, or ``None``.
        request_id:         Provider request/trace ID, or empty string.
        raw:                The original response dict (reference, not copied).
    """

    provider: Provider
    model: str
    content: str
    stop_reason: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    request_id: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------

    def total_tokens(self) -> int | None:
        """Sum of input and output tokens, or ``None`` if either is absent."""
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens

    def has_usage(self) -> bool:
        """``True`` if token usage data is available."""
        return self.input_tokens is not None and self.output_tokens is not None

    def is_complete(self) -> bool:
        """``True`` if a non-empty stop reason was returned."""
        return bool(self.stop_reason)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation (excludes ``raw``)."""
        return {
            "provider": self.provider.value,
            "model": self.model,
            "content": self.content,
            "stop_reason": self.stop_reason,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "request_id": self.request_id,
            "total_tokens": self.total_tokens(),
        }

    def __repr__(self) -> str:
        tokens = self.total_tokens()
        tok_str = f", tokens={tokens}" if tokens is not None else ""
        return (
            f"ResponseEnvelope(provider={self.provider.value!r}, "
            f"model={self.model!r}, "
            f"stop_reason={self.stop_reason!r}"
            f"{tok_str})"
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _extract_anthropic_text(content: Any) -> str:
    """Pull text from an Anthropic content list or bare string.

    Concatenates the ``text`` of every ``{"type": "text", ...}`` block with
    newlines, ignoring non-text blocks such as ``tool_use``. A bare string is
    returned unchanged. Blocks whose ``text`` field is missing or not a string
    are skipped rather than raising, so malformed payloads degrade gracefully.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _extract_openai_text(response: dict[str, Any]) -> str:
    """Pull text from OpenAI choices[0].message.content."""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message", {})
    if not isinstance(message, dict):
        return ""
    content = message.get("content", "")
    return content if isinstance(content, str) else ""


def _detect_provider(response: dict[str, Any]) -> Provider:
    """Heuristic provider detection from response keys."""
    # Anthropic: has "content" list and "stop_reason" at top level
    if "stop_reason" in response and "content" in response:
        return Provider.ANTHROPIC
    # OpenAI: has "choices" list
    if "choices" in response:
        return Provider.OPENAI
    # Anthropic fallback: has "type": "message"
    if response.get("type") == "message":
        return Provider.ANTHROPIC
    return Provider.UNKNOWN


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class ResponseEnvelopeParser:
    """Parse LLM API response dicts into :class:`ResponseEnvelope` objects.

    Example::

        parser = ResponseEnvelopeParser()

        env = parser.parse(response)              # auto-detect
        env = parser.parse_anthropic(response)    # force Anthropic
        env = parser.parse_openai(response)       # force OpenAI
    """

    # ------------------------------------------------------------------
    # Provider-specific parsers
    # ------------------------------------------------------------------

    def parse_anthropic(self, response: dict[str, Any]) -> ResponseEnvelope:
        """Parse an Anthropic Messages API response dict.

        Args:
            response: Raw Anthropic API response as a dict.

        Returns:
            Populated :class:`ResponseEnvelope`.
        """
        content = _extract_anthropic_text(response.get("content", []))
        stop_reason = response.get("stop_reason", "") or ""
        model = response.get("model", "") or ""
        request_id = response.get("id", "") or ""

        usage = response.get("usage") or {}
        input_tokens: int | None = usage.get("input_tokens")
        output_tokens: int | None = usage.get("output_tokens")
        cache_read: int | None = usage.get("cache_read_input_tokens")
        cache_write: int | None = usage.get("cache_creation_input_tokens")

        return ResponseEnvelope(
            provider=Provider.ANTHROPIC,
            model=model,
            content=content,
            stop_reason=stop_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            request_id=request_id,
            raw=response,
        )

    def parse_openai(self, response: dict[str, Any]) -> ResponseEnvelope:
        """Parse an OpenAI Chat Completions API response dict.

        Args:
            response: Raw OpenAI API response as a dict.

        Returns:
            Populated :class:`ResponseEnvelope`.
        """
        content = _extract_openai_text(response)
        model = response.get("model", "") or ""
        request_id = response.get("id", "") or ""

        # finish_reason from first choice
        choices = response.get("choices") or []
        stop_reason = ""
        if choices and isinstance(choices[0], dict):
            stop_reason = choices[0].get("finish_reason", "") or ""

        usage = response.get("usage") or {}
        input_tokens: int | None = usage.get("prompt_tokens")
        output_tokens: int | None = usage.get("completion_tokens")

        return ResponseEnvelope(
            provider=Provider.OPENAI,
            model=model,
            content=content,
            stop_reason=stop_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            raw=response,
            request_id=request_id,
        )

    def parse(self, response: dict[str, Any]) -> ResponseEnvelope:
        """Auto-detect provider and parse the response.

        Args:
            response: Raw API response dict from any supported provider.

        Returns:
            Populated :class:`ResponseEnvelope`.
        """
        provider = _detect_provider(response)
        if provider == Provider.ANTHROPIC:
            return self.parse_anthropic(response)
        if provider == Provider.OPENAI:
            return self.parse_openai(response)
        # Unknown provider — return a minimal envelope
        return ResponseEnvelope(
            provider=Provider.UNKNOWN,
            model=response.get("model", "") or "",
            content="",
            stop_reason="",
            raw=response,
        )
