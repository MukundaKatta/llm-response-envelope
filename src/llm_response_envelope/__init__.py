"""Normalize Anthropic and OpenAI API responses into a common envelope."""

from __future__ import annotations

from .core import Provider, ResponseEnvelope, ResponseEnvelopeParser

__all__ = [
    "Provider",
    "ResponseEnvelope",
    "ResponseEnvelopeParser",
]
