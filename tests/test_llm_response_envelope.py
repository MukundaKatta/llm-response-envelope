"""Tests for llm_response_envelope.

These tests use only the Python standard library (``unittest``) so they run
with::

    python3 -m unittest discover -s tests

No third-party test runner is required.
"""

from __future__ import annotations

import os
import sys
import unittest

# Make the src-layout package importable without an editable install, so the
# suite runs with a bare `python3 -m unittest discover -s tests`.
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from llm_response_envelope import (  # noqa: E402
    Provider,
    ResponseEnvelope,
    ResponseEnvelopeParser,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

ANTHROPIC_RESPONSE = {
    "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-6",
    "stop_reason": "end_turn",
    "content": [{"type": "text", "text": "Hello, world!"}],
    "usage": {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_input_tokens": 2,
        "cache_creation_input_tokens": 8,
    },
}

OPENAI_RESPONSE = {
    "id": "chatcmpl-abc123",
    "object": "chat.completion",
    "model": "gpt-5.4",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from OpenAI!"},
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 12,
        "completion_tokens": 6,
        "total_tokens": 18,
    },
}

PARSER = ResponseEnvelopeParser()


# ---------------------------------------------------------------------------
# Provider enum
# ---------------------------------------------------------------------------


class ProviderEnumTest(unittest.TestCase):
    def test_provider_values(self):
        self.assertEqual(Provider.ANTHROPIC.value, "anthropic")
        self.assertEqual(Provider.OPENAI.value, "openai")
        self.assertEqual(Provider.UNKNOWN.value, "unknown")

    def test_provider_is_str(self):
        # Provider is a str subclass, so equality with the raw value holds.
        self.assertEqual(Provider.ANTHROPIC, "anthropic")


# ---------------------------------------------------------------------------
# ResponseEnvelope
# ---------------------------------------------------------------------------


class ResponseEnvelopeTest(unittest.TestCase):
    def test_total_tokens_both_present(self):
        env = ResponseEnvelope(
            provider=Provider.ANTHROPIC,
            model="m",
            content="hi",
            stop_reason="end_turn",
            input_tokens=10,
            output_tokens=5,
        )
        self.assertEqual(env.total_tokens(), 15)

    def test_total_tokens_input_none(self):
        env = ResponseEnvelope(
            provider=Provider.ANTHROPIC,
            model="m",
            content="",
            stop_reason="",
            input_tokens=None,
            output_tokens=5,
        )
        self.assertIsNone(env.total_tokens())

    def test_total_tokens_output_none(self):
        env = ResponseEnvelope(
            provider=Provider.ANTHROPIC,
            model="m",
            content="",
            stop_reason="",
            input_tokens=10,
            output_tokens=None,
        )
        self.assertIsNone(env.total_tokens())

    def test_total_tokens_both_none(self):
        env = ResponseEnvelope(
            provider=Provider.UNKNOWN, model="", content="", stop_reason=""
        )
        self.assertIsNone(env.total_tokens())

    def test_total_tokens_zero(self):
        # Zero is a valid count and must not be treated like None.
        env = ResponseEnvelope(
            provider=Provider.OPENAI,
            model="m",
            content="",
            stop_reason="stop",
            input_tokens=0,
            output_tokens=0,
        )
        self.assertEqual(env.total_tokens(), 0)
        self.assertTrue(env.has_usage())

    def test_has_usage_true(self):
        env = ResponseEnvelope(
            provider=Provider.OPENAI,
            model="m",
            content="",
            stop_reason="stop",
            input_tokens=5,
            output_tokens=3,
        )
        self.assertTrue(env.has_usage())

    def test_has_usage_false_missing_input(self):
        env = ResponseEnvelope(
            provider=Provider.OPENAI,
            model="m",
            content="",
            stop_reason="stop",
            output_tokens=3,
        )
        self.assertFalse(env.has_usage())

    def test_has_usage_false_missing_output(self):
        env = ResponseEnvelope(
            provider=Provider.OPENAI,
            model="m",
            content="",
            stop_reason="stop",
            input_tokens=5,
        )
        self.assertFalse(env.has_usage())

    def test_is_complete_true(self):
        env = ResponseEnvelope(
            provider=Provider.ANTHROPIC, model="m", content="", stop_reason="end_turn"
        )
        self.assertTrue(env.is_complete())

    def test_is_complete_false(self):
        env = ResponseEnvelope(
            provider=Provider.ANTHROPIC, model="m", content="", stop_reason=""
        )
        self.assertFalse(env.is_complete())

    def test_to_dict(self):
        env = ResponseEnvelope(
            provider=Provider.ANTHROPIC,
            model="claude-sonnet-4-6",
            content="hi",
            stop_reason="end_turn",
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=2,
            cache_write_tokens=8,
            request_id="req-abc",
        )
        d = env.to_dict()
        self.assertEqual(d["provider"], "anthropic")
        self.assertEqual(d["model"], "claude-sonnet-4-6")
        self.assertEqual(d["content"], "hi")
        self.assertEqual(d["stop_reason"], "end_turn")
        self.assertEqual(d["input_tokens"], 10)
        self.assertEqual(d["output_tokens"], 5)
        self.assertEqual(d["cache_read_tokens"], 2)
        self.assertEqual(d["cache_write_tokens"], 8)
        self.assertEqual(d["request_id"], "req-abc")
        self.assertEqual(d["total_tokens"], 15)

    def test_to_dict_excludes_raw(self):
        env = ResponseEnvelope(
            provider=Provider.UNKNOWN,
            model="",
            content="",
            stop_reason="",
            raw={"some": "payload"},
        )
        d = env.to_dict()
        self.assertNotIn("raw", d)

    def test_to_dict_is_json_serialisable(self):
        import json

        env = PARSER.parse(ANTHROPIC_RESPONSE)
        # Round-trips through JSON without error.
        restored = json.loads(json.dumps(env.to_dict()))
        self.assertEqual(restored["provider"], "anthropic")
        self.assertEqual(restored["total_tokens"], 15)

    def test_repr_with_tokens(self):
        env = ResponseEnvelope(
            provider=Provider.ANTHROPIC,
            model="claude-sonnet-4-6",
            content="hi",
            stop_reason="end_turn",
            input_tokens=10,
            output_tokens=5,
        )
        r = repr(env)
        self.assertIn("anthropic", r)
        self.assertIn("claude-sonnet-4-6", r)
        self.assertIn("end_turn", r)
        self.assertIn("tokens=15", r)

    def test_repr_no_tokens(self):
        env = ResponseEnvelope(
            provider=Provider.UNKNOWN, model="", content="", stop_reason=""
        )
        self.assertNotIn("tokens", repr(env))


# ---------------------------------------------------------------------------
# parse_anthropic
# ---------------------------------------------------------------------------


class ParseAnthropicTest(unittest.TestCase):
    def test_provider(self):
        env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
        self.assertEqual(env.provider, Provider.ANTHROPIC)

    def test_model(self):
        env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
        self.assertEqual(env.model, "claude-sonnet-4-6")

    def test_content(self):
        env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
        self.assertEqual(env.content, "Hello, world!")

    def test_stop_reason(self):
        env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
        self.assertEqual(env.stop_reason, "end_turn")

    def test_tokens(self):
        env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
        self.assertEqual(env.input_tokens, 10)
        self.assertEqual(env.output_tokens, 5)
        self.assertEqual(env.total_tokens(), 15)

    def test_cache_tokens(self):
        env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
        self.assertEqual(env.cache_read_tokens, 2)
        self.assertEqual(env.cache_write_tokens, 8)

    def test_request_id(self):
        env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
        self.assertEqual(env.request_id, "msg_01XFDUDYJgAACzvnptvVoYEL")

    def test_raw_is_original_reference(self):
        env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
        self.assertIs(env.raw, ANTHROPIC_RESPONSE)

    def test_multi_text_blocks_skip_tool_use(self):
        resp = {
            "type": "message",
            "stop_reason": "end_turn",
            "model": "m",
            "content": [
                {"type": "text", "text": "part one"},
                {"type": "tool_use", "name": "search", "input": {}},
                {"type": "text", "text": "part two"},
            ],
        }
        env = PARSER.parse_anthropic(resp)
        self.assertEqual(env.content, "part one\npart two")

    def test_bare_string_content(self):
        resp = {
            "type": "message",
            "stop_reason": "end_turn",
            "model": "m",
            "content": "raw string",
        }
        env = PARSER.parse_anthropic(resp)
        self.assertEqual(env.content, "raw string")

    def test_non_string_text_block_is_skipped(self):
        # Regression: a text block whose "text" is not a string must not raise.
        # The None-valued block is skipped entirely; the valid block is kept.
        resp = {
            "type": "message",
            "stop_reason": "end_turn",
            "model": "m",
            "content": [
                {"type": "text", "text": None},
                {"type": "text", "text": "kept"},
            ],
        }
        env = PARSER.parse_anthropic(resp)
        self.assertEqual(env.content, "kept")

    def test_content_not_a_list_or_string(self):
        resp = {"type": "message", "stop_reason": "end_turn", "model": "m",
                "content": 123}
        env = PARSER.parse_anthropic(resp)
        self.assertEqual(env.content, "")

    def test_no_usage(self):
        resp = {
            "type": "message",
            "stop_reason": "end_turn",
            "model": "m",
            "content": [],
        }
        env = PARSER.parse_anthropic(resp)
        self.assertIsNone(env.input_tokens)
        self.assertIsNone(env.output_tokens)
        self.assertFalse(env.has_usage())

    def test_empty_stop_reason(self):
        resp = {"type": "message", "model": "m", "content": []}
        env = PARSER.parse_anthropic(resp)
        self.assertEqual(env.stop_reason, "")
        self.assertFalse(env.is_complete())

    def test_missing_fields_default_to_empty(self):
        env = PARSER.parse_anthropic({})
        self.assertEqual(env.model, "")
        self.assertEqual(env.content, "")
        self.assertEqual(env.stop_reason, "")
        self.assertEqual(env.request_id, "")
        self.assertEqual(env.provider, Provider.ANTHROPIC)


# ---------------------------------------------------------------------------
# parse_openai
# ---------------------------------------------------------------------------


class ParseOpenAITest(unittest.TestCase):
    def test_provider(self):
        env = PARSER.parse_openai(OPENAI_RESPONSE)
        self.assertEqual(env.provider, Provider.OPENAI)

    def test_model(self):
        env = PARSER.parse_openai(OPENAI_RESPONSE)
        self.assertEqual(env.model, "gpt-5.4")

    def test_content(self):
        env = PARSER.parse_openai(OPENAI_RESPONSE)
        self.assertEqual(env.content, "Hello from OpenAI!")

    def test_stop_reason(self):
        env = PARSER.parse_openai(OPENAI_RESPONSE)
        self.assertEqual(env.stop_reason, "stop")

    def test_tokens(self):
        env = PARSER.parse_openai(OPENAI_RESPONSE)
        self.assertEqual(env.input_tokens, 12)
        self.assertEqual(env.output_tokens, 6)
        self.assertEqual(env.total_tokens(), 18)

    def test_no_cache_tokens(self):
        env = PARSER.parse_openai(OPENAI_RESPONSE)
        self.assertIsNone(env.cache_read_tokens)
        self.assertIsNone(env.cache_write_tokens)

    def test_request_id(self):
        env = PARSER.parse_openai(OPENAI_RESPONSE)
        self.assertEqual(env.request_id, "chatcmpl-abc123")

    def test_no_choices(self):
        resp = {"model": "gpt-5.4", "choices": [], "usage": {}}
        env = PARSER.parse_openai(resp)
        self.assertEqual(env.content, "")
        self.assertEqual(env.stop_reason, "")

    def test_null_content_tool_call(self):
        # When the model calls a tool, message.content is null.
        resp = {
            "id": "x",
            "model": "gpt-5.4",
            "choices": [
                {
                    "message": {"role": "assistant", "content": None},
                    "finish_reason": "tool_calls",
                }
            ],
        }
        env = PARSER.parse_openai(resp)
        self.assertEqual(env.content, "")
        self.assertEqual(env.stop_reason, "tool_calls")

    def test_no_usage(self):
        resp = {
            "id": "x",
            "model": "gpt-5.4",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "hi"},
                    "finish_reason": "stop",
                }
            ],
        }
        env = PARSER.parse_openai(resp)
        self.assertIsNone(env.input_tokens)
        self.assertIsNone(env.output_tokens)


# ---------------------------------------------------------------------------
# parse (auto-detect)
# ---------------------------------------------------------------------------


class ParseAutoDetectTest(unittest.TestCase):
    def test_detects_anthropic(self):
        env = PARSER.parse(ANTHROPIC_RESPONSE)
        self.assertEqual(env.provider, Provider.ANTHROPIC)
        self.assertEqual(env.content, "Hello, world!")

    def test_detects_openai(self):
        env = PARSER.parse(OPENAI_RESPONSE)
        self.assertEqual(env.provider, Provider.OPENAI)
        self.assertEqual(env.content, "Hello from OpenAI!")

    def test_detects_anthropic_by_type_message(self):
        resp = {
            "type": "message",
            "model": "m",
            "content": [{"type": "text", "text": "hi"}],
        }
        env = PARSER.parse(resp)
        self.assertEqual(env.provider, Provider.ANTHROPIC)

    def test_unknown_provider(self):
        resp = {"something": "unexpected"}
        env = PARSER.parse(resp)
        self.assertEqual(env.provider, Provider.UNKNOWN)
        self.assertEqual(env.content, "")

    def test_unknown_model_fallback(self):
        resp = {"something": "else", "model": "custom-model"}
        env = PARSER.parse(resp)
        self.assertEqual(env.model, "custom-model")

    def test_unknown_keeps_raw(self):
        resp = {"weird": "shape"}
        env = PARSER.parse(resp)
        self.assertIs(env.raw, resp)

    def test_anthropic_is_complete(self):
        env = PARSER.parse(ANTHROPIC_RESPONSE)
        self.assertTrue(env.is_complete())

    def test_openai_is_complete(self):
        env = PARSER.parse(OPENAI_RESPONSE)
        self.assertTrue(env.is_complete())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
