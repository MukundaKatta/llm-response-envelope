"""Tests for llm_response_envelope."""

from __future__ import annotations

from llm_response_envelope import Provider, ResponseEnvelope, ResponseEnvelopeParser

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


# ---------------------------------------------------------------------------
# Provider enum
# ---------------------------------------------------------------------------


def test_provider_values():
    assert Provider.ANTHROPIC.value == "anthropic"
    assert Provider.OPENAI.value == "openai"
    assert Provider.UNKNOWN.value == "unknown"


# ---------------------------------------------------------------------------
# ResponseEnvelope
# ---------------------------------------------------------------------------


def test_envelope_total_tokens_both_present():
    env = ResponseEnvelope(
        provider=Provider.ANTHROPIC,
        model="m",
        content="hi",
        stop_reason="end_turn",
        input_tokens=10,
        output_tokens=5,
    )
    assert env.total_tokens() == 15


def test_envelope_total_tokens_input_none():
    env = ResponseEnvelope(
        provider=Provider.ANTHROPIC,
        model="m",
        content="",
        stop_reason="",
        input_tokens=None,
        output_tokens=5,
    )
    assert env.total_tokens() is None


def test_envelope_total_tokens_output_none():
    env = ResponseEnvelope(
        provider=Provider.ANTHROPIC,
        model="m",
        content="",
        stop_reason="",
        input_tokens=10,
        output_tokens=None,
    )
    assert env.total_tokens() is None


def test_envelope_total_tokens_both_none():
    env = ResponseEnvelope(
        provider=Provider.UNKNOWN, model="", content="", stop_reason=""
    )
    assert env.total_tokens() is None


def test_envelope_has_usage_true():
    env = ResponseEnvelope(
        provider=Provider.OPENAI,
        model="m",
        content="",
        stop_reason="stop",
        input_tokens=5,
        output_tokens=3,
    )
    assert env.has_usage() is True


def test_envelope_has_usage_false_missing_input():
    env = ResponseEnvelope(
        provider=Provider.OPENAI,
        model="m",
        content="",
        stop_reason="stop",
        output_tokens=3,
    )
    assert env.has_usage() is False


def test_envelope_has_usage_false_missing_output():
    env = ResponseEnvelope(
        provider=Provider.OPENAI,
        model="m",
        content="",
        stop_reason="stop",
        input_tokens=5,
    )
    assert env.has_usage() is False


def test_envelope_is_complete_true():
    env = ResponseEnvelope(
        provider=Provider.ANTHROPIC, model="m", content="", stop_reason="end_turn"
    )
    assert env.is_complete() is True


def test_envelope_is_complete_false():
    env = ResponseEnvelope(
        provider=Provider.ANTHROPIC, model="m", content="", stop_reason=""
    )
    assert env.is_complete() is False


def test_envelope_to_dict():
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
    assert d["provider"] == "anthropic"
    assert d["model"] == "claude-sonnet-4-6"
    assert d["content"] == "hi"
    assert d["stop_reason"] == "end_turn"
    assert d["input_tokens"] == 10
    assert d["output_tokens"] == 5
    assert d["cache_read_tokens"] == 2
    assert d["cache_write_tokens"] == 8
    assert d["request_id"] == "req-abc"
    assert d["total_tokens"] == 15


def test_envelope_to_dict_no_raw():
    env = ResponseEnvelope(
        provider=Provider.UNKNOWN, model="", content="", stop_reason=""
    )
    d = env.to_dict()
    assert "raw" not in d


def test_envelope_repr_with_tokens():
    env = ResponseEnvelope(
        provider=Provider.ANTHROPIC,
        model="claude-sonnet-4-6",
        content="hi",
        stop_reason="end_turn",
        input_tokens=10,
        output_tokens=5,
    )
    r = repr(env)
    assert "anthropic" in r
    assert "claude-sonnet-4-6" in r
    assert "end_turn" in r
    assert "tokens=15" in r


def test_envelope_repr_no_tokens():
    env = ResponseEnvelope(
        provider=Provider.UNKNOWN, model="", content="", stop_reason=""
    )
    r = repr(env)
    assert "tokens" not in r


# ---------------------------------------------------------------------------
# parse_anthropic
# ---------------------------------------------------------------------------

PARSER = ResponseEnvelopeParser()


def test_parse_anthropic_provider():
    env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
    assert env.provider == Provider.ANTHROPIC


def test_parse_anthropic_model():
    env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
    assert env.model == "claude-sonnet-4-6"


def test_parse_anthropic_content():
    env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
    assert env.content == "Hello, world!"


def test_parse_anthropic_stop_reason():
    env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
    assert env.stop_reason == "end_turn"


def test_parse_anthropic_tokens():
    env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
    assert env.input_tokens == 10
    assert env.output_tokens == 5
    assert env.total_tokens() == 15


def test_parse_anthropic_cache_tokens():
    env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
    assert env.cache_read_tokens == 2
    assert env.cache_write_tokens == 8


def test_parse_anthropic_request_id():
    env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
    assert env.request_id == "msg_01XFDUDYJgAACzvnptvVoYEL"


def test_parse_anthropic_raw():
    env = PARSER.parse_anthropic(ANTHROPIC_RESPONSE)
    assert env.raw is ANTHROPIC_RESPONSE


def test_parse_anthropic_multi_text_blocks():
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
    assert "part one" in env.content
    assert "part two" in env.content


def test_parse_anthropic_bare_string_content():
    resp = {
        "type": "message",
        "stop_reason": "end_turn",
        "model": "m",
        "content": "raw string",
    }
    env = PARSER.parse_anthropic(resp)
    assert env.content == "raw string"


def test_parse_anthropic_no_usage():
    resp = {
        "type": "message",
        "stop_reason": "end_turn",
        "model": "m",
        "content": [],
    }
    env = PARSER.parse_anthropic(resp)
    assert env.input_tokens is None
    assert env.output_tokens is None
    assert not env.has_usage()


def test_parse_anthropic_empty_stop_reason():
    resp = {"type": "message", "model": "m", "content": []}
    env = PARSER.parse_anthropic(resp)
    assert env.stop_reason == ""
    assert not env.is_complete()


# ---------------------------------------------------------------------------
# parse_openai
# ---------------------------------------------------------------------------


def test_parse_openai_provider():
    env = PARSER.parse_openai(OPENAI_RESPONSE)
    assert env.provider == Provider.OPENAI


def test_parse_openai_model():
    env = PARSER.parse_openai(OPENAI_RESPONSE)
    assert env.model == "gpt-5.4"


def test_parse_openai_content():
    env = PARSER.parse_openai(OPENAI_RESPONSE)
    assert env.content == "Hello from OpenAI!"


def test_parse_openai_stop_reason():
    env = PARSER.parse_openai(OPENAI_RESPONSE)
    assert env.stop_reason == "stop"


def test_parse_openai_tokens():
    env = PARSER.parse_openai(OPENAI_RESPONSE)
    assert env.input_tokens == 12
    assert env.output_tokens == 6
    assert env.total_tokens() == 18


def test_parse_openai_no_cache_tokens():
    env = PARSER.parse_openai(OPENAI_RESPONSE)
    assert env.cache_read_tokens is None
    assert env.cache_write_tokens is None


def test_parse_openai_request_id():
    env = PARSER.parse_openai(OPENAI_RESPONSE)
    assert env.request_id == "chatcmpl-abc123"


def test_parse_openai_no_choices():
    resp = {"model": "gpt-5.4", "choices": [], "usage": {}}
    env = PARSER.parse_openai(resp)
    assert env.content == ""
    assert env.stop_reason == ""


def test_parse_openai_no_usage():
    resp = {
        "id": "x",
        "model": "gpt-5.4",
        "choices": [
            {"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
        ],
    }
    env = PARSER.parse_openai(resp)
    assert env.input_tokens is None
    assert env.output_tokens is None


# ---------------------------------------------------------------------------
# parse (auto-detect)
# ---------------------------------------------------------------------------


def test_parse_detects_anthropic():
    env = PARSER.parse(ANTHROPIC_RESPONSE)
    assert env.provider == Provider.ANTHROPIC
    assert env.content == "Hello, world!"


def test_parse_detects_openai():
    env = PARSER.parse(OPENAI_RESPONSE)
    assert env.provider == Provider.OPENAI
    assert env.content == "Hello from OpenAI!"


def test_parse_detects_anthropic_by_type_message():
    resp = {
        "type": "message",
        "model": "m",
        "content": [{"type": "text", "text": "hi"}],
    }
    env = PARSER.parse(resp)
    assert env.provider == Provider.ANTHROPIC


def test_parse_unknown_provider():
    resp = {"something": "unexpected"}
    env = PARSER.parse(resp)
    assert env.provider == Provider.UNKNOWN
    assert env.content == ""


def test_parse_unknown_model_fallback():
    resp = {"something": "else", "model": "custom-model"}
    env = PARSER.parse(resp)
    assert env.model == "custom-model"


def test_parse_anthropic_is_complete():
    env = PARSER.parse(ANTHROPIC_RESPONSE)
    assert env.is_complete()


def test_parse_openai_is_complete():
    env = PARSER.parse(OPENAI_RESPONSE)
    assert env.is_complete()
