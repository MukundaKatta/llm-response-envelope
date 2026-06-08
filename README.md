# llm-response-envelope

[![CI](https://github.com/MukundaKatta/llm-response-envelope/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/llm-response-envelope/actions/workflows/ci.yml)

Normalize Anthropic and OpenAI API responses into a common envelope. Zero runtime dependencies, fully type-hinted.

Different LLM providers return different response shapes: Anthropic uses a
`content` block list with `usage.input_tokens`, OpenAI uses `choices[].message`
with `usage.prompt_tokens`. This library parses either raw response dict into a
single consistent `ResponseEnvelope` with the extracted text, token counts,
stop reason, and request ID — so the rest of your code does not have to branch
on the provider.

## Install

```bash
pip install llm-response-envelope
```

Requires Python 3.9+. No third-party dependencies.

## Usage

```python
from llm_response_envelope import ResponseEnvelopeParser

parser = ResponseEnvelopeParser()

# A raw response dict as returned by the Anthropic Messages API
# (for example, anthropic_client.messages.create(...).model_dump()).
anthropic_response = {
    "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
    "type": "message",
    "model": "claude-sonnet-4-6",
    "stop_reason": "end_turn",
    "content": [{"type": "text", "text": "Hello, world!"}],
    "usage": {"input_tokens": 42, "output_tokens": 128},
}

# Auto-detect the provider and normalize.
env = parser.parse(anthropic_response)

print(env.provider)        # Provider.ANTHROPIC
print(env.model)           # "claude-sonnet-4-6"
print(env.content)         # "Hello, world!"
print(env.stop_reason)     # "end_turn"
print(env.input_tokens)    # 42
print(env.output_tokens)   # 128
print(env.total_tokens())  # 170
print(env.has_usage())     # True
print(env.is_complete())   # True
```

The same code handles an OpenAI Chat Completions response without changes:

```python
openai_response = {
    "id": "chatcmpl-abc123",
    "model": "gpt-4o",
    "choices": [
        {
            "message": {"role": "assistant", "content": "Hello from OpenAI!"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 6},
}

env = parser.parse(openai_response)
print(env.provider)   # Provider.OPENAI
print(env.content)    # "Hello from OpenAI!"
print(env.stop_reason)  # "stop"
```

## Provider-specific parsing

```python
env = parser.parse_anthropic(response)   # force Anthropic
env = parser.parse_openai(response)      # force OpenAI
```

## ResponseEnvelope fields

| Field | Description |
|-------|-------------|
| `provider` | `Provider.ANTHROPIC`, `Provider.OPENAI`, or `Provider.UNKNOWN` |
| `model` | Model identifier string |
| `content` | Extracted text content |
| `stop_reason` | Stop/finish reason |
| `input_tokens` | Prompt token count (or `None`) |
| `output_tokens` | Completion token count (or `None`) |
| `cache_read_tokens` | Anthropic cache-read tokens (or `None`) |
| `cache_write_tokens` | Anthropic cache-creation tokens (or `None`) |
| `request_id` | Provider request/trace ID |
| `raw` | Original response dict |

## Methods

```python
env.total_tokens()   # input + output, or None if either missing
env.has_usage()      # True if both input/output tokens are present
env.is_complete()    # True if stop_reason is non-empty
env.to_dict()        # JSON-serialisable dict (excludes raw)
```

## Provider detection

`parser.parse()` auto-detects the provider from the response keys, in order:

1. `"stop_reason"` + `"content"` at top level → Anthropic
2. `"choices"` at top level → OpenAI
3. `"type": "message"` → Anthropic
4. Otherwise → `Provider.UNKNOWN` (a minimal envelope with empty `content`)

If you already know the provider, skip detection and call `parser.parse_anthropic(response)`
or `parser.parse_openai(response)` directly.

## Robust by design

Parsing never raises on a malformed payload — missing keys, `null` token usage,
a tool-call response whose `content` is `null`, or a text block whose `text` is
not a string all degrade gracefully to empty defaults rather than throwing.

## Development

The test suite uses only the Python standard library (`unittest`), so no
third-party packages are required to run it:

```bash
python3 -m unittest discover -s tests
```

Linting (optional, requires `pip install -e ".[dev]"`):

```bash
ruff check src tests
```

## License

MIT
