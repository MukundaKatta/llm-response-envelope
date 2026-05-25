# llm-response-envelope

Normalize Anthropic and OpenAI API responses into a common envelope. Zero dependencies.

Parse raw provider response dicts into a single consistent shape with extracted text, token counts, stop reason, and request ID.

## Install

```bash
pip install llm-response-envelope
```

## Usage

```python
from llm_response_envelope import ResponseEnvelopeParser

parser = ResponseEnvelopeParser()

# Auto-detect provider
env = parser.parse(response_dict)

print(env.provider)        # Provider.ANTHROPIC or Provider.OPENAI
print(env.model)           # "claude-sonnet-4-6"
print(env.content)         # extracted text
print(env.stop_reason)     # "end_turn" / "stop"
print(env.input_tokens)    # 42
print(env.output_tokens)   # 128
print(env.total_tokens())  # 170
print(env.has_usage())     # True
print(env.is_complete())   # True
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

Auto-detection checks:
1. `"stop_reason"` + `"content"` at top level → Anthropic
2. `"choices"` at top level → OpenAI
3. `"type": "message"` → Anthropic
4. Otherwise → `Provider.UNKNOWN`

## License

MIT
