# tool-schema-validator

Validate LLM tool schemas for Anthropic, OpenAI, and Gemini providers.

## Install

```
pip install tool-schema-validator
```

## Usage

```python
from tool_schema_validator import SchemaValidator

v = SchemaValidator()
schema = {
    "name": "search",
    "description": "Search the web",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
}
result = v.validate_anthropic(schema)
print(result.valid, result.errors)

# Other providers
v.validate_openai({"type": "function", "function": schema})
v.validate_gemini({"name": "search", "parameters": schema["input_schema"]})

# Validate a batch of schemas for one provider
results = v.validate_all([schema, schema], provider="anthropic")
print(v.all_valid([schema], provider="anthropic"))
```

## Development

```
pip install -e ".[dev]"
ruff check src/ tests/
pytest -v
```
