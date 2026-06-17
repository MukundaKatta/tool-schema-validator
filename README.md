# tool-schema-validator

[![CI](https://github.com/MukundaKatta/tool-schema-validator/actions/workflows/ci.yml/badge.svg)](https://github.com/MukundaKatta/tool-schema-validator/actions/workflows/ci.yml)

Validate LLM tool (function-calling) schemas for the **Anthropic**, **OpenAI**,
and **Gemini** providers before you ship them to an API.

Each provider expects a slightly different shape for tool definitions. A schema
that is valid for one provider is often subtly wrong for another (wrong wrapper
key, missing `input_schema` vs `parameters`, a non-`object` root type, and so
on). `tool-schema-validator` checks a tool definition against the conventions of
a given provider and returns a structured list of errors and warnings instead of
failing at request time.

- Zero runtime dependencies — pure Python standard library.
- Distinguishes **errors** (the schema will be rejected) from **warnings**
  (allowed, but probably not what you want, e.g. a missing `description`).
- Ships type hints and a `py.typed` marker (PEP 561).

## Install

```bash
pip install tool-schema-validator
```

Requires Python 3.9+.

## Usage

```python
from tool_schema_validator import SchemaValidator

v = SchemaValidator()

schema = {
    "name": "search",
    "description": "Search the web",
    "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
    },
}

result = v.validate_anthropic(schema)
print(result.valid)    # True
print(result.errors)   # []

# Other providers expect different wrapper shapes:
v.validate_openai({"type": "function", "function": schema})
v.validate_gemini({"name": "search", "parameters": schema["input_schema"]})

# Validate a batch of schemas for one provider:
results = v.validate_all([schema, schema], provider="anthropic")
print(v.all_valid([schema], provider="anthropic"))  # True
```

### Inspecting failures

`ValidationResult` carries every issue it found. Each `ValidationIssue` has a
`field` (a dotted path into the schema), a human-readable `reason`, and a
`severity` of `"error"` or `"warning"`:

```python
bad = {"description": "no name", "input_schema": {"type": "array"}}
result = v.validate_anthropic(bad)

print(result.valid)            # False (errors present)
for issue in result.issues:
    print(issue)
# [error] name: Missing required field 'name'
# [error] input_schema.type: Must be 'object'
# [error] input_schema.properties: Missing 'properties' field
```

A `ValidationResult` is also truthy when valid, so you can write
`if result: ...` or `assert result`.

## Provider shapes

| Provider    | Method               | Expected top-level shape                                              |
|-------------|----------------------|----------------------------------------------------------------------|
| Anthropic   | `validate_anthropic` | `{"name", "description", "input_schema": {"type": "object", ...}}`    |
| OpenAI      | `validate_openai`    | `{"type": "function", "function": {"name", "description", "parameters"}}` |
| Gemini      | `validate_gemini`    | `{"name", "description", "parameters": {...}}` (`parameters` optional)|

For all providers, a missing `description` is reported as a **warning**, not an
error, and a parameter property that omits its `type` is also a warning.

## API

### `SchemaValidator`

| Method | Description |
|--------|-------------|
| `validate_anthropic(schema) -> ValidationResult` | Validate an Anthropic tool definition. |
| `validate_openai(schema) -> ValidationResult` | Validate an OpenAI `type: function` tool definition. |
| `validate_gemini(schema) -> ValidationResult` | Validate a Gemini function declaration. |
| `validate_all(schemas, provider="anthropic") -> list[ValidationResult]` | Validate a list of schemas with one provider. Unknown providers fall back to Anthropic. |
| `all_valid(schemas, provider="anthropic") -> bool` | `True` if every schema in the list is valid for the provider. |

### `ValidationResult`

| Member | Description |
|--------|-------------|
| `schema` | The original schema that was validated. |
| `provider` | The provider name the schema was checked against. |
| `issues` | All `ValidationIssue`s found (errors and warnings). |
| `valid` *(property)* | `True` when there are no error-severity issues. |
| `errors` *(property)* | Only the error-severity issues. |
| `warnings` *(property)* | Only the warning-severity issues. |
| `bool(result)` | Equivalent to `result.valid`. |

### `ValidationIssue`

| Member | Description |
|--------|-------------|
| `field` | Dotted path to the offending field (e.g. `input_schema.properties`). |
| `reason` | Human-readable explanation. |
| `severity` | `"error"` or `"warning"` (defaults to `"error"`). |
| `str(issue)` | Formatted as `[severity] field: reason`. |

## Development

Run the tests with the standard library — no third-party dependencies needed:

```bash
python -m unittest discover -s tests -v
```

Optional linting (requires `ruff`):

```bash
pip install ruff
ruff check src/ tests/
```

## License

MIT — see [LICENSE](LICENSE).
