"""Tests for tool-schema-validator.

These tests use the Python standard-library ``unittest`` framework so they
run with no third-party dependencies::

    python3 -m unittest discover -s tests
"""

import sys
import unittest
from pathlib import Path

# Make the suite runnable straight from a checkout without an install step:
#   python3 -m unittest discover -s tests
# When the package is pip-installed, the installed copy wins and this is a
# harmless no-op.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import tool_schema_validator  # noqa: E402
from tool_schema_validator import (  # noqa: E402
    SchemaValidator,
    ValidationIssue,
    ValidationResult,
)

VALID_ANTHROPIC = {
    "name": "search_web",
    "description": "Search the web",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
        },
        "required": ["query"],
    },
}

VALID_OPENAI = {
    "type": "function",
    "function": {
        "name": "search_web",
        "description": "Search the web",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}

VALID_GEMINI = {
    "name": "search_web",
    "description": "Search the web",
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
    },
}


class AnthropicValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.v = SchemaValidator()

    def test_valid(self) -> None:
        result = self.v.validate_anthropic(VALID_ANTHROPIC)
        self.assertTrue(result.valid)
        self.assertEqual(result.provider, "anthropic")
        self.assertEqual(result.errors, [])

    def test_missing_name(self) -> None:
        schema = {**VALID_ANTHROPIC}
        del schema["name"]
        result = self.v.validate_anthropic(schema)
        self.assertFalse(result.valid)
        self.assertTrue(any("name" in i.field for i in result.errors))

    def test_missing_input_schema(self) -> None:
        schema = {"name": "search", "description": "test"}
        result = self.v.validate_anthropic(schema)
        self.assertFalse(result.valid)
        self.assertTrue(any(i.field == "input_schema" for i in result.errors))

    def test_bad_input_schema_type(self) -> None:
        schema = {**VALID_ANTHROPIC, "input_schema": {"type": "array"}}
        result = self.v.validate_anthropic(schema)
        self.assertFalse(result.valid)

    def test_input_schema_not_a_dict(self) -> None:
        schema = {**VALID_ANTHROPIC, "input_schema": "nope"}
        result = self.v.validate_anthropic(schema)
        self.assertFalse(result.valid)
        self.assertTrue(any(i.field == "input_schema" for i in result.errors))

    def test_missing_description_warning(self) -> None:
        schema = {k: v for k, v in VALID_ANTHROPIC.items() if k != "description"}
        result = self.v.validate_anthropic(schema)
        self.assertTrue(any(i.severity == "warning" for i in result.issues))
        # A missing description is only a warning, so the schema stays valid.
        self.assertTrue(result.valid)

    def test_empty_name(self) -> None:
        schema = {**VALID_ANTHROPIC, "name": ""}
        result = self.v.validate_anthropic(schema)
        self.assertFalse(result.valid)

    def test_non_string_name(self) -> None:
        schema = {**VALID_ANTHROPIC, "name": 123}
        result = self.v.validate_anthropic(schema)
        self.assertFalse(result.valid)

    def test_missing_properties(self) -> None:
        schema = {**VALID_ANTHROPIC, "input_schema": {"type": "object"}}
        result = self.v.validate_anthropic(schema)
        self.assertFalse(result.valid)
        self.assertTrue(
            any(i.field == "input_schema.properties" for i in result.errors)
        )

    def test_property_missing_type_is_warning(self) -> None:
        schema = {
            **VALID_ANTHROPIC,
            "input_schema": {
                "type": "object",
                "properties": {"query": {"description": "no type here"}},
            },
        }
        result = self.v.validate_anthropic(schema)
        # Missing per-property "type" is a warning, not an error.
        self.assertTrue(result.valid)
        self.assertTrue(
            any(
                i.severity == "warning" and i.field.endswith("query.type")
                for i in result.issues
            )
        )

    def test_property_schema_not_a_dict(self) -> None:
        schema = {
            **VALID_ANTHROPIC,
            "input_schema": {
                "type": "object",
                "properties": {"query": "not-a-dict"},
            },
        }
        result = self.v.validate_anthropic(schema)
        self.assertFalse(result.valid)


class OpenAIValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.v = SchemaValidator()

    def test_valid(self) -> None:
        result = self.v.validate_openai(VALID_OPENAI)
        self.assertTrue(result.valid)
        self.assertEqual(result.provider, "openai")

    def test_wrong_type(self) -> None:
        schema = {**VALID_OPENAI, "type": "tool"}
        result = self.v.validate_openai(schema)
        self.assertFalse(result.valid)

    def test_missing_function_name(self) -> None:
        schema = {"type": "function", "function": {"description": "test"}}
        result = self.v.validate_openai(schema)
        self.assertFalse(result.valid)

    def test_function_not_dict(self) -> None:
        schema = {"type": "function", "function": "nope"}
        result = self.v.validate_openai(schema)
        self.assertFalse(result.valid)
        self.assertTrue(any(i.field == "function" for i in result.errors))


class GeminiValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.v = SchemaValidator()

    def test_valid(self) -> None:
        result = self.v.validate_gemini(VALID_GEMINI)
        self.assertTrue(result.valid)
        self.assertEqual(result.provider, "gemini")

    def test_missing_name(self) -> None:
        schema = {k: v for k, v in VALID_GEMINI.items() if k != "name"}
        result = self.v.validate_gemini(schema)
        self.assertFalse(result.valid)

    def test_bad_parameters_type(self) -> None:
        schema = {**VALID_GEMINI, "parameters": {"type": "array"}}
        result = self.v.validate_gemini(schema)
        self.assertFalse(result.valid)

    def test_parameters_optional(self) -> None:
        # Gemini allows tools with no parameters at all.
        schema = {"name": "now", "description": "Current time"}
        result = self.v.validate_gemini(schema)
        self.assertTrue(result.valid)


class BatchValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.v = SchemaValidator()

    def test_validate_all_anthropic(self) -> None:
        results = self.v.validate_all(
            [VALID_ANTHROPIC, VALID_ANTHROPIC], provider="anthropic"
        )
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r.valid for r in results))

    def test_validate_all_openai(self) -> None:
        results = self.v.validate_all([VALID_OPENAI], provider="openai")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].provider, "openai")
        self.assertTrue(results[0].valid)

    def test_validate_all_gemini(self) -> None:
        results = self.v.validate_all([VALID_GEMINI], provider="gemini")
        self.assertEqual(results[0].provider, "gemini")
        self.assertTrue(results[0].valid)

    def test_all_valid_true(self) -> None:
        self.assertTrue(self.v.all_valid([VALID_ANTHROPIC], provider="anthropic"))

    def test_all_valid_false(self) -> None:
        bad = {"name": "", "input_schema": {"type": "object"}}
        self.assertFalse(self.v.all_valid([bad], provider="anthropic"))

    def test_validate_all_unknown_provider_falls_back_to_anthropic(self) -> None:
        results = self.v.validate_all([VALID_ANTHROPIC], provider="does-not-exist")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].provider, "anthropic")
        self.assertTrue(results[0].valid)

    def test_validate_all_empty_list(self) -> None:
        self.assertEqual(self.v.validate_all([], provider="anthropic"), [])
        self.assertTrue(self.v.all_valid([], provider="anthropic"))


class ResultAndIssueTests(unittest.TestCase):
    def test_result_bool_true(self) -> None:
        r = ValidationResult(schema={}, issues=[], provider="test")
        self.assertTrue(bool(r))

    def test_result_bool_false(self) -> None:
        r = ValidationResult(
            schema={}, issues=[ValidationIssue("x", "bad")], provider="test"
        )
        self.assertFalse(bool(r))

    def test_warning_only_is_valid(self) -> None:
        r = ValidationResult(
            schema={},
            issues=[ValidationIssue("x", "heads up", severity="warning")],
        )
        self.assertTrue(r.valid)

    def test_issue_str(self) -> None:
        i = ValidationIssue("name", "missing field")
        text = str(i)
        self.assertIn("name", text)
        self.assertIn("missing", text)
        self.assertIn("error", text)

    def test_issue_default_severity_is_error(self) -> None:
        self.assertEqual(ValidationIssue("x", "y").severity, "error")

    def test_errors_and_warnings_split(self) -> None:
        issues = [
            ValidationIssue("a", "bad", severity="error"),
            ValidationIssue("b", "warn", severity="warning"),
        ]
        r = ValidationResult(schema={}, issues=issues)
        self.assertEqual(len(r.errors), 1)
        self.assertEqual(len(r.warnings), 1)


class PackageMetadataTests(unittest.TestCase):
    def test_has_version(self) -> None:
        self.assertIsInstance(tool_schema_validator.__version__, str)
        self.assertTrue(tool_schema_validator.__version__)

    def test_public_exports(self) -> None:
        for name in ("SchemaValidator", "ValidationResult", "ValidationIssue"):
            self.assertIn(name, tool_schema_validator.__all__)


if __name__ == "__main__":
    unittest.main()
