"""
Tests for allowed_values / required enforcement and post-filter accounting.
"""

import json
import logging
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from delm.config import DELMConfig
from delm.core.extraction_manager import ExtractionManager
from delm.models import ExtractionVariable
from delm.schemas import Schema
from delm.utils.rate_limiter import NoOpRateLimiter


def _var(name="side", data_type="string", **kwargs):
    return ExtractionVariable(name, "desc", data_type, **kwargs)


SIDES = ["left", "right", "bilateral"]


class TestAllowedValuesValidation:
    @pytest.mark.parametrize(
        "data_type, allowed",
        [
            ("string", ["a"]),
            ("date", ["2024-01-01"]),
            ("integer", [-1, 0, 1]),
            ("number", [1, 2.5]),
            ("boolean", [True]),
            ("[integer]", [1, 2]),
        ],
    )
    def test_matching_types_accepted(self, data_type, allowed):
        Schema.simple(_var(data_type=data_type, allowed_values=allowed))

    @pytest.mark.parametrize(
        "data_type, allowed",
        [
            ("integer", ["-1", "0"]),
            ("integer", [1.0]),
            ("integer", [True]),
            ("number", [False]),
            ("number", ["1"]),
            ("boolean", [0, 1]),
            ("string", ["a", 1]),
            ("[string]", [None]),
        ],
    )
    def test_mismatched_types_raise(self, data_type, allowed):
        with pytest.raises(ValueError, match="do not match data_type"):
            _var(data_type=data_type, allowed_values=allowed)

    @pytest.mark.parametrize("allowed", [[], "left", ("left",)])
    def test_not_a_non_empty_list_raises(self, allowed):
        with pytest.raises(ValueError, match="non-empty list"):
            _var(allowed_values=allowed)

    def test_from_dict_raises(self):
        with pytest.raises(ValueError, match="do not match data_type"):
            Schema.from_dict(
                {
                    "variables": [
                        {
                            "name": "score",
                            "description": "d",
                            "data_type": "integer",
                            "allowed_values": ["1"],
                        }
                    ]
                }
            )


class TestResponseModel:
    def test_enum_in_json_schema(self):
        props = (
            Schema.simple(
                _var("a", allowed_values=SIDES, required=True),
                _var("b", "[integer]", allowed_values=[1, 2]),
                _var("c", "number", allowed_values=[1, 2], required=True),
            )
            .schema.create_pydantic_schema()
            .model_json_schema()
        )
        assert props["properties"]["a"]["enum"] == SIDES
        assert props["properties"]["a"]["type"] == "string"
        assert props["properties"]["b"]["anyOf"][0]["items"]["enum"] == [1, 2]
        assert props["properties"]["c"]["type"] == "number"
        assert props["required"] == ["a", "c"]

    @pytest.mark.parametrize(
        "kwargs",
        [{"side": "both"}, {"side": None}, {}],
    )
    def test_violations_rejected(self, kwargs):
        model = Schema.simple(
            _var(allowed_values=SIDES, required=True)
        ).schema.create_pydantic_schema()
        with pytest.raises(ValidationError):
            model(**kwargs)

    def test_required_list_must_be_present_but_may_be_empty(self):
        model = Schema.simple(
            _var(data_type="[string]", required=True)
        ).schema.create_pydantic_schema()
        assert model(side=[]).side == []
        for kwargs in ({}, {"side": None}):
            with pytest.raises(ValidationError):
                model(**kwargs)

    def test_nested_and_multiple_carry_constraints(self):
        schema = Schema.multiple(
            flat=Schema.simple(_var(allowed_values=SIDES, required=True)),
            many=Schema.nested(
                "items", _var("kind", allowed_values=["x"], required=True)
            ),
        ).schema
        model = schema.create_pydantic_schema()
        dumped = json.dumps(model.model_json_schema())
        assert '"enum": ["left", "right", "bilateral"]' in dumped
        assert '"const": "x"' in dumped
        model(flat={"side": "left"}, many={"items": []})
        with pytest.raises(ValidationError):
            model(flat={"side": "left"}, many={"items": [{"kind": "y"}]})

    def test_prompt_shows_json_literals(self):
        text = Schema.simple(
            _var("a", "integer", allowed_values=[1, 2]),
            _var("b", allowed_values=["é"]),
        ).schema.get_variables_text()
        assert "allowed values: 1, 2)" in text
        assert 'allowed values: "é")' in text


class TestPostFilterAccounting:
    def test_simple(self):
        schema = Schema.simple(
            _var("a", required=True),
            _var("b", "[string]", validate_in_text=True),
        ).schema
        response = schema.create_pydantic_schema()(a="Unknown", b=["cat", "dog"])
        dropped = []
        assert (
            schema.validate_and_parse_response_to_dict(response, "a cat", dropped) == {}
        )
        assert dropped == [
            {"field": "a", "reason": "null_word", "value": "Unknown"},
            {"field": "a", "reason": "missing_required", "value": None},
            {"field": "b", "reason": "validate_in_text", "value": "dog"},
        ]

    def test_allowed_null_word_is_kept_regardless_of_case(self):
        schema = Schema.simple(_var(allowed_values=["Unknown", "left"])).schema
        response = schema.create_pydantic_schema()(side="Unknown")
        dropped = []
        result = schema.validate_and_parse_response_to_dict(response, "", dropped)
        assert result == {"side": "Unknown"}
        assert dropped == []

    def test_multiple_prefixes_sub_schema_name(self):
        schema = Schema.multiple(
            many=Schema.nested("items", _var("kind", required=True))
        ).schema
        response = schema.create_pydantic_schema()(
            many={"items": [{"kind": "none"}, {"kind": "ok"}]}
        )
        dropped = []
        result = schema.validate_and_parse_response_to_dict(response, "", dropped)
        assert result == {"many": [{"kind": "ok"}]}
        assert [d["field"] for d in dropped] == ["many.kind", "many.kind"]

    def test_parse_results_dataframe_records_and_logs(self, caplog):
        schema = Schema.simple(_var("a")).schema
        model = schema.create_pydantic_schema()
        manager = MagicMock(extraction_schema=schema)
        with caplog.at_level(logging.WARNING):
            df = ExtractionManager.parse_results_dataframe(
                manager,
                results=[
                    {"extracted_data": model(a="n/a"), "errors": []},
                    {"extracted_data": model(a="x"), "errors": []},
                    {"extracted_data": None, "errors": "boom"},
                ],
                text_chunks=["t", "t", "t"],
                text_chunk_ids=[0, 1, 2],
            )
        column = df["delm_dropped_values"]
        assert json.loads(column[0]) == [
            {"field": "a", "reason": "null_word", "value": "n/a"}
        ]
        assert column[1:].isna().all()
        assert "('a', 'null_word'): 1" in caplog.text


def test_cached_response_violating_constraints_is_re_extracted(monkeypatch):
    """The cache key omits the response schema, so old entries can violate it."""
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    schema = Schema.simple(_var(allowed_values=SIDES, required=True)).schema
    cache = MagicMock()
    cache.get.return_value = json.dumps({"side": None}).encode("utf-8")
    manager = ExtractionManager(
        DELMConfig(
            schema={"variables": [{"name": "x", "description": "d", "data_type": "string"}]},
            base_url="http://localhost:1/v1",
        ).llm_extraction_cfg,
        extraction_schema=schema,
        cost_tracker=None,
        semantic_cache=cache,
        rate_limiter=NoOpRateLimiter(),
    )
    fresh = schema.create_pydantic_schema()(side="left")
    manager.client = MagicMock()
    manager.client.chat.completions.create_with_completion.return_value = (
        fresh,
        MagicMock(usage=None),
    )

    assert manager._instructor_extract_with_retry("text") is fresh
    assert json.loads(cache.set.call_args[0][1]) == {"side": "left"}
