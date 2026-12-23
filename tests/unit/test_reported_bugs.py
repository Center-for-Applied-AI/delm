"""Scoring of invented and swapped values, retry delay, and public registries."""

import pytest

from delm import DELM, ExtractionVariable, Schema
from delm.strategies import SCORER_REGISTRY, SPLITTER_REGISTRY
from delm.utils.performance_estimation import (
    _aggregate_performance_metrics_across_records as score,
)

NAME = ExtractionVariable("name", "n", "string")
PRICE = ExtractionVariable("price", "p", "number")
ITEMS = Schema.nested("items", NAME, PRICE).schema


def items(*pairs):
    return {"items": [{"name": name, "price": price} for name, price in pairs]}


def counts(metric):
    return metric["tp"], metric["fp"], metric["fn"]


@pytest.mark.parametrize(
    "schema, expected, predicted, field",
    [
        (Schema.simple(PRICE), {"price": None}, {"price": 99.0}, "price"),
        (
            Schema.simple(ExtractionVariable("tags", "t", "[string]")),
            {"tags": []},
            {"tags": ["x"]},
            "tags",
        ),
        (Schema.nested("items", NAME, PRICE), items(), items(("a", None)), "items.name"),
        (
            Schema.nested("items", NAME, PRICE),
            items(("a", None)),
            items(("a", 9)),
            "items.price",
        ),
        (
            Schema.multiple(main=Schema.simple(PRICE)),
            {"main": {"price": None}},
            {"main": {"price": 9}},
            "main.price",
        ),
    ],
)
def test_invented_values_lower_precision(schema, expected, predicted, field):
    result = score([expected], [predicted], schema.schema)

    assert counts(result[field]) == (0, 1, 0)


def test_swapped_values_between_items_are_errors():
    result = score(
        [items(("a", 1), ("b", 2))], [items(("a", 2), ("b", 1))], ITEMS
    )

    assert counts(result["items.name"]) == (2, 0, 0)
    assert counts(result["items.price"]) == (0, 2, 2)


def test_item_order_does_not_matter():
    result = score(
        [items(("a", 1), ("b", 2))], [items(("b", 2), ("a", 1))], ITEMS
    )

    assert all(metric["f1"] == 1.0 for metric in result.values())


def test_missed_and_extra_items():
    result = score(
        [items(("a", 1), ("b", 2))], [items(("a", 1), ("c", 3))], ITEMS
    )

    assert counts(result["items.price"]) == (1, 1, 1)
    assert counts(result["items"]) == (1, 1, 1)


def test_swaps_in_a_multiple_schema_are_errors():
    schema = Schema.multiple(goods=Schema.nested("items", NAME, PRICE)).schema
    expected = {"goods": items(("a", 1), ("b", 2))["items"]}
    predicted = {"goods": items(("a", 2), ("b", 1))["items"]}

    result = score([expected], [predicted], schema)

    assert counts(result["goods.price"]) == (0, 2, 2)


def test_base_delay_reaches_the_retry_handler(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    delm = DELM(schema=Schema.simple(NAME), base_delay=7.0)

    assert delm.extraction_manager.retry_handler.base_delay == 7.0


def test_registries_are_public():
    assert "ParagraphSplit" in SPLITTER_REGISTRY
    assert "KeywordScorer" in SCORER_REGISTRY
