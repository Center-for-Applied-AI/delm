"""Batch jobs combined with independent variables, constraints and resume."""

import json

import pytest

from delm import ExtractionVariable, Schema

from . import fake_openai
from .test_batch import COST_PER_REQUEST, frame, make_delm, server  # noqa: F401

ANSWERS = {"company": "Apple", "sentiment": "good"}


def requested_fields(node):
    if isinstance(node, dict):
        if "properties" in node:
            return list(node["properties"])
        node = list(node.values())
    if isinstance(node, list):
        return next(filter(None, map(requested_fields, node)), None)
    return None


@pytest.fixture
def answer_requested_fields(monkeypatch):
    original = fake_openai.completion

    def completion(body):
        fields = requested_fields([body.get("tools"), body.get("response_format")])
        response = original(body)
        message = response["choices"][0]["message"]
        arguments = json.dumps({name: ANSWERS[name] for name in fields})
        if message.get("tool_calls"):
            message["tool_calls"][0]["function"]["arguments"] = arguments
        else:
            message["content"] = arguments
        return response

    monkeypatch.setattr(fake_openai, "completion", completion)


def two_field_schema(allowed=("good", "bad"), independent=True):
    return Schema.simple(
        ExtractionVariable("company", "Company name", "string", required=True),
        ExtractionVariable(
            "sentiment",
            "Tone",
            "string",
            allowed_values=list(allowed),
            independent=independent,
        ),
    )


def extracted(df):
    return [json.loads(v) for v in df["delm_extracted_data_json"]]


@pytest.mark.parametrize("cache_backend", ["sqlite", None])
def test_independent_variables_get_their_own_batch_requests(
    server, make_delm, answer_requested_fields, cache_backend  # noqa: F811
):
    delm = make_delm(schema=two_field_schema(), cache_backend=cache_backend)
    status = delm.submit_batch(frame(["a", "b"]))
    assert status["num_chunks"] == 2
    assert status["num_requests"] == 4
    sent = [
        requested_fields(line["body"]) for line in server.input_lines("batch_0")
    ]
    assert sorted(sent) == [["company"], ["company"], ["sentiment"], ["sentiment"]]

    server.finish_all()
    df = make_delm(
        schema=two_field_schema(), cache_backend=cache_backend
    ).retrieve_batch_results()

    assert extracted(df) == [ANSWERS, ANSWERS]
    assert df["delm_errors"].isna().all()
    assert list(df["source"]) == [0, 1]


def test_one_failed_request_fails_the_chunk(
    server, make_delm, answer_requested_fields  # noqa: F811
):
    delm = make_delm(schema=two_field_schema(), cache_backend=None)
    delm.submit_batch(frame(["a", "b"]))
    server.finish_all()
    output_id = server.batches["batch_0"]["output_file_id"]
    lines = server.files[output_id].splitlines(keepends=True)
    failed = json.loads(lines[0])
    failed["response"] = {
        "status_code": 400,
        "body": {"error": {"code": "bad_request", "message": "nope"}},
    }
    lines[0] = (json.dumps(failed) + "\n").encode()
    server.files[output_id] = b"".join(lines)

    df = delm.retrieve_batch_results().sort_values("delm_chunk_id")

    errors = df["delm_errors"].dropna()
    assert len(errors) == 1 and "bad_request: nope" in errors.iloc[0]
    assert df["delm_extracted_data_json"].notna().sum() == 1
    assert delm.get_cost_summary()["total_cost"] == pytest.approx(3 * COST_PER_REQUEST)


def test_cached_response_that_breaks_the_schema_is_requested_again(
    server, make_delm, tmp_path, answer_requested_fields  # noqa: F811
):
    old = make_delm(schema=two_field_schema(independent=False))
    old.extract(frame(["a"]))

    narrowed = make_delm(
        schema=two_field_schema(allowed=("bad",), independent=False),
        experiment_path=tmp_path / "narrowed",
    )
    # Same prompt text despite the narrower values, so the cache key matches
    narrowed.extraction_manager.extraction_schema.get_variables_text = (
        old.extraction_manager.extraction_schema.get_variables_text
    )

    status = narrowed.submit_batch(frame(["a"]))

    assert status["num_cached"] == 0
    assert status["num_requests"] == 1


def test_resume_keeps_batch_token_counts(server, make_delm, tmp_path):  # noqa: F811
    delm = make_delm()
    delm.submit_batch(frame())
    server.finish_all()
    delm.retrieve_batch_results()
    # As if the process stopped after saving costs but before saving results
    (tmp_path / "experiment" / "delm_data" / "extraction_result.feather").unlink()

    summary = make_delm().get_cost_summary()

    assert summary["batch_input_tokens"] == summary["input_tokens"] == 300
    assert summary["total_cost"] == pytest.approx(3 * COST_PER_REQUEST)
