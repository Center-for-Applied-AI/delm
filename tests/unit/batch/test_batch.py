"""Batch API lifecycle tests against a local fake OpenAI server."""

import json

import pandas as pd
import pytest

from delm import DELM, BatchJobError, ExtractionVariable, Schema
from delm.core import batch_manager
from delm.utils.cost_tracker import CostTracker
from .fake_openai import FakeOpenAI

TEXTS = ["Apple", "Tesla", "Nvidia"]
# Synchronous prices of 1 and 2 dollars per 1M tokens, billed at half in batches
COST_PER_REQUEST = (100 * 1.0 + 20 * 2.0) / 1_000_000 * 0.5


@pytest.fixture
def server():
    fake = FakeOpenAI()
    yield fake
    fake.close()


@pytest.fixture
def make_delm(server, tmp_path):
    def make(**overrides):
        kwargs = dict(
            schema=Schema.simple(
                ExtractionVariable("company", "Company name", "string")
            ),
            base_url=server.base_url,
            prompt_template="{variables}\n<text>{text}</text>",
            batch_size=2,
            model_input_cost_per_1M_tokens=1.0,
            model_output_cost_per_1M_tokens=2.0,
            cache_path=tmp_path / "cache",
            use_disk_storage=True,
            experiment_path=tmp_path / "experiment",
        )
        kwargs.update(overrides)
        return DELM(**kwargs)

    return make


def frame(texts=TEXTS):
    return pd.DataFrame({"text": texts, "source": range(len(texts))})


def companies(results):
    return [
        None if value is None else json.loads(value)["company"]
        for value in results.sort_values("delm_chunk_id")["delm_extracted_data_json"]
    ]


def test_lifecycle_across_restarts(server, make_delm, tmp_path):
    submitted = make_delm().submit_batch(frame())
    assert submitted["ready"] is False
    assert submitted["num_requests"] == 3
    assert [b["status"] for b in submitted["batches"]] == ["in_progress"]

    restarted = make_delm()
    assert restarted.get_batch_status()["ready"] is False
    with pytest.raises(BatchJobError, match="not ready"):
        restarted.retrieve_batch_results()

    server.finish_all()
    results = make_delm()
    df = results.retrieve_batch_results()

    assert companies(df) == TEXTS
    assert df["delm_errors"].isna().all()
    assert list(df["delm_batch_id"]) == [0, 0, 1]
    assert list(df["source"]) == [0, 1, 2]
    summary = results.get_cost_summary()
    assert summary["input_tokens"] == summary["batch_input_tokens"] == 300
    assert summary["total_cost"] == pytest.approx(3 * COST_PER_REQUEST)
    saved = pd.read_feather(
        tmp_path / "experiment" / "delm_data" / "extraction_result.feather"
    )
    assert len(saved) == 3

    # Retrieving again must not double count
    results.retrieve_batch_results()
    assert results.get_cost_summary()["total_cost"] == pytest.approx(
        3 * COST_PER_REQUEST
    )


def test_results_match_synchronous_extraction(server, make_delm, tmp_path):
    batch = make_delm()
    batch.submit_batch(frame())
    server.finish_all()
    batch_df = batch.retrieve_batch_results()

    sync_df = make_delm(
        experiment_path=tmp_path / "sync", cache_backend=None
    ).extract(frame())

    pd.testing.assert_frame_equal(batch_df, sync_df, check_dtype=False)


@pytest.mark.parametrize("mode", [None, "tools", "json", "json_schema", "md_json"])
def test_request_body_matches_synchronous_call(server, make_delm, tmp_path, mode):
    options = dict(
        mode=mode,
        cache_backend=None,
        api_kwargs={"store": False, "extra_body": {"custom_field": 1}},
    )
    make_delm(experiment_path=tmp_path / "sync", **options).extract(frame(["Apple"]))
    batch = make_delm(**options)
    batch.submit_batch(frame(["Apple"]))

    assert server.input_lines("batch_0")[0]["body"] == server.chat_requests[0]
    server.finish_all()
    assert companies(batch.retrieve_batch_results()) == ["Apple"]


@pytest.mark.parametrize("limit", ["count", "bytes"])
def test_splits_at_provider_limits(server, make_delm, monkeypatch, limit):
    if limit == "count":
        monkeypatch.setattr(batch_manager, "OPENAI_BATCH_MAX_REQUESTS", 2)
    else:
        probe = make_delm(cache_backend=None)
        schema = probe.extraction_manager.extraction_schema.create_pydantic_schema()
        body = probe._batch_manager()._request_body(schema, "x")[1]
        # Room for two request lines but not three
        monkeypatch.setattr(
            batch_manager,
            "OPENAI_BATCH_MAX_FILE_BYTES",
            int(len(json.dumps(body)) * 2.5),
        )
    delm = make_delm(cache_backend=None)
    status = delm.submit_batch(frame())

    assert [b["request_counts"]["total"] for b in status["batches"]] == [2, 1]
    server.finish("batch_0")
    assert delm.get_batch_status()["ready"] is False
    server.finish("batch_1")
    assert companies(delm.retrieve_batch_results()) == TEXTS


def test_oversized_request_raises(make_delm, monkeypatch):
    monkeypatch.setattr(batch_manager, "OPENAI_BATCH_MAX_FILE_BYTES", 10)
    with pytest.raises(BatchJobError, match="byte batch file limit"):
        make_delm().submit_batch(frame())


def test_per_request_failures(server, make_delm):
    delm = make_delm()
    delm.submit_batch(frame(["ok", "http", "parse", "long"]))
    server.finish_all(
        outcomes={"http": "http_error", "parse": "bad_output", "long": "truncated"}
    )

    df = delm.retrieve_batch_results().sort_values("delm_chunk_id")

    assert companies(df) == ["ok", None, None, None]
    errors = list(df["delm_errors"])
    assert pd.isna(errors[0])
    assert "bad_request: nope" in errors[1]
    assert errors[2] and errors[3]
    # Unparseable responses are billed; the HTTP error is not
    assert delm.get_cost_summary()["total_cost"] == pytest.approx(3 * COST_PER_REQUEST)
    assert delm.semantic_cache.stats()["entries"] == 1


@pytest.mark.parametrize("status", ["expired", "cancelled"])
def test_partial_results(server, make_delm, status):
    delm = make_delm()
    delm.submit_batch(frame(["done", "late"]))
    server.finish_all(status=status, outcomes={"late": "unfinished"})

    df = delm.retrieve_batch_results()

    assert companies(df) == ["done", None]
    assert "batch_expired" in df["delm_errors"].iloc[1]


def test_cancelled_without_result_files(server, make_delm):
    delm = make_delm()
    delm.submit_batch(frame())
    server.batches["batch_0"]["status"] = "cancelled"

    df = delm.retrieve_batch_results()

    assert df["delm_errors"].str.contains("expired or was cancelled").all()
    assert delm.get_cost_summary()["total_cost"] == 0


def test_rejected_batch_is_resubmitted(server, make_delm):
    delm = make_delm()
    delm.submit_batch(frame())
    server.reject("batch_0")

    status = delm.get_batch_status()
    assert status["needs_submission"] is True
    assert status["batches"][0]["errors"] == ["token_limit_exceeded: rejected"]
    with pytest.raises(BatchJobError, match="token_limit_exceeded"):
        delm.retrieve_batch_results()

    resubmitted = make_delm().submit_batch()
    assert resubmitted["batches"][0]["batch_id"] == "batch_1"
    server.finish_all()
    assert companies(make_delm().retrieve_batch_results()) == TEXTS


@pytest.mark.parametrize("batch_was_created", [True, False])
def test_interrupted_submission_resumes(
    server, make_delm, tmp_path, batch_was_created
):
    make_delm().submit_batch(frame())
    job_path = (
        tmp_path / "experiment" / "delm_llm_processing" / "provider_batch" / "job.json"
    )
    job = json.loads(job_path.read_text())
    job["batches"][0]["batch_id"] = None
    job_path.write_text(json.dumps(job))
    if not batch_was_created:
        server.batches.clear()

    delm = make_delm()
    assert delm.get_batch_status()["needs_submission"] is True
    status = delm.submit_batch()

    assert len(server.batches) == 1
    assert status["batches"][0]["batch_id"] == "batch_0"


def test_submitting_twice_raises(make_delm):
    delm = make_delm()
    delm.submit_batch(frame())
    with pytest.raises(BatchJobError, match="already has a batch job"):
        delm.submit_batch(frame())
    with pytest.raises(BatchJobError, match="already submitted"):
        delm.submit_batch()


def test_synchronous_extraction_is_blocked_after_submit(make_delm):
    delm = make_delm()
    delm.submit_batch(frame())
    with pytest.raises(BatchJobError):
        delm.extract(frame())
    with pytest.raises(BatchJobError):
        delm.process_via_llm()


def test_duplicates_and_cache_hits(server, make_delm, tmp_path):
    first = make_delm(experiment_path=tmp_path / "first")
    status = first.submit_batch(frame(["Apple", "Apple", "Tesla"]))
    assert status["num_requests"] == 2
    server.finish_all()
    assert companies(first.retrieve_batch_results()) == ["Apple", "Apple", "Tesla"]

    second = make_delm(experiment_path=tmp_path / "second")
    status = second.submit_batch(frame(["Apple", "Nvidia"]))
    assert (status["num_cached"], status["num_requests"]) == (1, 1)
    server.finish_all()
    assert companies(second.retrieve_batch_results()) == ["Apple", "Nvidia"]
    assert second.get_cost_summary()["total_cost"] == pytest.approx(COST_PER_REQUEST)

    third = make_delm(experiment_path=tmp_path / "third")
    status = third.submit_batch(frame(["Apple"]))
    assert status["ready"] is True and status["batches"] == []
    assert companies(third.retrieve_batch_results()) == ["Apple"]

    # Synchronous extraction reads what the batch cached
    make_delm(experiment_path=tmp_path / "sync").extract(frame(["Nvidia"]))
    assert server.chat_requests == []


def test_without_cache_duplicates_are_sent_separately(make_delm):
    status = make_delm(cache_backend=None).submit_batch(frame(["Apple", "Apple"]))
    assert status["num_requests"] == 2


def test_budget_is_checked_before_upload(server, make_delm):
    with pytest.raises(BatchJobError, match="Over budget"):
        make_delm(max_budget=0.000001).submit_batch(frame())
    assert server.files == {}


def test_budget_uses_batch_price(make_delm):
    # 3 * 4096 output tokens cost $0.0246 synchronously and half that in a batch
    make_delm(max_budget=0.02).submit_batch(frame())


def test_without_cost_tracking(server, make_delm):
    delm = make_delm(track_cost=False)
    delm.submit_batch(frame())
    server.finish_all()
    assert companies(delm.retrieve_batch_results()) == TEXTS


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"use_disk_storage": False}, "use_disk_storage"),
        ({"auto_checkpoint_and_resume_experiment": False}, "auto_checkpoint"),
        ({"rate_limit_requests": 10}, "rate_limit"),
        ({"api_kwargs": {"timeout": 5}}, "timeout"),
    ],
)
def test_unsupported_settings_raise(server, make_delm, overrides, message):
    with pytest.raises(BatchJobError, match=message):
        make_delm(**overrides).submit_batch(frame())
    assert server.files == {}


def test_unsupported_provider_raises(make_delm, monkeypatch):
    delm = make_delm()
    monkeypatch.setattr(delm.config.llm_extraction_cfg, "provider", "anthropic")
    with pytest.raises(BatchJobError, match="provider='openai'"):
        delm.submit_batch(frame())


def test_status_without_job_raises(make_delm):
    with pytest.raises(BatchJobError, match="no batch job"):
        make_delm().get_batch_status()


def test_cost_tracker_batch_usage_round_trips():
    tracker = CostTracker(
        "openai",
        "gpt-4o-mini",
        model_input_cost_per_1M_tokens=1.0,
        model_output_cost_per_1M_tokens=2.0,
    )
    tracker.track_token_usage(1000, 1000)
    tracker.set_batch_usage(1000, 1000)
    tracker.set_batch_usage(1000, 1000)

    restored = CostTracker.from_dict(tracker.to_dict())

    assert restored.input_tokens == 2000
    assert restored.get_current_cost() == pytest.approx(0.0045)
