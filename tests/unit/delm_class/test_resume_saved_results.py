"""Resuming and reopening disk experiments, and reusing one DELM instance."""

import json
from unittest.mock import patch

import pandas as pd
import pytest

from delm import DELM, ExtractionVariable, Schema
from delm.core.extraction_manager import ExtractionManager


@pytest.fixture
def llm():
    """Stand in for the LLM; chunks listed in ``failing`` raise."""

    class LLM:
        calls, failing = [], set()

    def extract(self, text_chunk):
        LLM.calls.append(text_chunk)
        if text_chunk in LLM.failing:
            raise RuntimeError("server error")
        schema = self.extraction_schema.create_pydantic_schema()
        return schema(company=text_chunk)

    with patch.object(ExtractionManager, "_instructor_extract_with_retry", extract):
        yield LLM


@pytest.fixture
def make_delm(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def make(**overrides):
        kwargs = dict(
            schema=Schema.simple(ExtractionVariable("company", "c", "string")),
            batch_size=2,
            max_workers=1,
            cache_backend=None,
            use_disk_storage=True,
            experiment_path=tmp_path / "experiment",
        )
        kwargs.update(overrides)
        return DELM(**kwargs)

    return make


def frame(*texts):
    return pd.DataFrame({"text": list(texts), "id": range(len(texts))})


def companies(results):
    return [
        None if pd.isna(v) else json.loads(v)["company"]
        for v in results["delm_extracted_data_json"]
    ]


def test_only_failed_chunks_are_retried(llm, make_delm):
    llm.failing = {"b"}
    first = make_delm().extract(frame("a", "b", "c"))
    assert companies(first) == ["a", None, "c"]

    llm.failing, llm.calls[:] = set(), []
    second = make_delm().extract(frame("a", "b", "c"))

    assert llm.calls == ["b"]
    assert companies(second) == ["a", "b", "c"]
    assert second["delm_errors"].isna().all()
    assert second["id"].tolist() == [0, 1, 2]


def test_finished_experiment_reopens_without_requests(llm, make_delm):
    make_delm().extract(frame("a", "b", "c"))
    llm.calls[:] = []

    reopened = make_delm()

    assert companies(reopened.get_extraction_results()) == ["a", "b", "c"]
    assert companies(reopened.process_via_llm()) == ["a", "b", "c"]
    assert llm.calls == []


def test_interrupted_retry_keeps_earlier_rows(llm, make_delm):
    llm.failing = {"a", "c"}
    make_delm().extract(frame("a", "b", "c"))
    llm.failing, llm.calls[:] = set(), []
    retry = make_delm()
    save = retry.experiment_manager.save_batch_checkpoint

    def save_then_die(batch_df, batch_id):
        save(batch_df, batch_id)
        raise KeyboardInterrupt

    with patch.object(retry.experiment_manager, "save_batch_checkpoint", save_then_die):
        with pytest.raises(KeyboardInterrupt):
            retry.process_via_llm()

    results = make_delm().process_via_llm()

    assert llm.calls == ["a", "c"]
    assert companies(results) == ["a", "b", "c"]


def test_raised_budget_finishes_a_stopped_run(llm, make_delm):
    stopped = make_delm(max_budget=0.0)
    stopped.cost_tracker.input_tokens = 1
    stopped.prep_data(frame("a", "b", "c"))
    stopped.experiment_manager.save_extracted_data(
        pd.DataFrame(
            {
                "delm_chunk_id": [0],
                "delm_text_chunk": ["a"],
                "delm_errors": ['"Over budget"'],
            }
        )
    )

    results = make_delm(max_budget=10.0).process_via_llm()

    assert companies(results) == ["a", "b", "c"]


def test_different_data_in_a_new_process_raises(llm, make_delm):
    make_delm().extract(frame("a", "b"))

    with pytest.raises(ValueError, match="data differs"):
        make_delm().extract(frame("x", "b"))

    assert companies(make_delm().get_extraction_results()) == ["a", "b"]


def test_one_instance_can_extract_different_data(llm, make_delm):
    delm = make_delm()
    delm.extract(frame("a", "b"))

    assert companies(delm.extract(frame("x"))) == ["x"]


@pytest.mark.parametrize("use_disk_storage", [False, True])
def test_instance_reused_after_a_text_file(llm, make_delm, tmp_path, use_disk_storage):
    path = tmp_path / "note.txt"
    path.write_text("hello")
    delm = make_delm(use_disk_storage=use_disk_storage)
    assert companies(delm.extract(path)) == ["hello"]

    assert companies(delm.extract(frame("a", "b"))) == ["a", "b"]
