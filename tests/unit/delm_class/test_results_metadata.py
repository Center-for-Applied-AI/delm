"""
Tests that extraction results keep the metadata columns of the input data.
"""

from unittest.mock import patch

import pandas as pd
import pytest

from delm import DELM, ExtractionVariable, Schema
from delm.core.extraction_manager import ExtractionManager

SPLIT_ON_PARAGRAPH = {"type": "ParagraphSplit"}


@pytest.fixture
def llm_calls():
    """Replace the LLM call; records the chunks that were sent."""
    calls = []

    def fake_extract(self, text_chunk):
        calls.append(text_chunk)
        return {"extracted_data": None, "errors": "stubbed"}

    with patch.object(ExtractionManager, "_extract_from_text_chunk", fake_extract):
        yield calls


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def make_delm(**kwargs):
    schema = Schema.simple(
        variables_list=[
            ExtractionVariable(name="company", description="d", data_type="string")
        ]
    )
    return DELM(schema=schema, cache_backend=None, override_logging=False, **kwargs)


def records():
    return pd.DataFrame(
        {
            "text": ["one\n\ntwo", "three"],
            "company": ["Acme", "Globex"],
            "date": pd.to_datetime(["2024-01-01", "2024-02-01"]),
        },
        index=[10, 20],
    )


@pytest.mark.parametrize("use_disk_storage", [False, True])
def test_results_keep_metadata_on_every_chunk(llm_calls, tmp_path, use_disk_storage):
    delm = make_delm(
        splitting_strategy=SPLIT_ON_PARAGRAPH,
        use_disk_storage=use_disk_storage,
        experiment_path=tmp_path / "experiment",
    )

    extracted = delm.extract(records())
    results = delm.get_extraction_results()

    pd.testing.assert_frame_equal(results, extracted)
    assert results["delm_text_chunk"].tolist() == ["one", "two", "three"]
    assert results["company"].tolist() == ["Acme", "Acme", "Globex"]
    assert results["date"].dt.month.tolist() == [1, 1, 2]
    assert results["text"].tolist() == ["one\n\ntwo", "one\n\ntwo", "three"]
    assert results["delm_record_id"].tolist() == [0, 0, 1]


def test_results_without_splitter_keep_metadata_and_score(llm_calls):
    delm = make_delm(
        relevance_scorer={"type": "KeywordScorer", "keywords": ["three"]},
    )

    delm.extract(records())
    results = delm.get_extraction_results()

    assert results["company"].tolist() == ["Acme", "Globex"]
    assert results["delm_score"].tolist() == [0.0, 1.0]
    assert "text" not in results.columns


def test_text_directory_results_keep_file_names(llm_calls, tmp_path):
    (tmp_path / "a.txt").write_text("one\n\ntwo")
    (tmp_path / "b.txt").write_text("three")
    delm = make_delm(splitting_strategy=SPLIT_ON_PARAGRAPH)

    delm.extract(tmp_path)
    results = delm.get_extraction_results()

    file_names = dict(zip(results["delm_text_chunk"], results["delm_file_name"]))
    assert file_names == {"one": "a.txt", "two": "a.txt", "three": "b.txt"}


def test_csv_file_results_keep_metadata(llm_calls, tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"text": ["one"], "id": [7]}).to_csv(path, index=False)
    delm = make_delm()

    delm.extract(path)

    assert delm.get_extraction_results()["id"].tolist() == [7]


def test_resumed_results_keep_metadata(llm_calls, tmp_path):
    kwargs = dict(
        batch_size=1,
        splitting_strategy=SPLIT_ON_PARAGRAPH,
        use_disk_storage=True,
        experiment_path=tmp_path / "experiment",
    )
    interrupted = make_delm(**kwargs)
    interrupted.prep_data(records())
    # Stop after the first batch, as a killed run would
    save_checkpoint = interrupted.experiment_manager.save_batch_checkpoint

    def save_then_die(batch_df, batch_id):
        save_checkpoint(batch_df, batch_id)
        raise KeyboardInterrupt

    with patch.object(
        interrupted.experiment_manager, "save_batch_checkpoint", save_then_die
    ):
        with pytest.raises(KeyboardInterrupt):
            interrupted.process_via_llm()
    llm_calls.clear()

    resumed = make_delm(**kwargs)
    resumed.process_via_llm()
    results = resumed.get_extraction_results()

    # "one" is sent again because the stub fails every request
    assert llm_calls == ["one", "two", "three"]
    assert results["delm_text_chunk"].tolist() == ["one", "two", "three"]
    assert results["company"].tolist() == ["Acme", "Acme", "Globex"]


@pytest.mark.parametrize(
    "column",
    [
        "delm_record_id",
        "delm_chunk_id",
        "delm_text_chunk",
        "delm_batch_id",
        "delm_errors",
        "delm_extracted_data_json",
    ],
)
def test_reserved_input_column_raises(llm_calls, column):
    data = records().assign(**{column: 1})

    with pytest.raises(ValueError, match=f"reserved by DELM.*{column}"):
        make_delm().extract(data)
    assert llm_calls == []


def test_score_column_is_reserved_only_with_a_scorer(llm_calls):
    data = records().assign(delm_score=1)

    make_delm().extract(data)
    with pytest.raises(ValueError, match="reserved by DELM.*delm_score"):
        make_delm(
            relevance_scorer={"type": "KeywordScorer", "keywords": ["x"]}
        ).extract(data)


def test_reserved_column_in_preprocessed_file_raises(llm_calls, tmp_path):
    path = tmp_path / "preprocessed.feather"
    pd.DataFrame(
        {"delm_text_chunk": ["one"], "delm_chunk_id": [0], "delm_errors": ["x"]}
    ).to_feather(path)
    delm = make_delm(use_disk_storage=True, experiment_path=tmp_path / "experiment")

    with pytest.raises(ValueError, match="reserved by DELM.*delm_errors"):
        delm.process_via_llm(path)
    assert llm_calls == []
