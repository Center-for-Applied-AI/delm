"""Tests for delm.utils.stability against a local OpenAI-compatible server."""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest

from delm import DELM, ExtractionVariable, Schema
from delm.utils.stability import _field_values, _pairwise_agreement, measure_stability

RECIPE_PATH = Path("docs/advanced/prompt-refinement.md")


class FakeLLM:
    """Answer each tool call with ``respond(prompt, call_index_for_that_prompt)``."""

    def __init__(self):
        self.respond = None
        self.prompts = []
        self._lock = threading.Lock()

    def answer(self, prompt):
        with self._lock:
            index = self.prompts.count(prompt)
            self.prompts.append(prompt)
        return self.respond(prompt, index)


@pytest.fixture
def fake_llm(monkeypatch, tmp_path):
    llm = FakeLLM()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            arguments = llm.answer(body["messages"][-1]["content"])
            if arguments is None:
                self.send_response(400)
                self.end_headers()
                return
            function = {
                "name": body["tools"][0]["function"]["name"],
                "arguments": json.dumps(arguments),
            }
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call", "type": "function", "function": function}
                ],
            }
            payload = json.dumps(
                {
                    "id": "completion",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": "tool_calls"}
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    repo_root = Path.cwd()
    monkeypatch.chdir(tmp_path)
    llm.repo_root = repo_root
    yield llm
    server.shutdown()
    server.server_close()


def _delm(**kwargs):
    schema = Schema.simple(
        ExtractionVariable("color", "Color", "string"),
        ExtractionVariable("tags", "Tags", "[string]"),
    )
    return DELM(schema, max_retries=0, **kwargs)


def test_repeats_bypass_cache_and_score_disagreement(fake_llm):
    fake_llm.respond = lambda prompt, i: {
        # Call 0 is the cache-warming extract, so the runs are calls 1 to 4.
        "color": "red" if "stable" in prompt or i < 4 else "blue",
        "tags": ["a", "b"] if i % 2 else ["b", "a"],
    }
    data = pd.DataFrame({"text": ["stable text", "shaky text"]})
    delm = _delm(max_workers=2)
    delm.extract(data)  # warms the cache that the measurement must ignore

    report = measure_stability(delm, data, num_runs=4)

    assert len(fake_llm.prompts) == 2 + 4 * 2
    assert report.num_chunks == 2
    assert report.fields["color"] == {"agreement": 0.75, "unanimous_rate": 0.5}
    assert report.fields["tags"] == {"agreement": 1.0, "unanimous_rate": 1.0}
    assert report.overall_agreement == 0.875
    assert report.total_cost > 0
    assert sorted(report.runs["delm_run"].unique()) == [0, 1, 2, 3]
    unstable = report.unstable_cases()
    assert unstable["delm_text_chunk"].tolist() == ["shaky text"]
    assert sorted(unstable["values"].iloc[0]) == ["blue", "red", "red", "red"]
    assert delm.config.semantic_cache_cfg.backend == "sqlite"


def test_failed_extraction_raises(fake_llm):
    fake_llm.respond = lambda prompt, i: None if i == 1 else {"color": "red"}

    with pytest.raises(RuntimeError, match="run 1 is incomplete"):
        measure_stability(_delm(), pd.DataFrame({"text": ["x"]}))


def test_exhausted_budget_raises(fake_llm):
    fake_llm.respond = lambda prompt, i: {"color": "red"}
    delm = _delm(max_budget=1e-9)

    with pytest.raises(RuntimeError, match="Over budget"):
        measure_stability(delm, pd.DataFrame({"text": ["x"]}))


@pytest.mark.parametrize(
    "kwargs", [{"num_runs": 1}, {"record_sample_size": 0}], ids=["runs", "sample"]
)
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        measure_stability({}, pd.DataFrame({"text": ["x"]}), **kwargs)


def test_pairwise_agreement():
    assert _pairwise_agreement(["a", "a", "a", "b"]) == 0.5
    assert _pairwise_agreement([None, None]) == 1.0
    assert _pairwise_agreement([1, 2, 3]) == 0.0


def test_nested_and_multiple_field_paths():
    nested = Schema.nested(
        "books",
        ExtractionVariable("title", "Title", "string"),
        ExtractionVariable("year", "Year", "integer"),
    )
    multiple = Schema.multiple(
        books=nested,
        store=Schema.simple(ExtractionVariable("name", "Name", "string")),
    )
    a, b = {"title": "A", "year": 1}, {"title": "B", "year": 2}
    swapped = [{"title": "A", "year": 2}, {"title": "B", "year": 1}]

    values = _field_values({"books": [a, b]}, nested.schema)
    reordered = _field_values({"books": [b, a]}, nested.schema)
    mismatched = _field_values({"books": swapped}, nested.schema)
    assert values == reordered
    assert mismatched["books"] != values["books"]
    assert mismatched["books.title"] == values["books.title"]

    combined = _field_values({"books": [a], "store": {"name": "S"}}, multiple.schema)
    assert set(combined) == {"books", "books.title", "books.year", "store.name"}
    assert combined["store.name"] == "S"
    assert _field_values({}, nested.schema)["books"] == []


def test_documented_recipe_refines_until_stable(fake_llm, capsys):
    page = (fake_llm.repo_root / RECIPE_PATH).read_text()
    # Captures the body of every fenced Python block in the page.
    (code,) = re.findall(r"```python\n(.*?)```", page, flags=re.DOTALL)

    def respond(prompt, i):
        if "disagreed with itself" in prompt:
            return {"guidelines": "Use {neutral} for mixed reviews."}
        settled = "Use {neutral} for mixed reviews." in prompt
        sentiment = "neutral" if settled or i % 2 else "positive"
        return {"sentiment": sentiment, "complaints": []}

    fake_llm.respond = respond

    exec(compile(code, str(RECIPE_PATH), "exec"), {"__name__": "__main__"})

    output = capsys.readouterr().out
    assert "Round 0: lowest field agreement 0.400" in output
    assert "Round 1: lowest field agreement 1.000" in output
    assert "Use {neutral} for mixed reviews." in output
