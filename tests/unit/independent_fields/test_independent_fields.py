"""
Unit tests for independent variables (issue #70): each is extracted in its own
LLM request and merged back into the usual output shape. The LLM is a local fake
OpenAI-compatible server.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import pytest

from delm import DELM, DELMConfig, ExtractionVariable, Schema
from delm.constants import SYSTEM_ERRORS_COLUMN, SYSTEM_EXTRACTED_DATA_JSON_COLUMN
from delm.utils.cost_estimation import (
    estimate_input_token_cost,
    estimate_max_total_cost,
    estimate_total_cost,
)
from delm.utils.request_builder import build_requests
from delm.utils.few_shot import FewShotExampleSelector

VALUES = {
    "company": "Acme",
    "sentiment": "positive",
    "price": 10.0,
    "products": [{"name": "widget"}],
}
TEMPLATE = "{variables}\n\n{text}"


def _fill(schema, root):
    """Answer exactly the fields a JSON schema asks for."""
    if "$ref" in schema:
        schema = root["$defs"][schema["$ref"].split("/")[-1]]
    return {
        name: VALUES[name] if name in VALUES else _fill(prop, root)
        for name, prop in schema["properties"].items()
    }


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        function = body["tools"][0]["function"]
        parameters = function["parameters"]
        if self.server.fail_on in parameters["properties"]:
            self.send_response(400)
            self.end_headers()
            return
        payload = json.dumps(
            {
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "t",
                                    "type": "function",
                                    "function": {
                                        "name": function["name"],
                                        "arguments": json.dumps(
                                            _fill(parameters, parameters)
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "total_tokens": 110,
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


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.requests = []
    server.fail_on = None
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _variables(independent):
    return [
        ExtractionVariable("company", "Company name", "string"),
        ExtractionVariable(
            "sentiment", "Tone", "string", required=True, independent=independent
        ),
        ExtractionVariable("price", "Price", "number", independent=independent),
    ]


def _config(server, schema, tmp_path, **overrides):
    kwargs = dict(
        schema=schema,
        base_url=f"http://127.0.0.1:{server.server_port}/v1",
        cache_path=tmp_path / "cache",
        max_retries=0,
        model_input_cost_per_1M_tokens=1.0,
        model_output_cost_per_1M_tokens=2.0,
    )
    kwargs.update(overrides)
    return DELMConfig(**kwargs)


def _delm(config, **kwargs):
    return DELM.from_config(config, console_log_level="CRITICAL", **kwargs)


def _extracted(df):
    return json.loads(df[SYSTEM_EXTRACTED_DATA_JSON_COLUMN].iloc[0])


def _asked(request):
    return list(request["tools"][0]["function"]["parameters"]["properties"])


DATA = pd.DataFrame({"text": ["Acme sells widgets for $10."]})


class TestSchemaSplitting:
    def test_without_independent_variables_is_one_request(self):
        schema = Schema.simple(variables_list=_variables(False)).schema
        assert schema.request_schemas == [schema]

    def test_single_independent_variable_is_one_request(self):
        schema = Schema.simple(
            ExtractionVariable("a", "A", "string", independent=True)
        ).schema
        assert schema.request_schemas == [schema]

    def test_shared_request_then_one_per_independent_variable(self):
        schema = Schema.simple(variables_list=_variables(True)).schema
        assert [[v.name for v in s.variables] for s in schema.request_schemas] == [
            ["company"],
            ["sentiment"],
            ["price"],
        ]

    def test_nested_schema_rejects_independent(self):
        with pytest.raises(ValueError, match="nested"):
            Schema.nested("items", *_variables(True))

    def test_flag_round_trips_through_dict(self):
        schema = Schema.simple(variables_list=_variables(True))
        restored = Schema.from_dict(schema.to_dict())
        assert [v.independent for v in restored.schema.variables] == [False, True, True]

    def test_non_boolean_flag_raises(self):
        with pytest.raises(ValueError, match="independent"):
            ExtractionVariable("a", "A", "string", independent="false")


class TestExtraction:
    def test_separate_requests_merge_to_same_output(self, server, tmp_path):
        outputs = []
        for independent in (False, True):
            schema = Schema.simple(variables_list=_variables(independent))
            config = _config(server, schema, tmp_path, cache_backend=None)
            outputs.append(
                _delm(config).extract(DATA)[SYSTEM_EXTRACTED_DATA_JSON_COLUMN].iloc[0]
            )
        assert outputs[0] == outputs[1]
        assert [_asked(r) for r in server.requests[1:]] == [
            ["company"],
            ["sentiment"],
            ["price"],
        ]
        sentiment_prompt = server.requests[2]["messages"][1]["content"]
        assert "company" not in sentiment_prompt
        assert "price:" not in sentiment_prompt

    def test_multiple_schema(self, server, tmp_path):
        schema = Schema.multiple(
            report=Schema.simple(variables_list=_variables(True)),
            catalog=Schema.nested(
                "products", ExtractionVariable("name", "Name", "string")
            ),
        )
        delm = _delm(_config(server, schema, tmp_path))
        assert _extracted(delm.extract(DATA)) == {
            "report": {"company": "Acme", "sentiment": "positive", "price": 10.0},
            "catalog": [{"name": "widget"}],
        }
        assert len(server.requests) == 3
        assert _asked(server.requests[0]) == ["report", "catalog"]

    def test_cost_counts_every_request_and_cache_reuses_each(self, server, tmp_path):
        schema = Schema.simple(variables_list=_variables(True))
        config = _config(server, schema, tmp_path)

        first = _delm(config)
        first.extract(DATA)
        summary = first.get_cost_summary()
        assert (summary["input_tokens"], summary["output_tokens"]) == (300, 30)

        second = _delm(config)
        assert _extracted(second.extract(DATA))["price"] == 10.0
        assert len(server.requests) == 3
        assert second.get_cost_summary()["total_cost"] == 0

    def test_one_failed_request_fails_the_chunk_and_rerun_retries_only_it(
        self, server, tmp_path
    ):
        schema = Schema.simple(variables_list=_variables(True))
        config = _config(server, schema, tmp_path)
        server.fail_on = "price"
        result = _delm(config).extract(DATA)
        assert result[SYSTEM_EXTRACTED_DATA_JSON_COLUMN].iloc[0] is None
        assert result[SYSTEM_ERRORS_COLUMN].notna().all()

        server.fail_on = None
        server.requests.clear()
        _delm(config).extract(DATA)
        assert [_asked(r) for r in server.requests] == [["price"]]

    def test_budget_covers_each_request(self, server, tmp_path):
        schema = Schema.simple(variables_list=_variables(True))
        # Each request reserves about $0.0021 and spends $0.00012.
        config = _config(
            server,
            schema,
            tmp_path,
            max_completion_tokens=1000,
            max_budget=0.00225,
        )
        delm = _delm(config)
        result = delm.extract(DATA)
        assert "Over budget" in result[SYSTEM_ERRORS_COLUMN].iloc[0]
        assert 0 < len(server.requests) < 3
        assert delm.get_cost_summary()["total_cost"] <= 0.00225

    def test_disk_checkpoint_resume(self, server, tmp_path):
        schema = Schema.simple(variables_list=_variables(True))
        config = _config(server, schema, tmp_path, batch_size=1, cache_backend=None)
        data = pd.DataFrame({"text": ["first", "second"]})
        disk = dict(use_disk_storage=True, experiment_path=tmp_path / "exp")

        interrupted = _delm(config, **disk)
        interrupted.prep_data(data)
        manager = interrupted.experiment_manager
        manager.consolidate_batches = lambda: (_ for _ in ()).throw(KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            interrupted.process_via_llm()
        manager.delete_batch_checkpoint(1)
        server.requests.clear()

        changed = _config(
            server,
            Schema.simple(variables_list=_variables(False)),
            tmp_path,
            batch_size=1,
            cache_backend=None,
        )
        with pytest.raises(ValueError, match="Config mismatch"):
            _delm(changed, **disk)

        resumed = _delm(config, **disk)
        result = resumed.process_via_llm()
        assert len(server.requests) == 3
        assert len(result) == 2
        assert resumed.get_cost_summary()["input_tokens"] == 900


class TestEstimationAndPreview:
    def test_offline_estimates_count_every_request(self, server, tmp_path):
        estimates = {}
        for independent in (False, True):
            schema = Schema.simple(variables_list=_variables(independent))
            config = _config(server, schema, tmp_path)
            estimates[independent] = [
                estimate(config, DATA, console_log_level="CRITICAL")
                for estimate in (estimate_input_token_cost, estimate_max_total_cost)
            ]
        input_split, max_split = estimates[True]
        assert input_split > estimates[False][0]
        # Three requests, each bounded by max_completion_tokens output tokens.
        assert max_split - input_split == pytest.approx(3 * 4096 * 2.0 / 1e6)
        assert server.requests == []

    def test_sampled_estimate(self, server, tmp_path):
        schema = Schema.simple(variables_list=_variables(True))
        config = _config(server, schema, tmp_path)
        data = pd.DataFrame({"text": ["Acme one", "Acme two"]})
        cost = estimate_total_cost(
            config, data, sample_size=1, console_log_level="CRITICAL"
        )
        assert cost == pytest.approx(2 * 3 * (100 * 1.0 + 10 * 2.0) / 1e6, rel=0.05)

    def test_preview_shows_every_request(self, server, tmp_path):
        schema = Schema.simple(variables_list=_variables(True))
        preview = _delm(_config(server, schema, tmp_path)).preview_prompt("hello")
        assert "=== Request 3 of 3 ===" in preview


class TestPromptInputs:
    EXAMPLE = {
        "text": "Example text",
        "output": {"company": "Initech", "sentiment": "negative", "price": 7.0},
    }

    def test_few_shot_outputs_do_not_leak_other_fields(self):
        schema = Schema.simple(variables_list=_variables(True)).schema
        selector = FewShotExampleSelector([self.EXAMPLE], num_examples=1)
        prompts = [p for p, _ in build_requests(schema, "t", TEMPLATE, selector)]
        assert 'Output: {"company": "Initech"}\n' in prompts[0]
        assert 'Output: {"sentiment": "negative"}\n' in prompts[1]
        assert 'Output: {"price": 7.0}\n' in prompts[2]

    def test_unknown_example_field_raises(self, server, tmp_path):
        config = _config(
            server,
            Schema.simple(variables_list=_variables(True)),
            tmp_path,
            few_shot_examples=[{"text": "t", "output": {"sentimnet": "x"}}],
        )
        with pytest.raises(ValueError, match="few_shot_examples"):
            _delm(config)

    def test_template_without_variables_raises(self, server, tmp_path):
        config = _config(
            server,
            Schema.simple(variables_list=_variables(True)),
            tmp_path,
            prompt_template="{text}",
        )
        with pytest.raises(ValueError, match="variables"):
            _delm(config)
