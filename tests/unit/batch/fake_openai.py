"""A small local server speaking the OpenAI Files, Batches, and Chat formats."""

import json
import re
import threading
from email.parser import BytesParser
from email.policy import default as default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

USAGE = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}


def text_of(body: dict) -> str:
    """Return the chunk text from a request built with the test prompt template."""
    # Matches the text between the <text> and </text> tags of the test template
    for message in body["messages"]:
        found = re.search(r"<text>(.*?)</text>", message["content"], re.DOTALL)
        if found:
            return found.group(1)
    raise ValueError("no <text> in request")


def completion(body: dict) -> dict:
    """Answer a chat request with the chunk text as the 'company' value."""
    arguments = json.dumps({"company": text_of(body)})
    message = {"role": "assistant", "content": None}
    if "tools" in body:
        message["tool_calls"] = [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": body["tools"][0]["function"]["name"],
                    "arguments": arguments,
                },
            }
        ]
    elif "```json" in body["messages"][-1]["content"]:
        message["content"] = f"```json\n{arguments}\n```"
    else:
        message["content"] = arguments
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": body["model"],
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": USAGE,
    }


class FakeOpenAI:
    """In-memory Files and Batches state plus the HTTP server exposing it.

    Batches stay ``in_progress`` until a test calls ``finish``.
    """

    def __init__(self):
        self.files = {}
        self.batches = {}
        self.chat_requests = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def add_file(self, content: bytes, purpose: str) -> dict:
        file_id = f"file-{len(self.files)}"
        self.files[file_id] = content
        return {
            "id": file_id,
            "object": "file",
            "bytes": len(content),
            "created_at": 0,
            "filename": "batch.jsonl",
            "purpose": purpose,
        }

    def input_lines(self, batch_id: str) -> list:
        content = self.files[self.batches[batch_id]["input_file_id"]]
        return [json.loads(line) for line in content.splitlines()]

    def create_batch(self, params: dict) -> dict:
        assert params["completion_window"] == "24h"
        assert params["endpoint"] == "/v1/chat/completions"
        batch_id = f"batch_{len(self.batches)}"
        self.batches[batch_id] = {
            "id": batch_id,
            "object": "batch",
            "endpoint": params["endpoint"],
            "completion_window": "24h",
            "created_at": 0,
            "input_file_id": params["input_file_id"],
            "metadata": params.get("metadata"),
            "status": "validating",
            "output_file_id": None,
            "error_file_id": None,
            "errors": None,
            "request_counts": {"total": 0, "completed": 0, "failed": 0},
        }
        lines = self.input_lines(batch_id)
        custom_ids = [line["custom_id"] for line in lines]
        assert len(set(custom_ids)) == len(custom_ids)
        assert len({line["body"]["model"] for line in lines}) == 1
        for line in lines:
            assert line["method"] == "POST" and line["url"] == params["endpoint"]
        self.batches[batch_id]["status"] = "in_progress"
        self.batches[batch_id]["request_counts"]["total"] = len(lines)
        return self.batches[batch_id]

    def reject(self, batch_id: str, code: str = "token_limit_exceeded"):
        """Fail a batch at validation, as OpenAI does for enqueued token limits."""
        self.batches[batch_id].update(
            status="failed",
            errors={
                "object": "list",
                "data": [{"code": code, "message": "rejected", "line": None}],
            },
        )

    def finish(self, batch_id: str, status: str = "completed", outcomes=None):
        """Write result files.

        ``outcomes`` maps chunk text to ``"http_error"``, ``"bad_output"``,
        ``"truncated"``, or ``"unfinished"``; other requests succeed.
        """
        outcomes = outcomes or {}
        output, errors = [], []
        for line in self.input_lines(batch_id):
            custom_id, body = line["custom_id"], line["body"]
            outcome = outcomes.get(text_of(body))
            record = {"id": "batch_req", "custom_id": custom_id, "error": None}
            if outcome == "unfinished":
                record["response"] = None
                record["error"] = {"code": "batch_expired", "message": "expired"}
                errors.append(record)
                continue
            if outcome == "http_error":
                record["response"] = {
                    "status_code": 400,
                    "request_id": "req",
                    "body": {"error": {"code": "bad_request", "message": "nope"}},
                }
                errors.append(record)
                continue
            answer = completion(body)
            if outcome == "bad_output":
                call = answer["choices"][0]["message"]["tool_calls"][0]
                call["function"]["arguments"] = "not json"
            if outcome == "truncated":
                answer["choices"][0]["finish_reason"] = "length"
            record["response"] = {
                "status_code": 200,
                "request_id": "req",
                "body": answer,
            }
            output.append(record)

        batch = self.batches[batch_id]
        # Result order is not guaranteed to match input order
        for field, records in (
            ("output_file_id", output[::-1]),
            ("error_file_id", errors),
        ):
            if records:
                content = "".join(json.dumps(r) + "\n" for r in records).encode()
                batch[field] = self.add_file(content, "batch_output")["id"]
        batch["status"] = status
        batch["request_counts"].update(completed=len(output), failed=len(errors))

    def finish_all(self, **kwargs):
        for batch_id, batch in self.batches.items():
            if batch["status"] == "in_progress":
                self.finish(batch_id, **kwargs)

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, payload, content_type="application/json"):
                if not isinstance(payload, bytes):
                    payload = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path == "/v1/files":
                    header = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n"
                    form = BytesParser(policy=default_policy).parsebytes(
                        header.encode() + raw
                    )
                    parts = {
                        part.get_param("name", header="content-disposition"): part
                        for part in form.iter_parts()
                    }
                    purpose = parts["purpose"].get_content().strip()
                    assert purpose == "batch"
                    content = parts["file"].get_payload(decode=True)
                    self._send(fake.add_file(content, purpose))
                elif self.path == "/v1/batches":
                    self._send(fake.create_batch(json.loads(raw)))
                elif self.path == "/v1/chat/completions":
                    body = json.loads(raw)
                    fake.chat_requests.append(body)
                    self._send(completion(body))
                else:
                    self.send_error(404)

            def do_GET(self):
                url = urlparse(self.path)
                parts = url.path.strip("/").split("/")
                if parts[:2] == ["v1", "files"] and parts[-1] == "content":
                    self._send(fake.files[parts[2]], "application/octet-stream")
                elif parts == ["v1", "batches"]:
                    query = parse_qs(url.query)
                    ids = list(fake.batches)[::-1]
                    start = ids.index(query["after"][0]) + 1 if "after" in query else 0
                    page = ids[start : start + int(query.get("limit", ["20"])[0])]
                    self._send(
                        {
                            "object": "list",
                            "data": [fake.batches[i] for i in page],
                            "has_more": start + len(page) < len(ids),
                        }
                    )
                elif parts[:2] == ["v1", "batches"]:
                    self._send(fake.batches[parts[2]])
                else:
                    self.send_error(404)

        return Handler
