"""
OpenAIBatchManager - Extraction through the OpenAI Batch API.

Instructor's ``BatchProcessor`` is not used: it ignores the Instructor mode,
``base_url`` and extra request arguments, and drops token usage. Requests and
responses instead go through the same Instructor handlers as synchronous calls,
and files and batches through the OpenAI SDK.
"""

import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from instructor.processing import handle_response_model, process_response
from instructor.v2.core.patch import _apply_openai_model_defaults
from instructor.v2.core.providers import Provider
from openai.types.chat import ChatCompletion
from tqdm.auto import tqdm

from delm.constants import (
    OPENAI_BATCH_MAX_FILE_BYTES,
    OPENAI_BATCH_MAX_REQUESTS,
    PROVIDER_BATCH_DIR_NAME,
    PROVIDER_BATCH_JOB_FILE_NAME,
)
from delm.core.extraction_manager import ExtractionManager
from delm.exceptions import BatchJobError
from delm.utils.semantic_cache import NoOpCache

log = logging.getLogger(__name__)

ENDPOINT = "/v1/chat/completions"

# Statuses whose batch will produce no further results and can be collected
RETRIEVABLE_STATUSES = {"completed", "expired", "cancelled"}

# api_kwargs that configure the HTTP call or Instructor's client-side behaviour
# and therefore cannot be expressed in a batch request line
UNSUPPORTED_API_KWARGS = {
    "cache",
    "context",
    "extra_headers",
    "extra_query",
    "hooks",
    "max_retries",
    "messages",
    "response_model",
    "stream",
    "stream_options",
    "strict",
    "timeout",
    "token_budget",
    "validation_context",
}


class OpenAIBatchManager:
    """Submit, monitor, and collect one experiment's OpenAI Batch API job."""

    def __init__(self, extraction_manager: ExtractionManager, state_dir: Path):
        self.extraction_manager = extraction_manager
        self.config = extraction_manager.model_config
        self.job_dir = state_dir / PROVIDER_BATCH_DIR_NAME
        self.job_path = self.job_dir / PROVIDER_BATCH_JOB_FILE_NAME

    def has_job(self) -> bool:
        return self.job_path.exists()

    def create_job(self, text_chunks: List[str], text_chunk_ids: List[int]) -> None:
        """Write the request files and job manifest without contacting OpenAI."""
        self._require_supported()
        if not text_chunks:
            raise BatchJobError("There are no text chunks to submit.")

        manager = self.extraction_manager
        schema = manager.extraction_schema.create_pydantic_schema()
        use_cache = not isinstance(manager.semantic_cache, NoOpCache)
        chunks: List[Dict[str, Any]] = []
        cached: Dict[str, Any] = {}
        requests: Dict[str, int] = {}  # custom_id -> estimated input tokens
        lines: List[bytes] = []

        for text_chunk, chunk_id in tqdm(
            zip(text_chunks, text_chunk_ids),
            total=len(text_chunks),
            desc="[batch] Build requests",
            unit="chunk",
        ):
            prompt = manager.build_prompt(text_chunk)
            # Identical prompts share one request, as they would share one
            # cache entry synchronously. Without a cache each chunk is its own.
            custom_id = (
                manager.cache_key(prompt) if use_cache else f"chunk-{chunk_id}"
            )
            chunks.append(
                {"chunk_id": chunk_id, "text": text_chunk, "custom_id": custom_id}
            )
            if custom_id in cached or custom_id in requests:
                continue
            hit = manager.semantic_cache.get(custom_id)
            if hit:
                cached[custom_id] = json.loads(hit.decode("utf-8"))
                continue
            requests[custom_id] = manager._estimate_input_tokens(
                manager.system_prompt, prompt, schema
            )
            line = {
                "custom_id": custom_id,
                "method": "POST",
                "url": ENDPOINT,
                "body": self._request_body(schema, prompt)[1],
            }
            lines.append((json.dumps(line, ensure_ascii=False) + "\n").encode("utf-8"))

        self._require_within_budget(requests)

        self.job_dir.mkdir(parents=True, exist_ok=True)
        batches = []
        for index, shard in enumerate(self._split(lines)):
            file_name = f"requests_{index:04d}.jsonl"
            (self.job_dir / file_name).write_bytes(b"".join(shard))
            batches.append(
                {"request_file": file_name, "input_file_id": None, "batch_id": None}
            )

        # Written last: its existence means the job is complete on disk.
        self._save_job(
            {
                "job_id": uuid.uuid4().hex,
                "chunks": chunks,
                "cached": cached,
                "requests": requests,
                "batches": batches,
            }
        )
        log.info(
            "Prepared %d requests in %d batches (%d chunks, %d cache hits)",
            len(requests),
            len(batches),
            len(chunks),
            len(cached),
        )

    def submit(self) -> None:
        """Upload every batch that OpenAI has not accepted yet."""
        self._require_supported()
        job = self._load_job()
        client = self._client()

        pending = []
        for batch in job["batches"]:
            if batch["batch_id"] is None:
                pending.append(batch)
            elif client.batches.retrieve(batch["batch_id"]).status == "failed":
                # Rejected during validation, so nothing ran or was billed.
                batch["input_file_id"] = batch["batch_id"] = None
                pending.append(batch)
        if not pending and job["batches"]:
            raise BatchJobError(
                "The batch job is already submitted. Use get_batch_status() and "
                "retrieve_batch_results()."
            )

        for batch in tqdm(pending, desc="[batch] Submit batches", unit="batch"):
            if batch["input_file_id"] is None:
                batch["input_file_id"] = client.files.create(
                    file=self.job_dir / batch["request_file"], purpose="batch"
                ).id
                self._save_job(job)
            else:
                # A previous run stopped around batch creation; adopt the batch
                # it created rather than paying for a second one.
                batch["batch_id"] = next(
                    (
                        existing.id
                        for existing in client.batches.list(limit=100)
                        if existing.input_file_id == batch["input_file_id"]
                    ),
                    None,
                )
            if batch["batch_id"] is None:
                batch["batch_id"] = client.batches.create(
                    input_file_id=batch["input_file_id"],
                    endpoint=ENDPOINT,
                    completion_window="24h",
                    metadata={"delm_job_id": job["job_id"]},
                ).id
            self._save_job(job)
            log.info("Submitted OpenAI batch %s", batch["batch_id"])

    def status(self) -> Dict[str, Any]:
        """Summarize the job from the manifest and OpenAI's batch objects."""
        self._require_supported()
        job = self._load_job()
        client = self._client()

        batches = []
        for batch in job["batches"]:
            if batch["batch_id"] is None:
                batches.append(
                    {
                        "batch_id": None,
                        "status": "not_submitted",
                        "request_counts": None,
                        "errors": [],
                    }
                )
                continue
            remote = client.batches.retrieve(batch["batch_id"])
            errors = remote.errors.data if remote.errors else None
            batches.append(
                {
                    "batch_id": remote.id,
                    "status": remote.status,
                    "request_counts": (
                        remote.request_counts.model_dump()
                        if remote.request_counts
                        else None
                    ),
                    "errors": [f"{e.code}: {e.message}" for e in errors or []],
                }
            )

        return {
            "job_id": job["job_id"],
            "ready": all(b["status"] in RETRIEVABLE_STATUSES for b in batches),
            "needs_submission": any(
                b["status"] in {"not_submitted", "failed"} for b in batches
            ),
            "num_chunks": len(job["chunks"]),
            "num_requests": len(job["requests"]),
            "num_cached": len(job["cached"]),
            "batches": batches,
        }

    def retrieve(self, batch_size: int) -> pd.DataFrame:
        """Collect a ready job into the same DataFrame as synchronous extraction."""
        status = self.status()
        if not status["ready"]:
            summary = ", ".join(
                f"{b['batch_id']}: {b['status']} {b['errors']}"
                for b in status["batches"]
            )
            raise BatchJobError(f"Batch results are not ready ({summary}).")

        job = self._load_job()
        client = self._client()
        records: Dict[str, Dict[str, Any]] = {}
        for batch in status["batches"]:
            remote = client.batches.retrieve(batch["batch_id"])
            for kind, file_id in (
                ("output", remote.output_file_id),
                ("errors", remote.error_file_id),
            ):
                if file_id is None:
                    continue
                # Kept on disk: OpenAI deletes result files after 30 days.
                path = self.job_dir / f"{remote.id}_{kind}.jsonl"
                path.write_bytes(client.files.content(file_id).content)
                with path.open("rb") as f:
                    for raw_line in f:
                        record = json.loads(raw_line)
                        records[record["custom_id"]] = record

        unknown = set(records) - set(job["requests"])
        if unknown:
            raise BatchJobError(f"Results contain unknown custom_ids: {unknown}")
        missing = set(job["requests"]) - set(records)
        if missing and all(b["status"] == "completed" for b in status["batches"]):
            raise BatchJobError(
                f"Completed batches returned no result for custom_ids: {missing}"
            )

        results = self._parse_records(job, records)

        ordered = [results[chunk["custom_id"]] for chunk in job["chunks"]]
        frames = [
            self.extraction_manager.parse_results_dataframe(
                results=ordered[start : start + batch_size],
                text_chunks=[c["text"] for c in job["chunks"][start : start + batch_size]],
                text_chunk_ids=[
                    c["chunk_id"] for c in job["chunks"][start : start + batch_size]
                ],
                batch_id=start // batch_size,
            )
            for start in range(0, len(ordered), batch_size)
        ]
        return pd.concat(frames, ignore_index=True)

    def _parse_records(
        self, job: Dict[str, Any], records: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        """Turn cache hits and result lines into per-request extraction results."""
        manager = self.extraction_manager
        schema = manager.extraction_schema.create_pydantic_schema()
        response_model = self._request_body(schema, "")[0]
        input_tokens = output_tokens = 0
        results: Dict[str, Dict[str, Any]] = {
            custom_id: {"extracted_data": schema(**data), "errors": []}
            for custom_id, data in job["cached"].items()
        }

        for custom_id, estimated_input_tokens in tqdm(
            job["requests"].items(), desc="[batch] Parse results", unit="request"
        ):
            record = records.get(custom_id)
            if record is None:
                results[custom_id] = {
                    "extracted_data": None,
                    "errors": "No result: the batch expired or was cancelled",
                }
                continue
            response = record.get("response")
            if response is None or response["status_code"] != 200:
                error = record.get("error") or response["body"]["error"]
                results[custom_id] = {
                    "extracted_data": None,
                    "errors": f"{error.get('code')}: {error.get('message')}",
                }
                continue

            completion = ChatCompletion.model_validate(response["body"])
            # A response that fails validation is one failed row, not a failed
            # job, matching synchronous extraction. Its tokens are still billed.
            try:
                parsed = process_response(
                    completion,
                    response_model=response_model,
                    stream=False,
                    strict=True,
                    mode=manager.client.mode,
                    provider=Provider.OPENAI,
                )
                results[custom_id] = {"extracted_data": parsed, "errors": []}
            except Exception as e:
                log.error("Could not parse response %s: %s", custom_id, e)
                parsed = None
                results[custom_id] = {"extracted_data": None, "errors": str(e)}

            if parsed is not None:
                manager.semantic_cache.set(
                    custom_id,
                    json.dumps(parsed.model_dump(mode="json")).encode("utf-8"),
                )
            if completion.usage is not None:
                input_tokens += completion.usage.prompt_tokens
                output_tokens += completion.usage.completion_tokens
            elif manager.cost_tracker is not None:
                # OpenAI-compatible servers may omit usage
                input_tokens += estimated_input_tokens
                output_tokens += manager.cost_tracker.count_tokens(
                    completion.model_dump_json()
                )

        if manager.cost_tracker is not None:
            manager.cost_tracker.set_batch_usage(input_tokens, output_tokens)
        return results

    def _request_body(self, schema: type, prompt: str) -> tuple:
        """Build the response model and body Instructor would send synchronously."""
        mode = self.extraction_manager.client.mode
        api_kwargs = dict(self.config.api_kwargs)
        extra_body = api_kwargs.pop("extra_body", {})
        response_model, body = handle_response_model(
            response_model=schema,
            mode=mode,
            provider=Provider.OPENAI,
            model=self.config.model,
            temperature=self.extraction_manager.temperature,
            messages=[
                {"role": "system", "content": self.extraction_manager.system_prompt},
                {"role": "user", "content": prompt},
            ],
            max_completion_tokens=self.config.max_completion_tokens,
            **api_kwargs,
        )
        _apply_openai_model_defaults(Provider.OPENAI, mode, body)
        return response_model, {**body, **extra_body}

    def _require_supported(self) -> None:
        if self.config.provider != "openai":
            raise BatchJobError(
                f"Batch jobs support only provider='openai', not '{self.config.provider}'."
            )
        if self.config.rate_limit_tokens or self.config.rate_limit_requests:
            raise BatchJobError(
                "rate_limit_tokens and rate_limit_requests do not apply to batch "
                "jobs; remove them."
            )
        unsupported = UNSUPPORTED_API_KWARGS & set(self.config.api_kwargs)
        if unsupported:
            raise BatchJobError(
                f"api_kwargs not supported by batch jobs: {sorted(unsupported)}"
            )

    def _require_within_budget(self, requests: Dict[str, int]) -> None:
        """Batches cannot be stopped mid-flight, so reserve the worst case up front."""
        tracker = self.extraction_manager.cost_tracker
        if tracker is None or tracker.max_budget is None:
            return
        worst_case = tracker.estimate_batch_cost(
            sum(requests.values()),
            len(requests) * self.config.max_completion_tokens,
        )
        projected = tracker.get_current_cost() + worst_case
        if projected > tracker.max_budget:
            raise BatchJobError(
                f"Over budget: the worst-case cost ${projected:.4f} exceeds "
                f"max_budget ${tracker.max_budget:.4f}. Nothing was submitted. "
                "Use a new experiment_path with a higher max_budget, a lower "
                "max_completion_tokens, or less data."
            )

    def _split(self, lines: List[bytes]) -> List[List[bytes]]:
        """Group request lines into files within OpenAI's count and size limits."""
        shards: List[List[bytes]] = []
        size = 0
        for line in lines:
            if len(line) > OPENAI_BATCH_MAX_FILE_BYTES:
                raise BatchJobError(
                    f"A single request is {len(line)} bytes, over the "
                    f"{OPENAI_BATCH_MAX_FILE_BYTES} byte batch file limit."
                )
            if (
                not shards
                or len(shards[-1]) == OPENAI_BATCH_MAX_REQUESTS
                or size + len(line) > OPENAI_BATCH_MAX_FILE_BYTES
            ):
                shards.append([])
                size = 0
            shards[-1].append(line)
            size += len(line)
        return shards

    def _client(self):
        # Instructor's underlying SDK client, so base_url and key match sync calls.
        return self.extraction_manager.client.client

    def _load_job(self) -> Dict[str, Any]:
        if not self.has_job():
            raise BatchJobError(
                "This experiment has no batch job. Call submit_batch(data) first."
            )
        return json.loads(self.job_path.read_text(encoding="utf-8"))

    def _save_job(self, job: Dict[str, Any]) -> None:
        # Replace atomically: losing batch IDs would orphan paid-for work.
        temporary_path = self.job_path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(job), encoding="utf-8")
        os.replace(temporary_path, self.job_path)
