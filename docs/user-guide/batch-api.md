# OpenAI Batch API

The [OpenAI Batch API](https://developers.openai.com/api/docs/guides/batch) runs requests asynchronously within 24 hours at half the synchronous price, under its own rate limits. Use it for large jobs that do not need an immediate answer.

## Submit, Check, Retrieve

A batch job outlives your Python process, so it requires disk storage. Submission returns as soon as the requests are uploaded.

```python
from delm import DELM

def pipeline():
    return DELM(
        schema="schema.yaml",
        provider="openai",
        model="gpt-4o-mini",
        use_disk_storage=True,
        experiment_path="experiments/reports_batch",
    )

# Run once
pipeline().submit_batch("data/reports.csv")
```

Later, in the same or a new process, with the same configuration:

```python
delm = pipeline()
status = delm.get_batch_status()

if status["ready"]:
    results_df = delm.retrieve_batch_results()
    print(delm.get_cost_summary())
```

`retrieve_batch_results()` returns the same DataFrame as `extract()`. A later process can read the saved results with `get_extraction_results()`.

!!! warning
    Do not set `overwrite_experiment=True` in a script you will re-run to collect a job. It deletes the batch IDs, while the batches keep running and are still billed.

With [independent variables](schemas.md), each chunk has one request per independent variable plus one for the rest, and fails as a whole if any of them fails.

## Job Status

| Key | Meaning |
| --- | --- |
| `ready` | Every batch has finished; results can be retrieved. |
| `needs_submission` | Some batch was never accepted by OpenAI, or was rejected. Call `submit_batch()`. |
| `num_chunks`, `num_requests`, `num_cached` | Chunks in the job, requests sent, and answers taken from the cache. |
| `batches` | Per batch: `batch_id`, OpenAI `status`, `request_counts`, and validation `errors`. |

## Size and Rate Limits

A batch file may hold at most 50,000 requests and 200 MB. DELM splits larger jobs into several batches automatically.

OpenAI also caps the tokens a model may have enqueued at once, which depends on your account tier. A batch over that cap gets status `failed`; nothing in it runs or is billed. Wait for the other batches to finish, then call `submit_batch()` without data to resubmit only the rejected ones.

`submit_batch()` without data also finishes a submission that was interrupted.

## Failed Requests

A request that fails, returns output that does not match the schema, or is left unfinished when a batch expires or is cancelled becomes a row with `delm_errors` set. Unlike synchronous runs, a batch job does not retry them on resume. Successful responses are written to the [semantic cache](caching.md), so to retry only the failures, submit the same data with a new `experiment_path`.

## Cost and Budget

Batch tokens are priced at 50% of the synchronous price, including prices you set with `model_input_cost_per_1M_tokens` and `model_output_cost_per_1M_tokens`. Cost appears in `get_cost_summary()` once results are retrieved. Cache hits are free.

A submitted batch cannot be stopped by DELM, so `max_budget` is checked before upload against the worst case: estimated input tokens plus `max_completion_tokens` for every request. If that exceeds the budget, nothing is submitted.

The [cost estimation](cost-management.md) functions report synchronous prices.

## Unsupported

`submit_batch()` raises `BatchJobError` for:

- any `provider` other than `"openai"`
- `use_disk_storage=False` or `auto_checkpoint_and_resume_experiment=False`
- `rate_limit_tokens` or `rate_limit_requests`, which throttle synchronous requests
- `api_kwargs` that only configure the client call, such as `timeout`, `stream`, or `extra_headers` (`extra_body` is merged into each request)

`max_workers`, `max_retries`, and `base_delay` have no effect on batch jobs. `batch_size` is DELM's checkpoint size and does not set the size of OpenAI batches.

With `base_url`, the server must implement OpenAI's `/files` and `/batches` endpoints. DELM still applies the 50% price.

Result files are copied into the experiment directory on retrieval. OpenAI deletes its copies after 30 days, so retrieve within that window.
