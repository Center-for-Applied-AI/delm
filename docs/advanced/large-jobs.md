# Large Jobs & Checkpointing

Process large datasets reliably with automatic progress saving and resumption.

## Overview

When processing thousands of documents, failures happen (network timeouts, rate limits, crashes). DELM handles this through:

1. **Automatic Checkpointing**: Saves progress after each batch completes
2. **Automatic Resumption**: Detects existing progress and continues from where it left off
3. **Experiment Management**: Organizes all data, configs, and checkpoints in a structured directory

**Note**: For moderate datasets, **caching alone is often sufficient** - interrupted jobs can simply be re-run with cached results returned instantly at no cost. Use disk storage/checkpointing for very large datasets (100K+ chunks) or when you want to save configs and/or reload results later.

## Enabling Disk Storage & Checkpointing

Checkpointing requires disk storage to be enabled:

```python
from delm import DELM, Schema, ExtractionVariable

schema = Schema.simple(variables_list=[
    ExtractionVariable(name="company", description="Company", data_type="string"),
    ExtractionVariable(name="revenue", description="Revenue", data_type="number")
])

delm = DELM(
    schema=schema,
    provider="openai",
    model="gpt-4o-mini",
    
    # Enable disk storage for checkpointing
    use_disk_storage=True,
    experiment_path="experiments/annual_reports_2024",
    auto_checkpoint_and_resume_experiment=True  # Default is True
)

# Run extraction - progress saved automatically after each batch
results_df = delm.extract("data/reports.csv")
```

## How Checkpointing Works

### Automatic Progress Saving

DELM processes data in batches. After each batch completes, it saves:
1. **Batch results** - Extracted data for that batch
2. **State** - Cost tracker and progress information

If your job crashes after processing 5,000 of 10,000 chunks, those 5,000 are already saved.

### Automatic Resumption

Simply **re-run the same code**. DELM will:
1. Load the results and checkpoints saved in the experiment directory
2. Keep every chunk that was extracted successfully
3. Send the rest: chunks not reached yet, and chunks whose request failed or was skipped for budget

```python
# First run - crashes at 50%, or some requests fail
results_df = delm.extract("data/reports.csv")

# ... Fix the issue (server address, rate limit, max_budget, etc.) ...

# Second run - only the missing and failed chunks are sent
results_df = delm.extract("data/reports.csv")
```

The data must be the same as before. If a saved chunk no longer matches, DELM raises a `ValueError` and does not mix old results with new data. Appending records is fine. A single instance may still call `extract()` on different data, which replaces its own results.

**Important**: Settings that can change extracted values must match between runs. If they don't, DELM raises an error to prevent data inconsistency. See [What Can Change Between Runs](#what-can-change-between-runs).

### What Can Change Between Runs

These settings only control how requests are sent and accounted for, so you can change them and resume:

- **Endpoint**: `base_url`
- **Concurrency and retries**: `max_workers`, `max_retries`, `base_delay`
- **Rate limits**: `rate_limit_tokens`, `rate_limit_requests`, `rate_limit_period_seconds`
- **Cost tracking and budget**: `track_cost`, `max_budget`, `model_input_cost_per_1M_tokens`, `model_output_cost_per_1M_tokens`
- **Caching**: `cache_backend`, `cache_path`, `cache_max_size_mb`, `cache_synchronous`

Each change is logged (for example, `Resuming with max_workers 4 -> 16`), and `config.yaml` is updated to the values of the latest run. When resuming, `max_budget` and token prices from the current run apply to all tokens counted so far. Tokens used while `track_cost=False` are not counted.

Everything else must match, including `provider`, `model`, `mode`, `temperature`, `prompt_template`, `system_prompt`, `max_completion_tokens`, `api_kwargs`, the few-shot settings, the schema, the preprocessing settings (`target_column`, `drop_target_column`, `splitting_strategy`, `relevance_scorer`, `score_filter`), and `batch_size` (checkpoints are indexed by batch).

DELM cannot tell what is being served at a `base_url`. Only change it to an endpoint that serves the same model.

## Configuration Options

### Batch Size

Batch size determines how many chunks are processed before a checkpoint:

```python
delm = DELM(
    schema=schema,
    batch_size=10,  # Checkpoint every 10 chunks
    use_disk_storage=True,
    experiment_path="experiments/my_experiment"
)
```

**Trade-offs:**
- **Smaller batches (1-10)**: More frequent checkpoints, less work lost on failure, but more checkpoint overhead
- **Larger batches (50-100)**: Less checkpoint overhead, but more work lost if a batch fails

**Note**: A batch is saved once all its chunks finish. If the process dies midway through a batch, that batch is sent again. Smaller batches mean less repeated work.

### Concurrent Workers

Process chunks within a batch concurrently for speed:

```python
delm = DELM(
    schema=schema,
    batch_size=10,
    max_workers=4,  # Process 4 chunks in parallel within each batch
    use_disk_storage=True,
    experiment_path="experiments/my_experiment"
)
```

**How it works**: All workers process chunks from the **same batch** in parallel. Once all chunks in a batch complete, the checkpoint is saved, and they move to the next batch.

**Best Practice**: Set `max_workers` ≤ `batch_size`. Having more workers than chunks in a batch just wastes resources. For example, if `batch_size=10` and `max_workers=20`, you'll have 10 idle workers.

**Warning**: More workers = more concurrent API calls = higher rate limit usage. If you hit "429 Too Many Requests" errors, you may need to reduce `max_workers` or increase `base_delay`. A better solution is to set `rate_limit_tokens` and `rate_limit_requests` to match your provider's limits (with `rate_limit_period_seconds` to set the time window).

### Overwrite vs Resume

```python
# Resume from existing checkpoints (default)
delm = DELM(
    schema=schema,
    use_disk_storage=True,
    experiment_path="experiments/my_experiment",
    auto_checkpoint_and_resume_experiment=True  # Resume if possible
)

# Start fresh, delete existing experiment (waits 3 seconds as safety)
delm = DELM(
    schema=schema,
    use_disk_storage=True,
    experiment_path="experiments/my_experiment",
    overwrite_experiment=True  # Delete and start over
)
```

## Experiment Directory Structure

When `use_disk_storage=True`, DELM creates this structure:

```
experiments/
└── my_experiment/
    ├── config/
    │   └── config.yaml              # Saved config for verification
    ├── delm_data/
    │   ├── preprocessed.feather     # Preprocessed data (chunks, scores)
    │   └── extraction_result.feather # Final consolidated results
    └── delm_llm_processing/
        ├── batch_000000.feather     # Batch checkpoint files
        ├── batch_000001.feather
        ├── batch_000002.feather
        ├── ...
        └── state.json               # Cost tracker state
```

**File purposes:**
- **`config.yaml`**: Config of the latest run, used for verification on resume
- **`preprocessed.feather`**: Processed text chunks ready for LLM extraction
- **`extraction_result.feather`**: Final results after all batches complete
- **`batch_*.feather`**: Individual batch checkpoints (deleted after consolidation)
- **`state.json`**: Tracks costs and progress

## Retrieving Results

### During Extraction

The `extract()` method returns results directly:

```python
results_df = delm.extract("data/reports.csv")
# Results available immediately
print(results_df.head())
```

### After Completion

Results, including your original metadata columns, are saved to the experiment directory. Read them from the instance that ran the extraction, or from a new one with the same result-defining settings:

```python
results_df = delm.get_extraction_results()
```

Running a finished experiment again sends no requests if every chunk succeeded.

## Troubleshooting

### "Experiment directory already exists"

If you see this error and want to continue from checkpoints:

```python
delm = DELM(
    schema=schema,
    use_disk_storage=True,
    experiment_path="experiments/my_experiment",
    auto_checkpoint_and_resume_experiment=True  # Enable resumption
)
```

If you want to start fresh:

```python
delm = DELM(
    schema=schema,
    use_disk_storage=True,
    experiment_path="experiments/my_experiment",
    overwrite_experiment=True  # Delete existing experiment
)
```

### "Config mismatch" Error

This happens when trying to resume with a different schema or result-defining setting (see [What Can Change Between Runs](#what-can-change-between-runs)). The error lists the mismatched fields. Either:
- Restore those fields to the values of the original run, or
- Use `overwrite_experiment=True` to start fresh
