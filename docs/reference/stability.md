# Stability

Measure how consistently a configuration labels the same text. Stability needs no hand labels, so it complements [performance evaluation](performance-evaluation.md): it shows where the prompt leaves a decision open, not whether the decision is right.

## measure_stability()

```python
from delm.utils.stability import measure_stability

report = measure_stability(
    config: DELM | DELMConfig | dict | str | Path,
    data_source: str | Path | pd.DataFrame,
    num_runs: int = 3,
    record_sample_size: int = -1,
) -> StabilityReport
```

**Parameters:**

- `config`: DELM instance, DELMConfig, config dict, or path to config YAML
- `data_source`: Input data
- `num_runs`: Times each chunk is labeled (at least 2)
- `record_sample_size`: Number of records to sample (`-1` = all). Sampling is seeded, so different prompts are compared on the same records.

**Raises:** `RuntimeError` if any extraction fails or is skipped, including when `max_budget` is reached. No report is produced from partial runs.

**Warning:** Makes `num_runs` API calls per chunk (costs apply). The semantic cache is neither read nor written during the measurement, because it would answer every repeat with the first response. `max_budget` applies to all runs together.

## StabilityReport

| Attribute | Description |
|-----------|-------------|
| `overall_agreement` | Mean agreement over every (chunk, field) pair |
| `fields` | `{field: {"agreement": float, "unanimous_rate": float}}` |
| `cases` | DataFrame with one row per chunk and field: `delm_record_id`, `delm_chunk_id`, `delm_text_chunk`, `field`, `agreement`, `values` (one per run) |
| `runs` | Raw extraction output of every run, with a `delm_run` column |
| `num_runs`, `num_chunks` | Size of the measurement |
| `total_cost` | Cost of all runs, or `None` if `track_cost=False` |

`report.unstable_cases()` returns the rows of `cases` with any disagreement, worst first.

## How Stability Is Defined

For one chunk and one field, **agreement** is the share of run pairs that produced the same value. With 4 runs returning `oil, oil, oil, gas`, 3 of the 6 pairs match, so agreement is 0.5. A value of 1.0 means every run agreed and 0.0 means no two runs did.

A field's `agreement` is the mean over chunks, and its `unanimous_rate` is the share of chunks where all runs agreed.

Values are compared after DELM's usual cleaning (`allowed_values`, `validate_in_text`, `required`), so the score describes the output you would actually get:

- Matching is exact. `"Apple"` and `"apple"` disagree.
- Two missing values agree.
- List order is ignored, duplicates are not. A list agrees only if it matches completely.
- For nested schemas, items are compared as a whole under the container name (`books`), and each variable is also compared across all items (`books.title`). The per-variable score does not check which item a value belongs to.
- For multiple schemas, field paths are prefixed with the sub-schema name (`companies.name`).

Agreement is not corrected for chance. A field that is empty in most chunks can score high while being unreliable on the few chunks where it appears, so look at `unstable_cases()` and not only the averages.

## Example

```python
from delm import DELM
from delm.utils.stability import measure_stability

delm = DELM(schema="schema.yaml", model="gpt-4o-mini", temperature=0.0)
report = measure_stability(delm, "data.csv", num_runs=5, record_sample_size=50)

print(f"Overall agreement: {report.overall_agreement:.3f}")
for field, scores in report.fields.items():
    print(f"{field}: {scores['agreement']:.3f}")

print(report.unstable_cases()[["delm_text_chunk", "field", "values"]])
```

The score reflects the configured settings. A fixed `seed` in `api_kwargs` is sent with every run and can make outputs look more stable than they are without it.

To improve a prompt automatically until it is stable enough, see the [prompt refinement recipe](../advanced/prompt-refinement.md).
