# Output Data

Understand the structure of DELM's extraction results and how to transform them for analysis.

## Output Columns

`delm.extract()`, `delm.process_via_llm()` and `delm.get_extraction_results()` return the same DataFrame, with one row per processed chunk:

1. **Your original columns** (from input data), repeated on every chunk of the same record
2. **DELM system columns** (added during processing):

| Column | Description |
|--------|-------------|
| `delm_chunk_id` | Unique ID for each text chunk processed |
| `delm_record_id` | Links chunks back to original records |
| `delm_text_chunk` | The actual text chunk sent to the LLM |
| `delm_score` | Relevance score (if scorer was used) |
| `delm_batch_id` | Batch number for processing |
| `delm_errors` | Error messages (if extraction failed) |
| `delm_dropped_values` | JSON list of values removed by the post-filter (empty if none) |
| `delm_extracted_data_json` | JSON string of extracted data |

**Without a splitting strategy**, your target column is renamed to `delm_text_chunk` rather than duplicated. With one, the target column is kept unless `drop_target_column=True`.

**File and directory inputs**: text, HTML, Markdown, Word and PDF files have no columns of their own, so their metadata is `delm_file_name` (and `delm_raw_data`, the full text, when splitting).

Records with no chunks left after score filtering have no rows. The DataFrame index of your input is not preserved.

**Example:**

```python
results_df = delm.extract("data.csv")  # columns: id, company, text
print(results_df.columns)
# Output: ['delm_chunk_id', 'delm_batch_id', 'delm_text_chunk',
#          'delm_extracted_data_json', 'delm_errors', 'delm_dropped_values',
#          'id', 'company', 'delm_record_id']
```

### Reserved column names

Input data must not contain `delm_record_id`, `delm_chunk_id`, `delm_text_chunk`, `delm_batch_id`, `delm_errors`, `delm_dropped_values` or `delm_extracted_data_json`, nor `delm_score` when a relevance scorer is configured. DELM raises a `ValueError` instead of overwriting them. To re-run extraction on an earlier result, drop these columns first.

### Reloading saved results

With `use_disk_storage=True`, results (including your metadata columns) are saved in the experiment directory. `get_extraction_results()` reads them, including from a new instance pointed at the same `experiment_path` in a later session. You can also read the file directly:

```python
results_df = pd.read_feather("experiments/my_run/delm_data/extraction_result.feather")
```

## Post-filtered Values

After the model responds, DELM removes null-like words (`"none"`, `"null"`, `"unknown"`, `"n/a"`, `""`) from text fields that have no `allowed_values`, and values that fail `validate_in_text`. If that leaves a `required` field empty, or the model returns an empty list for a required list field, the whole record (or nested item) is discarded.

Each removal is recorded in `delm_dropped_values`:

```json
[
  {"field": "company", "reason": "null_word", "value": "unknown"},
  {"field": "company", "reason": "missing_required", "value": null}
]
```

`reason` is `null_word`, `validate_in_text`, or `missing_required`. In multiple schemas, `field` is prefixed with the sub-schema name (e.g. `products.name`). Totals are logged per batch and in the run summary.

A value outside `allowed_values` is not post-filtered: the response fails validation and the error appears in `delm_errors`.

## Transforming Results with `explode_json_results()`

The `explode_json_results()` function converts nested JSON into flat, tabular format for analysis. How it works depends on your schema type.

### Simple Schema

For simple schemas, each row represents one chunk with all extracted fields as columns.

```python
from delm import DELM, Schema, ExtractionVariable
from delm.utils.post_processing import explode_json_results

# Define simple schema
schema = Schema.simple(variables_list=[
    ExtractionVariable(name="company", description="Company", data_type="string"),
    ExtractionVariable(name="price", description="Price", data_type="number"),
    ExtractionVariable(name="currency", description="Currency", data_type="string")
])

delm = DELM(schema=schema, provider="openai", model="gpt-4o-mini")
results = delm.extract("data.csv")

# Explode JSON
exploded = explode_json_results(results, schema)
```

**Input JSON** (in `delm_extracted_data_json`):
```json
{"company": "Apple", "price": 150, "currency": "USD"}
```

**Output Table:**

| delm_chunk_id | company | price | currency |
|---------------|---------|-------|----------|
| 0             | Apple   | 150   | USD      |
| 1             | Google  | 2800  | USD      |

### Nested Schema

For nested schemas, each item in the list becomes its own row. Multiple items from the same chunk will create multiple rows.

```python
schema = Schema.nested(
    container_name="commodities",
    variables_list=[
        ExtractionVariable(name="commodity", description="Commodity", data_type="string"),
        ExtractionVariable(name="price", description="Price", data_type="number"),
        ExtractionVariable(name="unit", description="Unit", data_type="string")
    ]
)

delm = DELM(schema=schema, provider="openai", model="gpt-4o-mini")
results = delm.extract("data.csv")

# Explode JSON
exploded = explode_json_results(results, schema)
```

**Input JSON** (in `delm_extracted_data_json`):
```json
{
  "commodities": [
    {"commodity": "oil", "price": 75, "unit": "barrel"},
    {"commodity": "gold", "price": 1950, "unit": "ounce"}
  ]
}
```

**Output Table:**

| delm_chunk_id | commodity | price | unit   |
|---------------|-----------|-------|--------|
| 0             | oil       | 75    | barrel |
| 0             | gold      | 1950  | ounce  |
| 1             | silver    | 24    | ounce  |

**Note**: Both "oil" and "gold" have the same `delm_chunk_id` (0) because they came from the same chunk.

### Multiple Schema

For multiple schemas, each sub-schema is exploded separately, and a `schema_name` column identifies which schema each row belongs to.

```python
schema = Schema.multiple(
    commodities=Schema.nested(
        container_name="items",
        variables_list=[
            ExtractionVariable(name="name", description="Name", data_type="string"),
            ExtractionVariable(name="price", description="Price", data_type="number")
        ]
    ),
    companies=Schema.nested(
        container_name="items",
        variables_list=[
            ExtractionVariable(name="name", description="Name", data_type="string"),
            ExtractionVariable(name="sector", description="Sector", data_type="string")
        ]
    )
)

delm = DELM(schema=schema, provider="openai", model="gpt-4o-mini")
results = delm.extract("data.csv")

# Explode JSON
exploded = explode_json_results(results, schema)
```

**Input JSON** (in `delm_extracted_data_json`):
```json
{
  "commodities": [{"name": "oil", "price": 75}],
  "companies": [{"name": "Exxon", "sector": "energy"}]
}
```

**Output Table:**

| delm_chunk_id | schema_name  | name  | price | sector |
|---------------|--------------|-------|-------|--------|
| 0             | commodities  | oil   | 75    | None   |
| 0             | companies    | Exxon | None  | energy |
| 1             | commodities  | gold  | 1950  | None   |
| 1             | companies    | Shell | None  | energy |

**Note**: Fields that don't exist in a schema are filled with `None` (e.g., "sector" is `None` for commodities rows).
