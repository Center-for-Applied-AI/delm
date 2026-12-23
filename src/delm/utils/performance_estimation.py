"""
Performance estimation utilities for DELM.

Encapsulates schema-aware precision/recall and merging logic for pipeline evaluation.
"""

from __future__ import annotations

import logging
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Union, Optional
import pandas as pd

from delm.config import DELMConfig
from delm.constants import (
    SYSTEM_EXTRACTED_DATA_JSON_COLUMN,
    SYSTEM_RANDOM_SEED,
    SYSTEM_RECORD_ID_COLUMN,
    SYSTEM_CHUNK_ID_COLUMN,
    SYSTEM_LOG_FILE_PREFIX,
    SYSTEM_LOG_FILE_SUFFIX,
)
from delm.utils.post_processing import merge_jsons_for_record
from delm.schemas.schemas import ExtractionSchema
from delm.delm import DELM

# Module-level logger
log = logging.getLogger(__name__)


def estimate_performance(
    config: Union[str, Dict[str, Any], DELMConfig, DELM],
    data_source: Union[str, Path, pd.DataFrame],
    expected_extraction_output_df: pd.DataFrame,
    true_json_column: str,
    matching_id_column: str,
    record_sample_size: int = -1,
    save_file_log: bool = False,
    log_dir: Optional[Union[str, Path]] = Path(".delm/logs/performance_estimation"),
    console_log_level: str = "INFO",
    file_log_level: str = "DEBUG",
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """
    Estimate the performance of the DELM pipeline.
    Returns a dict with both the aggregated_extracted_data and field-level precision/recall metrics.

    Args:
        config: Configuration for the DELM pipeline.
        data_source: Source data for extraction.
        expected_extraction_output_df: DataFrame with expected extraction results.
        true_json_column: Column name containing true JSON data.
        matching_id_column: Column name for matching records.
        record_sample_size: Number of records to sample (-1 for all).
        save_file_log: Whether to save a log file.
        log_dir: Optional path to log directory. If None, creates {DEFAULT_LOG_DIR}/{DEFAULT_LOG_FILE_PREFIX}_performance_estimation_run_<timestamp>.log at project root.
        console_log_level: Log level for console output.
        file_log_level: Log level for file output.
    """
    from delm.delm import DELM
    from delm.logging import configure
    from datetime import datetime

    # Configure logging
    # Configure logging
    if save_file_log:
        current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_file_name = f"{SYSTEM_LOG_FILE_PREFIX}performance_estimation_{current_time}{SYSTEM_LOG_FILE_SUFFIX}"
    else:
        log_file_name = None

    configure(
        console_level=console_log_level,
        file_dir=log_dir,
        file_name=log_file_name,
        file_level=file_log_level,
    )

    log.warning(
        "This method will use the API to estimate performance. This will charge you for the sampled data requests."
    )

    log.debug(
        "Estimating performance: data_source=%s, true_json_column=%s, matching_id_column=%s, record_sample_size=%d",
        data_source,
        true_json_column,
        matching_id_column,
        record_sample_size,
    )

    if isinstance(config, DELM):
        config = config.config
    config_obj = DELMConfig.from_any(config)
    log.debug(
        "Config loaded: %s",
        config_obj.name if hasattr(config_obj, "name") else "unknown",
    )

    delm = DELM.from_config(
        config=config_obj,
        use_disk_storage=False,
    )
    log.debug("DELM instance created for performance estimation")

    source_df = delm.data_processor.load_data(data_source)
    total_source_records = len(source_df)
    total_expected_records = len(expected_extraction_output_df)
    log.debug(
        "Data loaded: %d source records, %d expected records",
        total_source_records,
        total_expected_records,
    )

    # Sampling
    if record_sample_size < 1:
        record_sample_size = total_expected_records
        log.debug("Using all expected records for sampling: %d", record_sample_size)

    record_sample_size = min(
        record_sample_size, total_expected_records, total_source_records
    )
    log.debug("Final sample size: %d", record_sample_size)

    sampled_expected_df = expected_extraction_output_df.sample(
        n=record_sample_size, random_state=SYSTEM_RANDOM_SEED
    )
    log.debug(
        "Sampled %d expected records for performance estimation",
        len(sampled_expected_df),
    )

    if matching_id_column not in source_df.columns:
        log.error(
            "Matching ID column '%s' not found in source data columns: %s",
            matching_id_column,
            list(source_df.columns),
        )
        raise ValueError(
            f"Matching ID column `{matching_id_column}` not found in source data columns {source_df.columns}"
        )
    if matching_id_column not in sampled_expected_df.columns:
        log.error(
            "Matching ID column '%s' not found in expected data columns: %s",
            matching_id_column,
            list(sampled_expected_df.columns),
        )
        raise ValueError(
            f"Matching ID column `{matching_id_column}` not found in expected data columns {sampled_expected_df.columns}"
        )

    log.debug("Matching ID column validation passed")

    sampled_source_df = source_df[
        source_df[matching_id_column].isin(sampled_expected_df[matching_id_column])
    ]
    log.debug(
        "Filtered source data to %d records matching expected data",
        len(sampled_source_df),
    )

    prepped_data = delm.data_processor.process_dataframe(sampled_source_df)  # type: ignore
    log.debug("Processed source data into %d chunks", len(prepped_data))

    if len(prepped_data) == 0:
        log.error(
            "No data to process. There may be no overlap in '%s' in input data.",
            matching_id_column,
        )
        raise ValueError(
            f"No data to process. There may be no overlap in `{matching_id_column}` in input data."
        )

    delm.experiment_manager.save_preprocessed_data(prepped_data)
    log.debug("Saved preprocessed data for performance estimation")

    log.debug("Starting LLM processing for performance estimation")
    results = delm.process_via_llm()
    log.debug("LLM processing completed, got %d results", len(results))

    if results.empty or SYSTEM_EXTRACTED_DATA_JSON_COLUMN not in results.columns:
        log.error(
            "No results or missing DICT column. Results columns: %s",
            list(results.columns) if not results.empty else "empty",
        )
        raise ValueError("No results or missing DICT column.")

    extraction_schema = delm.config.schema.schema

    # Parse expected JSON column if needed (if user provided as string)
    if isinstance(expected_extraction_output_df[true_json_column].iloc[0], str):
        log.debug("Parsing expected JSON column from strings")
        expected_extraction_output_df[true_json_column] = expected_extraction_output_df[
            true_json_column
        ].apply(json.loads)

    # Verify that that expected_extraction_output is valid against the schema
    log.debug("Validating expected extraction output against schema")
    for i, row in expected_extraction_output_df.iterrows():
        extraction_schema.is_valid_json_dict(row[true_json_column], path=f"expected_extraction_output[{i}]")  # type: ignore
    log.debug(
        "Schema validation completed for %d expected records",
        len(expected_extraction_output_df),
    )

    # Group and merge extracted data by record_id using agg to keep dicts as values
    # Drop SYSTEM_CHUNK_ID_COLUMN from results
    log.debug(
        "Preparing results for aggregation: dropping %s column", SYSTEM_CHUNK_ID_COLUMN
    )
    results = results.drop(columns=[SYSTEM_CHUNK_ID_COLUMN])
    other_cols = [
        col
        for col in results.columns
        if col not in [SYSTEM_RECORD_ID_COLUMN, SYSTEM_EXTRACTED_DATA_JSON_COLUMN]
    ]
    log.debug("Other columns for aggregation: %s", other_cols)

    def collapse_or_list(series):
        unique = series.dropna().unique()
        if len(unique) == 1:
            return unique[0]
        else:
            return list(unique)

    agg_dict = {
        SYSTEM_EXTRACTED_DATA_JSON_COLUMN: lambda x: merge_jsons_for_record(
            list(x), extraction_schema
        )
    }
    agg_dict.update({col: collapse_or_list for col in other_cols})
    log.debug("Aggregation dictionary created with %d columns", len(agg_dict))

    log.debug("Aggregating results by record ID")
    extracted_data_df = (
        results.groupby(SYSTEM_RECORD_ID_COLUMN).agg(agg_dict).reset_index()
    )
    log.debug("Aggregation completed: %d unique records", len(extracted_data_df))

    log.debug("Merging expected and extracted data")
    record_id_extracted_expected_dicts_df = pd.merge(
        expected_extraction_output_df[[matching_id_column, true_json_column]],
        extracted_data_df[[matching_id_column, SYSTEM_EXTRACTED_DATA_JSON_COLUMN]],
        on=matching_id_column,
        how="inner",
    )
    record_id_extracted_expected_dicts_df.columns = [
        matching_id_column,
        "expected_dict",
        "extracted_dict",
    ]
    log.debug(
        "Merge completed: %d matched records",
        len(record_id_extracted_expected_dicts_df),
    )

    log.debug("Calculating performance metrics")
    performance_metrics_dict = _aggregate_performance_metrics_across_records(
        record_id_extracted_expected_dicts_df["expected_dict"].tolist(),
        record_id_extracted_expected_dicts_df["extracted_dict"].tolist(),
        extraction_schema,
    )
    log.info(
        "Performance estimation completed: %d fields with metrics",
        len(performance_metrics_dict),
    )
    return performance_metrics_dict, record_id_extracted_expected_dicts_df


def _is_missing(val: Any) -> bool:
    """Return True when `val` is semantically ‘no information’.

    Args:
        val: The value to check.

    Returns:
        True if the value is semantically ‘no information’, False otherwise.
    """
    return val is None or val == "" or (isinstance(val, (list, dict)) and len(val) == 0)


def _make_hashable(val: Any) -> Any:
    """
    Convert lists/dicts to a stable JSON string; return None for missing values
    so they can be filtered out of set calculations.

    Args:
        val: The value to convert.

    Returns:
        A hashable value.
    """
    if _is_missing(val):
        return None
    if isinstance(val, (list, dict)):
        return json.dumps(val, sort_keys=True)
    return val


def _calculate_confusion_matrix_counts(
    t_values: Counter, p_values: Counter
) -> Counter:
    """Calculate confusion matrix counts from true and predicted values.

    Args:
        t_values: The true values.
        p_values: The predicted values.

    Returns:
        A counter with tp, fp, fn counts.
    """
    return Counter(
        tp=sum((t_values & p_values).values()),
        fp=sum((p_values - t_values).values()),
        fn=sum((t_values - p_values).values()),
    )


def _value_set(val: Any) -> Counter:
    """Return the distinct values of a scalar or list field."""
    values = val if isinstance(val, list) else [val]
    return Counter({_make_hashable(v) for v in values} - {None})


def _pair_items(
    true_items: list[dict], pred_items: list[dict], fields: list[str]
) -> list[tuple[dict, dict]]:
    """Pair true and predicted items that describe the same thing.

    Pairs sharing earlier fields win, so the first schema variable acts as the
    item's identifier. Items with no partner are paired with an empty item, which
    counts their values as missed or invented.
    """
    candidates = []
    for i, t in enumerate(true_items):
        for j, p in enumerate(pred_items):
            matches = tuple(
                not _is_missing(t.get(f))
                and _make_hashable(t.get(f)) == _make_hashable(p.get(f))
                for f in fields
            )
            if any(matches):
                candidates.append((matches, i, j))
    candidates.sort(key=lambda c: c[0], reverse=True)

    pairs, used_true, used_pred = [], set(), set()
    for _, i, j in candidates:
        if i not in used_true and j not in used_pred:
            pairs.append((true_items[i], pred_items[j]))
            used_true.add(i)
            used_pred.add(j)
    pairs += [(t, {}) for i, t in enumerate(true_items) if i not in used_true]
    pairs += [({}, p) for j, p in enumerate(pred_items) if j not in used_pred]
    return pairs


def _score_items(
    true_items: list[dict],
    pred_items: list[dict],
    fields: list[str],
    path: str,
) -> dict[str, Counter]:
    """Score whole items under ``path`` and each field between paired items."""
    results = {
        path: _calculate_confusion_matrix_counts(
            Counter(json.dumps(d, sort_keys=True) for d in true_items),
            Counter(json.dumps(d, sort_keys=True) for d in pred_items),
        )
    }
    for true_item, pred_item in _pair_items(true_items, pred_items, fields):
        for field in fields:
            # A list-valued field of an item is compared as one value
            counts = _calculate_confusion_matrix_counts(
                Counter({_make_hashable(true_item.get(field))} - {None}),
                Counter({_make_hashable(pred_item.get(field))} - {None}),
            )
            if any(counts.values()):
                results.setdefault(f"{path}.{field}", Counter()).update(counts)
    return results


def _all_levels_precision_recall(
    y_true: Any,
    y_pred: Any,
    item_fields: dict[str, list[str]],
    path: tuple[str, ...] = (),
) -> dict[str, Counter]:
    """Calculate confusion matrix counts for every field of one record.

    A field is scored when either side has a value, so values predicted where
    there are none count against precision.

    Args:
        y_true: The true value.
        y_pred: The predicted value.
        item_fields: Variable names of each list of items, keyed by its path.
        path: The path to the value.

    Returns:
        Counts of tp, fp and fn per field path.
    """
    if isinstance(y_true, dict) or isinstance(y_pred, dict):
        true_dict, pred_dict = y_true or {}, y_pred or {}
        results: dict[str, Counter] = {}
        for key in sorted(set(true_dict) | set(pred_dict)):
            results.update(
                _all_levels_precision_recall(
                    true_dict.get(key),
                    pred_dict.get(key),
                    item_fields,
                    path + (key,),
                )
            )
        return results

    name = ".".join(path) or "root"
    if name in item_fields:
        true_items, pred_items = y_true or [], y_pred or []
        if not (true_items or pred_items):
            return {}
        return _score_items(true_items, pred_items, item_fields[name], name)

    counts = _calculate_confusion_matrix_counts(_value_set(y_true), _value_set(y_pred))
    return {name: counts} if any(counts.values()) else {}


def _item_fields(schema: ExtractionSchema) -> dict[str, list[str]]:
    """Map the path of each list of items to its variable names, in schema order."""
    stype = getattr(schema, "schema_type", type(schema).__name__).lower()
    if stype == "nestedschema":
        return {schema.container_name: [v.name for v in schema.variables]}
    if stype == "multipleschema":
        # Merged records hold a nested sub-schema's items directly under its name
        return {
            name: [v.name for v in sub.variables]
            for name, sub in schema.schemas.items()
            if getattr(sub, "container_name", None) is not None
        }
    return {}


def _aggregate_performance_metrics_across_records(
    expected_list: list[Any],
    predicted_list: list[Any],
    schema: ExtractionSchema,
) -> dict[str, dict[str, float]]:
    log.debug("Aggregating performance metrics across %d records", len(expected_list))
    item_fields = _item_fields(schema)

    agg = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for i, (y_true, y_pred) in enumerate(zip(expected_list, predicted_list)):
        if i % 100 == 0:  # Log progress every 100 records
            log.debug("Processing record %d/%d for metrics", i + 1, len(expected_list))
        rec_metrics = _all_levels_precision_recall(y_true, y_pred, item_fields)
        for field, m in rec_metrics.items():
            agg[field]["tp"] += m["tp"]
            agg[field]["fp"] += m["fp"]
            agg[field]["fn"] += m["fn"]

    log.debug("Calculating final metrics for %d fields", len(agg))
    result = {}
    for field, counts in agg.items():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        result[field] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    log.debug("Performance metrics aggregation completed: %d fields", len(result))
    return result
