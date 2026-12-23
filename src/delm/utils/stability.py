"""
Stability measurement utilities for DELM.

Labels the same text chunks several times with one configuration and reports how
often the repeated labels agree, per schema field.
"""

from __future__ import annotations

import copy
import json
import logging
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd
from tqdm.auto import tqdm

from delm.config import DELMConfig
from delm.constants import (
    SYSTEM_CHUNK_COLUMN,
    SYSTEM_CHUNK_ID_COLUMN,
    SYSTEM_ERRORS_COLUMN,
    SYSTEM_EXTRACTED_DATA_JSON_COLUMN,
    SYSTEM_RECORD_ID_COLUMN,
)
from delm.delm import DELM
from delm.models import ExtractionVariable
from delm.schemas.schemas import ExtractionSchema, MultipleSchema, NestedSchema

# Module-level logger
log = logging.getLogger(__name__)

RUN_COLUMN = "delm_run"


@dataclass
class StabilityReport:
    """Result of :func:`measure_stability`.

    Attributes:
        overall_agreement: Mean pairwise agreement over every (chunk, field) case.
        fields: Per field, ``"agreement"`` (mean pairwise agreement over chunks)
            and ``"unanimous_rate"`` (share of chunks where all runs agreed).
        cases: One row per (chunk, field) with the record id, chunk id, chunk
            text, field path, agreement, and the list of values in run order.
        runs: Raw extraction output of every run, with a ``delm_run`` column.
        num_runs: Number of times each chunk was labeled.
        num_chunks: Number of chunks labeled.
        total_cost: Dollar cost of all runs, or None if cost tracking is off.
    """

    overall_agreement: float
    fields: Dict[str, Dict[str, float]]
    cases: pd.DataFrame
    runs: pd.DataFrame
    num_runs: int
    num_chunks: int
    total_cost: Optional[float]

    def unstable_cases(self) -> pd.DataFrame:
        """Return the cases where at least two runs disagreed, worst first."""
        unstable = self.cases[self.cases["agreement"] < 1.0]
        return unstable.sort_values("agreement", kind="stable").reset_index(drop=True)


def measure_stability(
    config: Union[str, Path, Dict[str, Any], DELMConfig, DELM],
    data_source: Union[str, Path, pd.DataFrame],
    num_runs: int = 3,
    record_sample_size: int = -1,
) -> StabilityReport:
    """Measure how consistently a configuration labels the same inputs.

    Makes ``num_runs`` API calls per chunk. The semantic cache is neither read
    nor written, because it would answer every repeat with the first response.

    Args:
        config: ``DELM`` instance, ``DELMConfig``, config dict, or YAML path.
            ``max_budget`` applies to all runs together.
        data_source: Source data for extraction.
        num_runs: Number of times to label each chunk (at least 2).
        record_sample_size: Number of records to sample (-1 for all). Sampling is
            seeded, so two configurations are compared on the same records.

    Returns:
        A :class:`StabilityReport`.

    Raises:
        ValueError: If the arguments are invalid or there is nothing to label.
        RuntimeError: If any extraction fails or is skipped, since agreement
            over a partial set of runs would be misleading.
    """
    if not isinstance(num_runs, int) or num_runs < 2:
        raise ValueError(f"num_runs must be an integer of at least 2, got {num_runs}")
    if record_sample_size != -1 and record_sample_size < 1:
        raise ValueError(
            f"record_sample_size must be -1 or positive, got {record_sample_size}"
        )

    if isinstance(config, DELM):
        config = config.config
    uncached_config = copy.copy(DELMConfig.from_any(config))
    uncached_config.semantic_cache_cfg = replace(
        uncached_config.semantic_cache_cfg, backend=None
    )
    delm = DELM.from_config(
        uncached_config,
        auto_checkpoint_and_resume_experiment=False,
        override_logging=False,
    )

    chunks = delm.prep_data(data_source, record_sample_size)
    if chunks.empty:
        raise ValueError("No chunks to label after preprocessing")

    run_frames = []
    for run in tqdm(range(num_runs), desc="[stability] Label runs", unit="run"):
        results = delm.process_via_llm()
        _check_run_complete(results, expected_chunks=len(chunks), run=run)
        run_frames.append(results.assign(**{RUN_COLUMN: run}))
    runs = pd.concat(run_frames, ignore_index=True)

    cases = _compare_runs(runs, delm.config.schema.schema)
    by_field = cases.groupby("field", sort=False)["agreement"]
    fields = {
        field: {
            "agreement": float(agreement.mean()),
            "unanimous_rate": float((agreement == 1.0).mean()),
        }
        for field, agreement in by_field
    }

    return StabilityReport(
        overall_agreement=float(cases["agreement"].mean()),
        fields=fields,
        cases=cases,
        runs=runs,
        num_runs=num_runs,
        num_chunks=len(chunks),
        total_cost=(
            None if delm.cost_tracker is None else delm.cost_tracker.get_current_cost()
        ),
    )


def _check_run_complete(results: pd.DataFrame, expected_chunks: int, run: int) -> None:
    errors = results[SYSTEM_ERRORS_COLUMN].dropna()
    if len(results) != expected_chunks or not errors.empty:
        first_error = "none recorded" if errors.empty else errors.iloc[0]
        raise RuntimeError(
            f"Stability run {run} is incomplete: {len(results)} of {expected_chunks} "
            f"chunks returned, {len(errors)} with errors. First error: {first_error}"
        )


def _compare_runs(runs: pd.DataFrame, schema: ExtractionSchema) -> pd.DataFrame:
    rows = []
    grouped = runs.groupby(SYSTEM_CHUNK_ID_COLUMN, sort=True)
    for chunk_id, group in tqdm(
        grouped, desc="[stability] Compare chunks", unit="chunk"
    ):
        group = group.sort_values(RUN_COLUMN)
        labels = [
            _field_values(json.loads(raw), schema)
            for raw in group[SYSTEM_EXTRACTED_DATA_JSON_COLUMN]
        ]
        for field in labels[0]:
            values = [label[field] for label in labels]
            rows.append(
                {
                    SYSTEM_RECORD_ID_COLUMN: group[SYSTEM_RECORD_ID_COLUMN].iloc[0],
                    SYSTEM_CHUNK_ID_COLUMN: chunk_id,
                    SYSTEM_CHUNK_COLUMN: group[SYSTEM_CHUNK_COLUMN].iloc[0],
                    "field": field,
                    "agreement": _pairwise_agreement(values),
                    "values": values,
                }
            )
    return pd.DataFrame(rows)


def _pairwise_agreement(values: list) -> float:
    """Return the share of run pairs that produced the same value."""
    counts = Counter(json.dumps(v, sort_keys=True) for v in values).values()
    n = len(values)
    return sum(c * (c - 1) for c in counts) / (n * (n - 1))


def _field_values(data: Dict[str, Any], schema: ExtractionSchema) -> Dict[str, Any]:
    """Map each field path of one extraction to its order-normalized value."""
    if isinstance(schema, MultipleSchema):
        values: Dict[str, Any] = {}
        for name, sub_schema in schema.schemas.items():
            if isinstance(sub_schema, NestedSchema):
                # MultipleSchema output unwraps nested containers to a bare list.
                values.update(_item_values(data.get(name, []), sub_schema, name))
            else:
                sub_data = data.get(name, {})
                for var in sub_schema.variables:
                    values[f"{name}.{var.name}"] = _variable_value(sub_data, var)
        return values

    if isinstance(schema, NestedSchema):
        items = data.get(schema.container_name, [])
        return _item_values(items, schema, schema.container_name)

    return {var.name: _variable_value(data, var) for var in schema.variables}


def _item_values(items: list, schema: NestedSchema, path: str) -> Dict[str, Any]:
    # Items have no identity across runs, so they are compared as multisets:
    # whole items under the container path, and each variable on its own.
    records = [
        {var.name: _variable_value(item, var) for var in schema.variables}
        for item in items
    ]
    values = {path: _sorted_values(records)}
    for var in schema.variables:
        values[f"{path}.{var.name}"] = _sorted_values([r[var.name] for r in records])
    return values


def _variable_value(data: Dict[str, Any], var: ExtractionVariable) -> Any:
    value = data.get(var.name)
    if var.is_list():
        return _sorted_values(value or [])
    return value


def _sorted_values(values: list) -> list:
    return sorted(values, key=lambda v: json.dumps(v, sort_keys=True))
