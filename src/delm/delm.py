from __future__ import annotations

from delm.utils.rate_limiter import BucketRateLimiter, NoOpRateLimiter

"""DELM extraction pipeline core module.
"""
from datetime import datetime
import json
import logging
from pathlib import Path
import pandas as pd

# Module-level logger
log = logging.getLogger(__name__)

from delm.config import DELMConfig
from delm.core.data_processor import DataProcessor
from delm.core.experiment_manager import (
    DiskExperimentManager,
    InMemoryExperimentManager,
)
from delm.core.extraction_manager import ExtractionManager
from delm.core.batch_manager import OpenAIBatchManager
from delm.schemas import Schema
from delm.logging import configure as _configure_logging
from delm.constants import (
    SYSTEM_RECORD_ID_COLUMN,
    SYSTEM_CHUNK_COLUMN,
    SYSTEM_RANDOM_SEED,
    SYSTEM_CHUNK_ID_COLUMN,
    SYSTEM_ERRORS_COLUMN,
    SYSTEM_DROPPED_VALUES_COLUMN,
    SYSTEM_EXTRACTION_COLUMNS,
    SYSTEM_LOG_FILE_SUFFIX,
)
from delm.exceptions import BatchJobError
from delm.strategies import SplitStrategy, RelevanceScorer
from delm.utils.cost_tracker import CostTracker
from delm.utils.few_shot import FewShotExampleSelector
from delm.utils.request_builder import build_requests
from delm.utils.semantic_cache import SemanticCacheFactory
from typing import Any, Dict, List, Union, Optional

# --------------------------------------------------------------------------- #
# Main class                                                                  #
# --------------------------------------------------------------------------- #


class DELM:
    """
    Data Extraction with Language Model (DELM) pipeline.
    """

    def __init__(
        self,
        schema: Union[str, Path, dict, Schema],
        *,
        # LLM Settings (flat)
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        mode: Optional[str] = None,
        temperature: float = 0.0,
        batch_size: int = 10,
        max_workers: int = 1,
        max_retries: int = 3,
        base_delay: float = 1.0,
        rate_limit_tokens: Optional[int] = None,
        rate_limit_requests: Optional[int] = None,
        rate_limit_period_seconds: float = 60.0,
        track_cost: bool = True,
        max_budget: Optional[float] = None,
        model_input_cost_per_1M_tokens: Optional[float] = None,
        model_output_cost_per_1M_tokens: Optional[float] = None,
        max_completion_tokens: int = 4096,
        api_kwargs: Optional[Dict[str, Any]] = None,
        few_shot_examples: Optional[List[Dict[str, Any]]] = None,
        few_shot_num_examples: int = 3,
        few_shot_truncate_length: Optional[int] = None,
        few_shot_random_sample: bool = False,
        # Data Preprocessing (flat)
        target_column: str = "text",
        drop_target_column: bool = False,
        splitting_strategy: Optional[Union[dict, SplitStrategy]] = None,
        relevance_scorer: Optional[Union[dict, RelevanceScorer]] = None,
        score_filter: Optional[str] = None,  # pandas query syntax
        # Prompt Settings
        prompt_template: Optional[
            str
        ] = "Extract the following information from the text:\n\n{variables}\n\nText to analyze:\n{text}",
        system_prompt: Optional[str] = "You are a precise data-extraction assistant.",
        # Semantic Cache Settings
        cache_backend: Optional[str] = "sqlite",
        cache_path: Union[str, Path] = ".delm/cache",
        cache_max_size_mb: int = 512,
        cache_synchronous: str = "normal",
        # =============================================
        # Non-DELMConfig Settings
        # Experiment Settings (if using disk storage)
        use_disk_storage: bool = False,
        experiment_path: Optional[
            Union[str, Path]
        ] = None,  # experiment directory and path
        overwrite_experiment: bool = False,
        auto_checkpoint_and_resume_experiment: bool = True,
        # Logging Settings
        save_log_file: bool = False,
        log_dir: Optional[Union[str, Path]] = ".delm/logs",
        log_file_prefix: str = "",
        console_log_level: str = "INFO",
        file_log_level: str = "DEBUG",
        override_logging: bool = True,
    ) -> None:
        """Initialize the DELM extraction pipeline.

        Args:
            schema: Extraction schema defining the variables to extract. Can be a path
                to a YAML file, a dictionary, or a Schema object.

            provider: LLM provider to use.
            model: Model name to use for extraction.
            base_url: Custom API base URL for the provider. Useful for proxies or
                self-hosted endpoints.
            mode: Instructor mode for structured output.
            temperature: Sampling temperature for LLM responses. Lower values produce
                more deterministic outputs.
            batch_size: Number of text chunks to process per API batch.
            max_workers: Maximum number of concurrent workers for parallel processing.
            max_retries: Maximum number of retry attempts for failed API calls.
            base_delay: Base delay in seconds for exponential backoff between retries.
            rate_limit_tokens: Maximum number of tokens allowed per rate limit period.
            rate_limit_requests: Maximum number of requests allowed per rate limit period.
            rate_limit_period_seconds: Duration of the rate limit window in seconds
                (default 60). For example, set to 2 for "tokens per 2 seconds".
            track_cost: Whether to track API costs during extraction.
            max_budget: Maximum budget in dollars. Extraction stops if exceeded.
            model_input_cost_per_1M_tokens: Override input token cost per 1M tokens.
                Uses tokencost pricing if not specified.
            model_output_cost_per_1M_tokens: Override output token cost per 1M tokens.
                Uses tokencost pricing if not specified.
            api_kwargs: Extra keyword arguments passed through to the underlying LLM API
                call (e.g. ``{"store": False}`` for Fireworks AI).
            few_shot_examples: Pool of hand-labeled examples to include in the
                extraction prompt. Each example is a dict with ``"text"`` (source
                text) and ``"output"`` (expected extraction as dict or JSON string).
            few_shot_num_examples: Number of few-shot examples to include per prompt.
            few_shot_truncate_length: Maximum token length for each example's text.
                ``None`` disables truncation.
            few_shot_random_sample: Whether to randomly sample examples from the
                pool for each request (seeded with ``SYSTEM_RANDOM_SEED``).

            target_column: Name of the column containing text to extract from.
            drop_target_column: Whether to drop the original target column after
                splitting into chunks.
            splitting_strategy: Strategy for splitting text into chunks. Can be a
                dict config or a ``SplitStrategy`` instance.
            relevance_scorer: Strategy for scoring chunk relevance. Can be a dict
                config or a ``RelevanceScorer`` instance.
            score_filter: Pandas query string to filter chunks by score
                (e.g., ``"delm_score > 0.5"``).

            prompt_template: Template for the extraction prompt. Must contain
                ``{variables}`` and ``{text}`` placeholders.
            system_prompt: System prompt for the LLM.

            cache_backend: Backend for semantic caching. Options: ``"sqlite"``,
                ``"lmdb"``, ``"filesystem"``, ``"none"``, or ``None`` to disable.
            cache_path: Directory path for cache storage.
            cache_max_size_mb: Maximum cache size in megabytes.
            cache_synchronous: SQLite synchronous mode (``"normal"`` or ``"full"``).

            use_disk_storage: Whether to use disk-based storage for experiment data
                and checkpoints.
            experiment_path: Directory path for experiment data when using disk storage.
                Required if ``use_disk_storage=True``.
            overwrite_experiment: Whether to overwrite an existing experiment directory.
            auto_checkpoint_and_resume_experiment: Whether to automatically save
                checkpoints and resume from them on restart.

            save_log_file: Whether to save logs to a file.
            log_dir: Directory for log files.
            log_file_prefix: Prefix for log file names.
            console_log_level: Logging level for console output.
            file_log_level: Logging level for file output.
            override_logging: Whether to override existing logging configuration.
        """
        config = DELMConfig(
            schema=schema,
            provider=provider,
            model=model,
            base_url=base_url,
            mode=mode,
            temperature=temperature,
            batch_size=batch_size,
            max_workers=max_workers,
            max_retries=max_retries,
            base_delay=base_delay,
            rate_limit_tokens=rate_limit_tokens,
            rate_limit_requests=rate_limit_requests,
            rate_limit_period_seconds=rate_limit_period_seconds,
            track_cost=track_cost,
            max_budget=max_budget,
            model_input_cost_per_1M_tokens=model_input_cost_per_1M_tokens,
            model_output_cost_per_1M_tokens=model_output_cost_per_1M_tokens,
            max_completion_tokens=max_completion_tokens,
            api_kwargs=api_kwargs,
            few_shot_examples=few_shot_examples,
            few_shot_num_examples=few_shot_num_examples,
            few_shot_truncate_length=few_shot_truncate_length,
            few_shot_random_sample=few_shot_random_sample,
            target_column=target_column,
            drop_target_column=drop_target_column,
            splitting_strategy=splitting_strategy,
            relevance_scorer=relevance_scorer,
            score_filter=score_filter,
            prompt_template=prompt_template,
            system_prompt=system_prompt,
            cache_backend=cache_backend,
            cache_path=cache_path,
            cache_max_size_mb=cache_max_size_mb,
            cache_synchronous=cache_synchronous,
        )

        # Configure logging
        if save_log_file:
            current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            log_file_name = f"{log_file_prefix}{current_time}{SYSTEM_LOG_FILE_SUFFIX}"
        else:
            log_file_name = None

        _configure_logging(
            console_level=console_log_level,
            file_dir=log_dir,
            file_name=log_file_name,
            file_level=file_log_level,
            force=override_logging,
        )

        log.debug("Initialising DELM…")

        # Validate configuration before proceeding
        config.validate()
        self.config = config

        self.experiment_path = experiment_path
        self.overwrite_experiment = overwrite_experiment
        self.auto_checkpoint_and_resume_experiment = (
            auto_checkpoint_and_resume_experiment
        )
        self.use_disk_storage = use_disk_storage
        self._initialize_components()

        log.debug("DELM pipeline initialized successfully")

    @classmethod
    def from_config(
        cls,
        config: Union[str, Path, DELMConfig],
        *,
        # =============================================
        # Non-DELMConfig Settings
        # Experiment Settings (if using disk storage)
        use_disk_storage: bool = False,
        experiment_path: Optional[
            Union[str, Path]
        ] = None,  # experiment directory and path
        overwrite_experiment: bool = False,
        auto_checkpoint_and_resume_experiment: bool = True,
        # Logging Settings
        save_log_file: bool = False,
        log_dir: Optional[Union[str, Path]] = ".delm/logs",
        log_file_prefix: str = "",
        console_log_level: str = "INFO",
        file_log_level: str = "DEBUG",
        override_logging: bool = True,
    ) -> DELM:
        """
        Create a DELM instance from a DELMConfig object.
        """
        config = DELMConfig.from_any(config)

        return cls(
            schema=config.schema,
            provider=config.llm_extraction_cfg.provider,
            model=config.llm_extraction_cfg.model,
            base_url=config.llm_extraction_cfg.base_url,
            mode=config.llm_extraction_cfg.mode,
            temperature=config.llm_extraction_cfg.temperature,
            prompt_template=config.llm_extraction_cfg.prompt_template,
            system_prompt=config.llm_extraction_cfg.system_prompt,
            batch_size=config.llm_extraction_cfg.batch_size,
            max_workers=config.llm_extraction_cfg.max_workers,
            max_retries=config.llm_extraction_cfg.max_retries,
            base_delay=config.llm_extraction_cfg.base_delay,
            rate_limit_tokens=config.llm_extraction_cfg.rate_limit_tokens,
            rate_limit_requests=config.llm_extraction_cfg.rate_limit_requests,
            rate_limit_period_seconds=config.llm_extraction_cfg.rate_limit_period_seconds,
            track_cost=config.llm_extraction_cfg.track_cost,
            max_budget=config.llm_extraction_cfg.max_budget,
            model_input_cost_per_1M_tokens=config.llm_extraction_cfg.model_input_cost_per_1M_tokens,
            model_output_cost_per_1M_tokens=config.llm_extraction_cfg.model_output_cost_per_1M_tokens,
            max_completion_tokens=config.llm_extraction_cfg.max_completion_tokens,
            api_kwargs=config.llm_extraction_cfg.api_kwargs,
            few_shot_examples=config.llm_extraction_cfg.few_shot_examples,
            few_shot_num_examples=config.llm_extraction_cfg.few_shot_num_examples,
            few_shot_truncate_length=config.llm_extraction_cfg.few_shot_truncate_length,
            few_shot_random_sample=config.llm_extraction_cfg.few_shot_random_sample,
            target_column=config.data_preprocessing_cfg.target_column,
            drop_target_column=config.data_preprocessing_cfg.drop_target_column,
            splitting_strategy=config.data_preprocessing_cfg.splitting_strategy,
            relevance_scorer=config.data_preprocessing_cfg.relevance_scorer,
            score_filter=config.data_preprocessing_cfg.score_filter,
            cache_backend=config.semantic_cache_cfg.backend,
            cache_path=config.semantic_cache_cfg.path,
            cache_max_size_mb=config.semantic_cache_cfg.max_size_mb,
            cache_synchronous=config.semantic_cache_cfg.synchronous,
            use_disk_storage=use_disk_storage,
            experiment_path=experiment_path,
            overwrite_experiment=overwrite_experiment,
            auto_checkpoint_and_resume_experiment=auto_checkpoint_and_resume_experiment,
            save_log_file=save_log_file,
            log_dir=log_dir,
            log_file_prefix=log_file_prefix,
            console_log_level=console_log_level,
            file_log_level=file_log_level,
            override_logging=override_logging,
        )

    ## ------------------------------- Public API ------------------------------- ##

    def extract(
        self, data: str | Path | pd.DataFrame, sample_size: int = -1
    ) -> pd.DataFrame:
        """Extract data from the given data source.

        Args:
            data: The data source to extract data from.
            sample_size: Optional number of records to sample before processing. ``-1``
                (default) processes all rows; a positive value samples deterministically
                using ``SYSTEM_RANDOM_SEED``.

        Returns:
            A DataFrame containing the extracted data.
        """
        self.prep_data(data, sample_size)
        return self.process_via_llm()

    def prep_data(
        self, data: str | Path | pd.DataFrame, sample_size: int = -1
    ) -> pd.DataFrame:
        """Preprocess data using the instance config and always save to the experiment manager.

        Args:
            data: Input data as a string path, ``Path``, or ``DataFrame``.
            sample_size: Optional number of records to sample before processing. ``-1``
                (default) processes all rows; a positive value samples deterministically
                using ``SYSTEM_RANDOM_SEED``.

        Returns:
            A DataFrame containing chunked (and optionally scored) data ready for extraction.
        """
        self._require_no_batch_job()
        df = self._preprocess(data, sample_size)

        log.debug("Saving preprocessed data to experiment manager")
        self.experiment_manager.save_preprocessed_data(df)
        log.debug("Data preprocessing completed: %d processed rows saved", len(df))
        return df

    def _preprocess(
        self, data: str | Path | pd.DataFrame, sample_size: int
    ) -> pd.DataFrame:
        log.debug("Starting data preprocessing")
        log.debug("Loading data from source: %s", data)

        df = self.data_processor.load_data(data)
        log.debug("Data loaded: %d rows", len(df))

        if sample_size > 0 and sample_size < len(df):
            log.debug("Sampling %d rows from %d total rows", sample_size, len(df))
            df = df.sample(n=sample_size, random_state=SYSTEM_RANDOM_SEED)
            log.debug("Sampling completed: %d rows", len(df))

        log.debug("Processing dataframe with data processor")
        df = self.data_processor.process_dataframe(df)  # type: ignore
        log.info("Data processing completed: %d processed rows", len(df))
        return df

    def process_via_llm(
        self, preprocessed_file_path: Optional[Path] = None
    ) -> pd.DataFrame:
        """Process data through LLM extraction using configuration from constructor, with batch checkpointing and resuming.

        Args:
            preprocessed_file_path: The path to the preprocessed data. If None, the preprocessed data will be loaded from the experiment manager.

        Returns:
            A DataFrame containing the extracted data, one row per processed chunk,
            with the metadata columns of the record each chunk came from.

        Raises:
            ValueError: If the preprocessed data has columns that extraction would add.
        """
        log.debug("Starting LLM processing pipeline")
        self._require_no_batch_job()

        # Load preprocessed data from the experiment manager
        log.debug("Loading preprocessed data from experiment manager")
        data = self.experiment_manager.load_preprocessed_data(preprocessed_file_path)
        log.debug("Loaded preprocessed data: %d rows", len(data))

        meta_data = data.drop(columns=[SYSTEM_CHUNK_COLUMN])
        # A user-supplied preprocessed file skips load_data, so check before paying for calls
        collisions = [c for c in meta_data.columns if c in SYSTEM_EXTRACTION_COLUMNS]
        if collisions:
            raise ValueError(
                f"Preprocessed data uses column names reserved by DELM: {collisions}, suggestion: Rename or drop these columns"
            )
        chunk_ids = data[SYSTEM_CHUNK_ID_COLUMN].tolist()
        text_chunks = data[SYSTEM_CHUNK_COLUMN].tolist()
        log.debug("Prepared %d chunks for LLM processing", len(text_chunks))

        log.debug(
            "Starting batch processing with batch_size: %d",
            self.config.llm_extraction_cfg.batch_size,
        )
        final_df = self.extraction_manager.process_with_batching(
            text_chunks=text_chunks,
            text_chunk_ids=chunk_ids,
            batch_size=self.config.llm_extraction_cfg.batch_size,
            experiment_manager=self.experiment_manager,
            auto_checkpoint=self.auto_checkpoint_and_resume_experiment,
        )
        log.debug("Batch processing completed: %d results", len(final_df))

        return self._save_and_merge_results(final_df, data)

    def submit_batch(
        self,
        data: Optional[str | Path | pd.DataFrame] = None,
        sample_size: int = -1,
    ) -> Dict[str, Any]:
        """Submit an extraction job to the OpenAI Batch API.

        Requires ``provider="openai"`` and ``use_disk_storage=True``. Returns as
        soon as the requests are uploaded; use ``get_batch_status`` and
        ``retrieve_batch_results`` later, from this or a new process.

        Args:
            data: The data source to extract data from. Omit to finish an
                interrupted submission or to resubmit batches that OpenAI
                rejected (status ``"failed"``).
            sample_size: Same as in ``extract``.

        Returns:
            The job status, as returned by ``get_batch_status``.

        Raises:
            BatchJobError: If the configuration is unsupported, the job is
                already submitted, or its worst-case cost exceeds ``max_budget``.
        """
        manager = self._batch_manager()
        if manager.has_job():
            if data is not None:
                raise BatchJobError(
                    "This experiment already has a batch job. Call submit_batch() "
                    "without data to finish or resubmit it, or use a new experiment_path."
                )
        else:
            if data is None:
                raise BatchJobError("data is required to create a batch job.")
            if not self.auto_checkpoint_and_resume_experiment:
                raise BatchJobError(
                    "Batch jobs require auto_checkpoint_and_resume_experiment=True "
                    "so they can be retrieved after a restart."
                )
            if self.experiment_manager.list_batch_checkpoints():
                raise BatchJobError(
                    "This experiment has synchronous extraction checkpoints. "
                    "Use a new experiment_path for the batch job."
                )
            df = self._preprocess(data, sample_size)
            self.experiment_manager.save_preprocessed_data(df)
            manager.create_job(
                text_chunks=df[SYSTEM_CHUNK_COLUMN].tolist(),
                text_chunk_ids=df[SYSTEM_CHUNK_ID_COLUMN].tolist(),
            )
        manager.submit()
        return manager.status()

    def get_batch_status(self) -> Dict[str, Any]:
        """Get the status of this experiment's Batch API job.

        Returns:
            A dictionary with ``ready`` (results can be retrieved),
            ``needs_submission`` (call ``submit_batch()``), chunk and request
            counts, and one entry per provider batch under ``batches``.

        Raises:
            BatchJobError: If the experiment has no batch job.
        """
        return self._batch_manager().status()

    def retrieve_batch_results(self) -> pd.DataFrame:
        """Download, parse, and save the results of a finished Batch API job.

        Failed, expired, and cancelled requests appear as rows with
        ``delm_errors`` set.

        Returns:
            The same DataFrame layout as ``extract``.

        Raises:
            BatchJobError: If the job is not ready.
        """
        results_df = self._batch_manager().retrieve(
            batch_size=self.config.llm_extraction_cfg.batch_size
        )
        self.experiment_manager.save_state(self.cost_tracker)
        data = self.experiment_manager.load_preprocessed_data()
        return self._save_and_merge_results(results_df, data)

    def _save_and_merge_results(
        self, final_df: pd.DataFrame, data: pd.DataFrame
    ) -> pd.DataFrame:
        meta_data = data.drop(columns=[SYSTEM_CHUNK_COLUMN])

        # left join with meta_data on chunk id
        log.debug("Merging results with metadata")
        final_df = pd.merge(final_df, meta_data, on=SYSTEM_CHUNK_ID_COLUMN, how="left")
        log.debug("Merge completed: %d final rows", len(final_df))

        log.debug("Saving extracted data to experiment manager")
        self.experiment_manager.save_extracted_data(final_df)
        self.experiment_manager.cleanup_batch_checkpoints()

        # get unique record ids
        num_records_processed = len(final_df[SYSTEM_RECORD_ID_COLUMN].unique())
        num_chunks_processed = len(final_df[SYSTEM_CHUNK_ID_COLUMN].unique())
        num_chunks_with_errors = len(final_df[final_df[SYSTEM_ERRORS_COLUMN].notna()])

        # Read from the results, so that batches from a resumed run are included
        drop_reasons = [
            d["reason"]
            for cell in final_df[SYSTEM_DROPPED_VALUES_COLUMN].dropna()
            for d in json.loads(cell)
        ]
        num_missing_required = drop_reasons.count("missing_required")

        log.info(
            "LLM processing completed: %d chunks (%d with errors) from %d records; "
            "post-filter dropped %d values and found %d required fields empty",
            num_chunks_processed,
            num_chunks_with_errors,
            num_records_processed,
            len(drop_reasons) - num_missing_required,
            num_missing_required,
        )

        return final_df

    def get_extraction_results(self) -> pd.DataFrame:
        """Get the results from the experiment manager.

        Returns:
            The same DataFrame that extraction returned: one row per processed
            chunk, with the original metadata columns and DELM's columns.
        """
        log.debug("Retrieving extraction results DataFrame from experiment manager")
        results_df = self.experiment_manager.get_results()
        log.debug("Retrieved results: %d rows", len(results_df))
        return results_df

    def get_cost_summary(self) -> dict[str, Any]:
        """Get the cost summary from the cost tracker.

        Returns:
            A dictionary containing the cost summary.

        Raises:
            ValueError: If cost tracking is not enabled in the configuration.
        """
        if self.cost_tracker is None:
            log.error("Cost tracking not enabled in configuration")
            raise ValueError(
                "Cost tracking is not enabled in the configuration. Please set `track_cost` to `True` in the configuration."
            )

        log.debug("Retrieving cost summary")
        if not self.config.llm_extraction_cfg.track_cost:
            log.error("Cost tracking not enabled in configuration")
            raise ValueError(
                "Cost tracking is not enabled in the configuration. Please set `track_cost` to `True` in the configuration."
            )

        cost_summary = self.cost_tracker.get_cost_summary_dict()
        log.debug("Cost summary retrieved: %s", cost_summary)
        return cost_summary

    def preview_prompt(
        self,
        text: Optional[str] = None,
    ) -> str:
        """Preview the compiled prompt for the extraction schema.

        Returns:
            A string containing the compiled prompt. When the schema has
            independent variables, the prompt of every request, each under a
            ``=== Request i of n ===`` header.
        """
        target_column_name = self.config.data_preprocessing_cfg.target_column
        if text is None:
            text = f"<{target_column_name}>"
        llm_cfg = self.config.llm_extraction_cfg
        few_shot_selector = FewShotExampleSelector.from_optional(
            examples=llm_cfg.few_shot_examples,
            num_examples=llm_cfg.few_shot_num_examples,
            truncate_length=llm_cfg.few_shot_truncate_length,
            random_sample=llm_cfg.few_shot_random_sample,
        )
        requests = build_requests(
            self.config.schema.schema,
            text,
            llm_cfg.prompt_template,
            few_shot_selector,
        )
        if len(requests) == 1:
            return requests[0][0]
        return "\n\n".join(
            f"=== Request {i} of {len(requests)} ===\n{prompt}"
            for i, (prompt, _) in enumerate(requests, start=1)
        )

    ## ------------------------------ Private API ------------------------------- ##

    def _batch_manager(self) -> OpenAIBatchManager:
        if not self.use_disk_storage:
            raise BatchJobError(
                "Batch jobs can take 24 hours and require use_disk_storage=True."
            )
        return OpenAIBatchManager(
            self.extraction_manager, self.experiment_manager.cache_dir
        )

    def _require_no_batch_job(self) -> None:
        # Synchronous extraction here would pay twice and overwrite the data
        # that the batch results are merged back onto.
        if self.use_disk_storage and self._batch_manager().has_job():
            raise BatchJobError(
                "This experiment has a Batch API job; use retrieve_batch_results(), "
                "or a new experiment_path."
            )

    def _initialize_components(self) -> None:
        """Initialize all components using composition."""
        log.debug("Initializing DELM components")

        # Initialize components
        log.debug("Initializing data processor")
        self.data_processor = DataProcessor(self.config.data_preprocessing_cfg)

        if self.use_disk_storage:
            log.debug("Initializing disk-based experiment manager")
            self.experiment_manager = DiskExperimentManager(
                experiment_path=Path(self.experiment_path),
                overwrite_experiment=self.overwrite_experiment,
                auto_checkpoint_and_resume_experiment=self.auto_checkpoint_and_resume_experiment,
            )
        else:
            log.debug("Initializing in-memory experiment manager")
            self.experiment_manager = InMemoryExperimentManager()

        # Initialize experiment with DELMConfig object
        log.debug("Initializing experiment")
        self.experiment_manager.initialize_experiment(self.config)  # type: ignore

        # Initialize cost tracker (may be loaded from state if resuming)
        log.debug("Initializing cost tracker")
        if self.config.llm_extraction_cfg.track_cost:
            self.cost_tracker = CostTracker(
                provider=self.config.llm_extraction_cfg.provider,
                model=self.config.llm_extraction_cfg.model,
                max_budget=self.config.llm_extraction_cfg.max_budget,
                model_input_cost_per_1M_tokens=self.config.llm_extraction_cfg.model_input_cost_per_1M_tokens,
                model_output_cost_per_1M_tokens=self.config.llm_extraction_cfg.model_output_cost_per_1M_tokens,
            )
        else:
            self.cost_tracker = None

        # Restore only the token counts: budget and prices may change between runs
        if self.cost_tracker is not None and self.auto_checkpoint_and_resume_experiment:
            log.debug("Checking for existing state to resume")
            loaded_cost_tracker = self.experiment_manager.load_state()
            if loaded_cost_tracker is not None:
                for name in (
                    "input_tokens",
                    "output_tokens",
                    "batch_input_tokens",
                    "batch_output_tokens",
                ):
                    setattr(self.cost_tracker, name, getattr(loaded_cost_tracker, name))
                log.debug("Resumed token counts from saved state")
            else:
                log.debug("No saved state found, using fresh cost tracker")

        log.debug("Initializing semantic cache")
        self.semantic_cache = SemanticCacheFactory.from_config(
            self.config.semantic_cache_cfg
        )

        if (
            self.config.llm_extraction_cfg.rate_limit_tokens
            or self.config.llm_extraction_cfg.rate_limit_requests
        ):
            self.rate_limiter = BucketRateLimiter(
                rate_limit_tokens=self.config.llm_extraction_cfg.rate_limit_tokens,
                rate_limit_requests=self.config.llm_extraction_cfg.rate_limit_requests,
                period_seconds=self.config.llm_extraction_cfg.rate_limit_period_seconds,
            )
        else:
            self.rate_limiter = NoOpRateLimiter()

        log.debug("Initializing extraction manager")
        self.extraction_manager = ExtractionManager(
            self.config.llm_extraction_cfg,
            extraction_schema=self.config.schema.schema,
            cost_tracker=self.cost_tracker,
            semantic_cache=self.semantic_cache,
            rate_limiter=self.rate_limiter,
        )

        log.debug("All components initialized successfully")
