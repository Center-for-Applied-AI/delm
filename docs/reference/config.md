# DELMConfig

Configuration objects for DELM pipelines.

## DELMConfig

Main configuration object containing all settings.

```python
from delm import DELMConfig

config = DELMConfig(
    schema=schema,
    provider="openai",
    model="gpt-4o-mini",
    # ... any other DELM constructor argument
)
```

**Parameters:** Same as [`DELM` constructor](delm.md#constructor-parameters)

### Methods

#### from_yaml()

Load configuration from YAML file.

```python
config = DELMConfig.from_yaml("config.yaml")
```

---

#### to_dict()

Convert to dictionary.

```python
config_dict = config.to_dict()
```

To save a config to a file, write this dictionary as YAML. `from_yaml()` reads it back:

```python
import yaml

with open("config.yaml", "w") as f:
    yaml.safe_dump(config.to_dict(), f, sort_keys=False)
```

---

#### validate()

Validate configuration (called automatically on construction).

```python
config.validate()  # Raises ValueError if invalid
```

## Sub-Configurations

### LLMExtractionConfig

LLM and extraction settings.

**Attributes:**
- `provider`, `model`, `temperature`
- `batch_size`, `max_workers`, `max_retries`, `base_delay`
- `rate_limit_tokens`, `rate_limit_requests`, `rate_limit_period_seconds`
- `max_completion_tokens`
- `track_cost`, `max_budget`
- `model_input_cost_per_1M_tokens`, `model_output_cost_per_1M_tokens`
- `prompt_template`, `system_prompt`
- `api_kwargs`
- `few_shot_examples`, `few_shot_num_examples`, `few_shot_truncate_length`, `few_shot_random_sample`

---

### DataPreprocessingConfig

Data loading and preprocessing settings.

**Attributes:**
- `target_column`, `drop_target_column`
- `splitting_strategy`, `relevance_scorer`, `score_filter`

---

### SemanticCacheConfig

Caching settings.

**Attributes:**
- `backend` (`"sqlite"`, `"lmdb"`, `"filesystem"`, or `None`)
- `path`, `max_size_mb`, `synchronous`

## Example

```python
import yaml
from delm import DELM, DELMConfig

# Create and save config
delm = DELM(schema=schema, model="gpt-4o-mini")
with open("experiment_config.yaml", "w") as f:
    yaml.safe_dump(delm.config.to_dict(), f, sort_keys=False)

# Load and reuse config
config = DELMConfig.from_yaml("experiment_config.yaml")
delm2 = DELM.from_config(config)
```
