# Configuration Reference

## 1. Configuration overview

The active configuration layer defines four Pydantic v2 schemas with **24 declared fields total**: 8 data fields, 5 feature fields, 6 model fields, and 5 evaluation fields. The checked-in YAML files validate against those schemas in the integration test. This layer validates settings; it does not perform data ingestion, feature calculation, HMM fitting, Bayesian inference, regime classification, forecasting, or backtesting.

Schema definitions: [schemas.py](../src/regime_engine/config/schemas.py). Loader: [loader.py](../src/regime_engine/config/loader.py).

## 2. Configuration directory structure

| File | Schema |
|---|---|
| [configs/data.yaml](../configs/data.yaml) | DataConfig |
| [configs/features.yaml](../configs/features.yaml) | FeatureConfig |
| [configs/model.yaml](../configs/model.yaml) | ModelConfig |
| [configs/evaluation.yaml](../configs/evaluation.yaml) | EvaluationConfig |

The integration test loads each file with its matching schema in [test_config_integration.py](../tests/integration/test_config_integration.py).

## 3. Data configuration

Schema: **DataConfig**.

| Field | Type | Required? Default | Constraints and validation |
|---|---|---|---|
| primary_symbol | str | No; "^NSEI" | At least one character; whitespace-only values are rejected. |
| data_provider | Literal["yahoo_finance"] | No; "yahoo_finance" | Only the listed literal is accepted. This is a setting, not an implemented data fetcher. |
| start_date | date | Yes; no default | Required. An unquoted ISO YAML date is parsed as a date. |
| end_date | date or None | No; None | If supplied, must be on or after start_date. |
| interval | str | No; "1d" | At least one character; whitespace-only values are rejected. |
| timezone | str | No; "Asia/Kolkata" | At least one character; whitespace-only values are rejected. |
| raw_data_path | Path | No; data/raw | YAML path strings are accepted and represented as Path. |
| processed_data_path | Path | No; data/processed | YAML path strings are accepted and represented as Path. |

Actual checked-in YAML:

~~~yaml
primary_symbol: "^NSEI"
data_provider: yahoo_finance
start_date: 2000-01-01
interval: 1d
timezone: Asia/Kolkata
raw_data_path: data/raw
processed_data_path: data/processed
~~~

These are relative path values. The schema and loader do not resolve them relative to the YAML file or create directories.

## 4. Feature configuration

Schema: **FeatureConfig**.

| Field | Type | Required? Default | Constraints and validation |
|---|---|---|---|
| return_windows | list[int] | No; [1, 5, 20] | Non-empty; values must be positive and unique. |
| volatility_windows | list[int] | No; [20, 60] | Non-empty; values must be positive and unique. |
| moving_average_windows | list[int] | No; [20, 50, 200] | Non-empty; values must be positive and unique. |
| missing_data_policy | Literal["drop", "forward_fill", "interpolate"] | No; "drop" | Only listed values accepted. This setting does not implement missing-data processing. |
| minimum_observations | int | No; 252 | Must be at least 1. |

Actual checked-in YAML:

~~~yaml
return_windows: [1, 5, 20]
volatility_windows: [20, 60]
moving_average_windows: [20, 50, 200]
missing_data_policy: drop
minimum_observations: 252
~~~

The window values are configuration only; these schemas do not calculate features.

## 5. Model configuration

Schema: **ModelConfig**.

| Field | Type | Required? Default | Constraints and validation |
|---|---|---|---|
| model_type | Literal["hmm"] | No; "hmm" | Only "hmm" is accepted. This does not provide an HMM implementation. |
| number_of_regimes | int | No; 5 | Must be at least 2. |
| covariance_type | Literal["spherical", "diag", "full", "tied"] | No; "diag" | Only listed values accepted. |
| random_seed | int | No; 42 | Must be non-negative. |
| maximum_iterations | int | No; 500 | Must be at least 1. |
| convergence_tolerance | float | No; 0.001 (1e-3) | Must be greater than zero. |

Actual checked-in YAML:

~~~yaml
model_type: hmm
number_of_regimes: 5
covariance_type: diag
random_seed: 42
maximum_iterations: 500
convergence_tolerance: 0.001
~~~

These are model settings only. The active package does not fit an HMM or perform Bayesian inference.

## 6. Evaluation configuration

Schema: **EvaluationConfig**.

| Field | Type | Required? Default | Constraints and validation |
|---|---|---|---|
| validation_method | Literal["walk_forward"] | No; "walk_forward" | Only "walk_forward" is accepted. This is configuration only; validation is not implemented. |
| training_window | int | No; 756 | Must be at least 2. |
| test_window | int | No; 63 | Must be at least 1. |
| step_size | int | No; 21 | Must be at least 1. |
| random_seed | int | No; 42 | Must be non-negative. |

Actual checked-in YAML:

~~~yaml
validation_method: walk_forward
training_window: 756
test_window: 63
step_size: 21
random_seed: 42
~~~

## 7. Pydantic validation behavior

All schemas inherit common settings from _StrictConfig:

- strict=True requires expected value types rather than silently coercing ordinary mismatches. The loader test verifies that quoted "5" is rejected for integer number_of_regimes.
- extra="forbid" rejects keys not declared by the schema.
- Field and model validators enforce the constraints above, including positive unique feature windows and data date ordering.

YamlPath is a deliberate exception: YAML path strings can be converted to Path. DataConfig checks end_date >= start_date when an end date is supplied. The other schemas define no additional cross-field rules.

Defaults apply when a field is omitted; invalid values do not silently fall back to defaults. See [test_config_schemas.py](../tests/unit/test_config_schemas.py) for defaults and representative invalid values.

## 8. YAML loading process

The supported API is:

~~~python
from regime_engine.config.loader import load_config
from regime_engine.config.schemas import DataConfig

config = load_config("configs/data.yaml", DataConfig)
~~~

load_config(path, model_type) converts the path to Path, opens it as UTF-8, parses with yaml.safe_load, requires a mapping at the YAML root, validates using model_type.model_validate(values), and returns the typed model.

Load the other checked-in configs with their matching schemas:

~~~python
from regime_engine.config.loader import load_config
from regime_engine.config.schemas import EvaluationConfig, FeatureConfig, ModelConfig

features = load_config("configs/features.yaml", FeatureConfig)
model = load_config("configs/model.yaml", ModelConfig)
evaluation = load_config("configs/evaluation.yaml", EvaluationConfig)
~~~

These file/schema pairs are exercised by the integration test.

## 9. Error handling

- **ConfigurationFileNotFoundError**, a FileNotFoundError subclass, is raised when the requested file is missing. Its message includes the path.
- **ConfigurationFormatError**, a ValueError subclass, is raised for YAML syntax errors and roots that are not mappings, such as a sequence or null.
- **ConfigurationValidationError**, a ValueError subclass, is raised when parsed mapping values fail Pydantic validation. The message identifies the path and includes Pydantic details.

The loader tests cover valid YAML, malformed syntax, missing files, invalid field types, and a non-mapping root in [test_config_loader.py](../tests/unit/test_config_loader.py). Original exceptions are retained as chained causes.

## 10. How to modify configuration safely

1. Edit the appropriate file under configs/ and use only declared field names and accepted values.
2. Keep YAML values in their expected types. For example, use integer number_of_regimes: 5, not a quoted string.
3. Keep start_date in data.yaml; use an unquoted YYYY-MM-DD date.
4. Keep data paths explicit. The loader stores them as paths but does not create or resolve them.
5. Run the configuration tests from the repository root:

   ~~~cmd
   uv run pytest tests\unit\test_config_schemas.py tests\unit\test_config_loader.py tests\integration\test_config_integration.py
   ~~~

6. To verify all checked-in project configs load, run:

   ~~~cmd
   uv run pytest tests\integration\test_config_integration.py
   ~~~

HMM and walk-forward settings do not mean model fitting or evaluation exists.

## 11. Examples using the actual supported loader API

Because the project sets package=false, the repository package is not installed by uv sync. From the repository root in Windows CMD, set PYTHONPATH for the current command window, then start Python:

~~~cmd
cd /d path\to\bayesian-regime-detection-engine
set "PYTHONPATH=src"
uv run python
~~~

Enter one of the Python examples below in the interpreter. The PYTHONPATH setting makes the src-layout package importable; pytest's pythonpath setting applies only to pytest and does not configure ordinary Python sessions.

Load a project file and access validated values as model attributes:

~~~python
from regime_engine.config.loader import load_config
from regime_engine.config.schemas import DataConfig

data_config = load_config("configs/data.yaml", DataConfig)
print(data_config.primary_symbol)
print(data_config.start_date)
print(data_config.raw_data_path)
~~~

The API also accepts a Path object:

~~~python
from pathlib import Path

from regime_engine.config.loader import load_config
from regime_engine.config.schemas import ModelConfig

model_config = load_config(Path("configs/model.yaml"), ModelConfig)
print(model_config.number_of_regimes)
~~~

These examples show parsing and validation only; they do not call a provider, train a model, or run evaluation.
