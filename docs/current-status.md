# Current Project Status

## Project overview

The long-term objective is to develop a research engine for detecting Indian equity market regimes and producing probabilistic research outputs, potentially including forecasting. The current repository is at the foundation stage: it establishes configuration management and developer tooling, but does not yet implement a market analysis pipeline or generate model outputs.

## Implemented capabilities

The following capabilities are present in the active source tree:

- **Typed configuration schemas:** Pydantic models validate data, feature, model, and evaluation settings. Schemas reject unknown fields and enforce defined type and range constraints in [`schemas.py`](../src/regime_engine/config/schemas.py).
- **YAML configuration loading:** [`load_config`](../src/regime_engine/config/loader.py) safely parses YAML and validates it against a supplied schema. It raises distinct errors for missing files, malformed YAML or root structure, and schema validation failures.
- **Project configuration files:** [`data.yaml`](../configs/data.yaml), [`features.yaml`](../configs/features.yaml), [`model.yaml`](../configs/model.yaml), and [`evaluation.yaml`](../configs/evaluation.yaml) contain the initial configuration values.
- **Tests:** Unit tests cover configuration loading and schema validation; an integration test loads all four checked-in configuration files. See [`tests/unit`](../tests/unit) and [`tests/integration`](../tests/integration).
- **Development checks:** The project configures Ruff, mypy, and pytest in [`pyproject.toml`](../pyproject.toml). The cross-platform [`scripts/dev.py`](../scripts/dev.py) runner provides lint, format, typecheck, test, and combined check tasks.
- **Docker environment image:** The [`Dockerfile`](../Dockerfile) builds a Python 3.11 image with locked runtime dependencies and the source layout on `PYTHONPATH`. It does not define an application command.
- **GitHub Actions CI configuration:** [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) is configured to install locked dependencies and run Ruff, mypy, and pytest with coverage on pushes and pull requests. This describes the workflow configuration; it does not assert that a remote GitHub Actions run has passed.

## Not yet implemented

The active application does not currently implement:

- Market data ingestion.
- Data cleaning or preprocessing.
- Feature engineering or financial feature calculations.
- An HMM model, despite the HMM-related configuration fields.
- Bayesian inference.
- Regime classification.
- Directional forecasting.
- Walk-forward validation or backtesting.
- Model calibration or uncertainty estimation.
- An API or frontend.

These are future development areas, not current capabilities.

## Current architecture

The active Python package uses a `src/` layout under [`src/regime_engine`](../src/regime_engine). Its implemented application behavior is concentrated in `config/`:

1. [`schemas.py`](../src/regime_engine/config/schemas.py) defines `DataConfig`, `FeatureConfig`, `ModelConfig`, and `EvaluationConfig`.
2. [`loader.py`](../src/regime_engine/config/loader.py) reads YAML with `yaml.safe_load` and validates the resulting mapping through the requested Pydantic model.
3. The four files under [`configs/`](../configs) provide data, feature, model, and evaluation values.
4. Unit and integration tests under [`tests/`](../tests) verify this configuration behavior.

The `data`, `features`, `models`, `evaluation`, and `utils` package directories currently contain only package initialization files. Their presence establishes directory structure, not implemented processing or modeling functionality. Developer tooling is configured separately through `pyproject.toml`, `scripts/dev.py`, Docker, and GitHub Actions. See [Architecture](architecture.md) for the current package flow and the separately labeled target design.

## Verification status

The following results were reported from **Stage 3 local verification**; they are historical results from that verification and were not rerun while preparing this document:

- 17 tests passed.
- 99% test coverage.
- Ruff checks passed.
- mypy passed for 9 source files.
- Docker build and package import passed.

The GitHub Actions workflow is configured, but no remote run result is verified here.

## Important limitations

- HMM settings in `ModelConfig` do not mean an HMM implementation exists.
- The `yahoo_finance` provider setting in `DataConfig` does not mean market data is fetched.
- `walk_forward` settings in `EvaluationConfig` do not mean validation or backtesting is implemented.
- The Docker image provides an environment for the source tree; it is not a running application and has no application entry point.
- The repository currently generates no financial predictions, regime classifications, or investment recommendations.

## Historical project material

[`docs/archive/`](archive/README.md) preserves the v0-legacy implementation and documentation as read-only historical reference material. Its README states that the archive is excluded from linting, type checking, and tests. Claims in archived documents describe legacy work, design intent, or historical results; they must not be treated as evidence of current capabilities without independent verification against the active source and tests.
