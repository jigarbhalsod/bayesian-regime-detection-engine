# Bayesian Regime Detection Engine

A Python foundation for research into Indian equity market regimes. The active repository currently provides validated configuration loading and development tooling; it does not yet produce market or model outputs.

## Objective and research motivation

The long-term objective is to build a research engine for studying changing regimes in Indian equity markets and, if supported by research, producing probabilistic regime outputs. Directional forecasting is optional and must be evaluated as a separate task.

Markets can behave differently across periods, so regime analysis may help organize research about changing conditions. This is a research motivation, not a claim that the current code detects regimes or predicts markets. The project is at its foundation stage.

## Current implementation status

The active application currently implements Pydantic configuration schemas and safe YAML loading. The checked-in data, feature, model, and evaluation configurations are covered by unit and integration tests.

Developer infrastructure includes Ruff, mypy, pytest, a cross-platform task runner, a Docker dependency environment image, and a configured GitHub Actions workflow. The workflow's presence does not imply a successful remote run.

See [Current Status](docs/current-status.md) for the implementation inventory and limitations.

## Implemented today

- Strict Pydantic schemas for data, feature, model, and evaluation settings.
- YAML loading with safe parsing, root mapping checks, and schema validation.
- Four checked-in configuration files under configs/.
- Unit tests for schema and loader behavior, plus an integration test for the project configuration files.
- Developer commands for linting, formatting, type checking, and tests.
- A Docker image that contains the locked runtime dependencies and source package, but does not start an application.

## Not implemented yet

The active package does not implement:

- Market data ingestion, cleaning, or preprocessing.
- Financial feature calculations.
- An HMM or other regime detection model.
- Bayesian inference or uncertainty estimation.
- Regime classification or directional forecasting.
- Walk-forward validation, backtesting, or model calibration.
- An API, frontend, production deployment, or live monitoring.

Configuration fields such as model_type: hmm, data_provider: yahoo_finance, and validation_method: walk_forward describe settings only. They do not implement those systems.

## Current architecture

The package uses a src layout. Its active application flow is configuration loading and validation:

~~~mermaid
flowchart TD
    A["configs/*.yaml"] --> B["load_config(path, schema)"]
    B --> C["PyYAML safe_load"]
    C --> D["Root mapping check"]
    D --> E["Pydantic schema validation"]
    E --> F["Typed configuration object"]
    U["Unit tests"] -. "check loader and schemas" .-> B
    I["Integration test"] -. "loads all four project configs" .-> B
~~~

The config package contains the implemented schemas and loader. The data, features, models, evaluation, and utils directories are package placeholders. The diagram shows only implemented components.

## Technology stack

### Used in active code and workflow

- **Application code:** Python 3.11+, Pydantic v2, and PyYAML. The configuration implementation imports Pydantic and PyYAML.
- **Tests:** pytest for configuration unit and integration tests.
- **Development checks:** Ruff and mypy are configured for linting, formatting, and type checking.
- **Environment and CI:** uv manages the locked environment and runs tools; Docker builds a dependency environment image; GitHub Actions is configured for CI checks.

### Declared runtime dependencies

pyproject.toml declares NumPy, Pandas, PyArrow, SciPy, scikit-learn, statsmodels, hmmlearn, yfinance, Pydantic, and PyYAML. Pydantic and PyYAML are used by the active configuration implementation. The other listed runtime packages are declared dependencies, not evidence that their associated data, modeling, or analysis features exist.

The development dependency group includes pytest, pytest-cov, Ruff, mypy, pre-commit, pandas-stubs, and types-PyYAML. Dependencies are locked in uv.lock.

## Repository structure

~~~text
.
├── .github/workflows/ci.yml       # Configured lint, type-check, and test workflow
├── configs/                       # Data, feature, model, and evaluation YAML
├── docs/                          # Current guides and archived v0-legacy reference
│   ├── architecture.md
│   ├── configuration.md
│   ├── current-status.md
│   ├── development.md
│   ├── docker.md
│   ├── roadmap.md
│   └── archive/                   # Read-only historical material
├── scripts/dev.py                 # Cross-platform development task runner
├── src/regime_engine/
│   ├── config/                    # Implemented schemas and YAML loader
│   ├── data/                      # Package placeholder
│   ├── evaluation/                # Package placeholder
│   ├── features/                  # Package placeholder
│   ├── models/                    # Package placeholder
│   └── utils/                     # Package placeholder
├── tests/
│   ├── integration/               # Project configuration loading test
│   └── unit/                      # Schema and loader tests
├── Dockerfile                     # Python dependency environment image
├── pyproject.toml                 # Project and tool configuration
└── uv.lock                        # Locked dependency resolution
~~~

The archived implementation and documents are historical reference only. Their capabilities are not part of the active application.

## Prerequisites and local setup

Install Python 3.11 or newer, Git, and [uv](https://docs.astral.sh/uv/getting-started/installation/). Docker Desktop or another Docker Engine is optional for local development.

In Windows CMD:

~~~cmd
git clone https://github.com/jigarbhalsod/bayesian-regime-detection-engine.git
cd /d bayesian-regime-detection-engine
uv sync --locked --all-groups
~~~

uv creates a project-local .venv and installs dependencies from the lockfile. The project sets package=false, so uv does not install the project itself as a package. Pytest is configured with pythonpath=src for the src layout.

## Developer commands

Run the cross-platform task runner from the repository root:

~~~cmd
uv run python scripts/dev.py lint
uv run python scripts/dev.py format
uv run python scripts/dev.py typecheck
uv run python scripts/dev.py test
uv run python scripts/dev.py check
~~~

The format task applies Ruff formatting and can modify files. The check task runs lint, a formatting check, mypy, and pytest in sequence.

Direct equivalents:

~~~cmd
uv run ruff check .
uv run ruff format .
uv run ruff format --check .
uv run mypy src/regime_engine
uv run pytest --cov=regime_engine --cov-report=term-missing
~~~

To run the configured pre-commit hooks across tracked files:

~~~cmd
uv run pre-commit run --all-files
~~~

The current tests validate configuration behavior. They do not validate financial data, features, models, forecasts, or backtests.

## Configuration

The four YAML files are configs/data.yaml, configs/features.yaml, configs/model.yaml, and configs/evaluation.yaml. They are validated by their corresponding Pydantic schemas.

See the [Configuration Guide](docs/configuration.md) for fields, defaults, validation rules, errors, and loader examples. HMM and walk-forward settings are configuration only.

## Docker

Build the dependency environment image from the repository root:

~~~cmd
docker build -t bayesian-regime-detection-engine:dev .
~~~

For image details, inspection and run commands, and troubleshooting, see the [Docker Guide](docs/docker.md). The image has no application entry point; run an explicit Python command to inspect or import the package.

## Roadmap

See the [Roadmap](docs/roadmap.md) for proposed stages, prerequisites, completion criteria, and current status. Planned stages are not implemented capabilities.

## Documentation

- [Current status](docs/current-status.md) — implemented functionality and limitations.
- [Development guide](docs/development.md) — setup, developer tasks, tests, and CI.
- [Configuration guide](docs/configuration.md) — schemas, YAML, validation, and loader API.
- [Architecture](docs/architecture.md) — current configuration flow and proposed target design.
- [Docker guide](docs/docker.md) — image build and usage.
- [Roadmap](docs/roadmap.md) — research and engineering stages.

## Limitations and disclaimer

This repository is a research foundation, not a production trading system. It currently generates no market predictions, regime classifications, or investment recommendations. No financial results or predictive performance are claimed.

Any future model output would require independent statistical and financial validation. Nothing in this repository is investment advice or a recommendation to buy or sell any security.
