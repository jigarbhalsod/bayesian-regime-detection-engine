# Architecture

## 1. Current implementation architecture

The active application is a small Python package using a src layout. Configuration is the only implemented application flow: checked-in YAML is parsed by a generic loader, checked against a selected Pydantic schema, and returned as a typed configuration object. Unit and integration tests exercise this behavior. For the concise implementation inventory, see [Current Status](current-status.md).

~~~mermaid
flowchart TD
    subgraph Current["Current implementation"]
        A["configs/*.yaml"] --> B["load_config(path, model_type)"]
        B --> C["yaml.safe_load"]
        C --> D["YAML root mapping check"]
        D --> E["Pydantic model_validate"]
        E --> F["Typed configuration object"]
        F --> G["Test assertions"]
        U["Unit tests"] -. "exercise loader and schemas" .-> B
        I["Integration test"] -. "loads all four project configs" .-> B
    end
~~~

### Package layout and responsibilities

The package root is [src/regime_engine/](../src/regime_engine/). The src layout keeps importable application code separate from repository-level configuration, scripts, and tests.

- **config/** contains the implemented configuration layer. [schemas.py](../src/regime_engine/config/schemas.py) defines DataConfig, FeatureConfig, ModelConfig, and EvaluationConfig. [loader.py](../src/regime_engine/config/loader.py) loads YAML safely, checks the root shape, validates values against the requested schema, and returns the typed model. [config/__init__.py](../src/regime_engine/config/__init__.py) re-exports the loader, exceptions, and schema classes.
- **data/**, **features/**, **models/**, **evaluation/**, and **utils/** currently contain only package initialization docstrings. Their directory names establish intended package organization; they do not yet provide ingestion, feature calculation, model, evaluation, or utility behavior.
- **configs/** contains [data.yaml](../configs/data.yaml), [features.yaml](../configs/features.yaml), [model.yaml](../configs/model.yaml), and [evaluation.yaml](../configs/evaluation.yaml). The integration test pairs each file with its corresponding schema.

### Configuration layer

The loader accepts a path and a Pydantic model class. It opens the YAML as UTF-8 and parses it with yaml.safe_load. It requires a mapping at the document root, then calls the schema's model_validate method. It returns a typed model or raises one of its explicit file, format, or validation exceptions.

The schemas reject unknown fields and use strict validation, with a specific path annotation allowing YAML path strings to become Path values. DataConfig checks end-date ordering; FeatureConfig validates positive, unique window sizes. The model and evaluation schemas define settings only. Their HMM and walk-forward fields do not implement fitting or evaluation.

### Tests

- [tests/unit/test_config_loader.py](../tests/unit/test_config_loader.py) checks valid loading, malformed YAML, missing files, invalid field types, and a non-mapping YAML root.
- [tests/unit/test_config_schemas.py](../tests/unit/test_config_schemas.py) checks schema defaults, field ranges, invalid types, feature-window constraints, and date ordering.
- [tests/integration/test_config_integration.py](../tests/integration/test_config_integration.py) loads all four checked-in YAML files into the matching schemas.
- [tests/conftest.py](../tests/conftest.py) defines the shared project-root fixture.

These tests validate configuration behavior; they do not test market data processing, financial features, a regime model, forecasts, or investment outputs.

### Developer tooling

[pyproject.toml](../pyproject.toml) declares Python 3.11+, runtime and development dependencies, the src package discovery setting, Ruff, mypy, and pytest configuration. It also sets package=false, so uv does not install the project package itself by default.

[scripts/dev.py](../scripts/dev.py) exposes lint, format, typecheck, test, and check tasks through uv. The [Dockerfile](../Dockerfile) builds a Python environment image from locked dependencies, copies the source under /app/src, and sets PYTHONPATH. It has no application command or service entry point. GitHub Actions CI is configured separately in [ci.yml](../.github/workflows/ci.yml) to install locked dependencies and run Ruff, mypy, and pytest with coverage.

## 2. Proposed target architecture

The following is a **future design proposal**, not a description of implemented components. Each stage will need its own design, interfaces, tests, and validation before it can be considered part of the active system.

~~~mermaid
flowchart LR
    A["Market data ingestion"] --> B["Data validation and preprocessing"]
    B --> C["Feature engineering"]
    C --> D["Regime detection models"]
    D --> E["Probabilistic estimation"]
    E --> F["Directional forecasting"]
    F --> G["Walk-forward evaluation"]
    G --> H["Decision-support outputs"]
~~~

Proposed responsibilities:

1. **Market data ingestion** — acquire authorized market data, record source and timestamps, and preserve input provenance.
2. **Data validation and preprocessing** — check schema, ordering, duplicates, missing values, and data quality; apply documented transformations.
3. **Feature engineering** — compute explicitly defined features from validated input data, with documented windows and point-in-time availability.
4. **Regime detection models** — fit and apply selected regime models using controlled inputs and configuration.
5. **Probabilistic estimation** — produce and assess probabilities over candidate regimes, including uncertainty measures where supported by the chosen methods.
6. **Directional forecasting** — if adopted, estimate a clearly specified directional target and forecast horizon, distinct from regime identification.
7. **Walk-forward evaluation** — evaluate chronologically with training, test, and step windows to reduce temporal leakage; report suitable statistical and financial metrics.
8. **Decision-support outputs** — present validated outputs and limitations for human review. This stage would not itself constitute an investment recommendation.

The sequence is a proposal only. No stage above is implemented by the current package.

## 3. Design principles

### Current implementation decisions

- **Modular organization:** the src package separates configuration from future data, feature, model, and evaluation namespaces. Only configuration currently has functional modules.
- **Configuration-driven settings:** Pydantic schemas provide typed fields, defaults, and validation, while YAML files hold project values. Loading settings does not execute the behavior those settings describe.
- **Testability:** configuration loading and validation have unit tests and an integration test for all four checked-in files.
- **Reproducibility groundwork:** model and evaluation configurations include random-seed fields, and uv.lock supports repeatable dependency resolution. A seed field alone does not guarantee reproducible model results; there is no active model yet.

### Future design intentions

- **Separation of data, modeling, and evaluation:** future implementations should define clear inputs and outputs across those stages so each can be tested and changed independently.
- **Temporal validation:** walk-forward evaluation should respect chronology and avoid using information unavailable at each evaluation point. It is configured but not implemented.
- **Uncertainty-aware outputs:** probability and uncertainty reporting may be part of the intended system, but no probabilistic inference or uncertainty calculation currently exists.
- **Modularity:** future modules should expose stable, testable boundaries instead of coupling acquisition, transformation, modeling, and reporting in one workflow.
- **Testability:** future processing and model behavior should have deterministic fixtures and tests that do not depend on live market-data access.

## 4. Technology choices

The repository declares or configures the technologies below. A dependency being present does not mean its corresponding model or subsystem is implemented.

| Technology | Repository role or status |
|---|---|
| Python | Application language; Python 3.11 or newer is declared. |
| Pydantic | Used by the active configuration schemas for typed validation. |
| PyYAML | Used by the active loader through yaml.safe_load. |
| NumPy, Pandas, SciPy | Declared runtime dependencies; no active regime-engine processing code currently uses them. |
| scikit-learn, statsmodels | Declared runtime dependencies; no active model or statistical analysis subsystem currently uses them. |
| hmmlearn | Declared runtime dependency; an HMM configuration schema exists, but no HMM model implementation exists in active source. |
| pytest | Used for unit and integration tests. |
| Ruff | Configured for linting and formatting. |
| mypy | Configured for strict type checking of the application package. |
| uv | Manages the locked environment and runs project tools. |
| Docker | Dockerfile builds a dependency environment image; it does not launch an application. |
| GitHub Actions | CI workflow is configured to run lint, type checking, and tests. Its presence does not establish a successful remote run. |

The pyproject also declares yfinance, pyarrow, Pydantic, PyYAML and development tools. In particular, yfinance being declared does not mean an ingestion adapter exists, and hmmlearn being declared does not mean the project currently fits an HMM.

## 5. Current limitations

The active repository currently has no:

- Market data ingestion pipeline.
- Data cleaning or preprocessing pipeline.
- Feature engineering pipeline.
- Regime model implementation.
- Bayesian inference or probabilistic estimation implementation.
- Directional forecasting implementation.
- Walk-forward evaluation engine or backtest.
- API.
- Frontend.
- Production deployment or running application entry point.

The current functional scope is configuration loading and validation, associated tests, and developer tooling. The target architecture above describes possible future work, not current capability.
