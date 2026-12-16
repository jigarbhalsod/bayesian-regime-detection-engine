# Development Guide

This guide covers the repository's current Python setup and checks. The active application currently provides configuration schemas and YAML loading; the tests do not validate financial models or market predictions.

## 1. Prerequisites

- **Python 3.11 or newer.** The project declares `requires-python = ">=3.11"` in [`pyproject.toml`](../pyproject.toml).
- **uv** for managing the project environment and running tools. Install instructions are in the [official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).
- **Git** to clone the repository and work with branches and commits.
- **Docker Desktop or another Docker Engine** is optional for local development. It is needed only to build the environment image.

In Windows CMD, confirm Python, uv, and Git are available:

```cmd
py -3.11 --version
uv --version
git --version
```

## 2. Initial setup

Clone the repository and enter its directory:

```cmd
git clone https://github.com/jigarbhalsod/bayesian-regime-detection-engine.git
cd /d bayesian-regime-detection-engine
```

Install all dependency groups from the committed lockfile:

```cmd
uv sync --locked --all-groups
```

uv creates a project-local `.venv` and installs the locked runtime and development dependencies. The project sets `package = false`, so this command does not install the project itself as a wheel. Commands below use `uv run`, which runs tools in the managed environment. Pytest is configured to add `src` to its import path.

## 3. Developer commands

Run the cross-platform task runner from the repository root:

```cmd
uv run python scripts/dev.py lint
uv run python scripts/dev.py format
uv run python scripts/dev.py typecheck
uv run python scripts/dev.py test
uv run python scripts/dev.py check
```

`lint` runs Ruff checks. `format` applies Ruff formatting and may modify files. `typecheck` runs mypy on `src/regime_engine`. `test` runs pytest with coverage and missing-line reporting. `check` runs lint, formatting check, type checking, and tests in sequence; it stops on the first failure.

## 4. Direct commands

The corresponding direct commands are:

```cmd
uv run ruff check .
uv run ruff format .
uv run ruff format --check .
uv run mypy src/regime_engine
uv run pytest --cov=regime_engine --cov-report=term-missing
```

Use `ruff format .` to apply formatting and `ruff format --check .` to check without changing files. The `check` task uses the latter. The pytest command matches the task runner and CI coverage command.

## 5. Testing

Tests are organized by scope:

- `tests/unit/` covers configuration schema validation and YAML loader behavior.
- `tests/integration/` loads and validates the four checked-in configuration files.
- `tests/conftest.py` provides shared fixtures.

Run all tests, with coverage, using:

```cmd
uv run pytest --cov=regime_engine --cov-report=term-missing
```

The tests currently verify configuration behavior only. They do not test data ingestion, financial feature calculations, an HMM, Bayesian inference, forecasting, or backtesting.

## 6. Code quality

- **Ruff** checks the configured `E`, `F`, `I`, `UP`, `B`, and `SIM` rule families, targets Python 3.11, and uses a 100-character line length. Formatting uses double quotes and spaces. Archive and audit directories are excluded.
- **mypy** runs in strict mode against `src/regime_engine`; missing third-party stubs are ignored so they do not block the project.
- **pre-commit** is configured for trailing whitespace, end-of-file newlines, YAML validation, Ruff linting with `--fix`, and Ruff formatting. Its configured hook versions are pinned. Run all configured hooks across tracked files with:

```cmd
uv run pre-commit run --all-files
```

The hooks can modify files when they fix whitespace, lint, or formatting issues. Review the resulting diff before committing. Archive and audit paths are excluded by the pre-commit configuration.

## 7. Git workflow

Use Git to create a topic branch, inspect changes, and commit work when ready. For example:

```cmd
git switch -c feature/short-description
rem Make changes, then review them:
git status --short
git diff --check
git diff
rem Commit the reviewed changes:
git add path\to\changed-file
git commit -m "Describe the change"
```

These are general Git examples, not repository-specific team rules. Follow any workflow agreed by your collaborators. No commit or branch policy is defined in the inspected tooling files.

## 8. Continuous integration

The workflow in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) is configured to run on pushes to branches and pull requests. It uses Ubuntu, sets up Python 3.11 and uv 0.13.16, installs dependencies with `uv sync --locked --all-groups`, then runs Ruff, mypy, and pytest with coverage. A failing step fails the job.

This describes the checked-in CI configuration. It does not establish that a remote GitHub Actions run has completed successfully.

## 9. Troubleshooting

- **`uv` is not recognized in CMD:** Complete the uv installation steps, open a new CMD window so PATH is refreshed, then run `uv --version` again.
- **Python 3.11 is not found:** Install Python 3.11 and confirm the Windows Python launcher sees it with `py -0p` or `py -3.11 --version`. uv can also manage Python installations; see the [uv Python guide](https://docs.astral.sh/uv/guides/install-python/).
- **Dependencies differ from the lockfile:** From the repository root, run `uv sync --locked --all-groups`. If the lockfile is stale, `--locked` intentionally fails instead of silently changing it; do not remove the flag when reproducing CI.
- **A command is run outside the repository:** `scripts/dev.py` and the relative paths in these commands expect the project root as the working directory. In CMD, use `cd /d path\to\bayesian-regime-detection-engine` to change both drive and directory.
- **Tests cannot import `regime_engine`:** Ensure dependencies were synced and run pytest through `uv run` from the repository root. Pytest's `pythonpath = ["src"]` setting supports the source layout.
- **Docker cannot connect to the daemon:** Start Docker Desktop or the configured Docker Engine, then retry. To build the environment image from the repository root, run `docker build -t bayesian-regime-detection-engine:dev .`. For build and image usage details, see the [Docker guide](docker.md). The image has no application entry point, so a successful build does not start a service.
- **A test fails:** Read the first failure and traceback, then rerun the affected test file with `uv run pytest tests\unit\test_config_loader.py` or `uv run pytest tests\unit\test_config_schemas.py`. Current tests cover configuration behavior, not market data or model results.
