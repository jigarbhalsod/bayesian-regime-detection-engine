# Docker Guide

This repository's Docker image provides a Python dependency environment for the current src-layout package. It is not a deployed application: the image has no command, API server, or service entry point. For local setup and developer commands, see the [Development guide](development.md).

## 1. Prerequisites

- Docker Desktop on Windows, or another Docker Engine compatible with the commands below.
- Docker must be running and available in CMD.
- A network connection during the first build to retrieve the pinned base images and locked Python packages.
- Run build commands from the repository root so Docker can access the Dockerfile, pyproject.toml, uv.lock, and src directory.

Check Docker availability in Windows CMD:

~~~cmd
docker --version
docker info
~~~

## 2. Build the image

From the repository root:

~~~cmd
docker build -t bayesian-regime-detection-engine:dev .
~~~

The final dot is the build context. The image name is bayesian-regime-detection-engine:dev.

## 3. What the Dockerfile does

The [Dockerfile](../Dockerfile) uses a two-stage build:

1. **Builder stage:** starts from Python 3.11 slim, pinned by image digest. It copies uv 0.13.16 from its pinned image digest, sets the virtual environment to /opt/venv, then copies pyproject.toml and uv.lock.
2. **Locked dependency installation:** runs uv sync --locked --no-dev --no-install-project. The lockfile must match project metadata; dependency resolution is not allowed to update it. Development dependencies are excluded.
3. **Runtime stage:** starts again from the same digest-pinned Python 3.11 slim image. It copies the prepared /opt/venv and src/ into /app/src/.
4. **Import path and runtime environment:** sets PATH to use /opt/venv, sets PYTHONPATH=/app/src for the src layout, disables bytecode writes, and enables unbuffered Python output.
5. **Non-root execution:** creates a system app user and group, copies source with app ownership, and switches to USER app.

The project sets package=false in [pyproject.toml](../pyproject.toml), and the Docker sync command also specifies --no-install-project. Therefore, the project is not installed as a wheel in the image. PYTHONPATH=/app/src makes imports work from the copied source tree.

The [.dockerignore](../.dockerignore) excludes development and generated files, including .git, local environments, caches, tests, configs, data, docs, artifacts, and reports. Project YAML configuration files are not copied into the image by this build context setup.

## 4. Inspect the built image

List the image:

~~~cmd
docker image ls bayesian-regime-detection-engine
~~~

Inspect its configuration, including environment and user:

~~~cmd
docker image inspect bayesian-regime-detection-engine:dev
~~~

View its layer history:

~~~cmd
docker history --no-trunc bayesian-regime-detection-engine:dev
~~~

## 5. Run a temporary Python command

The image defines no application command. Pass a Python command explicitly:

~~~cmd
docker run --rm bayesian-regime-detection-engine:dev python --version
~~~

A one-off interpreter command also works:

~~~cmd
docker run --rm bayesian-regime-detection-engine:dev python -c "print('Python environment is ready')"
~~~

The container is removed after the command exits because of --rm.

## 6. Import regime_engine in the image

The runtime image copies src/ to /app/src and sets PYTHONPATH accordingly. Verify an import with:

~~~cmd
docker run --rm bayesian-regime-detection-engine:dev python -c "import regime_engine; print(regime_engine.__file__)"
~~~

This verifies importability only. The current package implements configuration schemas and YAML loading; it does not implement data ingestion, an HMM, Bayesian inference, forecasting, or a running service.

## 7. Why there is no application entry point

The Dockerfile ends after selecting the non-root app user. It defines no CMD or ENTRYPOINT, and the active package has no application runner. Docker therefore does not start a service automatically. Supply an explicit command such as python --version or python -c "...", as shown above. Do not expect a web server, API, or financial analysis process to start.

## 8. Troubleshooting

- **Cannot connect to the Docker daemon:** Start Docker Desktop or the configured Docker Engine, wait for it to become ready, then retry docker info.
- **Docker command is not recognized:** Install Docker Desktop or the Docker CLI and open a new CMD window after PATH changes.
- **Build cannot pull an image or package:** Check network access to the configured container registry and Python package index, then retry the build.
- **Build reports a lockfile mismatch:** The build uses uv sync --locked. Reconcile pyproject.toml and uv.lock in the development workflow; do not remove --locked to hide the mismatch.
- **Build cannot find Dockerfile or src/:** Change to the repository root and build with the repository as context: docker build -t bayesian-regime-detection-engine:dev .
- **Import fails:** Confirm the image was built from this Dockerfile and use the tagged image above. The Dockerfile sets PYTHONPATH=/app/src, and the package source must be copied under src/regime_engine.
- **A config file is missing in the container:** The `configs/` directory is excluded by `.dockerignore`, so it is unavailable to the Docker build context and is not included in the image.

## 9. Security and reproducibility

- The Python base image and uv image are pinned by digest, and uv's version is specified in the image reference.
- uv sync --locked installs the dependency versions represented in uv.lock and fails rather than changing the lock during the build.
- The runtime runs as the unprivileged app user.
- The build excludes local .env files and development/test content through .dockerignore. Do not pass secrets as build arguments or bake them into image layers.
- Dependency and base-image digest pinning improves repeatability, but does not eliminate the need to review and intentionally update dependencies and image digests for security fixes.
- The build still depends on retrieving the pinned image and package artifacts. Rebuilds use the same declared inputs, subject to those artifacts remaining available.
