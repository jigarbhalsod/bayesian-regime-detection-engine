# Project Roadmap

This roadmap describes a staged path from the current foundation to a research engine for Indian equity market regime detection. It separates research decisions from engineering work and does not treat archived plans or legacy code as active capabilities.

Status reflects the active repository and documentation work at the time this page is written:

- **Completed** — the stage's completion criteria have been verified.
- **In progress** — work in the stage has begun; the status notes identify its scope.
- **Planned** — the stage's scope and intent are established, but implementation has not begun.
- **Not started** — work has not begun and is not yet sufficiently prioritized or specified for execution.

## Documentation

Use these pages for the current implementation and contributor guidance:

- [Current status](current-status.md)
- [Development guide](development.md)
- [Configuration reference](configuration.md)
- [Architecture](architecture.md)
- [Docker guide](docker.md)
- [Roadmap](roadmap.md)

## Stage 1: Foundation and developer infrastructure

**Status: Completed**

**Objective:** Establish a maintainable project skeleton, validated configuration boundary, and repeatable local development workflow.

**Research objective:** No model-selection decision is required for this foundation stage. Keep unresolved product and methodology choices explicit for later research.

**Major engineering deliverables:**

- src-layout Python package and configuration module.
- Pydantic schemas and YAML loader for data, feature, model, and evaluation settings.
- Checked-in YAML configuration files and unit/integration tests.
- Locked dependencies, Ruff, mypy, pytest, and developer task runner.
- Docker dependency environment image and GitHub Actions CI configuration.

**Dependencies or prerequisites:** None; this is the project prerequisite for subsequent stages.

**Completion criteria:** Configuration files load through typed schemas; the configuration behavior is covered by tests; development tools and Docker/CI definitions are present. These criteria do not imply a data or model pipeline exists.

## Stage 2: Market data ingestion and validation

**Status: Planned**

**Objective:** Establish a small, reproducible, point-in-time-aware market data input path suitable for research on Indian equities.

**Research objective:** Compare feasible data sources for required symbols, history, frequency, availability, terms of use, reliability, and cost. Prefer sources usable within a free-tier-first workflow when they meet the research need. Do not assume the current Yahoo Finance provider setting guarantees availability or suitability.

**Major engineering deliverables:**

- Documented source and dataset contract, including timestamps, timezone, frequency, symbol identity, and provenance.
- An ingestion adapter for a selected source, with explicit request limits and errors.
- Local raw-data persistence and a repeatable way to reuse cached or fixture data.
- Validation for schema, ordering, duplicate timestamps, expected coverage, and source-specific quality issues.
- Offline tests using fixtures; tests should not require live network access.

**Dependencies or prerequisites:** Stage 1; source selection and access/usage review.

**Completion criteria:** A documented input dataset can be acquired or replayed reproducibly, its source and time metadata are retained, and invalid or incomplete inputs produce clear failures or documented warnings.

## Stage 3: Data preprocessing and feature engineering

**Status: Planned**

**Objective:** Convert validated raw observations into a documented analysis dataset without using information unavailable at each observation time.

**Research objective:** Determine which transformations and candidate features have a defensible financial rationale and are available point in time. Define missing-data, adjustment, and observation-window policies before interpreting results.

**Major engineering deliverables:**

- Explicit preprocessing rules for ordering, duplicates, missing values, invalid values, and any selected price adjustments.
- Feature definitions specifying inputs, formulas, parameters/windows, timestamps, and rationale.
- A feature pipeline that consumes validated data and produces a typed or otherwise documented output contract.
- Unit tests for formulas, edge cases, missingness, and temporal availability.
- Feature documentation and lineage to input columns and source observations.

**Dependencies or prerequisites:** Stage 2 data contracts and validated fixtures; reviewed feature definitions.

**Completion criteria:** Each implemented feature can be reproduced from documented input data and parameters, has tests for relevant edge cases, and does not use future observations to calculate a past value.

## Stage 4: Baseline regime detection

**Status: Planned**

**Objective:** Build a transparent baseline for identifying market regimes, providing a reference point before adding more complex methods.

**Research objective:** Define what “regime” means for the research question, whether labels are observed or inferred, how states will be interpreted, and which baseline method is appropriate. Do not assume the HMM configuration setting commits the project to an HMM implementation.

**Major engineering deliverables:**

- A recorded baseline-method decision and its assumptions.
- A training and inference interface separated from ingestion and feature code.
- A documented convention for interpreting and labeling model states, if the chosen method produces unlabeled states.
- Reproducible fitted artifacts or procedures, with configuration and input provenance.
- Tests for fitting, inference, serialization if used, and state-output contracts.

**Dependencies or prerequisites:** Stages 2 and 3; documented regime research and baseline selection.

**Completion criteria:** The baseline can be fit and applied through a reproducible interface, its state interpretation and limitations are documented, and its outputs can be evaluated independently of directional forecasting.

## Stage 5: Probabilistic modelling and uncertainty estimation

**Status: Planned**

**Objective:** Determine whether and how to produce useful probabilities over regimes and characterize uncertainty in those outputs.

**Research objective:** Compare candidate probabilistic and uncertainty methods against the research problem, data volume, computational limits, and validation design. Bayesian methods may be evaluated, but no particular Bayesian model is selected by this roadmap.

**Major engineering deliverables:**

- A research comparison and recorded model-selection decision, including reasons for rejecting alternatives.
- A probability-output contract that identifies what each probability means and its conditioning information.
- An implementation of selected probabilistic estimation and uncertainty methods, kept independently testable.
- Appropriate method-specific diagnostics and calibration evaluation plans.
- Tests for probability invariants, uncertainty outputs, reproducibility, and failure behavior.

**Dependencies or prerequisites:** Stage 4 baseline interface; adequate data and feature definitions; research evidence and evaluation criteria.

**Completion criteria:** The selected method's assumptions, outputs, diagnostics, and limitations are documented; its probabilities and uncertainty are tested and evaluated without implying certainty beyond the evidence.

## Stage 6: Directional forecasting (optional, independently evaluated)

**Status: Planned**

**Objective:** If the research justifies it, evaluate a directional forecast as a separate task from regime identification.

**Research objective:** Decide whether a directional target adds useful information beyond a regime description. Specify the target definition, forecast horizon, information set, and decision context before implementation.

**Major engineering deliverables:**

- A written go/no-go decision for forecasting.
- If proceeding, a distinct forecast target and output contract.
- A forecasting baseline and candidate method selected through research.
- Tests preventing target leakage and separating forecast output from regime output.
- Independent evaluation and reporting, with clear limitations.

**Dependencies or prerequisites:** Stages 2 and 3; a defined forecast target and horizon; evaluation criteria and methodology designed before forecasting implementation. Forecast-specific evaluation is required only if this stage proceeds. The full evaluation framework can be implemented after the relevant baseline models exist. Regime outputs alone are not evidence that directional forecasting is useful.

**Completion criteria:** Either a documented decision not to proceed, or an independently evaluated forecasting component with a clear target, horizon, baseline comparison, and reproducible evidence. Forecasting results must not be used to claim regime-detection quality.

## Stage 7: Walk-forward evaluation and statistical validation

**Status: Planned**

**Objective:** Evaluate regime outputs chronologically and test whether results are stable and statistically defensible.

**Research objective:** Select metrics and robustness checks appropriate to the output type and research question. Separate regime classification or segmentation assessment from forecasting and any downstream financial evaluation.

**Major engineering deliverables:**

- Evaluation criteria and methodology designed before any Stage 6 forecasting implementation.
- A chronological walk-forward splitter using explicit training, test, and step windows.
- Leakage checks for feature construction, fitting, model selection, and probability calibration.
- Model-appropriate regime metrics, probability metrics where applicable, stability and subperiod analyses.
- Separate forecasting metrics only if Stage 6 proceeds.
- Reproducible reports describing data periods, assumptions, comparisons, and failure cases.

**Dependencies or prerequisites:** Design of evaluation criteria and methodology precedes any Stage 6 forecasting implementation. Implement the full walk-forward framework after the relevant baseline model or models exist, using validated data and features. Stage 5 informs probabilistic metrics; forecast-specific evaluation is required only if Stage 6 proceeds.

**Completion criteria:** Splits respect time ordering; evaluation decisions are documented; reported results are regenerable from identified data, configuration, code, and model artifacts; limitations and robustness findings are visible.

## Stage 8: API and decision-support layer

**Status: Planned**

**Objective:** Make validated research outputs accessible in a clear format for review, without confusing model output with an investment decision.

**Research objective:** Identify intended users, review workflows, and the minimum information needed to interpret outputs. Define whether an API is useful before choosing an interface.

**Major engineering deliverables:**

- Versioned output schema with timestamps, model/data/config provenance, and limitations.
- A minimal API or report interface only if justified by user needs.
- Presentation of regime outputs and their uncertainty where available.
- Clear separation of regime results, optional forecasts, and any human decision.
- Access-control and error-handling decisions appropriate to the chosen deployment context.

**Dependencies or prerequisites:** Stage 7 validation and stable model-output contracts; user workflow requirements.

**Completion criteria:** A reviewer can identify what the output means, when and from which inputs it was produced, its known limitations, and whether it is a regime result or an optional forecast. No unvalidated result is represented as a recommendation.

## Stage 9: Deployment, monitoring, and documentation

**Status: In progress — documentation only; deployment and monitoring have not started**

**Objective:** Maintain accurate project documentation now, then establish an operational approach only after the research pipeline is validated.

**Research objective:** Determine operational needs from intended use, data-source constraints, model behavior, and governance needs. Avoid selecting paid infrastructure before the workload and need are known.

**Major engineering deliverables:**

- Current documentation that matches active source, configuration, tests, and known limitations.
- Reproducible local execution and packaging instructions.
- If deployment is justified, a cost-aware deployment plan that starts with a free-tier or local option where feasible.
- Operational logging, data/model lineage, failure handling, and monitoring appropriate to the actual system.
- Security and secrets handling; deployment and monitoring tests where applicable.

**Dependencies or prerequisites:** Documentation can proceed alongside implementation. Deployment and production monitoring depend on validated outputs, stable interfaces, operational requirements, and a reviewed cost/security plan.

**Completion criteria:** Documentation is checked against the implementation. Any deployed workflow can be reproduced and operated with documented configuration, access, failure handling, lineage, and cost boundaries. Monitoring claims are made only for implemented and observed checks.

## Status and scope notes

The active repository currently implements configuration schemas, YAML loading, configuration tests, and developer infrastructure. In particular, the HMM and walk-forward fields in the configuration are not implementations of a model or evaluation engine; see [Current Status](current-status.md) and [Architecture](architecture.md).

The archived [PRD](archive/docs/PRD.md), [architecture baseline](archive/docs/ARCHITECTURE.md), and [historical phase plan](archive/docs/PHASES.md) provide prior product, design, and sequencing context. The historical plan contains more phases and broader product proposals; this roadmap reorganizes selected themes into nine stages and does not treat archived status statements or legacy code as current implementation evidence.

## Free-tier-first delivery approach

- Start with local development, fixture-based tests, and small research datasets where feasible.
- Evaluate provider terms, rate limits, history, and reliability before relying on any free data source.
- Cache or snapshot data where permitted so development and tests do not repeatedly call external services.
- Prefer simple, inspectable baselines before considering compute-intensive methods or paid infrastructure.
- Add hosted services only when a validated need exists; document recurring cost, access controls, and an exit path before adoption.
