"""Tests for strict configuration schema validation and defaults."""

from datetime import date

import pytest
from pydantic import ValidationError

from regime_engine.config.schemas import DataConfig, EvaluationConfig, FeatureConfig, ModelConfig


def test_data_config_defaults_and_date_order() -> None:
    """Data defaults are useful and required dates stay explicit."""
    config = DataConfig(start_date=date(2020, 1, 1))

    assert config.primary_symbol == "^NSEI"
    assert config.data_provider == "yahoo_finance"
    assert config.end_date is None
    assert config.raw_data_path.as_posix() == "data/raw"
    assert config.processed_data_path.as_posix() == "data/processed"


def test_data_config_rejects_end_before_start() -> None:
    """Date ranges must be chronologically ordered."""
    with pytest.raises(ValidationError, match="end_date must be on or after start_date"):
        DataConfig(start_date=date(2020, 2, 1), end_date=date(2020, 1, 1))


def test_feature_config_defaults() -> None:
    """Feature windows and policy have explicit defaults."""
    config = FeatureConfig()

    assert config.return_windows == [1, 5, 20]
    assert config.volatility_windows == [20, 60]
    assert config.moving_average_windows == [20, 50, 200]
    assert config.missing_data_policy == "drop"
    assert config.minimum_observations == 252


@pytest.mark.parametrize(
    "field",
    ["return_windows", "volatility_windows", "moving_average_windows"],
)
def test_feature_config_rejects_nonpositive_windows(field: str) -> None:
    """All configured window lengths must be positive."""
    with pytest.raises(ValidationError, match="greater than zero"):
        FeatureConfig(**{field: [0, 5]})


def test_feature_config_rejects_duplicate_windows() -> None:
    """Duplicate windows are rejected to avoid ambiguous configuration."""
    with pytest.raises(ValidationError, match="unique"):
        FeatureConfig(return_windows=[5, 5])


def test_feature_config_rejects_invalid_types() -> None:
    """Strict field typing rejects numeric strings."""
    with pytest.raises(ValidationError):
        FeatureConfig(minimum_observations="252")  # type: ignore[arg-type]


def test_model_config_defaults_and_ranges() -> None:
    """Model defaults are explicit and parameter ranges are validated."""
    config = ModelConfig()

    assert config.model_type == "hmm"
    assert config.number_of_regimes == 5
    assert config.covariance_type == "diag"
    assert config.random_seed == 42
    assert config.maximum_iterations == 500
    assert config.convergence_tolerance == 1e-3

    with pytest.raises(ValidationError):
        ModelConfig(number_of_regimes=1)
    with pytest.raises(ValidationError):
        ModelConfig(maximum_iterations=0)
    with pytest.raises(ValidationError):
        ModelConfig(convergence_tolerance=0.0)


def test_model_config_rejects_wrong_types() -> None:
    """Strict integer fields reject strings instead of coercing them."""
    with pytest.raises(ValidationError):
        ModelConfig(number_of_regimes="5")  # type: ignore[arg-type]


def test_evaluation_config_defaults_and_ranges() -> None:
    """Walk-forward settings have valid defaults and positive windows."""
    config = EvaluationConfig()

    assert config.validation_method == "walk_forward"
    assert config.training_window == 756
    assert config.test_window == 63
    assert config.step_size == 21
    assert config.random_seed == 42

    with pytest.raises(ValidationError):
        EvaluationConfig(training_window=1)
    with pytest.raises(ValidationError):
        EvaluationConfig(test_window=0)
    with pytest.raises(ValidationError):
        EvaluationConfig(step_size=0)
