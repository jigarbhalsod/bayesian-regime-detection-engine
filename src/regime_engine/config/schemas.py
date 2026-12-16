"""Validated application configuration models."""

from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

YamlPath = Annotated[Path, Field(strict=False)]


class _StrictConfig(BaseModel):
    """Common strict settings for project configuration models."""

    model_config = ConfigDict(extra="forbid", strict=True)


class DataConfig(_StrictConfig):
    """Data-source and local data path settings."""

    primary_symbol: str = Field(default="^NSEI", min_length=1)
    data_provider: Literal["yahoo_finance"] = "yahoo_finance"
    start_date: date
    end_date: date | None = None
    interval: str = Field(default="1d", min_length=1)
    timezone: str = Field(default="Asia/Kolkata", min_length=1)
    raw_data_path: YamlPath = Path("data/raw")
    processed_data_path: YamlPath = Path("data/processed")

    @field_validator("primary_symbol", "interval", "timezone")
    @classmethod
    def reject_blank_strings(cls, value: str) -> str:
        """Reject whitespace-only strings while preserving the supplied value."""
        if not value.strip():
            raise ValueError("must contain at least one non-whitespace character")
        return value

    @model_validator(mode="after")
    def validate_date_order(self) -> Self:
        """Ensure an optional end date does not precede the start date."""
        if self.end_date is not None and self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        return self


class FeatureConfig(_StrictConfig):
    """Window and missing-value policy settings for feature generation."""

    return_windows: list[int] = Field(default_factory=lambda: [1, 5, 20], min_length=1)
    volatility_windows: list[int] = Field(default_factory=lambda: [20, 60], min_length=1)
    moving_average_windows: list[int] = Field(default_factory=lambda: [20, 50, 200], min_length=1)
    missing_data_policy: Literal["drop", "forward_fill", "interpolate"] = "drop"
    minimum_observations: int = Field(default=252, ge=1)

    @field_validator("return_windows", "volatility_windows", "moving_average_windows")
    @classmethod
    def validate_windows(cls, windows: list[int]) -> list[int]:
        """Require unique, positive window sizes."""
        if any(window < 1 for window in windows):
            raise ValueError("window sizes must be greater than zero")
        if len(set(windows)) != len(windows):
            raise ValueError("window sizes must be unique")
        return windows


class ModelConfig(_StrictConfig):
    """Settings for the initial hidden Markov model family."""

    model_type: Literal["hmm"] = "hmm"
    number_of_regimes: int = Field(default=5, ge=2)
    covariance_type: Literal["spherical", "diag", "full", "tied"] = "diag"
    random_seed: int = Field(default=42, ge=0)
    maximum_iterations: int = Field(default=500, ge=1)
    convergence_tolerance: float = Field(default=1e-3, gt=0)


class EvaluationConfig(_StrictConfig):
    """Chronological validation window settings."""

    validation_method: Literal["walk_forward"] = "walk_forward"
    training_window: int = Field(default=756, ge=2)
    test_window: int = Field(default=63, ge=1)
    step_size: int = Field(default=21, ge=1)
    random_seed: int = Field(default=42, ge=0)
