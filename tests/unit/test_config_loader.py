"""Tests for safe YAML loading and configuration errors."""

from pathlib import Path

import pytest

from regime_engine.config.loader import (
    ConfigurationFileNotFoundError,
    ConfigurationFormatError,
    ConfigurationValidationError,
    load_config,
)
from regime_engine.config.schemas import ModelConfig


def test_loads_valid_yaml(tmp_path: Path) -> None:
    """Valid YAML is returned as a typed model."""
    config_path = tmp_path / "model.yaml"
    config_path.write_text("model_type: hmm\nnumber_of_regimes: 3\n", encoding="utf-8")

    config = load_config(config_path, ModelConfig)

    assert isinstance(config, ModelConfig)
    assert config.number_of_regimes == 3


def test_rejects_invalid_yaml_syntax(tmp_path: Path) -> None:
    """Malformed YAML has a distinct, actionable error."""
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text("model_type: [hmm\n", encoding="utf-8")

    with pytest.raises(ConfigurationFormatError, match="Malformed YAML"):
        load_config(config_path, ModelConfig)


def test_missing_file_names_the_path(tmp_path: Path) -> None:
    """Missing configuration files raise a file-specific error."""
    config_path = tmp_path / "missing.yaml"

    with pytest.raises(ConfigurationFileNotFoundError, match="missing.yaml"):
        load_config(config_path, ModelConfig)


def test_invalid_field_type_is_not_coerced(tmp_path: Path) -> None:
    """Strict schemas reject string values for integer fields."""
    config_path = tmp_path / "wrong-type.yaml"
    config_path.write_text('number_of_regimes: "5"\n', encoding="utf-8")

    with pytest.raises(ConfigurationValidationError, match="number_of_regimes"):
        load_config(config_path, ModelConfig)


def test_non_mapping_yaml_root_is_rejected(tmp_path: Path) -> None:
    """A YAML sequence cannot stand in for a configuration mapping."""
    config_path = tmp_path / "sequence.yaml"
    config_path.write_text("- hmm\n", encoding="utf-8")

    with pytest.raises(ConfigurationFormatError, match="YAML mapping"):
        load_config(config_path, ModelConfig)
