"""Safe YAML configuration loading with Pydantic validation."""

from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel, ValidationError

ConfigModel = TypeVar("ConfigModel", bound=BaseModel)


class ConfigurationFileNotFoundError(FileNotFoundError):
    """Raised when a requested configuration file does not exist."""


class ConfigurationFormatError(ValueError):
    """Raised when configuration YAML is malformed or has an invalid root shape."""


class ConfigurationValidationError(ValueError):
    """Raised when parsed configuration values fail schema validation."""


def load_config(path: str | Path, model_type: type[ConfigModel]) -> ConfigModel:
    """Load YAML from ``path`` and validate it with ``model_type``."""
    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            values = yaml.safe_load(config_file)
    except FileNotFoundError as error:
        raise ConfigurationFileNotFoundError(
            f"Configuration file not found: {config_path}"
        ) from error
    except yaml.YAMLError as error:
        raise ConfigurationFormatError(
            f"Malformed YAML in configuration file '{config_path}': {error}"
        ) from error

    if not isinstance(values, dict):
        raise ConfigurationFormatError(
            f"Configuration file '{config_path}' must contain a YAML mapping at its root"
        )

    try:
        return model_type.model_validate(values)
    except ValidationError as error:
        raise ConfigurationValidationError(
            f"Invalid configuration in '{config_path}': {error}"
        ) from error
