"""Integration tests for checked-in YAML configuration files."""

from pathlib import Path

from regime_engine.config.loader import load_config
from regime_engine.config.schemas import DataConfig, EvaluationConfig, FeatureConfig, ModelConfig


def test_all_project_configs_load(project_root: Path) -> None:
    """All checked-in YAML files validate into their matching schemas."""
    config_dir = project_root / "configs"
    assert isinstance(load_config(config_dir / "data.yaml", DataConfig), DataConfig)
    assert isinstance(load_config(config_dir / "features.yaml", FeatureConfig), FeatureConfig)
    assert isinstance(load_config(config_dir / "model.yaml", ModelConfig), ModelConfig)
    evaluation = load_config(config_dir / "evaluation.yaml", EvaluationConfig)
    assert isinstance(evaluation, EvaluationConfig)
