"""Tests for configuration validation."""

import pytest
from pathlib import Path
from config import Settings, EEGConfig, PreprocessingConfig


def test_eeg_config_defaults():
    """Test EEG config with defaults."""
    cfg = EEGConfig()
    assert cfg.sampling_rate == 250
    assert cfg.channels == ["C3", "C4"]


def test_eeg_config_validation():
    """Test EEG config validation."""
    with pytest.raises(ValueError):
        EEGConfig(sampling_rate=0)


def test_preprocessing_config_validation():
    """Test preprocessing config validation (high > low)."""
    with pytest.raises(ValueError):
        PreprocessingConfig(low_freq=30.0, high_freq=8.0)


def test_settings_model_path():
    """Test model path property."""
    s = Settings(model_dir=Path("models"), model_file="model.pkl")
    assert s.model_path == Path("models/model.pkl")


def test_settings_random_seed():
    """Test random seed validation."""
    s = Settings(random_seed=42)
    assert s.random_seed == 42
    
    with pytest.raises(ValueError):
        Settings(random_seed=-1)
