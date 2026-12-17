"""
config.py — Single validated configuration entry point for BCI Motor Control.

Precedence: environment variables > config/config.yaml > defaults.
Uses pydantic-settings for validation and type coercion.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EEGConfig(BaseSettings):
    sampling_rate: int = Field(default=250, gt=0, description="EEG sampling rate in Hz")
    channels: list[str] = Field(default_factory=lambda: ["C3", "C4"], min_length=1)

    model_config = SettingsConfigDict(env_prefix="EEG_", env_nested_delimiter="_")


class PreprocessingConfig(BaseSettings):
    low_freq: float = Field(default=8.0, gt=0, description="Bandpass low frequency (Hz)")
    high_freq: float = Field(default=30.0, gt=0, description="Bandpass high frequency (Hz)")
    notch_freq: float = Field(default=50.0, ge=0, description="Notch filter frequency (Hz)")

    @field_validator("high_freq")
    @classmethod
    def _high_gt_low(cls, v: float, info) -> float:
        low = info.data.get("low_freq")
        if low is not None and v <= low:
            raise ValueError("high_freq must be greater than low_freq")
        return v

    model_config = SettingsConfigDict(env_prefix="PREPROCESSING_", env_nested_delimiter="_")


class FeatureExtractionConfig(BaseSettings):
    freq_bands: dict[str, list[float]] = Field(
        default_factory=lambda: {"alpha": [8.0, 13.0], "beta": [13.0, 30.0]}
    )

    model_config = SettingsConfigDict(env_prefix="FEATURE_", env_nested_delimiter="_")


class ClassificationConfig(BaseSettings):
    model: Literal["svm", "rf", "lr"] = Field(default="svm", description="Classifier type")
    kernel: Literal["rbf", "linear", "poly"] = Field(default="rbf", description="SVM kernel")

    model_config = SettingsConfigDict(env_prefix="CLASSIFICATION_", env_nested_delimiter="_")


class VisualizationConfig(BaseSettings):
    screen_width: int = Field(default=800, gt=0, le=4096)
    screen_height: int = Field(default=600, gt=0, le=4096)
    cursor_speed: int = Field(default=5, gt=0, le=100)

    model_config = SettingsConfigDict(env_prefix="VIS_", env_nested_delimiter="_")


class HardwareConfig(BaseSettings):
    openbci_port: str = Field(default="/dev/ttyUSB0", description="OpenBCI serial port")

    model_config = SettingsConfigDict(env_prefix="HARDWARE_", env_nested_delimiter="_")


class TrackingConfig(BaseSettings):
    mlflow_uri: str = Field(default="", description="MLflow tracking URI")
    mlflow_experiment: str = Field(default="bci-motor-control", description="MLflow experiment name")
    wandb_project: str = Field(default="bci-motor-control", description="W&B project name")
    wandb_entity: str = Field(default="", description="W&B entity/team")

    model_config = SettingsConfigDict(env_prefix="TRACKING_", env_nested_delimiter="_")


class Settings(BaseSettings):
    # Paths
    model_dir: Path = Field(default=Path("models"), description="Model directory")
    model_file: str = Field(default="classifier_model.pkl", description="Model filename")
    train_data_dir: Path = Field(default=Path("data/training"), description="Training data directory")

    # Reproducibility
    random_seed: int = Field(default=42, ge=0, description="Random seed for reproducibility")

    # Component configs
    eeg: EEGConfig = Field(default_factory=EEGConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    feature_extraction: FeatureExtractionConfig = Field(default_factory=FeatureExtractionConfig)
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)

    # Headless mode
    headless: bool = Field(default=False, description="Headless mode (no display)")

    model_config = SettingsConfigDict(
        yaml_file="config/config.yaml",
        env_nested_delimiter="_",
        extra="ignore",
    )

    @property
    def model_path(self) -> Path:
        """Full path to model file."""
        return self.model_dir / self.model_file


# Global singleton (lazy-loaded)
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get validated settings (loads on first call)."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Reset singleton (for testing)."""
    global _settings
    _settings = None


if __name__ == "__main__":
    # Quick validation test
    s = get_settings()
    print(f"Model path: {s.model_path}")
    print(f"Sampling rate: {s.eeg.sampling_rate} Hz")
    print(f"Channels: {s.eeg.channels}")
    print(f"Random seed: {s.random_seed}")
    print("Config validation: OK")