"""Tests for feature extraction."""

import numpy as np
import pytest
from src.feature_extraction import FeatureExtractor


def test_extractor_initialization():
    """Test feature extractor initializes with correct bands."""
    fe = FeatureExtractor()
    assert "alpha" in fe.freq_bands
    assert "beta" in fe.freq_bands
    assert fe.freq_bands["alpha"] == [8.0, 13.0]
    assert fe.freq_bands["beta"] == [13.0, 30.0]


def test_extract_features_shape():
    """Test feature extraction output shape."""
    fe = FeatureExtractor()
    # 2 channels, 250 samples
    data = np.random.randn(2, 250)
    features = fe.extract_features(data)
    # Should return features per channel per band
    assert features.shape[0] == 2  # 2 channels
    assert features.shape[1] == 2  # alpha + beta bands


def test_extract_features_alpha_power():
    """Test alpha band power extraction."""
    fe = FeatureExtractor()
    # Strong 10 Hz signal (alpha band)
    t = np.linspace(0, 1, 250)
    alpha_signal = np.sin(2 * np.pi * 10 * t)
    data = np.vstack([alpha_signal, np.zeros_like(alpha_signal)])
    features = fe.extract_features(data)
    # Channel 0 should have higher alpha power
    assert features[0, 0] > features[1, 0]  # alpha band index 0
