"""
Tests for FeatureExtractor.
"""

import numpy as np
import pytest

from src.feature_extraction import FeatureExtractor


class TestFeatureExtractor:
    """Test FeatureExtractor functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.extractor = FeatureExtractor()

    def test_extract_features_shape(self):
        """Features should have correct shape for given config."""
        # 2 channels, 1 second at 250 Hz
        data = np.random.randn(2, 250)
        features = self.extractor.extract_features(data)

        # 2 channels × 2 bands = 4 features
        assert features.shape == (4,)

    def test_extract_features_finite(self):
        """Features should be finite (no NaN/inf)."""
        data = np.random.randn(2, 250)
        features = self.extractor.extract_features(data)
        assert np.all(np.isfinite(features))

    def test_extract_features_deterministic(self):
        """Same input should produce same output."""
        data = np.random.randn(2, 250)
        features1 = self.extractor.extract_features(data)
        features2 = self.extractor.extract_features(data)
        np.testing.assert_array_equal(features1, features2)

    def test_extract_features_non_negative_psd(self):
        """PSD features should be non-negative."""
        data = np.random.randn(2, 250)
        features = self.extractor.extract_features(data)
        assert np.all(features >= 0), "PSD features should be non-negative"