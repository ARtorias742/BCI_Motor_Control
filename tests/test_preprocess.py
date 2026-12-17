"""
Tests for EEGPreprocessor.
"""

import numpy as np
import pytest

from src.preprocess import EEGPreprocessor


class TestPreprocessor:
    """Test EEGPreprocessor functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.preprocessor = EEGPreprocessor()

    def test_preprocess_shape_preserved(self):
        """Preprocessing should preserve data shape."""
        data = np.random.randn(2, 250)  # 2 channels, 1 second of data
        processed = self.preprocessor.preprocess(data)
        assert processed.shape == data.shape

    def test_preprocess_output_finite(self):
        """Preprocessing should not produce NaN or inf values."""
        data = np.random.randn(2, 250)
        processed = self.preprocessor.preprocess(data)
        assert np.all(np.isfinite(processed))

    def test_preprocess_deterministic(self):
        """Same input should produce same output."""
        data = np.random.randn(2, 250)
        processed1 = self.preprocessor.preprocess(data)
        processed2 = self.preprocessor.preprocess(data)
        np.testing.assert_array_equal(processed1, processed2)