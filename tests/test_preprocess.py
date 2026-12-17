"""Tests for EEG preprocessing."""

import numpy as np
import pytest
from src.preprocess import EEGPreprocessor


def test_preprocessor_initialization():
    """Test preprocessor initializes with correct params."""
    pre = EEGPreprocessor()
    assert pre.low_freq == 8.0
    assert pre.high_freq == 30.0
    assert pre.notch_freq == 50.0


def test_preprocess_shape():
    """Test preprocessing preserves channel dimension."""
    pre = EEGPreprocessor()
    # 2 channels, 250 samples (1 second at 250 Hz)
    data = np.random.randn(2, 250)
    processed = pre.preprocess(data)
    assert processed.shape == (2, 250)


def test_preprocess_bandpass():
    """Test bandpass filtering removes DC offset."""
    pre = EEGPreprocessor()
    # Signal with strong DC component
    data = np.ones((2, 250)) * 100.0 + np.random.randn(2, 250) * 0.1
    processed = pre.preprocess(data)
    # DC should be largely removed by high-pass at 8 Hz
    assert np.abs(processed.mean()) < 10.0


def test_preprocess_notch():
    """Test notch filter at 50 Hz."""
    pre = EEGPreprocessor()
    # Signal with 50 Hz noise
    t = np.linspace(0, 1, 250)
    data = np.sin(2 * np.pi * 50 * t) + np.random.randn(2, 250) * 0.01
    processed = pre.preprocess(data)
    # 50 Hz should be attenuated
    assert np.abs(processed).max() < 1.0
