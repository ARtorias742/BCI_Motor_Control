"""
Tests for EEGDataAcquisition.
"""

import numpy as np
import pytest

from src.acquire_data import EEGDataAcquisition


class TestEEGDataAcquisition:
    """Test EEGDataAcquisition functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.acquisition = EEGDataAcquisition(use_simulated=True)

    def test_simulate_eeg_shape(self):
        """Simulated EEG should have correct shape."""
        data = self.acquisition.simulate_eeg()
        assert data.shape == (2, 250)  # 2 channels, 250 samples

    def test_simulate_eeg_finite(self):
        """Simulated EEG should have finite values."""
        data = self.acquisition.simulate_eeg()
        assert np.all(np.isfinite(data))

    def test_acquire_returns_simulated(self):
        """acquire() should return simulated data when use_simulated=True."""
        data = self.acquisition.acquire()
        assert data.shape == (2, 250)
        assert np.all(np.isfinite(data))

    def test_simulate_eeg_deterministic_with_seed(self):
        """simulate_eeg should be deterministic with fixed seed."""
        import numpy as np
        np.random.seed(42)
        data1 = self.acquisition.simulate_eeg()
        np.random.seed(42)
        data2 = self.acquisition.simulate_eeg()
        np.testing.assert_array_equal(data1, data2)