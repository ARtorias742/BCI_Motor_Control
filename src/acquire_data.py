"""
EEG Data Acquisition module for BCI Motor Control.

Supports simulated EEG data and optional OpenBCI hardware integration.
"""

import time
from typing import Optional

import numpy as np

from config import get_settings


class EEGDataAcquisition:
    """Acquire EEG data from simulated or real sources."""

    def __init__(self, use_simulated: bool = True, openbci_port: Optional[str] = None):
        """
        Initialize EEG data acquisition.

        Args:
            use_simulated: If True, generate synthetic EEG data
            openbci_port: Serial port for OpenBCI board (e.g., '/dev/ttyUSB0' or 'COM3')
        """
        s = get_settings()
        self.sampling_rate = s.eeg.sampling_rate
        self.channels = s.eeg.channels
        self.use_simulated = use_simulated
        self.board = None

        if not use_simulated and openbci_port:
            try:
                from openbci import OpenBCIBoard
                self.board = OpenBCIBoard(port=openbci_port)
            except ImportError:
                raise RuntimeError("openbci-python not installed. Install with: pip install .[hardware]")

    def simulate_eeg(self) -> np.ndarray:
        """
        Simulate EEG data for testing (2 channels, alpha/beta bands).

        Returns:
            Array of shape (n_channels, n_samples)
        """
        t = np.linspace(0, 1, self.sampling_rate)
        # Alpha wave (10 Hz) on C3, Beta wave (20 Hz) on C4
        alpha = np.sin(2 * np.pi * 10 * t) + np.random.normal(0, 0.1, t.shape)
        beta = np.sin(2 * np.pi * 20 * t) + np.random.normal(0, 0.1, t.shape)
        data = np.vstack([alpha, beta])  # Shape: (2, n_samples)
        return data

    def acquire(self) -> np.ndarray:
        """
        Acquire EEG data (simulated or real).

        Returns:
            Array of shape (n_channels, n_samples)
        """
        if self.use_simulated:
            return self.simulate_eeg()
        else:
            # Stream real data from OpenBCI
            data = []

            def handle_sample(sample):
                data.append(sample.channels_data)

            if self.board is None:
                raise RuntimeError("OpenBCI board not initialized")
            self.board.start_streaming(handle_sample)
            time.sleep(1)  # Collect 1 second of data
            self.board.stop_streaming()
            return np.array(data).T  # Shape: (channels, samples)