"""
EEG Preprocessing module for BCI Motor Control.

Provides bandpass and notch filtering using MNE.
"""

import mne
import numpy as np

from config import get_settings


class EEGPreprocessor:
    """Preprocess EEG data: bandpass and notch filtering."""

    def __init__(self):
        """Initialize preprocessor with validated settings."""
        s = get_settings()
        self.sampling_rate = s.eeg.sampling_rate
        self.channels = s.eeg.channels
        self.low_freq = s.preprocessing.low_freq
        self.high_freq = s.preprocessing.high_freq
        self.notch_freq = s.preprocessing.notch_freq

    def preprocess(self, raw_data: np.ndarray) -> np.ndarray:
        """
        Preprocess EEG data: bandpass and notch filtering.

        Args:
            raw_data: Array of shape (n_channels, n_samples)

        Returns:
            Preprocessed array of same shape
        """
        # Create MNE Raw object
        info = mne.create_info(ch_names=self.channels, sfreq=self.sampling_rate, ch_types="eeg")
        raw = mne.io.RawArray(raw_data, info)

        # Apply notch filter (remove power line noise)
        if self.notch_freq > 0:
            raw.notch_filter(self.notch_freq)

        # Apply bandpass filter (alpha and beta bands)
        raw.filter(l_freq=self.low_freq, h_freq=self.high_freq)

        return raw.get_data()