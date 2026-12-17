"""
Feature Extraction module for BCI Motor Control.

Extracts PSD features for each channel and frequency band using MNE.
"""

import numpy as np

from config import get_settings


class FeatureExtractor:
    """Extract PSD features for each channel and frequency band."""

    def __init__(self):
        """Initialize feature extractor with validated settings."""
        s = get_settings()
        self.sampling_rate = s.eeg.sampling_rate
        self.freq_bands = s.feature_extraction.freq_bands
        self.channels = s.eeg.channels

    def extract_features(self, data: np.ndarray) -> np.ndarray:
        """
        Extract PSD features for each channel and frequency band.

        Args:
            data: Preprocessed EEG data of shape (n_channels, n_samples)

        Returns:
            Feature vector of shape (n_channels * n_bands,)
        """
        import mne.time_frequency

        n_samples = data.shape[1]
        # n_fft must be <= n_samples for psd_array_welch
        n_fft = min(256, n_samples)

        features = []
        for band, (low, high) in self.freq_bands.items():
            # Compute PSD for the frequency band
            psds, _ = mne.time_frequency.psd_array_welch(
                data,
                sfreq=self.sampling_rate,
                fmin=low,
                fmax=high,
                n_fft=n_fft,
            )
            # psds shape: (n_channels, n_freqs)
            # Average PSD across frequencies for each channel
            psd_mean = psds.mean(axis=1)
            features.append(psd_mean)

        return np.concatenate(features)  # Shape: (n_channels * n_bands,)
