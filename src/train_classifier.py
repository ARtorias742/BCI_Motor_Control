from pathlib import Path
from typing import Optional
"""
Training script for BCI Motor Control classifier.

Generates simulated training data, trains SVM classifier, and saves model.
"""

import os
import numpy as np
from sklearn.svm import SVC
import joblib

from config import get_settings
from src.feature_extraction import FeatureExtractor
from src.preprocess import EEGPreprocessor
from src.acquire_data import EEGDataAcquisition


def generate_simulated_training_data(n_samples: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate simulated EEG data and labels for training.

    Args:
        n_samples: Number of training samples to generate

    Returns:
        Tuple of (X, y) where X is features and y is labels
    """
    s = get_settings()
    # Set random seed for reproducibility
    np.random.seed(s.random_seed)

    acquisition = EEGDataAcquisition(use_simulated=True)
    preprocessor = EEGPreprocessor()
    extractor = FeatureExtractor()

    X = []
    y = []

    for _ in range(n_samples):
        # Simulate EEG data (2 channels)
        raw_data = acquisition.acquire()

        # Preprocess
        preprocessed_data = preprocessor.preprocess(raw_data)

        # Extract features
        features = extractor.extract_features(preprocessed_data)
        X.append(features)

        # Assign random labels (0: left, 1: right) for simulation
        label = np.random.choice([0, 1])
        y.append(label)

    return np.array(X), np.array(y)


def train_model(model_path: Optional[str] = None) -> Path:
    """
    Train the SVM classifier and save it.

    Args:
        model_path: Custom path for model file. If None, uses configured path.

    Returns:
        Path to saved model file
    """
    s = get_settings()
    model_path = Path(model_path) if model_path else s.model_path

    # Generate or load training data
    X, y = generate_simulated_training_data()

    # Initialize classifier
    classifier = SVC(kernel=s.classification.kernel, probability=True)

    # Train
    classifier.fit(X, y)

    # Save model
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, model_path)
    print(f"Model saved to {model_path}")

    return model_path


def main() -> None:
    """Main entry point for training."""
    # Ensure models/ directory exists
    s = get_settings()
    s.model_dir.mkdir(parents=True, exist_ok=True)

    # Train and save the model
    train_model()


if __name__ == "__main__":
    main()