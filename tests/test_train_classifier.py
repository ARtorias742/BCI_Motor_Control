"""
Tests for train_classifier module.
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.train_classifier import generate_simulated_training_data, train_model


class TestTrainClassifier:
    """Test train_classifier functionality."""

    def test_generate_simulated_training_data_shape(self):
        """Training data should have correct shape."""
        X, y = generate_simulated_training_data(n_samples=10)
        assert X.shape == (10, 4)  # 10 samples, 4 features (2 channels × 2 bands)
        assert y.shape == (10,)
        assert set(y) <= {0, 1}  # Labels should be 0 or 1

    def test_generate_simulated_training_data_reproducible(self):
        """Training data should be reproducible with fixed seed."""
        X1, y1 = generate_simulated_training_data(n_samples=5)
        X2, y2 = generate_simulated_training_data(n_samples=5)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_train_model_creates_file(self):
        """train_model should create model file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "test_model.pkl"
            train_model(str(model_path))
            assert model_path.exists()

    def test_trained_model_can_predict(self):
        """Trained model should be able to make predictions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "test_model.pkl"
            train_model(str(model_path))

            # Load and test
            import joblib
            model = joblib.load(model_path)
            test_features = np.random.randn(4)  # 4 features
            prediction = model.predict(test_features.reshape(1, -1))
            assert prediction in [0, 1]