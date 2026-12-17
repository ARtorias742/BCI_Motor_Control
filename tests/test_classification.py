"""
Tests for EEGClassifier.
"""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.classify import EEGClassifier


class TestClassifier:
    """Test EEGClassifier functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.config = {
            'classification': {
                'model': 'svm',
                'kernel': 'rbf'
            }
        }
        self.temp_dir = tempfile.mkdtemp()
        self.model_path = Path(self.temp_dir) / "test_classifier_model.pkl"
        self.classifier = EEGClassifier(model_path=str(self.model_path))

        # Sample data for testing
        self.X_train = np.array([
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 3.0, 4.0, 5.0],
            [3.0, 4.0, 5.0, 6.0]
        ])  # 3 samples, 4 features
        self.y_train = np.array([0, 1, 0])  # Binary labels (left/right)

    def teardown_method(self):
        """Clean up test artifacts."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_train_and_save(self):
        """Test training and saving the classifier model."""
        self.classifier.train(self.X_train, self.y_train)
        assert os.path.exists(self.model_path), "Model file was not saved."

    def test_predict(self):
        """Test classifier prediction."""
        self.classifier.train(self.X_train, self.y_train)
        test_feature = np.array([1.0, 2.0, 3.0, 4.0])
        prediction = self.classifier.predict(test_feature)
        assert prediction in [0, 1], "Prediction should be 0 or 1."

    def test_load_model(self):
        """Test loading a saved model."""
        self.classifier.train(self.X_train, self.y_train)
        self.classifier.load_model()
        test_feature = np.array([1.0, 2.0, 3.0, 4.0])
        prediction = self.classifier.predict(test_feature)
        assert prediction in [0, 1], "Loaded model should predict 0 or 1."