from typing import Optional
"""
Classification module for BCI Motor Control.

Provides SVM-based motor imagery classification using scikit-learn.
"""

import joblib
import numpy as np
from pathlib import Path

from config import get_settings
from sklearn.svm import SVC


class EEGClassifier:
    """SVM-based motor imagery classifier."""

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize EEG classifier.

        Args:
            model_path: Path to model file. If None, uses configured path.
        """
        s = get_settings()
        self.model_type = s.classification.model
        self.kernel = s.classification.kernel
        self.model_path = Path(model_path) if model_path else s.model_path
        self.model = SVC(kernel=self.kernel, probability=True)

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Train the classifier on feature data.

        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y: Labels of shape (n_samples,)
        """
        self.model.fit(X, y)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, self.model_path)

    def predict(self, X: np.ndarray) -> int:
        """
        Predict motor imagery class (0: left, 1: right).

        Args:
            X: Feature vector of shape (n_features,)

        Returns:
            Predicted class (0 or 1)
        """
        return self.model.predict(X.reshape(1, -1))[0]

    def load_model(self) -> None:
        """Load a pre-trained model from disk."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        self.model = joblib.load(self.model_path)

    def get_model_path(self) -> Path:
        """Get the model file path."""
        return self.model_path