"""Tests for EEG classifier."""

import numpy as np
import pytest
from src.classify import EEGClassifier


def test_classifier_initialization():
    """Test classifier initializes with correct params."""
    clf = EEGClassifier()
    assert clf.model_type == "svm"
    assert clf.kernel == "rbf"


def test_classifier_train_predict():
    """Test training and prediction."""
    clf = EEGClassifier()
    # 10 samples, 2 features (alpha, beta power per channel = 4 features)
    X = np.random.randn(10, 4)
    y = np.array([0, 1] * 5)
    clf.train(X, y)
    
    pred = clf.predict(X[:1])
    assert pred in [0, 1]


def test_classifier_save_load(tmp_path):
    """Test model save and load."""
    clf = EEGClassifier()
    X = np.random.randn(20, 4)
    y = np.array([0, 1] * 10)
    clf.train(X, y)
    
    model_path = tmp_path / "test_model.pkl"
    clf.save_model(model_path)
    
    clf2 = EEGClassifier()
    clf2.load_model(model_path)
    
    pred1 = clf.predict(X[:5])
    pred2 = clf2.predict(X[:5])
    np.testing.assert_array_equal(pred1, pred2)
