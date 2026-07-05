"""Tests for LogisticRegression, metrics, and preprocessing utilities."""

import numpy as np
import pytest
from sklearn.datasets import make_classification

from mlmastery import (
    LogisticRegression,
    StandardScaler,
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
    train_test_split,
)
from mlmastery.logistic_regression import sigmoid


# --------------------------------------------------------------------------- #
# Logistic regression
# --------------------------------------------------------------------------- #
def test_sigmoid_range_and_symmetry():
    z = np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0])
    s = sigmoid(z)
    assert np.all((s >= 0.0) & (s <= 1.0))  # bounded, no overflow warnings
    assert s[2] == pytest.approx(0.5)  # sigmoid(0) == 0.5
    assert sigmoid(np.array([2.0]))[0] == pytest.approx(
        1 - sigmoid(np.array([-2.0]))[0]
    )


def test_logistic_regression_learns_separable_data():
    X, y = make_classification(
        n_samples=400,
        n_features=4,
        n_informative=4,
        n_redundant=0,
        class_sep=2.0,
        random_state=1,
    )
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=1)
    scaler = StandardScaler().fit(Xtr)
    model = LogisticRegression(learning_rate=0.5, n_iterations=2000)
    model.fit(scaler.transform(Xtr), ytr)
    acc = model.score(scaler.transform(Xte), yte)
    assert acc > 0.8  # comfortably better than chance
    assert model.cost_history_[-1] < model.cost_history_[0]


def test_logistic_rejects_non_binary_labels():
    X = np.random.default_rng(0).normal(size=(10, 2))
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    with pytest.raises(ValueError):
        LogisticRegression().fit(X, y)


# --------------------------------------------------------------------------- #
# Regression metrics
# --------------------------------------------------------------------------- #
def test_regression_metrics_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    assert mean_squared_error(y, y) == 0.0
    assert root_mean_squared_error(y, y) == 0.0
    assert mean_absolute_error(y, y) == 0.0
    assert r2_score(y, y) == pytest.approx(1.0)


def test_rmse_is_sqrt_of_mse():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    yp = np.array([1.5, 2.5, 2.0, 5.0])
    assert root_mean_squared_error(y, yp) == pytest.approx(
        np.sqrt(mean_squared_error(y, yp))
    )


# --------------------------------------------------------------------------- #
# Classification metrics
# --------------------------------------------------------------------------- #
def test_confusion_matrix_and_derived_scores():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 0, 0, 1])
    # TP=2, FN=1, TN=2, FP=1
    cm = confusion_matrix(y_true, y_pred)
    np.testing.assert_array_equal(cm, [[2, 1], [1, 2]])
    assert accuracy_score(y_true, y_pred) == pytest.approx(4 / 6)
    assert precision_score(y_true, y_pred) == pytest.approx(2 / 3)
    assert recall_score(y_true, y_pred) == pytest.approx(2 / 3)
    assert f1_score(y_true, y_pred) == pytest.approx(2 / 3)


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def test_standard_scaler_zero_mean_unit_variance():
    rng = np.random.default_rng(2)
    X = rng.normal(loc=10.0, scale=3.0, size=(500, 3))
    Xs = StandardScaler().fit_transform(X)
    np.testing.assert_allclose(Xs.mean(axis=0), 0.0, atol=1e-9)
    np.testing.assert_allclose(Xs.std(axis=0), 1.0, atol=1e-9)


def test_train_test_split_sizes_and_reproducibility():
    X = np.arange(100).reshape(-1, 1)
    y = np.arange(100)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    assert len(Xte) == 20 and len(Xtr) == 80
    # Same seed -> identical split.
    Xtr2, Xte2, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    np.testing.assert_array_equal(Xte, Xte2)
