"""Tests for the from-scratch LinearRegression.

We check correctness on data with a known answer and confirm our implementation
agrees with scikit-learn to a tight tolerance.
"""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SKLinearRegression

from mlmastery import LinearRegression, r2_score


@pytest.fixture
def linear_data():
    """y = 3*x1 + 2*x2 + 5, no noise -> weights (3, 2), bias 5."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = 3.0 * X[:, 0] + 2.0 * X[:, 1] + 5.0
    return X, y


def test_normal_equation_recovers_true_parameters(linear_data):
    X, y = linear_data
    model = LinearRegression(method="normal_equation").fit(X, y)
    np.testing.assert_allclose(model.weights_, [3.0, 2.0], atol=1e-8)
    assert model.bias_ == pytest.approx(5.0, abs=1e-8)


def test_gradient_descent_converges(linear_data):
    X, y = linear_data
    model = LinearRegression(
        method="gradient_descent", learning_rate=0.1, n_iterations=5000
    ).fit(X, y)
    np.testing.assert_allclose(model.weights_, [3.0, 2.0], atol=1e-2)
    assert model.bias_ == pytest.approx(5.0, abs=1e-2)
    # Cost must decrease monotonically-ish: last cost < first cost.
    assert model.cost_history_[-1] < model.cost_history_[0]


def test_matches_sklearn(linear_data):
    X, y = linear_data
    ours = LinearRegression(method="normal_equation").fit(X, y)
    theirs = SKLinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.weights_, theirs.coef_, atol=1e-8)
    assert ours.bias_ == pytest.approx(float(theirs.intercept_), abs=1e-8)


def test_perfect_fit_scores_one(linear_data):
    X, y = linear_data
    model = LinearRegression().fit(X, y)
    assert model.score(X, y) == pytest.approx(1.0, abs=1e-10)


def test_single_feature_1d_input():
    X = np.array([1.0, 2.0, 3.0, 4.0])  # passed as a flat vector
    y = np.array([2.0, 4.0, 6.0, 8.0])  # y = 2x
    model = LinearRegression().fit(X, y)
    assert model.weights_[0] == pytest.approx(2.0, abs=1e-8)
    np.testing.assert_allclose(model.predict([5.0]), [10.0], atol=1e-8)


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        LinearRegression().predict([[1.0]])


def test_invalid_hyperparameters_raise():
    with pytest.raises(ValueError):
        LinearRegression(learning_rate=-1)
    with pytest.raises(ValueError):
        LinearRegression(n_iterations=0)
    with pytest.raises(ValueError):
        LinearRegression(method="magic")


def test_r2_of_mean_prediction_is_zero():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.full_like(y, y.mean())
    assert r2_score(y, y_pred) == pytest.approx(0.0)
