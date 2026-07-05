"""From-scratch binary Logistic Regression.

Logistic regression is linear regression's classification cousin. Instead of
predicting a raw number, it predicts a **probability** between 0 and 1 by pushing
a linear score through the sigmoid function:

    z = X @ w + b
    p = sigmoid(z) = 1 / (1 + e^(-z))

We train it by minimising the **binary cross-entropy** (log loss):

    J(w) = -(1/m) * Σ [ y*log(p) + (1-y)*log(1-p) ]

The gradient of this loss has the same clean shape as linear regression:

    ∇w = (1/m) * Xᵀ (p - y)

which is why gradient descent looks almost identical to the regression case.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def sigmoid(z: Array) -> Array:
    """Numerically stable logistic sigmoid, elementwise.

    A naive ``1 / (1 + np.exp(-z))`` overflows for large negative ``z``. We branch
    so that ``exp`` only ever sees non-positive numbers, which cannot overflow.
    """
    out = np.empty_like(z, dtype=np.float64)
    positive = z >= 0
    negative = ~positive
    # For z >= 0: 1 / (1 + e^-z)
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    # For z < 0:  e^z / (1 + e^z)  (mathematically identical, but stable)
    exp_z = np.exp(z[negative])
    out[negative] = exp_z / (1.0 + exp_z)
    return out


class LogisticRegression:
    """Binary logistic regression trained with batch gradient descent.

    Parameters
    ----------
    learning_rate:
        Gradient-descent step size.
    n_iterations:
        Number of full passes over the data.
    fit_intercept:
        Whether to learn a bias term.

    Attributes
    ----------
    weights_ : learned coefficients, shape (n_features,).
    bias_    : learned intercept.
    cost_history_ : log-loss after each iteration.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        n_iterations: int = 1000,
        fit_intercept: bool = True,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if n_iterations <= 0:
            raise ValueError(f"n_iterations must be positive, got {n_iterations}")
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.fit_intercept = fit_intercept
        self.weights_: Array | None = None
        self.bias_: float = 0.0
        self.cost_history_: list[float] = []

    @staticmethod
    def _as_2d_float(X: NDArray) -> Array:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr

    def fit(self, X: NDArray, y: NDArray) -> LogisticRegression:
        """Learn weights from features ``X`` and binary labels ``y`` in {0, 1}."""
        X = self._as_2d_float(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        unique = np.unique(y)
        if not np.all(np.isin(unique, [0.0, 1.0])):
            raise ValueError(f"y must contain only 0 and 1, found {unique}")

        n_samples, n_features = X.shape
        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        self.cost_history_ = []
        eps = 1e-12  # keeps log() away from log(0)

        for _ in range(self.n_iterations):
            z = X @ w + (b if self.fit_intercept else 0.0)
            p = sigmoid(z)  # predicted probabilities
            error = p - y  # same residual shape as OLS

            grad_w = (X.T @ error) / n_samples
            w -= self.learning_rate * grad_w
            if self.fit_intercept:
                grad_b = float(np.mean(error))
                b -= self.learning_rate * grad_b

            # Binary cross-entropy for the learning curve.
            cost = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
            self.cost_history_.append(float(cost))

        self.weights_ = w
        self.bias_ = float(b)
        return self

    def predict_proba(self, X: NDArray) -> Array:
        """Return P(y = 1) for each sample, shape (n_samples,)."""
        if self.weights_ is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        X = self._as_2d_float(X)
        return sigmoid(X @ self.weights_ + self.bias_)

    def predict(self, X: NDArray, threshold: float = 0.5) -> NDArray[np.int_]:
        """Return hard 0/1 labels by thresholding the predicted probability."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X: NDArray, y: NDArray) -> float:
        """Classification accuracy on ``(X, y)``."""
        from mlmastery.metrics import accuracy_score

        return accuracy_score(np.asarray(y).ravel(), self.predict(X))

    def __repr__(self) -> str:
        return (
            f"LogisticRegression(learning_rate={self.learning_rate}, "
            f"n_iterations={self.n_iterations}, fit_intercept={self.fit_intercept})"
        )
