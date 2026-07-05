"""From-scratch Linear Regression.

This module implements Ordinary Least Squares (OLS) linear regression two ways:

1. The **normal equation** (a closed-form solution using linear algebra), and
2. **Batch gradient descent** (an iterative optimization procedure).

The goal is teaching clarity, not raw speed. Every step maps directly to the
mathematics in ``book/chapter-10-regression/README.md``. The public API is
deliberately kept close to scikit-learn's ``LinearRegression`` so learners can
swap one for the other and compare.

Model
-----
We assume the target ``y`` is a linear function of the features ``X`` plus noise:

    y = X @ w + b + noise

where ``w`` is the weight vector (one weight per feature) and ``b`` is the bias
(intercept). We fold ``b`` into ``w`` by prepending a column of ones to ``X`` so
that the maths stays a single matrix expression.

Normal equation
---------------
The weights that minimise the mean squared error have a closed form:

    w = (Xᵀ X)⁻¹ Xᵀ y

We use the Moore–Penrose pseudo-inverse (``np.linalg.pinv``) instead of a raw
inverse so the solver stays stable even when ``Xᵀ X`` is singular (e.g. perfectly
correlated features).

Gradient descent
----------------
Gradient descent minimises the cost

    J(w) = (1 / 2m) * Σ (X @ w - y)²

by repeatedly stepping downhill:

    w := w - learning_rate * (1 / m) * Xᵀ (X @ w - y)
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

# A readable alias for "a NumPy array of 64-bit floats".
Array = NDArray[np.float64]


class LinearRegression:
    """Ordinary Least Squares linear regression, implemented from scratch.

    Parameters
    ----------
    method:
        ``"normal_equation"`` for the closed-form solution, or
        ``"gradient_descent"`` for the iterative solution.
    learning_rate:
        Step size for gradient descent. Ignored by the normal equation.
        Too large diverges; too small learns slowly.
    n_iterations:
        Number of gradient-descent passes over the full dataset.
    fit_intercept:
        If ``True`` (default) the model learns a bias term. Set to ``False``
        when your data is already centred and you want a line through the origin.

    Attributes
    ----------
    weights_:
        Learned coefficients, shape ``(n_features,)``. Populated after ``fit``.
    bias_:
        Learned intercept (a single float). ``0.0`` when ``fit_intercept=False``.
    cost_history_:
        Cost after each gradient-descent iteration. Empty for the normal
        equation. Useful for plotting a learning curve to check convergence.
    """

    def __init__(
        self,
        method: Literal["normal_equation", "gradient_descent"] = "normal_equation",
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
        fit_intercept: bool = True,
    ) -> None:
        # Validate eagerly so mistakes surface at construction, not deep in fit().
        if method not in ("normal_equation", "gradient_descent"):
            raise ValueError(
                f"method must be 'normal_equation' or 'gradient_descent', got {method!r}"
            )
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if n_iterations <= 0:
            raise ValueError(f"n_iterations must be positive, got {n_iterations}")

        self.method = method
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.fit_intercept = fit_intercept

        # Learned parameters. ``None`` until fit() is called.
        self.weights_: Array | None = None
        self.bias_: float = 0.0
        self.cost_history_: list[float] = []

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _as_2d_float(X: NDArray) -> Array:
        """Coerce input to a 2-D float64 array (rows = samples, cols = features)."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            # A single feature passed as a flat vector -> make it a column.
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2:
            raise ValueError(f"X must be 1-D or 2-D, got {arr.ndim}-D")
        return arr

    def _add_bias_column(self, X: Array) -> Array:
        """Prepend a column of ones so the intercept is learned like any weight."""
        ones = np.ones((X.shape[0], 1), dtype=np.float64)
        return np.hstack([ones, X])

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def fit(self, X: NDArray, y: NDArray) -> LinearRegression:
        """Learn weights and bias from training data.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
        y : array-like, shape (n_samples,)

        Returns
        -------
        self : so calls can be chained, e.g. ``model.fit(X, y).predict(X)``.
        """
        X = self._as_2d_float(X)
        y = np.asarray(y, dtype=np.float64).ravel()

        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X has {X.shape[0]} samples but y has {y.shape[0]}; they must match."
            )

        # Design matrix: optionally with a leading ones column for the intercept.
        X_design = self._add_bias_column(X) if self.fit_intercept else X

        if self.method == "normal_equation":
            theta = self._fit_normal_equation(X_design, y)
        else:
            theta = self._fit_gradient_descent(X_design, y)

        # Split the solved parameter vector back into bias + weights.
        if self.fit_intercept:
            self.bias_ = float(theta[0])
            self.weights_ = theta[1:]
        else:
            self.bias_ = 0.0
            self.weights_ = theta
        return self

    def _fit_normal_equation(self, X_design: Array, y: Array) -> Array:
        """Closed form: theta = pinv(Xᵀ X) Xᵀ y (via the stable pseudo-inverse)."""
        # np.linalg.pinv(X) computes (Xᵀ X)⁻¹ Xᵀ directly and safely.
        return np.linalg.pinv(X_design) @ y

    def _fit_gradient_descent(self, X_design: Array, y: Array) -> Array:
        """Iteratively minimise mean squared error with batch gradient descent."""
        n_samples, n_params = X_design.shape
        theta = np.zeros(n_params, dtype=np.float64)  # start at the origin
        self.cost_history_ = []

        for _ in range(self.n_iterations):
            predictions = X_design @ theta  # current model output
            errors = predictions - y  # residuals
            # Gradient of (1/2m)Σerror² w.r.t. theta.
            gradient = (X_design.T @ errors) / n_samples
            theta -= self.learning_rate * gradient  # step downhill

            # Track cost so learners can plot convergence.
            cost = float(np.mean(errors**2) / 2.0)
            self.cost_history_.append(cost)

        return theta

    def predict(self, X: NDArray) -> Array:
        """Predict target values for new samples.

        Returns
        -------
        y_pred : array, shape (n_samples,)
        """
        if self.weights_ is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        X = self._as_2d_float(X)
        if X.shape[1] != self.weights_.shape[0]:
            raise ValueError(
                f"X has {X.shape[1]} features but model was trained on "
                f"{self.weights_.shape[0]}."
            )
        return X @ self.weights_ + self.bias_

    def score(self, X: NDArray, y: NDArray) -> float:
        """Coefficient of determination R² of the prediction (higher is better).

        R² = 1 means perfect predictions; R² = 0 means the model does no better
        than always predicting the mean of ``y``.
        """
        from mlmastery.metrics import r2_score  # local import avoids a cycle

        return r2_score(np.asarray(y, dtype=np.float64).ravel(), self.predict(X))

    def __repr__(self) -> str:  # nicer printing in notebooks / REPLs
        return (
            f"LinearRegression(method={self.method!r}, "
            f"learning_rate={self.learning_rate}, "
            f"n_iterations={self.n_iterations}, "
            f"fit_intercept={self.fit_intercept})"
        )
