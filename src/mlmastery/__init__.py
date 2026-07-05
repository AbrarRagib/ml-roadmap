"""machine-learning-mastery: from-scratch ML implementations for learning.

This package accompanies the ``book/`` chapters. Each algorithm is written for
clarity, cross-checked against scikit-learn, and covered by unit tests in
``tests/``.

Example
-------
>>> import numpy as np
>>> from mlmastery import LinearRegression, r2_score
>>> X = np.array([[1.0], [2.0], [3.0]])
>>> y = np.array([2.0, 4.0, 6.0])            # y = 2x
>>> model = LinearRegression().fit(X, y)
>>> round(model.weights_[0], 6), round(model.bias_, 6)
(2.0, 0.0)
"""

from mlmastery.linear_regression import LinearRegression
from mlmastery.logistic_regression import LogisticRegression, sigmoid
from mlmastery.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from mlmastery.preprocessing import StandardScaler, train_test_split

__version__ = "0.1.0"

__all__ = [
    "LinearRegression",
    "LogisticRegression",
    "sigmoid",
    "StandardScaler",
    "train_test_split",
    "accuracy_score",
    "confusion_matrix",
    "f1_score",
    "mean_absolute_error",
    "mean_squared_error",
    "precision_score",
    "r2_score",
    "recall_score",
    "root_mean_squared_error",
    "__version__",
]
