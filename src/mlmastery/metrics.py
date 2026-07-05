"""Evaluation metrics implemented from scratch with NumPy.

Every metric here mirrors its scikit-learn counterpart so you can verify your
understanding by comparing outputs. Formulas appear in each docstring.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def _pair(y_true: NDArray, y_pred: NDArray) -> tuple[Array, Array]:
    """Coerce both inputs to flat float arrays and check they match in length."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: {yt.shape} vs {yp.shape}")
    return yt, yp


# --------------------------------------------------------------------------- #
# Regression metrics
# --------------------------------------------------------------------------- #
def mean_squared_error(y_true: NDArray, y_pred: NDArray) -> float:
    """MSE = mean( (y_true - y_pred)² ). Lower is better."""
    yt, yp = _pair(y_true, y_pred)
    return float(np.mean((yt - yp) ** 2))


def root_mean_squared_error(y_true: NDArray, y_pred: NDArray) -> float:
    """RMSE = sqrt(MSE). Same units as the target, so easier to interpret."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_absolute_error(y_true: NDArray, y_pred: NDArray) -> float:
    """MAE = mean( |y_true - y_pred| ). Less sensitive to outliers than MSE."""
    yt, yp = _pair(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def r2_score(y_true: NDArray, y_pred: NDArray) -> float:
    """Coefficient of determination.

        R² = 1 - SS_res / SS_tot
        SS_res = Σ (y_true - y_pred)²        (unexplained variance)
        SS_tot = Σ (y_true - mean(y_true))²  (total variance)

    Returns 1.0 for perfect predictions, 0.0 for predicting the mean, and can go
    negative for models worse than the mean.
    """
    yt, yp = _pair(y_true, y_pred)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot == 0.0:
        # y is constant: perfect only if predictions match it exactly.
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


# --------------------------------------------------------------------------- #
# Classification metrics
# --------------------------------------------------------------------------- #
def accuracy_score(y_true: NDArray, y_pred: NDArray) -> float:
    """Fraction of predictions that exactly match the true labels."""
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: {yt.shape} vs {yp.shape}")
    return float(np.mean(yt == yp))


def confusion_matrix(y_true: NDArray, y_pred: NDArray) -> NDArray[np.int_]:
    """Binary confusion matrix laid out as::

            [[TN, FP],
             [FN, TP]]

    Rows are the true class, columns the predicted class.
    """
    yt = np.asarray(y_true).ravel().astype(int)
    yp = np.asarray(y_pred).ravel().astype(int)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def precision_score(y_true: NDArray, y_pred: NDArray) -> float:
    """Precision = TP / (TP + FP). Of everything we flagged positive, how much was right?"""
    (_, fp), (_, tp) = confusion_matrix(y_true, y_pred)
    denom = tp + fp
    return float(tp / denom) if denom else 0.0


def recall_score(y_true: NDArray, y_pred: NDArray) -> float:
    """Recall = TP / (TP + FN). Of all real positives, how many did we catch?"""
    (_, _), (fn, tp) = confusion_matrix(y_true, y_pred)
    denom = tp + fn
    return float(tp / denom) if denom else 0.0


def f1_score(y_true: NDArray, y_pred: NDArray) -> float:
    """F1 = harmonic mean of precision and recall. Balances the two."""
    p = precision_score(y_true, y_pred)
    r = recall_score(y_true, y_pred)
    return float(2 * p * r / (p + r)) if (p + r) else 0.0
