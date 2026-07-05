"""From-scratch preprocessing utilities.

Contains a ``StandardScaler`` (z-score normalisation) and a ``train_test_split``
helper. Both mirror scikit-learn's behaviour closely enough for teaching.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class StandardScaler:
    """Standardise features to zero mean and unit variance.

        z = (x - mean) / std

    Fit the scaler on the **training set only**, then apply the same transform to
    the test set. Fitting on the test set leaks information and inflates scores.

    Attributes
    ----------
    mean_ : per-feature mean learned during ``fit``.
    std_  : per-feature standard deviation learned during ``fit``.
    """

    def __init__(self) -> None:
        self.mean_: Array | None = None
        self.std_: Array | None = None

    def fit(self, X: NDArray) -> StandardScaler:
        """Compute and store the per-column mean and standard deviation."""
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        # Guard against divide-by-zero for constant columns.
        std[std == 0.0] = 1.0
        self.std_ = std
        return self

    def transform(self, X: NDArray) -> Array:
        """Apply the stored mean/std to standardise ``X``."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler is not fitted. Call fit() first.")
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_

    def fit_transform(self, X: NDArray) -> Array:
        """Convenience: fit on ``X`` then return the transformed ``X``."""
        return self.fit(X).transform(X)


def train_test_split(
    X: NDArray,
    y: NDArray,
    test_size: float = 0.2,
    random_state: int | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Shuffle and split arrays into train and test subsets.

    Parameters
    ----------
    test_size : fraction of rows to place in the test set (0 < test_size < 1).
    random_state : seed for reproducible shuffling.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")

    X = np.asarray(X)
    y = np.asarray(y)
    n = X.shape[0]

    rng = np.random.default_rng(random_state)
    indices = rng.permutation(n)  # random ordering of row indices
    n_test = int(round(n * test_size))
    test_idx, train_idx = indices[:n_test], indices[n_test:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
