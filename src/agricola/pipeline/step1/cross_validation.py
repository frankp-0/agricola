# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Cross-validation folds: the train/test masks and the rows of each fold.

Step 1 works with each fold's rows directly: `split_folds` gathers them into a (K, n, ...)
array, padding the shorter folds with zero rows, and `merge_folds` puts per-fold values
back in sample order. Padding keeps every fold the same shape, so the kernels compile once.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike


def get_cv_mask(n: int, k: int, key: Array) -> tuple[Array, Array]:
    """Generate boolean train/test masks for k-fold cross-validation."""
    indices = jax.random.permutation(key, n)
    fold_sizes = jnp.full(k, n // k).at[: n % k].add(1)
    folds = []
    start = 0
    for size in fold_sizes:
        folds.append(indices[start : start + size])
        start += size

    train_mask = jnp.zeros((n, k), dtype=bool)
    test_mask = jnp.zeros((n, k), dtype=bool)
    for fold in range(k):
        test_indices = folds[fold]
        train_indices = jnp.concatenate([folds[i] for i in range(k) if i != fold])
        test_mask = test_mask.at[test_indices, fold].set(True)
        train_mask = train_mask.at[train_indices, fold].set(True)
    return train_mask, test_mask


def fold_rows(test_mask: ArrayLike) -> Array:
    """The samples held out in each fold, padded with N to equal length, (K, n).

    Args:
        test_mask: Held-out samples of each fold, (N, K); each sample is held out once.
    """
    test_mask = np.asarray(test_mask, dtype=bool)
    N, _ = test_mask.shape
    rows = [np.flatnonzero(column) for column in test_mask.T]
    n = max(len(r) for r in rows)
    return jnp.asarray(np.stack([np.pad(r, (0, n - len(r)), constant_values=N) for r in rows]))


@jax.jit
def split_folds(X: Array, rows: Array) -> Array:
    """Each fold's rows of X, (K, n, ...), with zero rows as padding.

    Compiled so that the gather and the padding make a single copy of X.

    Args:
        X: Values for each sample, (N, ...).
        rows: From `fold_rows`, (K, n).
    """
    padding = rows >= X.shape[0]
    X_folds = X[jnp.where(padding, 0, rows)]
    return jnp.where(padding.reshape(padding.shape + (1,) * (X.ndim - 1)), 0, X_folds)


def merge_folds(X_folds: Array, rows: Array, N: int) -> Array:
    """Put per-fold values back in sample order, (N, ...), dropping the padding.

    Args:
        X_folds: Values for each fold's rows, (K, n, ...).
        rows: From `fold_rows`, (K, n).
        N: Number of samples.
    """
    merged = jnp.zeros((N + 1, *X_folds.shape[2:]), dtype=X_folds.dtype)
    return merged.at[rows].set(X_folds)[:N]
