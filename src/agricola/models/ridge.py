# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Quantitative-trait ridge regression with cross-validation."""

import jax.numpy as jnp
from jax.scipy.linalg import cho_factor, cho_solve
from jaxtyping import Array


def ridge_cv(X_folds: Array, Y_folds: Array, alphas: Array) -> Array:
    """Ridge regression leaving out each fold in turn, for several penalties.

    XᵀX and XᵀY are computed once per fold, and each fold's training sums are the
    totals minus its own (as in regenie), so the data are read once rather than K times.

    Args:
        X_folds: Predictors split into folds by `split_folds`, (K, n, B).
        Y_folds: Outcomes split the same way, (K, n, P).
        alphas: Ridge penalties, (A,).

    Returns:
        Coefficients fitted without each fold, for each penalty, (A, K, B, P).
    """
    XtX = jnp.einsum("knb,knc->kbc", X_folds, X_folds)
    XtY = jnp.einsum("knb,knp->kbp", X_folds, Y_folds)
    XtX_train = jnp.sum(XtX, axis=0) - XtX
    XtY_train = jnp.sum(XtY, axis=0) - XtY

    identity = jnp.eye(XtX.shape[1], dtype=XtX.dtype)
    lhs = XtX_train[None] + alphas[:, None, None, None] * identity
    rhs = jnp.broadcast_to(XtY_train[None], (len(alphas), *XtY_train.shape))
    return cho_solve(cho_factor(lhs), rhs)


__all__ = ["ridge_cv"]
