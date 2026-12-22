# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Numerical preprocessing and covariate linear algebra."""

import jax.numpy as jnp
from jaxtyping import Array

from .rank import rank_aware_basis


def stdize(X: Array) -> Array:
    """Safely standardize an array along its first dimension."""
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    mean = jnp.where(std == 0, 0, mean)
    std = jnp.where(std == 0, 1, std)
    return (X - mean) / std


def assert_covar_full_rank(X: Array) -> None:
    """Raise ``ValueError`` if a covariate matrix lacks full column rank.

    Uses the rank rule in `agricola.numerical.rank`, which does not depend on the
    number of samples.
    """
    _, independent = rank_aware_basis(X)
    rank = int(jnp.sum(independent))
    if rank < X.shape[1]:
        raise ValueError(f"Covariates are collinear: rank={rank}, n_features={X.shape[1]}")
