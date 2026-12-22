# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Per-chromosome setup for step 2.

Before testing a chromosome's blocks, step 2 fits the null model they all share: the
outcomes conditioned on the step 1 predictions for that chromosome, the covariate
basis, and for binary traits the logistic offset.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import vmap
from jaxtyping import Array, ArrayLike
from lanctools import LancData

from ...io.variants import get_variant_indices, group_variant_indices_by_chromosome
from ...models.logistic import logistic_ridge_with_convergence
from ...numerical.rank import rank_aware_basis
from ...types import TraitType
from .config import Step2Config


class _NullModel(NamedTuple):
    """Null model shared by every block on one chromosome."""

    Y: Array
    """Outcomes for the test kernels, zero for unobserved samples, (N, P). Quantitative
    traits: residuals after the step 1 predictions, centered over observed samples.
    Binary traits: the 0/1 outcomes."""
    Q: Array
    """Orthonormal basis of the covariates beyond the intercept, over each phenotype's
    observed samples, (N, C, P)."""
    offset: Array | None
    """Binary traits: logit offset from the covariates and the step 1 predictions,
    (N, P). None for quantitative traits."""


def _blocks_by_chromosome(dataset: LancData, config: Step2Config) -> dict[str, list[np.ndarray]]:
    """Variants to test, grouped by chromosome and split into blocks of `block_size`."""
    idx_variant = get_variant_indices(dataset, config.variants)
    variants_by_chromosome = group_variant_indices_by_chromosome(dataset, idx_variant)
    if config.chrom is not None:
        chroms = [config.chrom] if config.chrom in variants_by_chromosome else []
    else:
        chroms = list(variants_by_chromosome)

    B = config.block_size
    return {
        chrom: [
            variants_by_chromosome[chrom][i : i + B]
            for i in range(0, len(variants_by_chromosome[chrom]), B)
        ]
        for chrom in chroms
    }


def _loco_predictions(
    step1_predictions: dict[str, np.ndarray] | None, chrom: str, Y: Array
) -> ArrayLike:
    """Step 1 predictions that leave out `chrom`, (N, P), or zeros without step 1."""
    if step1_predictions is None:
        return np.zeros(Y.shape, dtype=Y.dtype)
    if chrom in step1_predictions.keys():
        return step1_predictions[chrom]
    return step1_predictions["all"]


def _null_model(
    Y: Array, M: Array, X: Array, loco_predictions: ArrayLike, config: Step2Config
) -> _NullModel:
    """Fit the null model for one chromosome, conditioning on its step 1 predictions."""
    offset = None
    if config.trait_type == TraitType.QT:
        Y = Y - loco_predictions
        Y = Y - jnp.sum(Y * M, axis=0) / jnp.sum(M, axis=0)
    else:
        beta_offset, _ = vmap(
            lambda X, y, offset, train_mask, alpha: logistic_ridge_with_convergence(
                X, y, offset, train_mask, alpha, max_iter=50, tol=1e-5
            ),
            in_axes=(None, 1, 1, 1, None),
        )(X, Y, jnp.asarray(loco_predictions), M, 0)
        offset = X @ beta_offset.T + loco_predictions

    # Y is centered over observed samples, so the basis covers the covariates beyond the
    # intercept: the observed-sample intercept direction is projected out first.
    # Missingness can make covariates constant or collinear among one phenotype's
    # observed samples; the rank rule drops them (see agricola.numerical.rank).
    intercept = M / jnp.sqrt(jnp.sum(M, axis=0))
    Q, _ = vmap(
        lambda X_obs, q0: rank_aware_basis(X_obs, against=q0[:, None]),
        in_axes=(2, 1),
        out_axes=(2, 1),
    )(X[:, :, None] * M[:, None, :], intercept)
    return _NullModel(Y=Y * M, Q=Q, offset=offset)
