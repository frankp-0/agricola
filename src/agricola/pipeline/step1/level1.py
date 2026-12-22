# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Level-1 whole genome predictions.

This module performs "level 1" of agricola step1. It takes the block-wise predictions for
each trait and combines them into a single prediction per-chromosome per-trait
using ridge or logistic ridge regression with cross-validation. The entry-point
for this module is the `level1` function.
"""

import logging
import time
from datetime import timedelta

import jax
import jax.numpy as jnp
import numpy as np
from jax.nn import softplus
from jaxtyping import Array, ArrayLike
from numpy.typing import NDArray
from pandas import DataFrame, Index

from ...models.logistic import (
    logistic_ridge,
    logistic_ridge_loo,
    logistic_ridge_loo_lowmem,
    logistic_ridge_lowmem,
    logistic_ridge_lowmem_folds,
)
from ...models.ridge import ridge, ridge_lowmem, ridge_lowmem_folds
from ...numerical.linear_algebra import stdize
from ...types import TraitType
from ...validation.inputs import validate_level1_inputs
from ..progress import ProgressReporter

logger = logging.getLogger(__name__)

### ─────────────────────────────────────────────────────────────
### Computation
### ─────────────────────────────────────────────────────────────


_fit_ridge = jax.jit(ridge)
_fit_ridge_lowmem = jax.jit(ridge_lowmem)
_fit_ridge_lowmem_folds = jax.jit(ridge_lowmem_folds)
_fit_logistic_ridge = jax.vmap(
    jax.vmap(jax.jit(logistic_ridge), in_axes=(None, None, None, 1, None)),
    in_axes=(None, None, None, None, 0),
)
_fit_logistic_ridge_loo = jax.jit(
    jax.vmap(jax.jit(logistic_ridge_loo), in_axes=(None, None, None, 0, None)),
)


def _bt_cv_loglik(
    Y: Array | NDArray,
    eta: Array | NDArray,
    offset: Array | NDArray,
    observed: Array | NDArray | None = None,
) -> NDArray:
    """Bernoulli log-likelihood of out-of-fold predictions for each penalty

    Args:
        Y: A (N,) array of binary phenotypes
        eta: An (N, A) array of out-of-fold linear predictions, one column per penalty
        offset: A (N,) array of offsets from the covariate model
        observed: An optional (N,) mask of samples with an observed phenotype. Samples
            with a missing phenotype do not contribute to the log-likelihood.

    Returns:
        An (A,) numpy array with the log-likelihood for each penalty
    """
    logit = eta + offset[:, None]
    loglik_i = Y[:, None] * logit - softplus(logit)
    if observed is not None:
        loglik_i = loglik_i * observed[:, None]
    return np.sum(loglik_i, axis=0)


def _ridge_penalties(h2_prior: Array, n_columns: int) -> Array:
    """Ridge penalty for each prior SNP heritability, (A,), as in regenie.

    Args:
        h2_prior: Prior values for SNP heritability, (A,).
        n_columns: Number of level 0 prediction columns (blocks).
    """
    return n_columns * (1 - h2_prior) / h2_prior


def _chromosome_mask(n_blocks: list[int], n_columns: int, dtype) -> NDArray:
    """Which chromosome each level 0 prediction column belongs to, (B, C).

    Columns are ordered by chromosome: the first `n_blocks[0]` belong to the first
    chromosome, and so on.
    """
    mask = np.zeros(shape=(n_columns, len(n_blocks)), dtype=dtype)
    col0 = 0
    for c, n_block in enumerate(n_blocks):
        mask[np.arange(col0, col0 + n_block), c] = 1
        col0 = col0 + n_block
    return mask


def _cv_chromosome_contributions(
    Z: Array, beta: Array, chromosome_mask: NDArray, test_mask: Array
) -> Array:
    """Out-of-fold predictions split into each chromosome's contribution.

    Args:
        Z: Level 0 predictions, (N, B).
        beta: Level 1 coefficients for each penalty and fold, (A, K, B).
        chromosome_mask: From `_chromosome_mask`, (B, C).
        test_mask: Which fold each sample is held out in, (N, K).

    Returns:
        Each sample's prediction from the fold it is held out in, split by chromosome,
        (N, A, C).
    """
    eta = (
        jnp.einsum("nb,akbc->nack", Z, beta[:, :, :, None] * chromosome_mask[None, None, :, :])
        * test_mask[:, None, None, :]
    )
    return jnp.sum(eta, axis=3)


def _loco_predictions(
    eta: Array, eta_all: NDArray, idx_best: int | np.integer
) -> tuple[Array | NDArray, NDArray]:
    """Leave-one-chromosome-out (LOCO) predictions for the chosen penalty.

    Args:
        eta: Each chromosome's contribution to the predictions, (N, A, C).
        eta_all: The whole-genome predictions, eta summed over chromosomes, (N, A).
        idx_best: Index of the penalty chosen by cross-validation.

    Returns:
        The LOCO predictions, (N, C): for each chromosome, the whole-genome prediction
        minus that chromosome's contribution. And the whole-genome prediction, (N,).
    """
    return eta_all[:, idx_best][:, None] - eta[:, idx_best, :], eta_all[:, idx_best]


def _ridge_cv_qt(
    Z: Array,
    Y: Array,
    train_mask: Array,
    test_mask: Array,
    h2_prior: Array,
    n_blocks: list[int],
    memory_mode: str = "standard",
) -> tuple[Array | NDArray, NDArray]:
    """Get level 1 LOCO predictions for a quantitative trait

    Args:
        Z: A (N, N_blocks) jax array of level 0 predictions
        Y: A (N,) jax array of phenotypes
        train_mask: A (N, K) jax array indicating training set status for each set k in 1, ..., K
        test_mask: A (N, K) jax array indicating test set status for each set k in 1, ..., K
        h2_prior: A 1D jax array of prior values for snp heritability
        n_blocks: A list with number of blocks for each chromosome

    Returns:
        eta_loco: An (N, C) numpy array of LOCO level 1 predictions
    """
    _, B = Z.shape
    alphas = _ridge_penalties(h2_prior, B)

    if memory_mode == "lowest":
        fit_ridge = _fit_ridge_lowmem_folds
    elif memory_mode == "low":
        fit_ridge = _fit_ridge_lowmem
    else:
        fit_ridge = _fit_ridge
    beta = fit_ridge(Z, Y[:, None], train_mask, alphas)[:, :, :, 0]  # AKB
    eta = _cv_chromosome_contributions(Z, beta, _chromosome_mask(n_blocks, B, Z.dtype), test_mask)

    ## Choose the penalty with the smallest cross-validation error
    eta_all = np.sum(eta, axis=2)
    cv_errors = np.sum((np.asarray(Y)[:, None] - eta_all) ** 2, axis=0)
    return _loco_predictions(eta, eta_all, np.argmin(cv_errors))


def _ridge_cv_bt(
    Z: Array,
    Y: Array,
    train_mask: Array,
    test_mask: Array,
    offset: Array,
    observed: Array,
    h2_prior: Array,
    n_blocks: list[int],
    memory_mode: str = "standard",
) -> tuple[Array | NDArray, NDArray]:
    """Get level 1 LOCO predictions for a single binary trait

    Args:
        Z: A (N, N_blocks) jax array of level 0 predictions
        Y: A (N,) jax array of phenotypes
        train_mask: A (N, K) jax array indicating training set status for each set k in 1, ..., K
        test_mask: A (N, K) jax array indicating test set status for each set k in 1, ..., K
        offset: A (N,) jax array of offsets from covariate model
        observed: A (N,) mask of samples with an observed phenotype. Samples with a
            missing phenotype are excluded from fitting and from the CV criterion, but
            still receive predictions.
        h2_prior: A 1D jax array of prior values for snp heritability
        n_blocks: A list with number of blocks for each chromosome

    Returns:
        eta_loco: An (N, C) numpy array of LOCO level 1 predictions (linear predictor)
    """
    ## Exclude samples with a missing phenotype from fitting
    train_mask = train_mask * observed[:, None]

    _, B = Z.shape
    alphas = _ridge_penalties(h2_prior, B)

    if memory_mode == "lowest":
        beta = logistic_ridge_lowmem_folds(Z, Y, offset, train_mask, alphas)
    elif memory_mode == "low":
        beta = logistic_ridge_lowmem(Z, Y, offset, train_mask, alphas)
    else:
        beta = _fit_logistic_ridge(Z, Y, offset, train_mask, alphas)  # AKB
    eta = _cv_chromosome_contributions(Z, beta, _chromosome_mask(n_blocks, B, Z.dtype), test_mask)

    ## Choose the penalty with the largest cross-validation log-likelihood
    eta_all = np.sum(eta, axis=2)
    return _loco_predictions(eta, eta_all, np.argmax(_bt_cv_loglik(Y, eta_all, offset, observed)))


def _ridge_loocv_bt(
    Z: Array,
    Y: Array,
    offset: Array,
    observed: Array,
    h2_prior: Array,
    n_blocks: list[int],
    memory_mode: str = "standard",
) -> tuple[Array | NDArray, NDArray]:
    """Get level 1 LOCO LOOCV predictions for a single binary trait

    Args:
        Z: A (N, N_blocks) jax array of level 0 predictions
        Y: A (N,) jax array of phenotypes
        offset: A (N,) jax array of offsets from covariate model
        observed: A (N,) mask of samples with an observed phenotype. Samples with a
            missing phenotype are excluded from fitting and from the CV criterion, but
            still receive predictions.
        h2_prior: A 1D jax array of prior values for snp heritability
        n_blocks: A list with number of blocks for each chromosome

    Returns:
        An (N, C) numpy array of LOCO level 1 predictions (linear predictor)
    """
    _, B = Z.shape
    alphas = _ridge_penalties(h2_prior, B)

    beta = (
        logistic_ridge_loo_lowmem(Z, Y, offset, alphas, observed)
        if memory_mode != "standard"
        else _fit_logistic_ridge_loo(Z, Y, offset, alphas, observed)
    )  # ABN
    beta = jnp.moveaxis(beta, (0, 1, 2), (0, 2, 1))  # ANB
    # Each sample's own leave-one-out fit, split by chromosome: (A, N, C), then (N, A, C)
    chromosome_mask = _chromosome_mask(n_blocks, B, Z.dtype)
    eta = jnp.sum(
        Z[None, :, :, None] * beta[:, :, :, None] * chromosome_mask[None, None, :, :], axis=2
    )
    eta = jnp.moveaxis(eta, (0, 1, 2), (1, 0, 2))

    ## Choose the penalty with the largest leave-one-out log-likelihood
    eta_all = np.sum(eta, axis=2)
    return _loco_predictions(eta, eta_all, np.argmax(_bt_cv_loglik(Y, eta_all, offset, observed)))


### ─────────────────────────────────────────────────────────────
### Public-facing
### ─────────────────────────────────────────────────────────────


def level1(
    level0_files: dict[str, dict[str, str]],
    Y: ArrayLike,
    X: ArrayLike | None,
    phenotypes: list[str],
    train_mask: ArrayLike,
    test_mask: ArrayLike,
    h2_prior: ArrayLike,
    trait_type: str | TraitType,
    loocv: bool = False,
    memory_mode: str = "standard",
) -> dict[str, DataFrame]:
    """Perform level 1 ridge regressions

    Args:
        level0_files: A two-level dict. The outer keys are phenotypes, the inner
            keys are chromosomes, and the values are paths to .npy files containing
            (N, n_blocks) level 0 predictions.
        Y: A (N, P) ArrayLike of phenotypes
        X: An optional (N, C) ArrayLike of covariates (no intercept)
        phenotypes: A list of phenotype names, ordered as the columns of Y
        train_mask: An (N, K) ArrayLike indicating training set status for each set k in 1, ..., K
        test_mask: An (N, K) ArrayLike indicating test set status for each set k in 1, ..., K
        h2_prior: A 1D ArrayLike of prior values for snp heritability
        trait_type: Either "qt" or "bt"
        loocv: A boolean indicating whether to perform LOOCV instead of standard
            cross validation. Ignored for trait_type="qt".

    Returns:
        A dict where keys are chromosomes and values are (N, P) pandas DataFrames
            of level 1 predictions
    """
    ## Record missing phenotypes before validation mean-imputes them
    observed_all = (~jnp.isnan(jnp.asarray(Y, dtype=float))).astype(float)

    ## Validate inputs
    Y, X, train_mask, test_mask, h2_prior, trait = validate_level1_inputs(
        Y, X, phenotypes, train_mask, test_mask, h2_prior, trait_type
    )
    N, P = Y.shape
    C = len(level0_files[phenotypes[0]])

    ## Standardize Y if QT
    if trait == TraitType.QT:
        Q, _ = jnp.linalg.qr(X, mode="reduced")
        Y = stdize(Y - (Q @ (Q.T @ Y)))

    loco_arr = np.zeros(shape=(N, P, C), dtype=Y.dtype)
    all_arr = np.zeros(shape=(N, P), dtype=Y.dtype)
    logger.info("Getting level 1 predictions")
    time_total_start = time.perf_counter()
    with ProgressReporter(Y.shape[1], "phenotypes", logger) as pbar:
        for p in range(P):
            pheno: str = phenotypes[p]
            Zs = [np.asarray(np.load(v), dtype=Y.dtype) for v in level0_files[pheno].values()]
            n_blocks = [z.shape[1] for z in Zs]
            Z = jnp.concatenate(Zs, axis=1)

            if trait == TraitType.BT:
                observed = observed_all[:, p]
                beta_covar = logistic_ridge(X, Y[:, p], jnp.zeros(N), observed, 0, max_iter=50)
                offset = X @ beta_covar

                if not loocv:
                    loco_p, all_p = _ridge_cv_bt(
                        Z,
                        Y[:, p],
                        train_mask,
                        test_mask,
                        offset,
                        observed,
                        h2_prior,
                        n_blocks,
                        memory_mode,
                    )
                else:
                    loco_p, all_p = _ridge_loocv_bt(
                        Z, Y[:, p], offset, observed, h2_prior, n_blocks, memory_mode
                    )

            else:
                loco_p, all_p = _ridge_cv_qt(
                    Z,
                    Y[:, p],
                    train_mask,
                    test_mask,
                    h2_prior,
                    n_blocks,
                    memory_mode,
                )

            loco_arr[:, p, :] = loco_p
            all_arr[:, p] = all_p
            pbar.update(1)

    time_total = str(timedelta(seconds=int(time.perf_counter() - time_total_start)))
    logger.info(f"Step 1 level 1 completed in: {time_total}\n")
    level1_loco = {}
    for i, chrom in enumerate(level0_files[phenotypes[0]].keys()):
        level1_loco[chrom] = DataFrame(loco_arr[:, :, i], columns=Index(phenotypes))

    level1_loco["all"] = DataFrame(all_arr, columns=Index(phenotypes))

    return level1_loco
