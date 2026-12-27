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
from ...models.ridge import ridge_cv
from ...numerical.linear_algebra import stdize
from ...types import TraitType
from ...validation.step1 import validate_level1_inputs
from ..progress import ProgressReporter
from .cross_validation import fold_rows, merge_folds, split_folds

logger = logging.getLogger(__name__)

### ─────────────────────────────────────────────────────────────
### Helpers
### ─────────────────────────────────────────────────────────────


_fit_ridge_cv = jax.jit(ridge_cv)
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
    """Bernoulli log-likelihood of out-of-fold predictions, for each penalty.

    Args:
        Y: Binary phenotype, (N,).
        eta: Out-of-fold linear predictions, one column per penalty, (N, A).
        offset: Offset from the covariate model, (N,).
        observed: Samples with an observed phenotype, (N,), or None for all. Samples
            with a missing phenotype do not contribute.

    Returns:
        The log-likelihood for each penalty, (A,).
    """
    logit = eta + offset[:, None]
    loglik_i = Y[:, None] * logit - softplus(logit)
    if observed is not None:
        loglik_i = loglik_i * observed[:, None]
    return np.sum(loglik_i, axis=0)


def _ridge_penalties(h2_prior: Array, n_columns: int, logistic: bool = False) -> Array:
    """Ridge penalty for each prior SNP heritability, (A,), as in regenie.

    For a logistic (binary trait) model the penalty is the inverse prior variance of the
    effects on the logit scale, where the residual variance is pi^2/3 rather than 1, so it
    is scaled by 3/pi^2 (regenie, Step1_Models.cpp).

    Args:
        h2_prior: Prior values for SNP heritability, on the liability scale for binary
            traits, (A,).
        n_columns: Number of level 0 prediction columns (blocks).
        logistic: Whether the penalties are for a logistic ridge regression.
    """
    penalty = n_columns * (1 - h2_prior) / h2_prior
    return penalty * 3 / np.pi**2 if logistic else penalty


def _load_level0_predictions(files: list[str], dtype) -> tuple[Array, list[int]]:
    """Read one phenotype's level 0 predictions for all chromosomes, side by side.

    The files are copied into one preallocated array, so the predictions are held only
    once on the host before moving to the device.

    Args:
        files: The phenotype's prediction files, one per chromosome, in column order.
        dtype: Data type of the result.

    Returns:
        The predictions, (N, B), and the number of columns from each chromosome.
    """
    shapes = [np.load(f, mmap_mode="r").shape for f in files]  # reads only the headers
    n_blocks = [n for _, n in shapes]
    Z = np.empty((shapes[0][0], sum(n_blocks)), dtype=dtype)
    col0 = 0
    for f, n in zip(files, n_blocks, strict=True):
        Z[:, col0 : col0 + n] = np.load(f)
        col0 += n
    return jnp.asarray(Z), n_blocks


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
    Z_folds: Array, beta: Array, chromosome_mask: NDArray, rows: Array, N: int
) -> Array:
    """Out-of-fold predictions split into each chromosome's contribution.

    Args:
        Z_folds: Level 0 predictions split into folds by `split_folds`, (K, n, B).
        beta: Level 1 coefficients for each penalty and fold, (A, K, B).
        chromosome_mask: From `_chromosome_mask`, (B, C).
        rows: Samples held out in each fold, from `fold_rows`, (K, n).
        N: Number of samples.

    Returns:
        Each sample's prediction from the fold it is held out in, split by chromosome,
        (N, A, C).
    """
    beta_by_chromosome = beta[:, :, :, None] * chromosome_mask[None, None, :, :]
    eta_folds = jnp.einsum("knb,akbc->knac", Z_folds, beta_by_chromosome)
    return merge_folds(eta_folds, rows, N)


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
    Z_folds: Array,
    Y: Array,
    rows: Array,
    h2_prior: Array,
    n_blocks: list[int],
) -> tuple[Array | NDArray, NDArray]:
    """Level 1 ridge regression with K-fold cross-validation, for a quantitative trait.

    Args:
        Z_folds: Level 0 predictions, all chromosomes' blocks side by side, split into
            folds by `split_folds`, (K, n, B).
        Y: Phenotype, (N,).
        rows: Samples held out in each fold, from `fold_rows`, (K, n).
        h2_prior: Prior SNP heritabilities, one ridge penalty each, (A,).
        n_blocks: Number of level 0 columns from each chromosome, in column order.

    Returns:
        The LOCO predictions, (N, C), and the whole-genome prediction, (N,), for the
        penalty chosen by cross-validation.
    """
    B = Z_folds.shape[2]
    alphas = _ridge_penalties(h2_prior, B)

    beta = _fit_ridge_cv(Z_folds, split_folds(Y[:, None], rows), alphas)[..., 0]
    chromosome_mask = _chromosome_mask(n_blocks, B, Z_folds.dtype)
    eta = _cv_chromosome_contributions(Z_folds, beta, chromosome_mask, rows, len(Y))

    # Choose the penalty with the smallest cross-validation error
    eta_all = np.sum(eta, axis=2)
    cv_errors = np.sum((np.asarray(Y)[:, None] - eta_all) ** 2, axis=0)
    return _loco_predictions(eta, eta_all, np.argmin(cv_errors))


def _ridge_cv_bt(
    Z: Array,
    Y: Array,
    train_mask: Array,
    rows: Array,
    offset: Array,
    observed: Array,
    h2_prior: Array,
    n_blocks: list[int],
    memory_mode: str = "standard",
) -> tuple[Array | NDArray, NDArray]:
    """Level 1 logistic ridge regression with K-fold cross-validation, for a binary trait.

    Args:
        Z: Level 0 predictions, all chromosomes' blocks side by side, (N, B).
        Y: Phenotype, (N,).
        train_mask: Training samples of each fold, (N, K).
        rows: Samples held out in each fold, from `fold_rows`, (K, n).
        offset: Offset from the covariate model, (N,).
        observed: Samples with an observed phenotype, (N,). Samples with a missing
            phenotype are excluded from fitting and from the CV criterion, but still
            receive predictions.
        h2_prior: Prior SNP heritabilities, one ridge penalty each, (A,).
        n_blocks: Number of level 0 columns from each chromosome, in column order.
        memory_mode: "standard", "low" or "lowest" (see `MemoryMode`).

    Returns:
        The LOCO predictions, (N, C), and the whole-genome prediction, (N,), for the
        penalty chosen by cross-validation.
        Both are on the linear predictor (logit) scale.
    """
    # Exclude samples with a missing phenotype from fitting
    train_mask = train_mask * observed[:, None]

    _, B = Z.shape
    alphas = _ridge_penalties(h2_prior, B, logistic=True)

    if memory_mode == "lowest":
        beta = logistic_ridge_lowmem_folds(Z, Y, offset, train_mask, alphas)
    elif memory_mode == "low":
        beta = logistic_ridge_lowmem(Z, Y, offset, train_mask, alphas)
    else:
        beta = _fit_logistic_ridge(Z, Y, offset, train_mask, alphas)  # AKB
    chromosome_mask = _chromosome_mask(n_blocks, B, Z.dtype)
    eta = _cv_chromosome_contributions(split_folds(Z, rows), beta, chromosome_mask, rows, len(Y))

    # Choose the penalty with the largest cross-validation log-likelihood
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
    """Level 1 logistic ridge regression with leave-one-out CV, for a binary trait.

    Args:
        Z: Level 0 predictions, all chromosomes' blocks side by side, (N, B).
        Y: Phenotype, (N,).
        offset: Offset from the covariate model, (N,).
        observed: Samples with an observed phenotype, (N,). Samples with a missing
            phenotype are excluded from fitting and from the CV criterion, but still
            receive predictions.
        h2_prior: Prior SNP heritabilities, one ridge penalty each, (A,).
        n_blocks: Number of level 0 columns from each chromosome, in column order.
        memory_mode: "standard", "low" or "lowest" (see `MemoryMode`).

    Returns:
        The LOCO predictions, (N, C), and the whole-genome prediction, (N,), for the
        penalty chosen by leave-one-out cross-validation.
        Both are on the linear predictor (logit) scale.
    """
    _, B = Z.shape
    alphas = _ridge_penalties(h2_prior, B, logistic=True)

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

    # Choose the penalty with the largest leave-one-out log-likelihood
    eta_all = np.sum(eta, axis=2)
    return _loco_predictions(eta, eta_all, np.argmax(_bt_cv_loglik(Y, eta_all, offset, observed)))


### ─────────────────────────────────────────────────────────────
### Entry point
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
    """Fit level 1: combine the level 0 predictions into LOCO predictions per phenotype.

    Args:
        level0_files: Paths to the level 0 predictions, as returned by `level0`.
        Y: Phenotypes, (N, P). Missing values are excluded from binary-trait fits.
        X: Covariates without an intercept, (N, C), or None.
        phenotypes: Phenotype names, in the column order of Y.
        train_mask: Training samples of each fold, (N, K).
        test_mask: Held-out samples of each fold, (N, K).
        h2_prior: Prior SNP heritabilities, one ridge penalty each, (A,).
        trait_type: "qt" or "bt".
        loocv: Use leave-one-out instead of K-fold cross-validation (binary traits
            only; ignored for quantitative traits).
        memory_mode: "standard", "low" or "lowest" (see `MemoryMode`); binary traits
            only.

    Returns:
        Leave-one-chromosome-out predictions: for each chromosome, an (N, P) DataFrame of
        predictions from all other chromosomes, plus "all" for the whole genome.
    """
    # Record missing phenotypes before validation mean-imputes them
    observed_all = (~jnp.isnan(jnp.asarray(Y, dtype=float))).astype(float)

    # Validate inputs
    Y, X, train_mask, test_mask, h2_prior, trait = validate_level1_inputs(
        Y, X, phenotypes, train_mask, test_mask, h2_prior, trait_type
    )
    N, P = Y.shape
    C = len(level0_files[phenotypes[0]])
    rows = fold_rows(test_mask)

    # Standardize Y if QT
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
            Z, n_blocks = _load_level0_predictions(list(level0_files[pheno].values()), Y.dtype)

            if trait == TraitType.BT:
                observed = observed_all[:, p]
                beta_covar = logistic_ridge(X, Y[:, p], jnp.zeros(N), observed, 0, max_iter=50)
                offset = X @ beta_covar

                if not loocv:
                    loco_p, all_p = _ridge_cv_bt(
                        Z=Z,
                        Y=Y[:, p],
                        train_mask=train_mask,
                        rows=rows,
                        offset=offset,
                        observed=observed,
                        h2_prior=h2_prior,
                        n_blocks=n_blocks,
                        memory_mode=memory_mode,
                    )
                else:
                    loco_p, all_p = _ridge_loocv_bt(
                        Z=Z,
                        Y=Y[:, p],
                        offset=offset,
                        observed=observed,
                        h2_prior=h2_prior,
                        n_blocks=n_blocks,
                        memory_mode=memory_mode,
                    )

            else:
                # Only the fold-split copy is needed, so free the other
                Z_folds = split_folds(Z, rows)
                del Z
                loco_p, all_p = _ridge_cv_qt(
                    Z_folds=Z_folds, Y=Y[:, p], rows=rows, h2_prior=h2_prior, n_blocks=n_blocks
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
