# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""agricola step 2 tests.

This module uses whole-genome predictions from steps 0/1 to adjust traits and
perform single variant association tests. The entry-point is the `step2` function.
"""

import logging
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pyarrow as pa
from jax import jit, vmap
from jaxtyping import Array, ArrayLike
from lanctools import LancData
from scipy.stats import chi2

from ..io.genotypes import get_geno_lanc_deconv
from ..io.variants import get_variant_indices, group_variant_indices_by_chromosome
from ..models.logistic import logistic_ridge_with_convergence
from ..numerical.linear_algebra import stdize
from ..numerical.rank import rank_aware_basis
from ..statistics.binary import (
    bt_score_lanc,
    bt_score_lanc_no_diff,
    bt_score_nolanc,
    bt_score_nolanc_no_diff,
    bt_wald_lanc,
    bt_wald_nolanc,
)
from ..statistics.common import KernelResult
from ..statistics.quantitative import (
    qt_score_lanc,
    qt_score_lanc_impute,
    qt_score_nolanc,
    qt_score_nolanc_impute,
    qt_wald_lanc,
    qt_wald_lanc_impute,
    qt_wald_nolanc,
    qt_wald_nolanc_impute,
)
from ..types import TestType, TraitType
from ..validation.inputs import validate_step2_inputs
from .progress import ProgressReporter
from .writer import ParquetRotatingWriter

logger = logging.getLogger(__name__)


### ─────────────────────────────────────────────────────────────
### Settings
### ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Step2Config:
    """Settings for one step 2 run, fixed once the inputs are validated.

    `step2` builds this from its arguments, after resolving defaults and validating
    inputs, and passes it to the internal functions instead of separate arguments.

    Attributes:
        trait_type: Quantitative (qt) or binary (bt) traits.
        test_type: Score or Wald tests.
        adjust_lanc: Whether tests adjust for local ancestry.
        impute: Whether missing phenotypes are mean-imputed (quantitative traits only).
            Set automatically when no phenotype values are missing.
        p_het_threshold: Report the het-vs-hom test only where P_HET is at most this
            value; 0 never reports it and 1 always does.
        min_ac_g: Minimum minor allele count for ancestry-specific genotype columns.
        min_ac_h: Minimum minor allele count for the homogeneous genotype column.
        block_size: Maximum number of variants read and tested at once.
        chrom: Test only this chromosome, or None for all.
        variants: Test only these variant IDs, or None for all.
    """

    trait_type: TraitType
    test_type: TestType
    adjust_lanc: bool
    impute: bool
    p_het_threshold: float
    min_ac_g: int
    min_ac_h: int
    block_size: int
    chrom: str | None = None
    variants: list[str] | None = None


### ─────────────────────────────────────────────────────────────
### Test kernels
### ─────────────────────────────────────────────────────────────


_QT_FUNCTIONS = {
    (TestType.SCORE, True, False): qt_score_lanc,
    (TestType.SCORE, True, True): qt_score_lanc_impute,
    (TestType.WALD, True, False): qt_wald_lanc,
    (TestType.WALD, True, True): qt_wald_lanc_impute,
    (TestType.SCORE, False, False): qt_score_nolanc,
    (TestType.SCORE, False, True): qt_score_nolanc_impute,
    (TestType.WALD, False, False): qt_wald_nolanc,
    (TestType.WALD, False, True): qt_wald_nolanc_impute,
}

_BT_FUNCTIONS = {
    (TestType.SCORE, True): bt_score_lanc,
    (TestType.WALD, True): bt_wald_lanc,
    (TestType.SCORE, False): bt_score_nolanc,
    (TestType.WALD, False): bt_wald_nolanc,
}


### ─────────────────────────────────────────────────────────────
### Chromosome setup
### ─────────────────────────────────────────────────────────────
#
# Before testing a chromosome's blocks, `_step2_dataset` fits the null model they all
# share: the outcomes conditioned on the step 1 predictions for that chromosome, the
# covariate basis, and for binary traits the logistic offset.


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


### ─────────────────────────────────────────────────────────────
### Block stages
### ─────────────────────────────────────────────────────────────
#
# `_step2_block` runs these in order: load the block, choose the test kernel and its
# inputs, turn the kernel's statistics into log10 p-values, apply the het-vs-hom
# threshold, and build the output table.


class _BlockData(NamedTuple):
    """Genotypes for one block of B variants, prepared for testing."""

    G: Array
    """Ancestry-specific genotypes, centered over observed samples, (N, B, K, P)."""
    L: Array
    """Local ancestry without the first ancestry, centered the same way, (N, B, K-1, P)."""
    M: Array
    """Observed-sample mask, (N, P), or (N, 1) when imputing."""
    N_eff: Array
    """Number of observed samples per phenotype, (P,)."""
    af_lanc: Array
    """Allele frequency on each ancestry, (B, K, P)."""
    prop_lanc: Array
    """Proportion of haplotypes from each ancestry, (B, K, P)."""
    allele_G_mask: Array
    """Ancestry-specific columns passing the minor allele count filter, (B, K, P)."""
    allele_H_mask: Array
    """Homogeneous columns passing the minor allele count filter, (B, P)."""
    reported: np.ndarray
    """Variants written to the output: any column passes the filter, (B, P)."""


class _BlockResults(NamedTuple):
    """Effect estimates and log10 p-values for one block of B variants and P phenotypes."""

    beta_het: Array
    """Ancestry-specific effects, (B, K, P)."""
    beta_hom: Array
    """Homogeneous effect, (B, P)."""
    log10p_het: np.ndarray
    """Joint test of the ancestry-specific effects, (B, P)."""
    log10p_hom: np.ndarray
    """Test of the homogeneous effect, (B, P)."""
    log10p_cct: np.ndarray
    """Cauchy combination of the het and hom tests, (B, P)."""
    log10p_anc: np.ndarray
    """Per-ancestry tests, (B, K, P)."""
    log10p_het_vs_hom: Array
    """Het-vs-hom test, NaN where not computed or not reported, (B, P)."""
    converged: np.ndarray | None
    """Binary traits: whether all logistic fits converged, (B, P). None for
    quantitative traits."""


def _uses_selected_het_vs_hom(config: Step2Config) -> bool:
    """Whether het-vs-hom is computed only for selected variants, in a second pass.

    Het-vs-hom is computed for every variant inside the test kernel and then masked
    by the threshold, except for the binary score test with a threshold below 1: there
    it needs an extra logistic fit per variant, so the kernel skips it and
    `_selected_het_vs_hom` computes it only for the selected variants.
    """
    return (
        config.trait_type == TraitType.BT
        and config.test_type == TestType.SCORE
        and config.p_het_threshold < 1
    )


@jit
def _prep_block(G, L, M, min_ac_g, min_ac_h):
    """Center genotypes over observed samples and compute per-ancestry allele summaries.

    Returns the centered G and L (L without its first ancestry), M, the observed sample
    count, allele frequency and haplotype proportion per ancestry, and the minor allele
    count masks for the ancestry-specific and homogeneous columns.
    """
    N_eff = jnp.sum(M, axis=0)
    GM = G[:, :, :, None] * M[:, None, None, :]
    LM = L[:, :, :, None] * M[:, None, None, :]
    ac = GM.sum(axis=0)
    lac = LM.sum(axis=0)
    af_lanc = ac / lac
    prop_lanc = lac / N_eff[None, None, :] / 2
    L = L[:, :, 1:]
    LM = LM[:, :, 1:, :]
    G = G[:, :, :, None] - GM.sum(axis=0) / N_eff
    L = L[:, :, :, None] - LM.sum(axis=0) / N_eff
    minor_ac = jnp.minimum(ac, lac - ac)
    minor_ac_hom = jnp.minimum(ac.sum(axis=1), lac.sum(axis=1) - ac.sum(axis=1))
    allele_G_mask = minor_ac >= min_ac_g
    allele_H_mask = minor_ac_hom >= min_ac_h
    return G, L, M, N_eff, af_lanc, prop_lanc, allele_G_mask, allele_H_mask


def _load_block(
    dataset: LancData,
    block: np.ndarray,
    idx_sample: Array | None,
    M: Array,
    n_phenotypes: int,
    config: Step2Config,
) -> _BlockData:
    """Read a block of genotypes and local ancestry and apply the allele count filters."""
    G, L = get_geno_lanc_deconv(dataset, block)
    if idx_sample is not None:
        G = G[idx_sample]
        L = L[idx_sample]

    if config.impute:
        M = M[:, 0][:, None]
    G, L, M, N_eff, af_lanc, prop_lanc, allele_G_mask, allele_H_mask = _prep_block(
        G, L, M, config.min_ac_g, config.min_ac_h
    )

    n_variants = G.shape[1]
    reported = np.broadcast_to(
        np.asarray(allele_G_mask.any(axis=1) | allele_H_mask), (n_variants, n_phenotypes)
    )
    return _BlockData(
        G=G,
        L=L,
        M=M,
        N_eff=jnp.broadcast_to(N_eff, (n_phenotypes)),
        af_lanc=af_lanc,
        prop_lanc=prop_lanc,
        allele_G_mask=allele_G_mask,
        allele_H_mask=allele_H_mask,
        reported=reported,
    )


def _kernel_call(data: _BlockData, null: _NullModel, config: Step2Config) -> tuple[Callable, tuple]:
    """Choose the test kernel for this run and assemble its positional arguments."""
    Y = null.Y
    G, L, Q_, N_eff = data.G, data.L, null.Q, data.N_eff
    allele_G_mask, allele_H_mask = data.allele_G_mask, data.allele_H_mask

    if config.trait_type == TraitType.QT:
        if config.impute:
            # With imputed phenotypes all phenotypes share one design
            G, L, Q_, N_eff = G[:, :, :, 0], L[:, :, :, 0], Q_[:, :, 0], N_eff[0]
            allele_G_mask, allele_H_mask = allele_G_mask[:, :, 0], allele_H_mask[:, 0]
        if config.adjust_lanc:
            args = (G, L, Y, Q_, N_eff, allele_G_mask, allele_H_mask)
        else:
            args = (G, Y, Q_, N_eff, allele_G_mask, allele_H_mask)
        return _QT_FUNCTIONS[(config.test_type, config.adjust_lanc, config.impute)], args

    if config.adjust_lanc:
        args = (G, L, Y, Q_, null.offset, data.M, allele_G_mask, allele_H_mask)
    else:
        args = (G, Y, Q_, null.offset, data.M, allele_G_mask, allele_H_mask)
    if _uses_selected_het_vs_hom(config):
        kernel = bt_score_lanc_no_diff if config.adjust_lanc else bt_score_nolanc_no_diff
    else:
        kernel = _BT_FUNCTIONS[(config.test_type, config.adjust_lanc)]
    return kernel, args


# Below this log10 p-value, tan(pi * (0.5 - p)) is replaced by its asymptote 1 / (pi * p).
_CCT_SMALL_LOG10P = -15.0
_LOG10_PI = np.log10(np.pi)


def _log10p_cct(log10p_het: ArrayLike, log10p_hom: ArrayLike) -> np.ndarray:
    """Equal-weight Cauchy combination test of two p-values, in log10 space.

    Computes log10 of p = 1/2 - arctan(T)/pi, where T = sum_i 0.5 * tan(pi * (0.5 - p_i)),
    without materializing tiny p-values. For p_i below 1e-15 the term
    tan(pi * (0.5 - p_i)) is replaced by its asymptote 1 / (pi * p_i). All terms are
    scaled by 10**-shift, where shift is the largest such -log10(p_i), so that
    p-values below the float64 range do not overflow. For T > 0 the identity
    1/2 - arctan(T)/pi = arctan(1/T)/pi avoids the cancellation in the direct form,
    and for very large T, p = 1 / (pi * T).

    Args:
        log10p_het: Array of log10 p-values for the heterogeneous model
        log10p_hom: Array of log10 p-values for the homogeneous model (same shape)

    Returns:
        Array of log10 combined p-values. NaN inputs propagate to NaN outputs.
    """
    log10p = np.stack(
        [np.asarray(log10p_het, dtype=np.float64), np.asarray(log10p_hom, dtype=np.float64)]
    )
    small = log10p < _CCT_SMALL_LOG10P
    shift = np.max(np.where(small, -log10p, 0.0), axis=0)

    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        # tan(pi * (0.5 - p)) == 1 / tan(pi * p), which keeps full precision as p -> 0.
        scaled_terms = np.where(
            small,
            10.0 ** (-log10p - shift) / np.pi,
            10.0**-shift / np.tan(np.pi * 10.0**log10p),
        )
        scaled_T = 0.5 * np.sum(scaled_terms, axis=0)  # T = scaled_T * 10**shift
        log10_T = shift + np.log10(scaled_T)
        large_T = (scaled_T > 0) & (log10_T > -_CCT_SMALL_LOG10P)

        T = np.where(large_T, 1.0, scaled_T * 10.0**shift)
        p_moderate = np.where(T > 0, np.arctan(1.0 / T) / np.pi, 0.5 - np.arctan(T) / np.pi)
        log10p_cct = np.where(large_T, -log10_T - _LOG10_PI, np.log10(p_moderate))

    # A p-value of exactly zero dominates the combination.
    return np.where(np.any(log10p == -np.inf, axis=0), -np.inf, log10p_cct)


def _block_results(result: KernelResult, B: int, K: int, P: int) -> _BlockResults:
    """Convert a kernel's chi-square statistics into effect estimates and log10 p-values."""
    chisq_diff = jnp.reshape(result.chisq_diff, (B, P))
    df_diff = result.df_diff
    if df_diff.ndim == 1:
        df_diff = df_diff[:, None]
    log10p_het_vs_hom = chi2.logsf(chisq_diff, df_diff) / np.log(10)

    chisq_hom = jnp.reshape(result.chisq_hom, (B, P))
    chisq_anc = jnp.reshape(result.chisq_anc, (B, K, P))
    df_het = result.df_het
    if df_het.ndim < 2:
        df_het = jnp.broadcast_to(df_het[:, None], (B, P))
    df_het = jnp.reshape(df_het, (B, P))
    chisq_het = jnp.reshape(result.chisq_het, (B, P))

    log10p_het = chi2.logsf(chisq_het, df_het) / np.log(10)
    log10p_hom = chi2.logsf(chisq_hom, 1) / np.log(10)
    return _BlockResults(
        beta_het=jnp.reshape(result.beta_het, (B, K, P)),
        beta_hom=jnp.reshape(result.beta_hom, (B, P)),
        log10p_het=log10p_het,
        log10p_hom=log10p_hom,
        log10p_cct=_log10p_cct(log10p_het, log10p_hom),
        log10p_anc=chi2.logsf(chisq_anc, 1) / np.log(10),
        log10p_het_vs_hom=log10p_het_vs_hom,
        converged=result.converged,
    )


def _het_vs_hom(
    results: _BlockResults, data: _BlockData, null: _NullModel, config: Step2Config
) -> _BlockResults:
    """Apply --p-het-threshold: report het-vs-hom only where P_HET is at most it."""
    if _uses_selected_het_vs_hom(config):
        return _selected_het_vs_hom(results, data, null, config)
    if config.p_het_threshold == 1:
        return results
    B, P = results.log10p_het.shape
    selected = (
        jnp.zeros((B, P), dtype=bool)
        if config.p_het_threshold == 0
        else results.log10p_het <= np.log10(config.p_het_threshold)
    )
    return results._replace(
        log10p_het_vs_hom=jnp.where(selected, results.log10p_het_vs_hom, jnp.nan)
    )


# The binary score test computes het-vs-hom only for variants selected by
# --p-het-threshold. They are processed in chunks of this fixed size so the kernel
# compiles once, however many variants are selected.
_SELECTED_CHUNK_SIZE = 16


def _fixed_size_chunks(idx: np.ndarray, size: int):
    """Split indices into chunks of exactly `size`.

    The last chunk is padded by repeating its last index; callers keep only the first
    `n_real` results of each chunk.

    Args:
        idx: Indices to split, (n,).
        size: Chunk size.

    Yields:
        (chunk, n_real): the padded chunk, (size,), and how many of its entries are real.
    """
    for start in range(0, len(idx), size):
        real = idx[start : start + size]
        yield np.pad(real, (0, size - len(real)), mode="edge"), len(real)


def _selected_diff_args(
    G: Array,
    L: Array,
    Y: Array,
    Q: Array,
    offset: Array,
    M: Array,
    allele_G_mask: Array,
    allele_H_mask: Array,
    variant_idx: np.ndarray,
    phenotype_idx: int,
    adjust_lanc: bool,
) -> tuple[Array, ...]:
    """Build single-phenotype binary score test inputs for a selected variant subset."""
    phenotype = slice(phenotype_idx, phenotype_idx + 1)
    if adjust_lanc:
        return (
            G[:, variant_idx, :, phenotype],
            L[:, variant_idx, :, phenotype],
            Y[:, phenotype],
            Q[:, :, phenotype],
            offset[:, phenotype],
            M[:, phenotype],
            allele_G_mask[variant_idx, :, phenotype],
            allele_H_mask[variant_idx, phenotype],
        )
    return (
        G[:, variant_idx, :, phenotype],
        Y[:, phenotype],
        Q[:, :, phenotype],
        offset[:, phenotype],
        M[:, phenotype],
        allele_G_mask[variant_idx, :, phenotype],
        allele_H_mask[variant_idx, phenotype],
    )


def _selected_het_vs_hom(
    results: _BlockResults, data: _BlockData, null: _NullModel, config: Step2Config
) -> _BlockResults:
    """Binary score test: compute het-vs-hom for the selected variants only.

    A variant is selected when P_HET is at most the threshold and, with local-ancestry
    adjustment, its first-pass logistic fit converged. Selected variants go through
    the full kernel in fixed-size chunks (see `_SELECTED_CHUNK_SIZE`).
    """
    B, P = results.log10p_het.shape
    selected = (
        np.zeros((B, P), dtype=bool)
        if config.p_het_threshold == 0
        else np.asarray(results.log10p_het <= np.log10(config.p_het_threshold))
    )
    if config.adjust_lanc:
        selected &= np.asarray(results.converged, dtype=bool)

    log10p_het_vs_hom = np.full((B, P), np.nan, dtype=results.log10p_het.dtype)
    converged = np.array(
        np.broadcast_to(np.asarray(results.converged, dtype=bool), (B, P)), copy=True
    )
    kernel = _BT_FUNCTIONS[(TestType.SCORE, config.adjust_lanc)]
    for phenotype_idx in range(P):
        selected_idx = np.flatnonzero(selected[:, phenotype_idx])
        for chunk, n_real in _fixed_size_chunks(selected_idx, _SELECTED_CHUNK_SIZE):
            args = _selected_diff_args(
                data.G,
                data.L,
                null.Y,
                null.Q,
                null.offset,
                data.M,
                data.allele_G_mask,
                data.allele_H_mask,
                chunk,
                phenotype_idx,
                config.adjust_lanc,
            )
            result = kernel(*args)
            variant_idx = chunk[:n_real]
            chisq_diff = np.asarray(result.chisq_diff).reshape(-1)[:n_real]
            df_diff = np.asarray(result.df_diff).reshape(-1)[:n_real]
            log10p_het_vs_hom[variant_idx, phenotype_idx] = chi2.logsf(
                chisq_diff, df_diff
            ) / np.log(10)
            converged[variant_idx, phenotype_idx] = np.asarray(
                result.converged, dtype=bool
            ).reshape(-1)[:n_real]
    return results._replace(log10p_het_vs_hom=log10p_het_vs_hom, converged=converged)


def _results_table(
    dataset: LancData,
    block: np.ndarray,
    phenotypes: list[str],
    data: _BlockData,
    results: _BlockResults,
) -> pa.Table:
    """Build the output table: one row per reported variant and phenotype."""
    B, K = data.af_lanc.shape[:2]
    P = len(phenotypes)
    ancestries = dataset.ancestries
    # (column names, values of shape (B, n_columns, P))
    groups = [
        (["N"], np.broadcast_to(data.N_eff, (B, 1, P))),
        ([f"AF_{a}" for a in ancestries], np.broadcast_to(data.af_lanc, (B, K, P))),
        ([f"LA_PROP_{a}" for a in ancestries], np.broadcast_to(data.prop_lanc, (B, K, P))),
        ([f"BETA_{a}" for a in ancestries], results.beta_het),
        (["BETA_HOM"], results.beta_hom[:, None, :]),
        (["LOG10P_HET"], results.log10p_het[:, None, :]),
        (["LOG10P_HOM"], results.log10p_hom[:, None, :]),
        (["LOG10P_CCT"], results.log10p_cct[:, None, :]),
        ([f"LOG10P_{a}" for a in ancestries], results.log10p_anc),
        (["LOG10P_HET_VS_HOM"], results.log10p_het_vs_hom[:, None, :]),
        # LOG10P_LRT is a deprecated duplicate of LOG10P_HET_VS_HOM
        (["LOG10P_LRT"], results.log10p_het_vs_hom[:, None, :]),
    ]
    colnames = [name for names, _ in groups for name in names]
    values = np.concatenate([group_values for _, group_values in groups], axis=1)
    converged = None if results.converged is None else np.asarray(results.converged)

    variant_info = dataset.get_info(block)
    tables = []
    for i, phenotype in enumerate(phenotypes):
        rows = data.reported[:, i]
        info = pa.Table.from_pandas(variant_info[rows].reset_index(drop=True), preserve_index=False)
        columns = {name: info[name] for name in info.column_names}
        for j, name in enumerate(colnames):
            columns[name] = pa.array(values[rows, j, i])
        if converged is not None:
            columns["CONVERGED"] = pa.array(converged[rows, i])
        columns["phenotype"] = pa.array([phenotype] * rows.sum(), type=pa.string())
        tables.append(pa.table(columns))
    return pa.concat_tables(tables)


### ─────────────────────────────────────────────────────────────
### Orchestration
### ─────────────────────────────────────────────────────────────


def _step2_block(
    dataset: LancData,
    null: _NullModel,
    M: Array,
    phenotypes: list[str],
    block: np.ndarray,
    idx_sample: Array | None,
    config: Step2Config,
    debug_dump_path: str | Path | None = None,
) -> pa.Table:
    """Run step 2 for a single block of variants.

    Args:
        dataset: A LancData object
        null: The null model for this block's chromosome
        M: A (N, P) mask for missing values in the phenotypes/covariates
        phenotypes: A list of phenotype names
        block: A (B,) array of variant indices
        idx_sample: An optional numpy array with ordered indices of samples (in
            the psam file) to retain
        config: Settings for this step 2 run
        debug_dump_path: If provided, write the exact arguments passed to the
            selected statistics kernel for this block to an .npz file, for
            troubleshooting. Intended for developer use on a single block.

    Returns:
        The block's results, one row per reported variant and phenotype.
    """
    P = null.Y.shape[1]
    data = _load_block(dataset, block, idx_sample, M, P, config)
    kernel, kernel_args = _kernel_call(data, null, config)
    if debug_dump_path is not None:
        _dump_test_func_call(debug_dump_path, kernel, kernel_args, block, config)

    _, B, K, _ = data.G.shape
    results = _block_results(kernel(*kernel_args), B, K, P)
    results = _het_vs_hom(results, data, null, config)
    return _results_table(dataset, block, phenotypes, data, results)


def _step2_dataset(
    dataset: LancData,
    writer: ParquetRotatingWriter,
    Y: Array,
    M: Array,
    step1_predictions: dict[str, np.ndarray] | None,
    X: Array,
    idx_sample: Array | None,
    phenotypes: list[str],
    config: Step2Config,
    debug_dump_path: str | Path | None = None,
) -> None:
    """Run step 2 for a single dataset

    Args:
        dataset: A LancData object
        writer: A Parquet writer
        Y: A (N, P) jax array of outcomes
        M: A (N, P) mask for missing values in the phenotypes/covariates
        step1_predictions: A dict of (N,P) pandas DataFrames containing LOCO predictions
        X: A (N, C) jax array of covariates
        idx_sample: An optional numpy array with ordered indices of samples (in
            the psam file) to retain
        phenotypes: A list of phenotype names
        config: Settings for this step 2 run
        debug_dump_path: If provided, write the exact arguments passed to the
            selected statistics kernel for only the first block processed to an
            .npz file, for troubleshooting
    """
    blocks_by_chromosome = _blocks_by_chromosome(dataset, config)
    n_blocks = sum(len(blocks) for blocks in blocks_by_chromosome.values())

    with ProgressReporter(n_blocks, "block", logger) as pbar:
        for chrom, blocks in blocks_by_chromosome.items():
            loco_predictions = _loco_predictions(step1_predictions, chrom, Y)
            null = _null_model(Y, M, X, loco_predictions, config)
            for block in blocks:
                result_table = _step2_block(
                    dataset=dataset,
                    null=null,
                    M=M,
                    phenotypes=phenotypes,
                    block=block,
                    idx_sample=idx_sample,
                    config=config,
                    debug_dump_path=debug_dump_path,
                )
                debug_dump_path = None  # only dump the first block processed
                writer.write(result_table)
                pbar.update(1)


def step2(
    datasets: list[LancData],
    Y: ArrayLike,
    X: ArrayLike | None,
    step1_predictions: dict[str, pd.DataFrame] | None,
    outdir: str | Path,
    phenotypes: list[str],
    trait_type: str | TraitType = TraitType.QT,
    test_type: str | TestType = TestType.SCORE,
    chrom: str | None = None,
    B: int = 1000,
    min_ac: int = 1,
    idx_sample: ArrayLike | None = None,
    variants: list[str] | None = None,
    adjust_lanc: bool = True,
    impute: bool = False,
    overwrite: bool = True,
    partition_phenotype: bool = True,
    max_rows: int | None = None,
    p_het_threshold: float = 1.0,
    min_ac_g: int | None = None,
    min_ac_h: int | None = None,
    debug_dump_path: str | Path | None = None,
) -> None:
    """Perform agricola step 2

    Args:
        datasets: A list of LancData objects (either single object or one
            per-chromosome)
        Y: A (N, P) jax array of outcomes
        X: A (N, C) jax array of covariates
        step1_predictions: A dict with LOCO linear predictions from step 1, as returned
            by `step1`. Keys are chromosomes (plus "all") and values are (N, P) pandas
            DataFrames. Pass None to skip conditioning on whole-genome regression.
        outdir: Directory for Parquet output. Results are written as
            `outdir/{phenotype}/part-*.parquet` when `partition_phenotype` is True, or
            as `outdir/part-*.parquet` with a `phenotype` column otherwise. An empty
            `_SUCCESS` file is written when step 2 completes.
        phenotypes: A list of phenotype names
        trait_type: either "qt" or "bt"
        test_type: Either "score" or "wald"
        B: The block size (max number of variants to read at once)
        min_ac: legacy minimum minor allele count used for both models when the
            model-specific thresholds are not supplied
        min_ac_g: minimum minor allele count for ancestry-specific genotype columns.
            Defaults to min_ac.
        min_ac_h: minimum minor allele count for the homogeneous genotype column.
            Defaults to min_ac.
        idx_sample: An optional numpy array with ordered indices of samples (in
            the psam file) to retain
        variants: An optional list of variant IDs to retain
        adjust_lanc: A boolean indicating whether to adjust tests for local ancestry
        impute: Whether to impute the phenotype. Much faster, but only available
            for qt traits. If all phenotypes are non-missing, this is ignored.
        p_het_threshold: Only report the heterogeneous-versus-homogeneous
            difference test for pairs with P_HET at or below this threshold.
            Set to zero to never report the test.
        overwrite: Whether to overwrite the outdir if it already exists
        partition_phenotype: Whether to partition output parquet files by phenotype
        max_rows: Max number of rows/variants per phenotype to keep in memory
            before writing an output file. Defaults to 5000000 / len(phenotypes)
        debug_dump_path: Developer option. If provided, write the exact
            arguments passed to the selected statistics kernel (`test_func`) for
            the very first variant block processed to an .npz file, for
            troubleshooting. The file also stores the kernel's function name and
            block-level metadata (variant indices, trait/test type, etc.).
    """
    if not 0 <= p_het_threshold <= 1:
        raise ValueError("p_het_threshold must be in [0, 1].")
    if min_ac_g is None:
        min_ac_g = min_ac
    if min_ac_h is None:
        min_ac_h = min_ac
    if min_ac_g < 0 or min_ac_h < 0:
        raise ValueError("min_ac_g and min_ac_h must be non-negative.")

    if impute:
        M = jnp.ones(shape=jnp.asarray(Y).shape)
    else:
        M = (~jnp.isnan(jnp.asarray(Y))).astype(float)

    Y, X, step1_predictions_np, idx_sample, test_type_enum, trait_type_enum = validate_step2_inputs(
        datasets,
        Y,
        X,
        phenotypes,
        step1_predictions,
        B,
        idx_sample,
        variants,
        test_type,
        trait_type,
    )

    ## Adjust phenotype for covariates to match step 1
    if trait_type_enum == TraitType.QT:
        Q, _ = jnp.linalg.qr(X, mode="reduced")
        Y = stdize(Y - (Q @ (Q.T @ Y)))
        if (M == 1).all():
            impute = True
    elif impute:
        raise ValueError("impute must be False for binary traits")

    config = Step2Config(
        trait_type=trait_type_enum,
        test_type=test_type_enum,
        adjust_lanc=adjust_lanc,
        impute=impute,
        p_het_threshold=p_het_threshold,
        min_ac_g=min_ac_g,
        min_ac_h=min_ac_h,
        block_size=B,
        chrom=chrom,
        variants=variants,
    )

    ## Create writer, only once the inputs are known to be valid, so an invalid call
    ## never deletes or replaces existing results
    outdir_path = Path(outdir)
    if overwrite and outdir_path.exists():
        shutil.rmtree(outdir_path)

    if max_rows:
        max_rows_total = max_rows * len(phenotypes)
    else:
        max_rows_total = 5000000

    with ParquetRotatingWriter(outdir_path, partition_phenotype, max_rows_total) as writer:
        time_total_start = time.perf_counter()
        for dataset in datasets:
            pgen_path = dataset.plink_prefix + ".pgen"
            logger.info("Testing associations for file: %s", pgen_path)

            time_ds_start = time.perf_counter()
            _step2_dataset(
                dataset=dataset,
                writer=writer,
                Y=Y,
                M=M,
                step1_predictions=step1_predictions_np,
                X=X,
                idx_sample=idx_sample,
                phenotypes=phenotypes,
                config=config,
                debug_dump_path=debug_dump_path,
            )
            debug_dump_path = None  # only dump the first block of the first dataset
            time_ds = str(timedelta(seconds=int(time.perf_counter() - time_ds_start)))
            logger.info("Elapsed time: %s", time_ds)

        time_total = str(timedelta(seconds=int(time.perf_counter() - time_total_start)))
        logger.info("Step 2 completed in: %s", time_total)


### ─────────────────────────────────────────────────────────────
### Debugging
### ─────────────────────────────────────────────────────────────


def _dump_test_func_call(
    path: str | Path,
    test_func: Callable,
    test_args: tuple,
    block: np.ndarray,
    config: Step2Config,
) -> None:
    """Write a statistics kernel call to an .npz file for troubleshooting.

    Saves the positional arguments passed to a `test_func` (e.g. `qt_score_lanc`) as
    `arg_0`, `arg_1`, ..., with the function name (`test_func_name`), the block's
    variant indices and the run settings, so that the exact call can be reloaded and
    re-run in isolation outside of the full step-2 pipeline.

    Args:
        path: Output .npz file path
        test_func: The statistics kernel that was called
        test_args: The positional arguments passed to `test_func`
        block: The block's variant indices, (B,)
        config: Settings for this step 2 run
    """
    path = Path(path)
    payload = {f"arg_{i}": np.asarray(arg) for i, arg in enumerate(test_args)}
    payload["test_func_name"] = np.array(getattr(test_func, "__name__", str(test_func)))
    metadata = {
        "block": block,
        "trait_type": config.trait_type.value,
        "test_type": config.test_type.value,
        "adjust_lanc": config.adjust_lanc,
        "impute": config.impute,
    }
    payload.update({key: np.asarray(value) for key, value in metadata.items()})
    np.savez(path, **payload)
    logger.info("Wrote debug dump of %s inputs to %s", payload["test_func_name"], path)
