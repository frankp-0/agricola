# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Gene-level p-values for cis mapping: permutations with a beta approximation.

As in FastQTL and tensorQTL, each gene's expression (residualized on the covariates) is
permuted, re-residualized and tested against the gene's cis variants, and the smallest
CCT p-value of each permutation is kept. A beta distribution fitted to these minima gives
the gene-level p-value of the observed minimum, and Storey's q-values across genes give
the false discovery rate. The permutations are shared by all genes, as in tensorQTL.

Each ancestry's test gets its own gene-level p-value the same way, from each
permutation's smallest per-ancestry p-value: is there an effect in that ancestry anywhere
in the window. The ancestry-specific genotype columns come from different haplotypes, so
a gene's per-ancestry statistics barely depend on other ancestries' effects, and the
permutation null (no eQTL) applies to them even when other ancestries have an effect.
"""

from typing import cast

import jax.numpy as jnp
import numpy as np
import pandas as pd
from jaxtyping import Array
from scipy.special import betaln
from scipy.stats import FitError, beta

from ...numerical.linear_algebra import stdize
from ...statistics.permutation import (
    permutation_design_lanc,
    permutation_design_nolanc,
    permutation_tests_score,
    permutation_tests_wald,
)
from ...types import TestType
from ..step2.block import _BlockData
from ..step2.config import Step2Config
from ..step2.devices import run_on_devices
from ..step2.memory import available_bytes

# Below this log10 p-value, the beta CDF is replaced by its asymptote (see `_log10p_beta`)
_BETA_SMALL_LOG10P = -300.0

# Storey's lambda: p-values above it are taken to come from null genes
_STOREY_LAMBDA = 0.5


def permutation_indices(n_permutations: int, n_samples: int, seed: int) -> np.ndarray:
    """Sample orders for each permutation, shared by all genes, (n_permutations, N)."""
    rng = np.random.default_rng(seed)
    return rng.permuted(np.tile(np.arange(n_samples), (n_permutations, 1)), axis=1)


def permuted_expression(Y: Array, Q: Array, order: np.ndarray) -> Array:
    """Permuted copies of the expression, re-residualized on the covariates.

    Permuting residualized expression undoes its orthogonality to the covariates, so each
    copy is residualized again and standardized, as the observed expression is.

    Args:
        Y: Expression residualized on the covariates, (N, G).
        Q: Orthonormal basis of the covariates, (N, C).
        order: Sample orders, (R, N).

    Returns:
        The copies, permutation-major: column r * G + g is gene g in permutation r,
        (N, R * G).
    """
    N = order.shape[1]
    Y = jnp.transpose(Y[order], (1, 0, 2)).reshape(N, -1)
    return stdize(Y - Q @ (Q.T @ Y))


def permutation_chunk(
    n_permutations: int, n_genes: int, n_samples: int, B: int, K: int, n_devices: int = 1
) -> int:
    """How many permutations of a block's genes to test at once, at least 1.

    Each device holds, per column (gene and permutation), the permuted expression twice
    while it is formed, (N,), since every device gets a full copy, and for its share of
    the block's variants the kernel's p-values and the minimum's copy of them,
    (B / devices, K + 1). XLA's memory analysis of these stages gives about
    4 * (2N + 2B(K + 1)) bytes per column in float32 on one device; the estimate below uses
    float64 sizes and a margin of 2. Each device may use its share of the memory a step 2
    block may use (see `agricola.pipeline.step2.memory`).

    Args:
        n_permutations: Number of permutations R.
        n_genes: Gene columns per block G.
        n_samples: Number of samples N.
        B: Variants per block.
        K: Number of ancestries.
        n_devices: Number of devices the block's variants are split across.
    """
    variants_per_device = -(-B // n_devices)
    bytes_per_column = 2 * 8 * (2 * n_samples + 2 * variants_per_device * (K + 1))
    budget = available_bytes() // n_devices
    return min(n_permutations, max(1, budget // (bytes_per_column * n_genes)))


def block_minima(
    data: _BlockData, Y: Array, Q: Array, order: np.ndarray, chunk: int, config: Step2Config
) -> np.ndarray:
    """Each permutation's smallest log10 p-value of each test over one block's tested pairs.

    The block's genotypes are adjusted once (`permutation_design_*`), then each chunk of
    permuted copies is tested with the `permutation_tests_*` kernels.

    Args:
        data: The block's genotypes; `reported` marks the tested gene-variant pairs,
            (B, G).
        Y: The block's genes' expression, residualized on the covariates, (N, G).
        Q: Orthonormal basis of the covariates, (N, C).
        order: Sample orders of the permutations, (R, N); R a multiple of chunk.
        chunk: Number of permutations tested at once.
        config: Settings for this run.

    Returns:
        Smallest log10 p-value per gene, permutation and test (the CCT, then the K
        ancestries), +inf where the block has no tested pair, (G, R, K + 1).
    """
    G, L = data.G[:, :, :, 0], data.L[:, :, :, 0]
    allele_G_mask, allele_H_mask = data.allele_G_mask[:, :, 0], data.allele_H_mask[:, 0]
    if config.adjust_lanc:
        args = (G, L, Q, allele_G_mask, allele_H_mask)
        design = cast(tuple, run_on_devices(permutation_design_lanc, args, config.n_devices))
    else:
        args = (G, Q, allele_G_mask, allele_H_mask)
        design = cast(tuple, run_on_devices(permutation_design_nolanc, args, config.n_devices))
    wald = config.test_type == TestType.WALD
    kernel = permutation_tests_wald if wald else permutation_tests_score

    n_genes = Y.shape[1]
    tested = jnp.tile(jnp.asarray(data.reported), (1, chunk))[:, None, :]
    minima = []
    for start in range(0, len(order), chunk):
        Y_perm = permuted_expression(Y, Q, order[start : start + chunk])
        # run_on_devices returns whatever the kernel returns, here (B, K + 1, chunk * G)
        args = (*design, Y_perm, data.N_eff[0])
        log10p = cast(Array, run_on_devices(kernel, args, config.n_devices))
        log10p = jnp.where(tested & ~jnp.isnan(log10p), log10p, jnp.inf).min(axis=0)
        minima.append(np.asarray(log10p).reshape(-1, chunk, n_genes).transpose(2, 1, 0))
    return np.concatenate(minima, axis=1)


def _log10p_beta(log10p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """log10 of the Beta(a, b) CDF at p = 10**log10p, without underflow.

    Below 1e-300 the CDF is replaced by its asymptote p**a / (a * B(a, b)).
    """
    small = log10p < _BETA_SMALL_LOG10P
    with np.errstate(under="ignore"):
        direct = beta.logcdf(10.0 ** np.where(small, 0.0, log10p), a, b) / np.log(10)
    asymptote = a * log10p - (np.log(a) + betaln(a, b)) / np.log(10)
    return np.where(small, asymptote, direct)


def _log10q_storey(log10p: np.ndarray) -> np.ndarray:
    """Storey's q-values in log10 space, with pi0 estimated at lambda = 0.5.

    q_i = pi0 * min over p_j >= p_i of (m * p_j / rank_j), the Benjamini-Hochberg
    adjustment scaled by the estimated proportion of null genes pi0. When no p-value
    exceeds lambda, the estimate is 0, which would make every q-value 0; pi0 is then 1
    (Benjamini-Hochberg), as R's qvalue refuses such data. NaN p-values are left out and
    stay NaN.
    """
    log10q = np.full(log10p.shape, np.nan)
    tested = ~np.isnan(log10p)
    m = tested.sum()
    if m == 0:
        return log10q
    pi0 = min(1.0, np.sum(log10p[tested] > np.log10(_STOREY_LAMBDA)) / (m * (1 - _STOREY_LAMBDA)))
    pi0 = pi0 if pi0 > 0 else 1.0
    order = np.argsort(log10p[tested])
    ranked = log10p[tested][order] + np.log10(m) - np.log10(np.arange(1, m + 1))
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(ranked + np.log10(pi0), 0.0)
    log10q[tested] = q
    return log10q


def gene_pvalues(observed: np.ndarray, minima: np.ndarray) -> pd.DataFrame:
    """Gene-level p-values from the permutation minima.

    Args:
        observed: Each gene's smallest CCT log10 p-value, NaN for untested genes, (G,).
        minima: Each permutation's smallest CCT log10 p-value, +inf where the gene has no
            tested pair, (G, R).

    Returns:
        One row per gene: `LOG10P_PERM`, the empirical p-value (1 + permutations at least
        as extreme) / (1 + R); `BETA_SHAPE1` and `BETA_SHAPE2`, the beta distribution
        fitted to the permutation minima; `LOG10P_BETA`, the observed minimum under that
        distribution; and `LOG10Q`, Storey's q-value of `LOG10P_BETA`. NaN for untested
        genes, and the beta columns NaN where the fit fails (possible with few
        permutations).
    """
    G, R = minima.shape
    shapes = np.full((G, 2), np.nan)
    for g in np.flatnonzero(~np.isnan(observed)):
        p = 10.0 ** minima[g]
        # Fit on p-values strictly inside (0, 1), where the beta likelihood is finite. The
        # fit can fail with few permutations; the beta p-value is then NaN
        try:
            shapes[g] = beta.fit(np.clip(p, 1e-300, 1 - 1e-16), floc=0, fscale=1)[:2]
        except FitError:
            pass
    with np.errstate(invalid="ignore"):
        n_extreme = np.sum(minima <= observed[:, None], axis=1)
    log10p_perm = np.where(np.isnan(observed), np.nan, np.log10((1 + n_extreme) / (1 + R)))
    log10p_beta = np.full(G, np.nan)
    fitted = ~np.isnan(shapes[:, 0])
    log10p_beta[fitted] = _log10p_beta(observed[fitted], shapes[fitted, 0], shapes[fitted, 1])
    return pd.DataFrame(
        {
            "LOG10P_PERM": log10p_perm,
            "BETA_SHAPE1": shapes[:, 0],
            "BETA_SHAPE2": shapes[:, 1],
            "LOG10P_BETA": log10p_beta,
            "LOG10Q": _log10q_storey(log10p_beta),
        }
    )
