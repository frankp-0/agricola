# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Gene-level p-values for cis mapping: permutations with a beta approximation.

As in FastQTL and tensorQTL, each gene's expression (residualized on the covariates) is
permuted, re-residualized and tested against the gene's cis variants, and the smallest
CCT p-value of each permutation is kept. A beta distribution fitted to these minima gives
the gene-level p-value of the observed minimum, and Storey's q-values across genes give
the false discovery rate. The permutations are shared by all genes, as in tensorQTL.
"""

import jax.numpy as jnp
import numpy as np
import pandas as pd
from jaxtyping import Array
from scipy.special import betaln, chdtrc
from scipy.stats import FitError, beta

from ...numerical.linear_algebra import stdize
from ...statistics.common import KernelResult
from ..step2.block import _log10p_cct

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


def permuted_log10p_cct(result: KernelResult, B: int, P: int) -> np.ndarray:
    """CCT log10 p-values of the permuted copies, (B, P).

    As `_block_results` computes them, but from only the het and hom tests that CCT
    combines, and with `chdtrc` in place of `chi2.logsf`: about ten times faster, and as
    accurate for permuted data, whose p-values are far above the 1e-308 where `chdtrc`
    underflows.
    """
    df_het = result.df_het
    if df_het.ndim < 2:
        df_het = np.broadcast_to(df_het[:, None], (B, P))
    with np.errstate(divide="ignore"):
        log10p_het = np.log10(
            chdtrc(np.reshape(df_het, (B, P)), np.reshape(result.chisq_het, (B, P)))
        )
        log10p_hom = np.log10(chdtrc(1, np.reshape(result.chisq_hom, (B, P))))
    return _log10p_cct(log10p_het, log10p_hom)


def block_minima(log10p_cct: np.ndarray, tested: np.ndarray, n_genes: int) -> np.ndarray:
    """Each permuted copy's smallest CCT p-value over the block's tested pairs.

    Args:
        log10p_cct: CCT log10 p-values of the permuted copies (see `permuted_expression`),
            (B, R * G).
        tested: Pairs tested in the observed data, (B, G).
        n_genes: Number of gene columns G.

    Returns:
        Smallest log10 p-value per gene and permutation, +inf where the block has no
        tested pair, (G, R).
    """
    B = log10p_cct.shape[0]
    log10p = log10p_cct.reshape(B, -1, n_genes)
    log10p = np.where(tested[:, None, :] & ~np.isnan(log10p), log10p, np.inf)
    return log10p.min(axis=0).T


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
    adjustment scaled by the estimated proportion of null genes pi0. NaN p-values are
    left out and stay NaN.
    """
    log10q = np.full(log10p.shape, np.nan)
    tested = ~np.isnan(log10p)
    m = tested.sum()
    if m == 0:
        return log10q
    pi0 = min(1.0, np.sum(log10p[tested] > np.log10(_STOREY_LAMBDA)) / (m * (1 - _STOREY_LAMBDA)))
    order = np.argsort(log10p[tested])
    ranked = log10p[tested][order] + np.log10(m) - np.log10(np.arange(1, m + 1))
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(ranked + np.log10(max(pi0, np.finfo(float).tiny)), 0.0)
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
