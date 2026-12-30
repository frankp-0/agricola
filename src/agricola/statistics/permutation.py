# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Kernels for testing many permuted copies of the outcome against a block of variants.

The quantitative-trait kernels (`quantitative.py`) residualize the outcome on each
variant's local ancestry, an (N, P) array per variant. The genotypes adjusted for the
covariates and local ancestry (Gl, Hl) are orthogonal to the local-ancestry basis QL,
so the same statistics follow from GlᵀY, HlᵀY and QLᵀY alone:

- Gᵀ r_L = GlᵀY, and ‖r_L‖² = ‖Y‖² - ‖QLᵀY‖², where r_L is Y residualized on QL;
- the Wald residual sums of squares subtract the fitted parts, UᵀA⁻¹U and U_H²/HlᵀHl.

The `permutation_design_*` kernels adjust each variant's genotypes once, and the
`permutation_tests_*` kernels then test any number of outcome columns with these products.
They compute the Cauchy combination of the het and hom tests and the per-ancestry tests,
in the arithmetic of the outcome (float32 by default), which suits permuted outcomes:
their p-values are moderate. The results equal those of the shared-design (`*_impute`)
quantitative kernels.

Kernel arguments, for one variant (K ancestries, N samples, C covariates, P columns):

- G: Ancestry-specific allele dosages, centered, (N, K).
- L: Local ancestry counts without the first ancestry, centered, (N, K-1).
- Q: Orthonormal basis of the covariates, (N, C).
- allele_G_mask, allele_H_mask: Columns passing the minor allele count filter, (K,)
  and ().
- Y: Outcome columns, each residualized on the covariates, (N, P).
- N_eff: Number of samples, ().
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jaxtyping import Array

from .common import (
    adj_by_lanc,
    apply_allele_masks,
    make_blockwise,
    masked_inv,
    prep_geno,
    prep_lanc_geno,
)


class PermutationDesign(NamedTuple):
    """One variant's genotypes adjusted for the covariates (and local ancestry)."""

    Gl: Array
    """Adjusted ancestry-specific columns, zero where masked, (N, K)."""
    Hl: Array
    """Adjusted homogeneous column, zero where masked, (N,)."""
    QL: Array
    """Orthonormal local-ancestry basis, zero columns where dropped; zeros without the
    local-ancestry adjustment, (N, K-1) or (N, 1)."""
    GtG_inv: Array
    """Inverse of GlᵀGl, identity rows for masked columns, (K, K)."""
    HtH: Array
    """HlᵀHl, ()."""
    G_mask: Array
    """Testable ancestry-specific columns, (K,)."""
    H_mask: Array
    """Whether the homogeneous column is testable, ()."""
    rank_L: Array
    """Rank of the local-ancestry basis, ()."""


def _design_lanc(G, L, Q, allele_G_mask, allele_H_mask) -> PermutationDesign:
    """Design adjusted for the covariates and local ancestry, as `_qt_*_lanc` adjust it."""
    G, L, H = prep_lanc_geno(G, L, Q)
    QL, G, Gl, G_mask, H, Hl, H_mask = adj_by_lanc(G, H, L)
    _, _, G_mask, H_mask = apply_allele_masks(G, H, G_mask, H_mask, allele_G_mask, allele_H_mask)
    Gl = Gl * G_mask
    Hl = Hl * H_mask
    rank_L = jnp.sum(jnp.sum(QL**2, axis=0) > 0)
    return PermutationDesign(
        Gl, Hl, QL, masked_inv(Gl.T @ Gl, G_mask), jnp.sum(Hl**2), G_mask, H_mask, rank_L
    )


def _design_nolanc(G, Q, allele_G_mask, allele_H_mask) -> PermutationDesign:
    """Design adjusted for the covariates only, as `_qt_*_nolanc` adjust it."""
    G, H = prep_geno(G, Q)
    G_mask = jnp.sum(G**2, axis=0) > 0
    G = G * G_mask[None, :]
    H_mask = jnp.sum(H**2, axis=0) > 0
    G, H, G_mask, H_mask = apply_allele_masks(G, H, G_mask, H_mask, allele_G_mask, allele_H_mask)
    QL = jnp.zeros((G.shape[0], 1), G.dtype)
    return PermutationDesign(
        G, H, QL, masked_inv(G.T @ G, G_mask), jnp.sum(H**2), G_mask, H_mask, jnp.array(0)
    )


def _chi2_tails(x: Array, df: Array | int, max_df: int) -> tuple[Array, Array]:
    """Upper and lower tail probabilities of a chi-square with integer df in 1..max_df.

    Closed forms with exp, erf and erfc, much faster than the incomplete gamma functions:
    for even df, p = exp(-x/2) * sum over r < df/2 of (x/2)^r / r!; for odd df,
    p = erfc(sqrt(x/2)) + exp(-x/2) * sqrt(2x/pi) * sum over 1 <= r <= (df-1)/2 of
    x^(r-1) / (1 * 3 * ... * (2r - 1)). The lower tail q is exact for df 1 and 2
    (erf and -expm1) and 1 - p otherwise, where it matters less: the het statistic is
    near zero only when the hom statistic is too, so their terms do not cancel.

    Returns:
        p and q, with NaN where df is outside 1..max_df.
    """
    h = x / 2
    e = jnp.exp(-h)
    p = q = jnp.full_like(x, jnp.nan)
    even_term, even_sum = e, jnp.zeros_like(x)
    odd_term, odd_sum = e * jnp.sqrt(2 * x / jnp.pi), jax.scipy.special.erfc(jnp.sqrt(h))
    for d in range(1, max_df + 1):
        if d % 2:
            if d > 1:
                odd_sum = odd_sum + odd_term
                odd_term = odd_term * x / d
            p = jnp.where(df == d, odd_sum, p)
        else:
            even_sum = even_sum + even_term
            even_term = even_term * h / (d // 2)
            p = jnp.where(df == d, even_sum, p)
    q = jnp.where(df == 1, jax.scipy.special.erf(jnp.sqrt(h)), 1 - p)
    q = jnp.where(df == 2, -jnp.expm1(-h), q)
    return p, jnp.where(jnp.isnan(p), jnp.nan, q)


def _cauchy(p: Array, q: Array) -> Array:
    """cot(pi * p) = tan(pi * (0.5 - p)), the Cauchy transform of a p-value p = 1 - q.

    Above p = 0.5 it uses cot(pi * p) = -cot(pi * q), with q computed directly as the lower
    tail. In float32, 1 - p loses most digits for p near 1, where the transform is large
    and may nearly cancel the other test's; and pi * p for p = 1 rounds above pi, giving
    a large positive cotangent instead of -inf.
    """
    return jnp.where(p <= 0.5, 1 / jnp.tan(jnp.pi * p), -1 / jnp.tan(jnp.pi * q))


def _log10p_cct(chisq_het: Array, df_het: Array | int, chisq_hom: Array, max_df: int) -> Array:
    """log10 of the equal-weight Cauchy combination of the het and hom p-values.

    The direct formula, accurate for p-values well within the floating-point range;
    `agricola.pipeline.step2.block._log10p_cct` handles arbitrarily small ones.
    """
    T = 0.5 * (
        _cauchy(*_chi2_tails(chisq_het, df_het, max_df)) + _cauchy(*_chi2_tails(chisq_hom, 1, 1))
    )
    p = jnp.where(T > 0, jnp.arctan(1 / T) / jnp.pi, 0.5 - jnp.arctan(T) / jnp.pi)
    return jnp.log10(p)


def _tests(Gl, Hl, QL, GtG_inv, HtH, G_mask, H_mask, rank_L, Y, N_eff, wald: bool) -> Array:
    """log10 p-values of one variant against each outcome column, (K + 1, P).

    Rows are the CCT and the K per-ancestry tests, NaN where a test is masked. The first
    eight arguments are the fields of the variant's `PermutationDesign`.
    """
    U = Gl.T @ Y
    U_H = Hl @ Y
    # ‖r_L‖², the residual sum of squares of Y on the local-ancestry basis
    ssr = jnp.sum(Y**2, axis=0) - jnp.sum((QL.T @ Y) ** 2, axis=0)
    fit_het = jnp.sum(U * (GtG_inv @ U), axis=0)
    fit_hom = U_H**2 / HtH
    df_het = jnp.sum(G_mask)
    if wald:
        mse_het = (ssr - fit_het) / (N_eff - rank_L - df_het)
        mse_hom = (ssr - fit_hom) / (N_eff - rank_L - H_mask)
    else:
        mse_het = mse_hom = ssr / (N_eff - rank_L)
    chisq_het = jnp.where(df_het > 0, fit_het / mse_het, jnp.nan)
    chisq_hom = jnp.where(H_mask, fit_hom / mse_hom, jnp.nan)
    beta = GtG_inv @ U
    chisq_anc = beta**2 / jnp.diagonal(GtG_inv)[:, None] / mse_het
    chisq_anc = jnp.where(G_mask[:, None], chisq_anc, jnp.nan)
    log10p_cct = _log10p_cct(chisq_het, df_het, chisq_hom, Gl.shape[1])
    log10p_anc = jnp.log10(_chi2_tails(chisq_anc, 1, 1)[0])
    return jnp.concatenate([log10p_cct[None], log10p_anc])


# Block-wise kernels: designs for a block of B variants, (G and L with variants on axis 1),
# and the log10 p-values of each variant against each column of Y, (B, K + 1, P)
permutation_design_lanc = make_blockwise(_design_lanc, (1, 1, None, 0, 0))
permutation_design_nolanc = make_blockwise(_design_nolanc, (1, None, 0, 0))
_TEST_AXES = (0,) * len(PermutationDesign._fields) + (None, None)
permutation_tests_score = make_blockwise(partial(_tests, wald=False), _TEST_AXES)
permutation_tests_wald = make_blockwise(partial(_tests, wald=True), _TEST_AXES)
