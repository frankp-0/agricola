# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Step 2 block stages.

`_step2_block` (in `run.py`) runs these in order for each block of variants: load the
block, choose the test kernel and its inputs, turn the kernel's statistics into log10
p-values, apply the het-vs-hom threshold (`het_vs_hom.py`), and build the output table.
"""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
import pyarrow as pa
from jax import jit, vmap
from jaxtyping import Array, ArrayLike
from lanctools import LancData
from scipy.stats import chi2

from ...io.genotypes import get_geno_lanc_deconv
from ...numerical.rank import project_out, retains_variation
from ...statistics.binary import (
    bt_score_lanc,
    bt_score_lanc_no_diff,
    bt_score_nolanc,
    bt_score_nolanc_no_diff,
    bt_wald_lanc,
    bt_wald_nolanc,
)
from ...statistics.common import KernelResult
from ...statistics.quantitative import (
    qt_score_lanc,
    qt_score_lanc_impute,
    qt_score_nolanc,
    qt_score_nolanc_impute,
    qt_wald_lanc,
    qt_wald_lanc_impute,
    qt_wald_nolanc,
    qt_wald_nolanc_impute,
)
from ...types import TestType, TraitType
from .config import Step2Config
from .null_model import _NullModel

logger = logging.getLogger(__name__)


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
    converged: Array | np.ndarray | None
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
    G, L = get_geno_lanc_deconv(dataset, block, idx_sample)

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


@jit
def _explained_by_covariates(G: Array, M: Array, Q: Array) -> tuple[Array, Array]:
    """Which genotype columns keep independent variation after projecting out covariates.

    A genotype column can lie in the span of the covariates, for example the dosage of a
    variant conditioned on. Its residual in the kernels is then rounding noise, not zero,
    so it must be found here, by the rule in `agricola.numerical.rank` (against each
    column's norm before the projection, over each phenotype's observed samples).

    Args:
        G: Ancestry-specific genotypes, centered over observed samples, (N, B, K, P).
        M: Observed-sample mask, (N, P).
        Q: Orthonormal basis of each phenotype's covariates, (N, C, P).

    Returns:
        For the ancestry-specific columns, (B, K, P), and the homogeneous column, (B, P),
        whether they keep independent variation.
    """
    N, B, K, P = G.shape
    X = jnp.concatenate([G, G.sum(axis=2, keepdims=True)], axis=2) * M[:, None, None, :]
    X = X.reshape(N, B * (K + 1), P)
    residual = vmap(project_out, in_axes=(2, 2), out_axes=2)(X, Q)
    keep = retains_variation(jnp.sum(residual**2, axis=0), jnp.sum(X**2, axis=0))
    keep = keep.reshape(B, K + 1, P)
    return keep[:, :K], keep[:, K]


def _mask_explained_by_covariates(data: _BlockData, Q: Array) -> _BlockData:
    """Mask the genotype columns the covariates explain, through the allele masks.

    The kernels zero masked columns and report NaN for their tests, so a conditioned
    variant's homogeneous test, for example, is NaN rather than a test of rounding noise.

    Args:
        data: The block's genotypes.
        Q: Orthonormal basis of each phenotype's covariates, (N, C, P), or of the shared
            covariates, (N, C, 1). When all phenotypes share the design, the first
            phenotype's basis is used, as in the kernels.
    """
    Q = Q[:, :, : data.G.shape[3]]
    keep_G, keep_H = _explained_by_covariates(data.G, data.M, Q)
    return data._replace(
        allele_G_mask=data.allele_G_mask & keep_G, allele_H_mask=data.allele_H_mask & keep_H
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
    np.savez(path, allow_pickle=True, **payload)
    logger.info("Wrote debug dump of %s inputs to %s", payload["test_func_name"], path)
