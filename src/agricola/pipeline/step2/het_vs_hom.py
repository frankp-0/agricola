# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""The het-vs-hom threshold (--p-het-threshold) in step 2.

Het-vs-hom is computed for every variant inside the test kernel and masked by the
threshold, except for the binary score test, where it needs an extra logistic fit per
variant and is computed in a second pass for the selected variants only.
"""

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array
from scipy.stats import chi2

from ...types import TestType
from .block import _BT_FUNCTIONS, _BlockData, _BlockResults, _uses_selected_het_vs_hom
from .config import Step2Config
from .null_model import _NullModel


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
    assert null.offset is not None, "binary traits always have a null-model offset"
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
