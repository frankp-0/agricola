# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Pairing variant blocks with the genes whose cis windows overlap them.

A gene is paired with a variant when the variant lies within `window` base pairs of the
gene's transcription start site (TSS). Each block is tested against the genes paired with
any of its variants. The gene count is padded to the same number for every block on a
chromosome, so the kernels compile once; padded columns and pairs outside a gene's window
are masked out.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd


class _BlockGenes(NamedTuple):
    """The genes one block of B variants is tested against, padded to a fixed count G."""

    columns: np.ndarray
    """Column of each tested gene in the chromosome's expression matrix, (G,). Padding
    repeats a real column."""
    in_window: np.ndarray
    """Whether each variant lies in each gene's window; False for padding, (B, G)."""


def _overlapping_genes(position: np.ndarray, tss: np.ndarray, window: int) -> np.ndarray:
    """Genes whose window contains at least one of the given variants.

    Args:
        position: Variant positions, sorted, (B,).
        tss: Gene TSS positions, (G_chr,).
        window: Distance from the TSS, in base pairs.

    Returns:
        The genes' columns, in TSS order.
    """
    lo = np.searchsorted(position, tss - window, side="left")
    hi = np.searchsorted(position, tss + window, side="right")
    overlapping = np.flatnonzero(hi > lo)
    return overlapping[np.argsort(tss[overlapping], kind="stable")]


def _genes_per_variant(genes: pd.DataFrame, window: int) -> int:
    """The most genes any single variant can be paired with, at least 1.

    Args:
        genes: Genes with `chrom` and `tss`.
        window: Distance from the TSS, in base pairs.
    """
    most = 1
    for _, chrom_genes in genes.groupby("chrom"):
        tss = np.sort(chrom_genes["tss"].to_numpy())
        # Genes whose TSS lies within 2 * window of each other share a variant
        in_reach = np.searchsorted(tss, tss + 2 * window, side="right") - np.arange(len(tss))
        most = max(most, int(in_reach.max()))
    return most


def _max_block_genes(blocks_position: list[np.ndarray], tss: np.ndarray, window: int) -> int:
    """The largest number of genes any block is paired with, at least 1."""
    counts = [len(_overlapping_genes(p, tss, window)) for p in blocks_position]
    return max([1, *counts])


def _block_genes(position: np.ndarray, tss: np.ndarray, window: int, n_genes: int) -> _BlockGenes:
    """The genes one block is tested against, padded to `n_genes`.

    Args:
        position: The block's variant positions, sorted, (B,).
        tss: TSS positions of the chromosome's genes, (G_chr,).
        window: Distance from the TSS, in base pairs.
        n_genes: Number of gene columns after padding, from `_max_block_genes`.
    """
    columns = _overlapping_genes(position, tss, window)
    n_real = len(columns)
    padding = np.full(n_genes - n_real, columns[0] if n_real else 0)
    in_window = np.abs(position[:, None] - tss[columns][None, :]) <= window
    in_window = np.concatenate([in_window, np.zeros((len(position), len(padding)), bool)], 1)
    return _BlockGenes(columns=np.concatenate([columns, padding]).astype(int), in_window=in_window)
