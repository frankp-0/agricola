# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Independent cis-eQTL signals per eGene, by forward-backward stepwise conditioning.

As in tensorQTL's `cis_independent` (the GTEx procedure): the threshold is the largest
gene-level p-value (`LOG10P_BETA`) among the eGenes. Starting from each eGene's lead
variant, the forward pass rescans the gene's window conditioning on the variants selected
so far, with new permutations and beta fit, and adds the new lead while its gene-level
p-value passes the threshold. With more than one variant selected, the backward pass
rescans once per variant, conditioning on all the others, and keeps a signal where that
scan's lead passes, reporting that lead.

Conditioning adds the variants' dosages to the gene's covariates, so each rescan is cis
mapping of one gene with its own covariates. A conditioned variant's homogeneous column
is then explained by the covariates, so it cannot be selected again.
"""

from collections.abc import Callable
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
import pandas as pd
from jaxtyping import Array
from lanctools import LancData

from ...io.genotypes import condition_dosages
from ...numerical.linear_algebra import stdize
from ...numerical.rank import rank_aware_basis
from ..step2.config import Step2Config
from ..step2.null_model import _null_model

Scan = Callable[[list[str]], pd.Series | None]


class Chromosome(NamedTuple):
    """One chromosome's dataset and blocks, from the main scan."""

    dataset: LancData
    blocks: list[np.ndarray]
    """Variant indices of each block."""
    first: np.ndarray
    """Position of each block's first variant, (n_blocks,)."""
    last: np.ndarray
    """Position of each block's last variant, (n_blocks,)."""


class Context(NamedTuple):
    """What a rescan of one gene needs from the main scan."""

    datasets: list[LancData]
    chromosomes: dict[str, Chromosome]
    Y: Array
    """Expression residualized on the covariates and standardized, (N, G)."""
    X: Array
    """Covariates with an intercept, standardized, (N, C)."""
    genes: pd.DataFrame
    """Genes (`gene_id`, `chrom`, `tss`), in the column order of Y."""
    window: int
    idx_sample: Array | None
    config: Step2Config
    order: np.ndarray
    """Sample orders of the permutations, (R, N)."""


def _signals(scan: Scan, lead: pd.Series, threshold: float) -> list[pd.Series]:
    """An eGene's independent signals, by forward selection then backward elimination.

    Args:
        scan: The gene's lead variant and its gene-level p-value (`ID`, `LOG10P_BETA`)
            when conditioning on the given variants, or None if nothing is tested.
        lead: The gene's lead variant without conditioning.
        threshold: Largest log10 gene-level p-value of a signal.

    Returns:
        One row per signal, in the order of selection.
    """
    selected = [lead]
    while True:
        row = scan([str(r["ID"]) for r in selected])
        if row is None or not row["LOG10P_BETA"] <= threshold:
            break
        selected.append(row)
    if len(selected) == 1:
        return selected
    signals = []
    for k in range(len(selected)):
        row = scan([str(r["ID"]) for j, r in enumerate(selected) if j != k])
        if row is not None and row["LOG10P_BETA"] <= threshold:
            signals.append(row)
    return signals


def _scan(context: Context, g: int, conditioning: list[str]) -> pd.Series | None:
    """Rescan gene g conditioning on the given variants (see `_signals`).

    Returns:
        The gene's row of the gene table for this scan, with its gene-level p-values, or
        None if no variant in its window is tested.
    """
    from .run import _cis_chromosome, _gene_table, _with_gene_pvalues

    gene = pd.DataFrame(context.genes.iloc[[g]]).reset_index(drop=True)
    chromosome = context.chromosomes.get(str(gene.at[0, "chrom"]))
    if chromosome is None:
        return None
    tss = int(np.asarray(gene["tss"])[0])
    near = (chromosome.last >= tss - context.window) & (chromosome.first <= tss + context.window)
    blocks = [block for block, keep in zip(chromosome.blocks, near, strict=True) if keep]

    N = context.Y.shape[0]
    idx = None if context.idx_sample is None else np.asarray(context.idx_sample)
    dosages = condition_dosages(context.datasets, conditioning, idx)
    X = jnp.concatenate([context.X, stdize(jnp.asarray(dosages, context.X.dtype))], axis=1)
    Q, _ = rank_aware_basis(X)
    y = context.Y[:, [g]]
    y = stdize(y - Q @ (Q.T @ y))
    null = _null_model(y, jnp.ones((N, 1)), X, jnp.zeros((N, 1)), context.config)
    leads, minima = _cis_chromosome(
        chromosome.dataset,
        None,
        null,
        gene,
        blocks,
        context.window,
        context.idx_sample,
        context.config,
        context.order,
    )
    if not leads or minima is None:
        return None
    table = _with_gene_pvalues(
        _gene_table(gene, leads), minima, list(chromosome.dataset.ancestries)
    )
    row = table.iloc[0]
    return None if pd.isna(row["LOG10P_CCT"]) else row


def independent_signals(context: Context, gene_table: pd.DataFrame, fdr: float) -> pd.DataFrame:
    """Independent signals of every eGene at the given false discovery rate.

    Args:
        context: What the rescans need from the main scan.
        gene_table: The main scan's gene table, with gene-level p-values, in the order of
            `context.genes`.
        fdr: eGenes are the genes with a q-value (`LOG10Q`) at most this, as in tensorQTL.

    Returns:
        One row per signal: the gene, its `RANK` (order of selection), and the lead
        variant's fields and gene-level p-values from the scan conditioned on the
        gene's other signals. q-value columns are dropped, as each scan has one gene.
    """
    egenes = gene_table.index[gene_table["LOG10Q"] <= np.log10(fdr)]
    threshold = float(gene_table.loc[egenes, "LOG10P_BETA"].max())
    records = []
    for g in egenes:
        signals = _signals(
            lambda conditioning, g=g: _scan(context, int(g), conditioning),
            gene_table.loc[g],
            threshold,
        )
        records += [{**row.to_dict(), "RANK": rank} for rank, row in enumerate(signals, 1)]
    if not records:
        return pd.DataFrame(columns=["gene_id", "RANK"])
    table = pd.DataFrame(records).infer_objects()
    table = table.drop(columns=[c for c in table.columns if c.startswith("LOG10Q")])
    columns = ["gene_id", "RANK", *[c for c in table.columns if c not in ("gene_id", "RANK")]]
    return pd.DataFrame(table[columns])
