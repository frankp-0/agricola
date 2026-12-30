# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""agricola cis: cis-eQTL mapping on the step 2 engine.

Each block of variants is tested against the genes whose cis windows overlap it (see
`pairing.py`), with step 2's quantitative-trait kernels. Expression has no missing
values, so all genes share each variant's design and the kernels map over variants only
(the `*_impute` kernels). Writes every gene-variant pair (nominal results) and each
gene's lead variant, the one with the smallest CCT p-value, with gene-level p-values from
permutations when requested (see `permutations.py`).
"""

import logging
import shutil
import time
from datetime import timedelta
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pyarrow as pa
from jaxtyping import Array, ArrayLike
from lanctools import LancData

from ...numerical.linear_algebra import stdize
from ...types import TestType, TraitType
from ...validation.cis import validate_cis_inputs
from ..progress import ProgressReporter
from ..step2.block import _block_results, _kernel_call, _load_block, _results_table
from ..step2.config import Step2Config
from ..step2.devices import run_on_devices
from ..step2.memory import auto_block_size, lanes_that_fit
from ..step2.null_model import _blocks_by_chromosome, _null_model, _NullModel
from ..writer import ParquetRotatingWriter
from .pairing import _block_genes, _genes_per_variant, _max_block_genes
from .permutations import (
    block_minima,
    gene_pvalues,
    permutation_indices,
    permuted_expression,
    permuted_log10p_cct,
)

logger = logging.getLogger(__name__)


def _cis_block(
    dataset: LancData,
    Y: Array,
    Q: Array,
    genes: pd.DataFrame,
    block: np.ndarray,
    position: np.ndarray,
    window: int,
    n_genes: int,
    idx_sample: Array | None,
    config: Step2Config,
    order: np.ndarray | None = None,
    chunk: int = 1,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None] | None:
    """Test one block of variants against the genes whose windows overlap it.

    Args:
        dataset: Genotype and local-ancestry dataset.
        Y: The chromosome's expression, residualized and centered, (N, G_chr).
        Q: Orthonormal basis of the covariates, (N, C, 1).
        genes: The chromosome's genes (`gene_id`, `tss`), in the column order of Y.
        block: Variant indices of the block, (B,).
        position: The block's variant positions, (B,).
        window: cis window, in base pairs from the TSS.
        n_genes: Number of gene columns per block, after padding.
        idx_sample: Rows of the .psam file to use, (N,), or None for all.
        config: Settings for this run.
        order: Sample orders of the permutations, (R, N), or None for none.
        chunk: Number of permutations tested at once; R must be a multiple of it.

    Returns:
        None if no gene's window overlaps the block. Otherwise one row per tested
        gene-variant pair, the genes' columns in Y (see `_BlockGenes`), and with
        permutations, each gene's smallest CCT log10 p-value per permutation, (G, R).
    """
    paired = _block_genes(position, genes["tss"].to_numpy(), window, n_genes)
    if not paired.in_window.any():
        return None
    gene_ids = genes["gene_id"].to_numpy()[paired.columns].tolist()

    N = Y.shape[0]
    data = _load_block(dataset, block, idx_sample, jnp.ones((N, n_genes)), n_genes, config)
    data = data._replace(reported=data.reported & paired.in_window)
    null = _NullModel(Y=Y[:, paired.columns], Q=Q, offset=None)
    kernel, kernel_args = _kernel_call(data, null, config)
    _, B, K, _ = data.G.shape
    results = _block_results(run_on_devices(kernel, kernel_args, config.n_devices), B, K, n_genes)

    table = _results_table(dataset, block, gene_ids, data, results).to_pandas()
    table = table.rename(columns={"phenotype": "gene_id"})
    tss = dict(zip(genes["gene_id"], genes["tss"], strict=True))
    table["TSS_DISTANCE"] = table["BP"].astype(np.int64) - table["gene_id"].map(tss)
    if order is None:
        return table, paired.columns, None

    minima = []
    for start in range(0, len(order), chunk):
        Y_perm = permuted_expression(Y[:, paired.columns], Q[:, :, 0], order[start : start + chunk])
        kernel, kernel_args = _kernel_call(data, null._replace(Y=Y_perm), config)
        result = run_on_devices(kernel, kernel_args, config.n_devices)
        log10p_cct = permuted_log10p_cct(result, B, n_genes * chunk)
        minima.append(block_minima(log10p_cct, data.reported, n_genes))
    return table, paired.columns, np.concatenate(minima, axis=1)


def _lead_variants(pairs: pd.DataFrame) -> pd.DataFrame:
    """Each gene's lead variant (smallest CCT p-value) and its number of tested variants."""
    pairs = pairs.loc[pairs["LOG10P_CCT"].notna()]
    leads = pairs.loc[pairs.groupby("gene_id", sort=False)["LOG10P_CCT"].idxmin()]
    counts = pairs.groupby("gene_id", sort=False)["LOG10P_CCT"].count()
    return leads.set_index("gene_id").assign(N_VARIANTS=counts).reset_index()


def _cis_chromosome(
    dataset: LancData,
    writer: ParquetRotatingWriter,
    null: _NullModel,
    genes: pd.DataFrame,
    blocks: list[np.ndarray],
    window: int,
    idx_sample: Array | None,
    config: Step2Config,
    order: np.ndarray | None = None,
    lanes: int = 0,
) -> tuple[list[pd.DataFrame], np.ndarray | None]:
    """Test one chromosome's blocks, writing the nominal results.

    Args:
        dataset: Genotype and local-ancestry dataset.
        writer: Writer for the nominal results.
        null: Null model for the chromosome's genes: expression, (N, G_chr), and the
            covariate basis, (N, C, 1).
        genes: The chromosome's genes (`gene_id`, `tss`), in the column order of null.Y.
        blocks: Variant indices of each block.
        window: cis window, in base pairs from the TSS.
        idx_sample: Rows of the .psam file to use, (N,), or None for all.
        config: Settings for this run.
        order: Sample orders of the permutations, (R, N), or None for none.
        lanes: Lanes (variants times phenotypes) that fit in memory at once, which sets
            how many permutations are tested together.

    Returns:
        Each block's lead variant per gene (see `_lead_variants`), and with permutations,
        each gene's smallest CCT log10 p-value per permutation, (G_chr, R).
    """
    positions = [np.asarray(dataset.get_info(block)["BP"], dtype=np.int64) for block in blocks]
    tss = np.asarray(genes["tss"], dtype=np.int64)
    n_genes = _max_block_genes(positions, tss, window)
    minima, chunk = None, 1
    if order is not None:
        R = len(order)
        minima = np.full((len(genes), R), np.inf)
        # Test as many permutations at once as fit, in equal chunks so each compiles once;
        # the last chunk is padded with repeated permutations, which are then dropped
        chunk = min(R, max(1, lanes // (config.block_size * n_genes)))
        n_chunks = -(-R // chunk)
        chunk = -(-R // n_chunks)
        order = np.concatenate([order, order[: n_chunks * chunk - R]])
    leads = []
    for block, position in zip(blocks, positions, strict=True):
        tested = _cis_block(
            dataset,
            null.Y,
            null.Q,
            genes,
            block,
            position,
            window,
            n_genes,
            idx_sample,
            config,
            order,
            chunk,
        )
        if tested is None:
            continue
        table, columns, block_min = tested
        if len(table):
            writer.write(pa.Table.from_pandas(table, preserve_index=False))
            leads.append(_lead_variants(table))
        if minima is not None and block_min is not None:
            np.minimum.at(minima, columns, block_min[:, : minima.shape[1]])
    return leads, minima


def cis(
    datasets: list[LancData],
    Y: ArrayLike,
    X: ArrayLike | None,
    genes: pd.DataFrame,
    outdir: str | Path,
    window: int = 1_000_000,
    test_type: str | TestType = TestType.SCORE,
    chrom: str | None = None,
    B: int | None = None,
    min_ac: int = 1,
    idx_sample: ArrayLike | None = None,
    variants: list[str] | None = None,
    adjust_lanc: bool = True,
    overwrite: bool = True,
    min_ac_g: int | None = None,
    min_ac_h: int | None = None,
    devices: int | None = None,
    permutations: int = 0,
    seed: int = 100,
) -> None:
    """Map cis-eQTLs: test each gene against the variants within its window.

    Writes `outdir/nominal/part-*.parquet`, one row per tested gene-variant pair with the
    step 2 statistics and `TSS_DISTANCE`, and `outdir/genes.parquet`, each gene's lead
    variant (smallest `LOG10P_CCT`) with its number of tested variants (`N_VARIANTS`).
    With permutations, the gene table also has the gene-level p-values (see
    `permutations.gene_pvalues`).

    Args:
        datasets: Genotype and local-ancestry datasets, one per PLINK2 fileset.
        Y: Normalized expression, (N, G), with no missing values.
        X: Covariates without an intercept, such as genetic and expression PCs, (N, C),
            or None.
        genes: One row per column of Y, with `gene_id`, `chrom` and `tss` (base pairs).
        outdir: Output directory.
        window: Test variants within this many base pairs of the TSS.
        test_type: "score" or "wald".
        chrom: Test only this chromosome, or None for all.
        B: Number of variants per block, or None for the largest that fits in memory.
        min_ac: Minimum minor allele count for both the ancestry-specific and the
            homogeneous columns, unless min_ac_g or min_ac_h is given.
        idx_sample: Rows of the .psam file to use, (N,), or None for all.
        variants: Variant IDs to test, or None for all.
        adjust_lanc: Adjust the tests for local ancestry.
        overwrite: Delete outdir first if it exists. Inputs are validated before
            anything is deleted.
        min_ac_g: Minimum minor allele count for the ancestry-specific columns.
        min_ac_h: Minimum minor allele count for the homogeneous column.
        devices: Number of JAX devices to split each block's variants across, or None for
            all of them.
        permutations: Number of permutations for the gene-level p-values, or 0 for none.
            Each costs about as much as the nominal scan.
        seed: Random seed for the permutations.
    """
    min_ac_g = min_ac if min_ac_g is None else min_ac_g
    min_ac_h = min_ac if min_ac_h is None else min_ac_h
    n_available = len(jax.devices())
    n_devices = n_available if devices is None else devices
    if not 1 <= n_devices <= n_available:
        raise ValueError(f"devices must be between 1 and {n_available} (the devices JAX sees).")

    if not isinstance(permutations, int) or permutations < 0:
        raise ValueError(f"permutations must be a non-negative integer, got {permutations}")
    Y, X, genes, idx_sample, test_type_enum = validate_cis_inputs(
        datasets, Y, X, genes, window, B, idx_sample, variants, test_type, min_ac_g, min_ac_h
    )

    # Residualize on the covariates and standardize, as step 2 does for quantitative traits
    Q, _ = jnp.linalg.qr(X, mode="reduced")
    Y = stdize(Y - (Q @ (Q.T @ Y)))
    N = Y.shape[0]

    if B is None:
        # Genes per block are only known once blocks exist; size them by the most genes
        # paired with a single variant, which a block's genes rarely exceed by much
        per_variant = _genes_per_variant(genes, window)
        B = auto_block_size(N, per_variant, len(datasets[0].ancestries), n_devices)
    n_devices = min(n_devices, B)
    K = len(datasets[0].ancestries)
    order = permutation_indices(permutations, N, seed) if permutations else None
    lanes = lanes_that_fit(N, K) if permutations else 0
    minima = np.full((len(genes), permutations), np.inf)

    config = Step2Config(
        trait_type=TraitType.QT,
        test_type=test_type_enum,
        adjust_lanc=adjust_lanc,
        impute=True,
        p_het_threshold=1.0,
        min_ac_g=min_ac_g,
        min_ac_h=min_ac_h,
        block_size=B,
        chrom=chrom,
        variants=variants,
        n_devices=n_devices,
    )

    outdir_path = Path(outdir)
    if overwrite and outdir_path.exists():
        shutil.rmtree(outdir_path)
    outdir_path.mkdir(parents=True, exist_ok=False)

    leads = []
    time_start = time.perf_counter()
    with ParquetRotatingWriter(outdir_path / "nominal", partition_phenotype=False) as writer:
        for dataset in datasets:
            logger.info("Mapping cis-eQTLs in: %s", dataset.plink_prefix + ".pgen")
            blocks_by_chromosome = _blocks_by_chromosome(dataset, config)
            n_blocks = sum(len(blocks) for blocks in blocks_by_chromosome.values())
            with ProgressReporter(n_blocks, "block", logger) as pbar:
                for chrom_name, blocks in blocks_by_chromosome.items():
                    on_chrom = np.asarray(genes["chrom"] == chrom_name)
                    if on_chrom.any():
                        null = _null_model(
                            Y[:, on_chrom], jnp.ones((N, 1)), X, jnp.zeros((N, 1)), config
                        )
                        chrom_genes = pd.DataFrame(genes.loc[on_chrom]).reset_index(drop=True)
                        chrom_leads, chrom_minima = _cis_chromosome(
                            dataset,
                            writer,
                            null,
                            chrom_genes,
                            blocks,
                            window,
                            idx_sample,
                            config,
                            order,
                            lanes,
                        )
                        leads += chrom_leads
                        if chrom_minima is not None:
                            minima[on_chrom] = np.minimum(minima[on_chrom], chrom_minima)
                    pbar.update(len(blocks))

    gene_table = _gene_table(genes, leads)
    if permutations:
        observed = gene_table.reindex(columns=["LOG10P_CCT"]).iloc[:, 0].to_numpy(np.float64)
        gene_table = pd.concat([gene_table, gene_pvalues(observed, minima)], axis=1)
    gene_table.to_parquet(outdir_path / "genes.parquet", index=False)
    elapsed = str(timedelta(seconds=int(time.perf_counter() - time_start)))
    logger.info("cis mapping completed in: %s", elapsed)


def _gene_table(genes: pd.DataFrame, block_leads: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine the blocks' lead variants into one row per gene, with every gene listed."""
    columns = ["gene_id", "chrom", "tss"]
    if not block_leads:
        return genes[columns].assign(N_VARIANTS=0)
    leads = pd.concat(block_leads, ignore_index=True)
    counts = leads.groupby("gene_id", sort=False)["N_VARIANTS"].sum()
    best = leads.loc[leads.groupby("gene_id", sort=False)["LOG10P_CCT"].idxmin()]
    best = best.drop(columns="N_VARIANTS").set_index("gene_id").join(counts)
    table = genes[columns].set_index("gene_id").join(best, how="left").reset_index()
    table["N_VARIANTS"] = table["N_VARIANTS"].fillna(0).astype(np.int64)
    return table
