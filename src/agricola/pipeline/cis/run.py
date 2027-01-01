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
from ..step2.block import (
    _block_results,
    _kernel_call,
    _load_block,
    _mask_explained_by_covariates,
    _results_table,
)
from ..step2.config import Step2Config
from ..step2.devices import run_on_devices
from ..step2.memory import auto_block_size
from ..step2.null_model import _blocks_by_chromosome, _null_model, _NullModel
from ..writer import ParquetRotatingWriter
from .independent import Chromosome, Context, independent_signals
from .pairing import _block_genes, _genes_per_variant, _max_block_genes
from .permutations import block_minima, gene_pvalues, permutation_chunk, permutation_indices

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
    data = _mask_explained_by_covariates(data, Q)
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

    minima = block_minima(data, Y[:, paired.columns], Q[:, :, 0], order, chunk, config)
    return table, paired.columns, minima


def _smallest(pairs: pd.DataFrame, column: str) -> pd.DataFrame:
    """Each gene's row with the smallest value of `column`, ignoring NaN, indexed by gene."""
    pairs = pairs.loc[pairs[column].notna()]
    return pairs.loc[pairs.groupby("gene_id", sort=False)[column].idxmin()].set_index("gene_id")


def _ancestry_leads(pairs: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Each gene's variant with the smallest p-value of each per-ancestry test.

    Args:
        pairs: Gene-variant pairs, with `ID`, and `LEAD_{anc}_LOG10P` or `LOG10P_{anc}`.
        columns: The per-ancestry p-value column of each ancestry in `pairs`.

    Returns:
        `LEAD_{anc}_ID` and `LEAD_{anc}_LOG10P` for each ancestry, indexed by gene.
    """
    leads = []
    for column in columns:
        anc = column.removeprefix("LOG10P_").removeprefix("LEAD_").removesuffix("_LOG10P")
        id_column = "ID" if column.startswith("LOG10P_") else f"LEAD_{anc}_ID"
        best = _smallest(pairs, column)[[id_column, column]]
        leads.append(best.set_axis([f"LEAD_{anc}_ID", f"LEAD_{anc}_LOG10P"], axis=1))
    return pd.concat(leads, axis=1)


def _lead_variants(pairs: pd.DataFrame, ancestries: list[str]) -> pd.DataFrame:
    """Each gene's lead variant (smallest CCT p-value) and its number of tested variants.

    Also each ancestry's own lead, the smallest per-ancestry p-value (see
    `_ancestry_leads`).
    """
    leads = _smallest(pairs, "LOG10P_CCT")
    leads["N_VARIANTS"] = pairs.groupby("gene_id", sort=False)["LOG10P_CCT"].count()
    columns = [f"LOG10P_{anc}" for anc in ancestries]
    return leads.join(_ancestry_leads(pairs, columns), how="outer").reset_index()


def _cis_chromosome(
    dataset: LancData,
    writer: ParquetRotatingWriter | None,
    null: _NullModel,
    genes: pd.DataFrame,
    blocks: list[np.ndarray],
    window: int,
    idx_sample: Array | None,
    config: Step2Config,
    order: np.ndarray | None = None,
) -> tuple[list[pd.DataFrame], np.ndarray | None]:
    """Test one chromosome's blocks, writing the nominal results.

    Args:
        dataset: Genotype and local-ancestry dataset.
        writer: Writer for the nominal results, or None to not write them.
        null: Null model for the chromosome's genes: expression, (N, G_chr), and the
            covariate basis, (N, C, 1).
        genes: The chromosome's genes (`gene_id`, `tss`), in the column order of null.Y.
        blocks: Variant indices of each block.
        window: cis window, in base pairs from the TSS.
        idx_sample: Rows of the .psam file to use, (N,), or None for all.
        config: Settings for this run.
        order: Sample orders of the permutations, (R, N), or None for none.

    Returns:
        Each block's lead variant per gene (see `_lead_variants`), and with permutations,
        each gene's smallest log10 p-value per permutation and test (see
        `permutations.block_minima`), (G_chr, R, K + 1).
    """
    positions = [np.asarray(dataset.get_info(block)["BP"], dtype=np.int64) for block in blocks]
    tss = np.asarray(genes["tss"], dtype=np.int64)
    n_genes = _max_block_genes(positions, tss, window)
    minima, chunk = None, 1
    if order is not None:
        R = len(order)
        minima = np.full((len(genes), R, len(dataset.ancestries) + 1), np.inf)
        # Test as many permutations at once as fit, in equal chunks so each compiles once;
        # the last chunk is padded with repeated permutations, which are then dropped
        N, K = null.Y.shape[0], len(dataset.ancestries)
        chunk = permutation_chunk(R, n_genes, N, config.block_size, K, config.n_devices)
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
            if writer is not None:
                writer.write(pa.Table.from_pandas(table, preserve_index=False))
            leads.append(_lead_variants(table, list(dataset.ancestries)))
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
    independent: bool = False,
    fdr: float = 0.05,
) -> None:
    """Map cis-eQTLs: test each gene against the variants within its window.

    Writes `outdir/nominal/part-*.parquet`, one row per tested gene-variant pair with the
    step 2 statistics and `TSS_DISTANCE`, and `outdir/genes.parquet`, each gene's lead
    variant (smallest `LOG10P_CCT`) with its number of tested variants (`N_VARIANTS`).
    Each gene also gets each ancestry's own lead variant (smallest per-ancestry p-value),
    `LEAD_{anc}_ID` and `LEAD_{anc}_LOG10P`. With permutations, the gene table also has
    the gene-level p-values of the CCT and, with the suffix `_{anc}`, of each ancestry's
    test (see `permutations.gene_pvalues`).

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
        seed: Random seed for the permutations.
        independent: Also find each eGene's independent signals by stepwise
            conditioning (see `independent.py`), written to `outdir/independent.parquet`.
            Requires permutations.
        fdr: False discovery rate defining eGenes for `independent`.
    """
    min_ac_g = min_ac if min_ac_g is None else min_ac_g
    min_ac_h = min_ac if min_ac_h is None else min_ac_h
    n_available = len(jax.devices())
    n_devices = n_available if devices is None else devices
    if not 1 <= n_devices <= n_available:
        raise ValueError(f"devices must be between 1 and {n_available} (the devices JAX sees).")

    if not isinstance(permutations, int) or permutations < 0:
        raise ValueError(f"permutations must be a non-negative integer, got {permutations}")
    if independent and permutations == 0:
        raise ValueError("independent requires permutations")
    if not 0 < fdr <= 1:
        raise ValueError(f"fdr must be in (0, 1], got {fdr}")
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
    order = permutation_indices(permutations, N, seed) if permutations else None
    ancestries = list(datasets[0].ancestries)
    minima = np.full((len(genes), permutations, len(ancestries) + 1), np.inf)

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
    chromosomes: dict[str, Chromosome] = {}
    time_start = time.perf_counter()
    with ParquetRotatingWriter(outdir_path / "nominal", partition_phenotype=False) as writer:
        for dataset in datasets:
            logger.info("Mapping cis-eQTLs in: %s", dataset.plink_prefix + ".pgen")
            blocks_by_chromosome = _blocks_by_chromosome(dataset, config)
            if independent:
                for chrom_name, blocks in blocks_by_chromosome.items():
                    bp = [np.asarray(dataset.get_info(b)["BP"], dtype=np.int64) for b in blocks]
                    first = np.array([p[0] for p in bp])
                    last = np.array([p[-1] for p in bp])
                    chromosomes[chrom_name] = Chromosome(dataset, blocks, first, last)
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
                        )
                        leads += chrom_leads
                        if chrom_minima is not None:
                            minima[on_chrom] = np.minimum(minima[on_chrom], chrom_minima)
                    pbar.update(len(blocks))

    gene_table = _gene_table(genes, leads)
    if permutations:
        gene_table = _with_gene_pvalues(gene_table, minima, ancestries)
    gene_table.to_parquet(outdir_path / "genes.parquet", index=False)
    if independent and order is not None:
        logger.info("Finding independent signals of the eGenes at FDR %g", fdr)
        context = Context(datasets, chromosomes, Y, X, genes, window, idx_sample, config, order)
        signals = independent_signals(context, gene_table, fdr)
        signals.to_parquet(outdir_path / "independent.parquet", index=False)
    elapsed = str(timedelta(seconds=int(time.perf_counter() - time_start)))
    logger.info("cis mapping completed in: %s", elapsed)


def _with_gene_pvalues(
    gene_table: pd.DataFrame, minima: np.ndarray, ancestries: list[str]
) -> pd.DataFrame:
    """The gene table with the gene-level p-values of the CCT and each ancestry's test.

    Args:
        gene_table: One row per gene (see `_gene_table`).
        minima: Each permutation's smallest log10 p-value per gene and test, the CCT
            then each ancestry, (G, R, K + 1).
        ancestries: Ancestry names, (K,).
    """
    observed_columns = ["LOG10P_CCT", *[f"LEAD_{anc}_LOG10P" for anc in ancestries]]
    observed = gene_table.reindex(columns=observed_columns).to_numpy(np.float64)
    parts: list[pd.DataFrame] = [gene_table, gene_pvalues(observed[:, 0], minima[:, :, 0])]
    for k, anc in enumerate(ancestries, start=1):
        pvalues = gene_pvalues(observed[:, k], minima[:, :, k])
        columns = ["LOG10P_PERM", "LOG10P_BETA", "LOG10Q"]
        parts.append(pd.DataFrame(pvalues[columns]).add_suffix(f"_{anc}"))
    return pd.concat(parts, axis=1)


def _gene_table(genes: pd.DataFrame, block_leads: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine the blocks' lead variants into one row per gene, with every gene listed."""
    columns = ["gene_id", "chrom", "tss"]
    if not block_leads:
        return genes[columns].assign(N_VARIANTS=0)
    leads = pd.concat(block_leads, ignore_index=True)
    ancestry = [c for c in leads.columns if c.startswith("LEAD_")]
    counts = pd.Series(leads.groupby("gene_id", sort=False)["N_VARIANTS"].sum())
    best = _smallest(leads, "LOG10P_CCT").drop(columns=["N_VARIANTS", *ancestry]).join(counts)
    lead_columns = [c for c in ancestry if c.endswith("_LOG10P")]
    best = best.join(_ancestry_leads(leads, lead_columns), how="outer")
    table = genes[columns].set_index("gene_id").join(best, how="left").reset_index()
    table["N_VARIANTS"] = table["N_VARIANTS"].fillna(0).astype(np.int64)
    return table
