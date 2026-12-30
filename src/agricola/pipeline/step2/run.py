# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""agricola step 2: single-variant association tests.

Uses whole-genome predictions from step 1 to adjust traits and performs single-variant
association tests. The entry point is the `step2` function; this module orchestrates
the run, and the other modules in this package hold its stages.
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
from ...validation.step2 import validate_step2_inputs
from ..progress import ProgressReporter
from ..writer import ParquetRotatingWriter
from .block import (
    _block_results,
    _dump_test_func_call,
    _kernel_call,
    _load_block,
    _mask_explained_by_covariates,
    _results_table,
)
from .config import Step2Config
from .devices import run_on_devices
from .het_vs_hom import _het_vs_hom
from .memory import auto_block_size
from .null_model import _blocks_by_chromosome, _loco_predictions, _null_model, _NullModel

logger = logging.getLogger(__name__)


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
        dataset: Genotype and local-ancestry dataset.
        null: Null model for the block's chromosome.
        M: Observed-sample mask, (N, P).
        phenotypes: Phenotype names, in the column order of the outcomes.
        block: Variant indices of the block, (B,).
        idx_sample: Rows of the .psam file to use, (N,), or None for all.
        config: Settings for this step 2 run.
        debug_dump_path: If given, write this block's kernel inputs to this .npz file
            for troubleshooting.

    Returns:
        The block's results, one row per reported variant and phenotype.
    """
    P = null.Y.shape[1]
    data = _load_block(dataset, block, idx_sample, M, P, config)
    data = _mask_explained_by_covariates(data, null.Q)
    kernel, kernel_args = _kernel_call(data, null, config)
    if debug_dump_path is not None:
        _dump_test_func_call(debug_dump_path, kernel, kernel_args, block, config)

    _, B, K, _ = data.G.shape
    results = _block_results(run_on_devices(kernel, kernel_args, config.n_devices), B, K, P)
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
    """Run step 2 for one dataset, chromosome by chromosome and block by block.

    Args:
        dataset: Genotype and local-ancestry dataset.
        writer: Writer that receives each block's results.
        Y: Phenotypes, prepared by `step2`, (N, P).
        M: Observed-sample mask, (N, P).
        step1_predictions: LOCO predictions as NumPy arrays by chromosome, (N, P) each,
            or None.
        X: Covariates with an intercept, (N, C).
        idx_sample: Rows of the .psam file to use, (N,), or None for all.
        phenotypes: Phenotype names, in the column order of Y.
        config: Settings for this step 2 run.
        debug_dump_path: If given, write the first block's kernel inputs to this .npz
            file for troubleshooting.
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
    B: int | None = None,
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
    devices: int | None = None,
    debug_dump_path: str | Path | None = None,
) -> None:
    """Run step 2: local-ancestry-aware association tests, written as Parquet files.

    Args:
        datasets: Genotype and local-ancestry datasets, one per PLINK2 fileset (e.g. one
            per chromosome).
        Y: Phenotypes, (N, P). Missing values are NaN.
        X: Covariates without an intercept, (N, C), or None.
        step1_predictions: LOCO predictions from `step1`: (N, P) DataFrames keyed by
            chromosome, plus "all". None skips conditioning on whole-genome regression.
        outdir: Output directory. Results are written as
            `outdir/{phenotype}/part-*.parquet` when `partition_phenotype` is True, or as
            `outdir/part-*.parquet` with a `phenotype` column otherwise. An empty
            `_SUCCESS` file is written when step 2 completes.
        phenotypes: Phenotype names, in the column order of Y.
        trait_type: "qt" or "bt".
        test_type: "score" or "wald".
        chrom: Test only this chromosome, or None for all.
        B: Number of variants read and tested at once, or None for the largest that
            fits in memory (see `memory.py`).
        min_ac: Minimum minor allele count for both the ancestry-specific and the
            homogeneous columns, unless min_ac_g or min_ac_h is given.
        idx_sample: Rows of the .psam file to use, (N,), or None for all.
        variants: Variant IDs to test, or None for all.
        adjust_lanc: Adjust the tests for local ancestry.
        impute: Mean-impute missing phenotypes (quantitative traits only). Much faster;
            set automatically when no values are missing.
        overwrite: Delete outdir first if it exists. Inputs are validated before
            anything is deleted.
        partition_phenotype: Write one subdirectory per phenotype.
        max_rows: Rows per phenotype to buffer before writing a file. Defaults to
            5000000 / number of phenotypes.
        p_het_threshold: Report the het-vs-hom test only where P_HET is at most this
            value; 0 never reports it and 1 always does.
        min_ac_g: Minimum minor allele count for the ancestry-specific columns.
        min_ac_h: Minimum minor allele count for the homogeneous column.
        devices: Number of JAX devices to split each block's variants across, or None
            for all of them. On CPU, JAX sees one device unless more are configured
            (`jax_num_cpu_devices`), which the command line does.
        debug_dump_path: Developer option: write the first block's kernel inputs, kernel
            name and settings to this .npz file for troubleshooting.
    """
    if not 0 <= p_het_threshold <= 1:
        raise ValueError("p_het_threshold must be in [0, 1].")
    if min_ac_g is None:
        min_ac_g = min_ac
    if min_ac_h is None:
        min_ac_h = min_ac
    if min_ac_g < 0 or min_ac_h < 0:
        raise ValueError("min_ac_g and min_ac_h must be non-negative.")
    n_available = len(jax.devices())
    n_devices = n_available if devices is None else devices
    if not 1 <= n_devices <= n_available:
        raise ValueError(f"devices must be between 1 and {n_available} (the devices JAX sees).")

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

    # Adjust phenotype for covariates to match step 1
    if trait_type_enum == TraitType.QT:
        Q, _ = jnp.linalg.qr(X, mode="reduced")
        Y = stdize(Y - (Q @ (Q.T @ Y)))
        if (M == 1).all():
            impute = True
    elif impute:
        raise ValueError("impute must be False for binary traits")
    if B is None:
        B = auto_block_size(Y.shape[0], Y.shape[1], len(datasets[0].ancestries), n_devices)
    # A block cannot use more devices than it has variants: padding would add work and memory
    n_devices = min(n_devices, B)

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
        n_devices=n_devices,
    )

    # Create writer, only once the inputs are known to be valid, so an invalid call
    # never deletes or replaces existing results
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
