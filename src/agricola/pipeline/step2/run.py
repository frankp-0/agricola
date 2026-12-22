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

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pyarrow as pa
from jaxtyping import Array, ArrayLike
from lanctools import LancData

from ...numerical.linear_algebra import stdize
from ...types import TestType, TraitType
from ...validation.inputs import validate_step2_inputs
from ..progress import ProgressReporter
from ..writer import ParquetRotatingWriter
from .block import _block_results, _dump_test_func_call, _kernel_call, _load_block, _results_table
from .config import Step2Config
from .het_vs_hom import _het_vs_hom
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
        dataset: A LancData object
        null: The null model for this block's chromosome
        M: A (N, P) mask for missing values in the phenotypes/covariates
        phenotypes: A list of phenotype names
        block: A (B,) array of variant indices
        idx_sample: An optional numpy array with ordered indices of samples (in
            the psam file) to retain
        config: Settings for this step 2 run
        debug_dump_path: If provided, write the exact arguments passed to the
            selected statistics kernel for this block to an .npz file, for
            troubleshooting. Intended for developer use on a single block.

    Returns:
        The block's results, one row per reported variant and phenotype.
    """
    P = null.Y.shape[1]
    data = _load_block(dataset, block, idx_sample, M, P, config)
    kernel, kernel_args = _kernel_call(data, null, config)
    if debug_dump_path is not None:
        _dump_test_func_call(debug_dump_path, kernel, kernel_args, block, config)

    _, B, K, _ = data.G.shape
    results = _block_results(kernel(*kernel_args), B, K, P)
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
    """Run step 2 for a single dataset

    Args:
        dataset: A LancData object
        writer: A Parquet writer
        Y: A (N, P) jax array of outcomes
        M: A (N, P) mask for missing values in the phenotypes/covariates
        step1_predictions: A dict of (N,P) pandas DataFrames containing LOCO predictions
        X: A (N, C) jax array of covariates
        idx_sample: An optional numpy array with ordered indices of samples (in
            the psam file) to retain
        phenotypes: A list of phenotype names
        config: Settings for this step 2 run
        debug_dump_path: If provided, write the exact arguments passed to the
            selected statistics kernel for only the first block processed to an
            .npz file, for troubleshooting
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
    B: int = 1000,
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
    debug_dump_path: str | Path | None = None,
) -> None:
    """Perform agricola step 2

    Args:
        datasets: A list of LancData objects (either single object or one
            per-chromosome)
        Y: A (N, P) jax array of outcomes
        X: A (N, C) jax array of covariates
        step1_predictions: A dict with LOCO linear predictions from step 1, as returned
            by `step1`. Keys are chromosomes (plus "all") and values are (N, P) pandas
            DataFrames. Pass None to skip conditioning on whole-genome regression.
        outdir: Directory for Parquet output. Results are written as
            `outdir/{phenotype}/part-*.parquet` when `partition_phenotype` is True, or
            as `outdir/part-*.parquet` with a `phenotype` column otherwise. An empty
            `_SUCCESS` file is written when step 2 completes.
        phenotypes: A list of phenotype names
        trait_type: either "qt" or "bt"
        test_type: Either "score" or "wald"
        B: The block size (max number of variants to read at once)
        min_ac: legacy minimum minor allele count used for both models when the
            model-specific thresholds are not supplied
        min_ac_g: minimum minor allele count for ancestry-specific genotype columns.
            Defaults to min_ac.
        min_ac_h: minimum minor allele count for the homogeneous genotype column.
            Defaults to min_ac.
        idx_sample: An optional numpy array with ordered indices of samples (in
            the psam file) to retain
        variants: An optional list of variant IDs to retain
        adjust_lanc: A boolean indicating whether to adjust tests for local ancestry
        impute: Whether to impute the phenotype. Much faster, but only available
            for qt traits. If all phenotypes are non-missing, this is ignored.
        p_het_threshold: Only report the heterogeneous-versus-homogeneous
            difference test for pairs with P_HET at or below this threshold.
            Set to zero to never report the test.
        overwrite: Whether to overwrite the outdir if it already exists
        partition_phenotype: Whether to partition output parquet files by phenotype
        max_rows: Max number of rows/variants per phenotype to keep in memory
            before writing an output file. Defaults to 5000000 / len(phenotypes)
        debug_dump_path: Developer option. If provided, write the exact
            arguments passed to the selected statistics kernel (`test_func`) for
            the very first variant block processed to an .npz file, for
            troubleshooting. The file also stores the kernel's function name and
            block-level metadata (variant indices, trait/test type, etc.).
    """
    if not 0 <= p_het_threshold <= 1:
        raise ValueError("p_het_threshold must be in [0, 1].")
    if min_ac_g is None:
        min_ac_g = min_ac
    if min_ac_h is None:
        min_ac_h = min_ac
    if min_ac_g < 0 or min_ac_h < 0:
        raise ValueError("min_ac_g and min_ac_h must be non-negative.")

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

    ## Adjust phenotype for covariates to match step 1
    if trait_type_enum == TraitType.QT:
        Q, _ = jnp.linalg.qr(X, mode="reduced")
        Y = stdize(Y - (Q @ (Q.T @ Y)))
        if (M == 1).all():
            impute = True
    elif impute:
        raise ValueError("impute must be False for binary traits")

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
    )

    ## Create writer, only once the inputs are known to be valid, so an invalid call
    ## never deletes or replaces existing results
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
