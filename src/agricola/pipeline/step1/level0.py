# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Level-0 block-wise whole-genome ridge predictions.

This module performs "level 0" of agricola step1. It splits the genome into blocks and
performs a ridge regression within each block. It returns block-wise predictions
for each trait across a sequence of heritability priors. The entry-point for this
module is the `level0` function.
"""

import logging
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike
from numpy.typing import NDArray

from ...io.genotypes import PgenData
from ...io.variants import get_variant_indices, group_variant_indices_by_chromosome
from ...models.ridge import ridge, ridge_lowmem, ridge_lowmem_folds
from ...numerical.linear_algebra import stdize
from ...validation.step1 import validate_level0_inputs
from ..progress import ProgressReporter

logger = logging.getLogger(__name__)

### ─────────────────────────────────────────────────────────────
### Helpers
### ─────────────────────────────────────────────────────────────


def _level0_ridge(G, Y, Q, train_mask, test_mask, M, h2_prior, memory_mode: str = "standard"):
    """Out-of-fold ridge predictions from one block of genotypes.

    Args:
        G: Haplotype allele counts for the block, (N, B, 2).
        Y: Phenotypes, residualized on covariates and standardized, (N, P).
        Q: Orthonormal basis of the covariates, (N, C).
        train_mask: Training samples of each fold, (N, K).
        test_mask: Held-out samples of each fold, (N, K).
        M: Total number of variants in step 1, which scales the ridge penalties.
        h2_prior: Prior SNP heritabilities, one ridge penalty each, (A,).
        memory_mode: "standard", "low" or "lowest" (see `MemoryMode`).

    Returns:
        Standardized out-of-fold predictions for each phenotype and penalty, (N, P, A).
    """
    # Standardize genotype block and residualize by covariates
    G = G[:, :, 0] + G[:, :, 1]
    G = stdize(G - (Q @ (Q.T @ G)))

    # Calculate penalties based on prior heritability
    alphas = M * (1 - h2_prior) / h2_prior

    if memory_mode == "lowest":
        ridge_beta = ridge_lowmem_folds(G, Y, train_mask, alphas)
    elif memory_mode == "low":
        ridge_beta = ridge_lowmem(G, Y, train_mask, alphas)
    else:
        ridge_beta = ridge(G, Y, train_mask, alphas)

    ridge_Z = jnp.einsum("nb,akbp->nkpa", G, ridge_beta) * test_mask[:, :, None, None]
    Z_block = stdize(jnp.sum(ridge_Z, axis=1))
    return Z_block


_level0_ridge_jit = jax.jit(_level0_ridge, static_argnames=("memory_mode",))


def _level0_block(
    dataset: PgenData,
    Y: Array,
    Q: Array,
    train_mask: Array,
    test_mask: Array,
    idx_sample: Array | None,
    block: NDArray,
    h2_prior: Array,
    M: int,
    B: int,
    memory_mode: str = "standard",
) -> NDArray:
    """Read one block of genotypes and compute its level 0 predictions.

    Args:
        dataset: Genotype dataset.
        Y: Phenotypes, residualized on covariates and standardized, (N, P).
        Q: Orthonormal basis of the covariates, (N, C).
        train_mask: Training samples of each fold, (N, K).
        test_mask: Held-out samples of each fold, (N, K).
        idx_sample: Rows of the .psam file to use, (N,), or None for all.
        block: Variant indices of the block, (B,).
        h2_prior: Prior SNP heritabilities, one ridge penalty each, (A,).
        M: Total number of variants in step 1.
        B: Full block size; only full blocks use the compiled kernel.
        memory_mode: "standard", "low" or "lowest" (see `MemoryMode`).

    Returns:
        Out-of-fold predictions for each phenotype and penalty, (N, P, A).
    """
    geno = dataset.get_geno(block)

    G = jnp.asarray(geno)
    G.block_until_ready()

    if idx_sample is not None:
        G = G[idx_sample]

    if block.shape[0] == B:
        Z_block = _level0_ridge_jit(G, Y, Q, train_mask, test_mask, M, h2_prior, memory_mode)
    else:
        Z_block = _level0_ridge(G, Y, Q, train_mask, test_mask, M, h2_prior, memory_mode)
    Z_block.block_until_ready()

    Z_block = np.asarray(Z_block)
    return Z_block


### ─────────────────────────────────────────────────────────────
### Entry point
### ─────────────────────────────────────────────────────────────


def level0(
    datasets: list[PgenData],
    Y: ArrayLike,
    X: ArrayLike | None,
    phenotypes: list[str],
    train_mask: ArrayLike,
    test_mask: ArrayLike,
    h2_prior: ArrayLike,
    B: int = 1000,
    idx_sample: ArrayLike | None = None,
    variants: list[str] | None = None,
    level0_dir: str | None = None,
    prune_blocks: bool | None = True,
    key: ArrayLike | None = None,
    memory_mode: str = "standard",
) -> dict[str, dict[str, str]]:
    """Fit level 0: block-wise ridge regressions, saving their predictions to disk.

    Args:
        datasets: Genotype datasets, one per PLINK2 fileset (e.g. one per chromosome).
        Y: Phenotypes, (N, P). Missing values are mean-imputed.
        X: Covariates without an intercept, (N, C), or None.
        phenotypes: Phenotype names, in the column order of Y.
        train_mask: Training samples of each cross-validation fold, (N, K).
        test_mask: Held-out samples of each cross-validation fold, (N, K).
        h2_prior: Prior SNP heritabilities, one ridge penalty each, (A,).
        B: Number of variants per block.
        idx_sample: Rows of the .psam file to use, (N,), or None for all.
        variants: Variant IDs to use, or None for all.
        level0_dir: Directory for the prediction files, or None for a temporary one.
        prune_blocks: Subsample each dataset's variants to a multiple of B, so every
            block has the same shape and compiles once.
        key: JAX random key for the subsampling, or None for a fixed default.
        memory_mode: "standard", "low" or "lowest" (see `MemoryMode`).

    Returns:
        Paths to the saved predictions: for each phenotype, for each chromosome, a .npy
        file with an (N, n_blocks * A) array.
    """
    (Y, X, train_mask, test_mask, h2_prior, idx_sample) = validate_level0_inputs(
        datasets, Y, X, train_mask, test_mask, h2_prior, B, idx_sample, variants
    )

    Q, _ = jnp.linalg.qr(X, mode="reduced")
    Y = stdize(Y - (Q @ (Q.T @ Y)))

    N, _ = Y.shape
    K = len(h2_prior)

    # Perform level 0 for each dataset
    output_dir = (
        Path(level0_dir)
        if level0_dir is not None
        else Path(tempfile.mkdtemp(prefix="agricola-level0-"))
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    level0_files_chrom = {}

    M = 0
    idx_variant_ds = {}
    keys = (
        jax.random.split(jax.random.key(0), len(datasets))
        if key is None
        else jax.random.split(jnp.asarray(key), len(datasets))
    )
    for i, ds in enumerate(datasets):
        idx_variant = get_variant_indices(ds, variants)
        if prune_blocks:
            M_ds = len(idx_variant)
            M_ds = M_ds - (M_ds % B)
            if not M_ds:
                M_ds = len(idx_variant)
            idx_variant = np.asarray(
                jax.random.choice(keys[i], idx_variant, shape=(M_ds,), replace=False)
            )

        idx_variant = np.sort(idx_variant)
        idx_variant_ds[i] = idx_variant
        M += idx_variant.shape[0]

    time_total_start = time.perf_counter()
    for i, ds in enumerate(datasets):
        pgen_path = ds.plink_prefix + ".pgen"
        time_ds_start = time.perf_counter()
        logger.info(f"Getting level 0 predictions for file: {pgen_path}")

        idx_variant = idx_variant_ds[i]
        variants_by_chromosome = group_variant_indices_by_chromosome(ds, idx_variant)
        for chrom, idx_chrom in variants_by_chromosome.items():
            blocks = [idx_chrom[i : i + B] for i in range(0, len(idx_chrom), B)]

            n_blocks = len(blocks)

            fnames = [str(output_dir / f"{pheno}_{chrom}.npy") for pheno in phenotypes]
            Zs = np.empty((N, len(phenotypes), n_blocks * K), dtype=Y.dtype)

            col0 = 0
            with ProgressReporter(n_blocks, "block", logger, desc=f"chr{chrom}") as pbar:
                for block in blocks:
                    Z_block = _level0_block(
                        dataset=ds,
                        Y=Y,
                        Q=Q,
                        train_mask=train_mask,
                        test_mask=test_mask,
                        idx_sample=idx_sample,
                        block=block,
                        h2_prior=h2_prior,
                        M=M,
                        B=B,
                        memory_mode=memory_mode,
                    )
                    Zs[:, :, col0 : col0 + K] = Z_block
                    col0 += K
                    pbar.update(1)

            for p in range(len(phenotypes)):
                np.save(fnames[p], Zs[:, p, :])

            level0_files_chrom[chrom] = fnames
        time_ds = str(timedelta(seconds=int(time.perf_counter() - time_ds_start)))
        logger.info(f"Elapsed time: {time_ds}\n")

    time_total = str(timedelta(seconds=int(time.perf_counter() - time_total_start)))
    logger.info(f"Step 1 Level 0 predictions completed in: {time_total}\n")
    level0_files = {
        k: {dk: dv[i] for dk, dv in level0_files_chrom.items()} for i, k in enumerate(phenotypes)
    }

    return level0_files
