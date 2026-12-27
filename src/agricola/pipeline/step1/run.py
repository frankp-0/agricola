# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Level-1 whole genome predictions.

This module performs "step 1" of agricola, combining the "level 0" and "level 1"
steps . The entry-point for this module is the `step1` function.
"""

import tempfile
from contextlib import nullcontext
from pathlib import Path

from jaxtyping import ArrayLike
from pandas import DataFrame

from ...io.genotypes import PgenData
from ...types import TraitType
from .level0 import level0
from .level1 import level1


def step1(
    datasets: list[PgenData],
    Y: ArrayLike,
    X: ArrayLike | None,
    phenotypes: list[str],
    train_mask: ArrayLike,
    test_mask: ArrayLike,
    h2_prior: ArrayLike,
    trait_type: str | TraitType,
    loocv: bool = False,
    B: int = 1000,
    idx_sample: ArrayLike | None = None,
    variants: list[str] | None = None,
    level0_dir: str | None = None,
    prune_blocks: bool = True,
    key: ArrayLike | None = None,
    memory_mode: str = "standard",
) -> dict[str, DataFrame]:
    """Run step 1: whole-genome regression producing LOCO predictions.

    Args:
        datasets: Genotype datasets, one per PLINK2 fileset (e.g. one per chromosome).
        Y: Phenotypes, (N, P). Missing values are mean-imputed.
        X: Covariates without an intercept, (N, C), or None.
        phenotypes: Phenotype names, in the column order of Y.
        train_mask: Training samples of each cross-validation fold, (N, K).
        test_mask: Held-out samples of each cross-validation fold, (N, K).
        h2_prior: Prior SNP heritabilities, one ridge penalty each, (A,).
        trait_type: "qt" or "bt".
        loocv: Use leave-one-out instead of K-fold cross-validation in level 1 (binary
            traits only; ignored for quantitative traits).
        B: Number of variants per level 0 block.
        idx_sample: Rows of the .psam file to use, (N,), or None for all.
        variants: Variant IDs to use, or None for all.
        level0_dir: Directory for the level 0 prediction files, or None for a temporary
            one that is deleted afterwards.
        prune_blocks: Subsample each dataset's variants to a multiple of B, so every
            level 0 block has the same shape and compiles once.
        key: JAX random key for the level 0 subsampling, or None for a fixed default.
        memory_mode: "standard", "low" or "lowest" (see `MemoryMode`); affects only
            binary level 1.

    Returns:
        Leave-one-chromosome-out predictions: for each chromosome, an (N, P) DataFrame of
        predictions from all other chromosomes, plus "all" for the whole genome.
    """
    directory_context = (
        tempfile.TemporaryDirectory() if level0_dir is None else nullcontext(level0_dir)
    )
    with directory_context as working_dir:
        level0_path = Path(working_dir)
        level0_path.mkdir(parents=True, exist_ok=True)

        level0_files = level0(
            datasets=datasets,
            Y=Y,
            X=X,
            phenotypes=phenotypes,
            train_mask=train_mask,
            test_mask=test_mask,
            h2_prior=h2_prior,
            B=B,
            idx_sample=idx_sample,
            variants=variants,
            level0_dir=str(level0_path),
            prune_blocks=prune_blocks,
            key=key,
        )

        return level1(
            level0_files=level0_files,
            Y=Y,
            X=X,
            phenotypes=phenotypes,
            train_mask=train_mask,
            test_mask=test_mask,
            h2_prior=h2_prior,
            trait_type=trait_type,
            loocv=loocv,
            memory_mode=memory_mode,
        )
