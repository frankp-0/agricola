# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Input validation for step 1 (levels 0 and 1)."""

from jaxtyping import Array, ArrayLike

from ..io.genotypes import PgenData
from ..types import TraitType
from .common import (
    _prepare_h2,
    _prepare_idx_sample,
    _prepare_masks,
    _prepare_x,
    _prepare_y,
    _validate_b,
    _validate_datasets,
    _validate_sample_count,
    _validate_variants,
)


def validate_level0_inputs(
    datasets: list[PgenData],
    Y: ArrayLike,
    X: ArrayLike | None,
    train_mask: ArrayLike,
    test_mask: ArrayLike,
    h2_prior: ArrayLike,
    B: int = 2000,
    idx_sample: ArrayLike | None = None,
    variants: list[str] | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array | None]:
    """Validate and prepare the inputs of level 0.

    Returns:
        Y with missing values mean-imputed, the prepared covariates (see `_prepare_x`),
        the cross-validation masks, the heritability priors and the sample indices.
    """
    _validate_datasets(datasets, PgenData)
    Y, N = _prepare_y(Y)
    X = _prepare_x(X, N)

    train_mask, test_mask = _prepare_masks(train_mask, test_mask, N)
    h2_prior = _prepare_h2(h2_prior)
    _validate_b(B)
    _validate_variants(variants)
    N_pgen = datasets[0].pgen.get_raw_sample_ct()
    if idx_sample is not None:
        idx_sample = _prepare_idx_sample(idx_sample, N_pgen)
    _validate_sample_count(idx_sample, N_pgen, N)

    return (Y, X, train_mask, test_mask, h2_prior, idx_sample)


def validate_level1_inputs(
    Y: ArrayLike,
    X: ArrayLike | None,
    phenotypes: list[str],
    train_mask: ArrayLike,
    test_mask: ArrayLike,
    h2_prior: ArrayLike,
    trait_type: str | TraitType,
) -> tuple[Array, Array, Array, Array, Array, TraitType]:
    """Validate and prepare the inputs of level 1.

    Returns:
        Y with missing values mean-imputed, the prepared covariates (see `_prepare_x`),
        the cross-validation masks, the heritability priors and the trait type.
    """
    Y, N = _prepare_y(Y)

    if len(phenotypes) != Y.shape[1]:
        raise ValueError(f"phenotype has length {len(phenotypes)}, but Y has {Y.shape[1]} columns")
    X = _prepare_x(X, N)

    train_mask, test_mask = _prepare_masks(train_mask, test_mask, N)
    h2_prior = _prepare_h2(h2_prior)

    return (Y, X, train_mask, test_mask, h2_prior, TraitType(trait_type))
