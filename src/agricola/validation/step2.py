# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Input validation for step 2."""

import numpy as np
import pandas as pd
from jaxtyping import Array, ArrayLike
from lanctools import LancData

from ..types import TestType, TraitType
from .common import (
    _prepare_idx_sample,
    _prepare_x,
    _prepare_y,
    _validate_b,
    _validate_datasets,
    _validate_sample_count,
    _validate_variants,
)


def validate_step2_inputs(
    datasets: list[LancData],
    Y: ArrayLike,
    X: ArrayLike | None,
    phenotypes: list[str],
    step1_predictions: dict[str, pd.DataFrame] | None,
    B: int | None,
    idx_sample: ArrayLike | None,
    variants: list[str] | None,
    test_type: str | TestType,
    trait_type: str | TraitType,
) -> tuple[Array, Array, dict[str, np.ndarray] | None, Array | None, TestType, TraitType]:
    """Validate and prepare the inputs of step 2.

    Returns:
        Y with missing values mean-imputed, the prepared covariates (see `_prepare_x`),
        the step 1 predictions as NumPy arrays in phenotype order, the sample indices,
        and the test and trait types.
    """
    Y, N = _prepare_y(Y)

    if len(phenotypes) != Y.shape[1]:
        raise ValueError(f"phenotype has length {len(phenotypes)}, but Y has {Y.shape[1]} columns")

    X = _prepare_x(X, N)
    _validate_datasets(datasets, LancData)
    N_pred = None
    P_pred = None
    step1_predictions_np = None
    if step1_predictions is not None:
        step1_predictions_np = {}
        for chrom, pred_chrom in step1_predictions.items():
            if not isinstance(pred_chrom, pd.DataFrame):
                raise TypeError(
                    f"step1_predictions[{chrom}] must be a pandas DataFrame, got {type(pred_chrom)}"
                )
            if pred_chrom.ndim != 2:
                raise ValueError(
                    f"step1_predictions[{chrom}] must be 2D (N, P), got shape {pred_chrom.shape}"
                )

            n_chrom, p_chrom = pred_chrom.shape

            if N_pred is None:
                N_pred = n_chrom
                P_pred = p_chrom
            else:
                if n_chrom != N_pred:
                    raise ValueError(
                        f"All step1_predictions arrays must have same N; got {N_pred} "
                        f"vs {n_chrom} in step1_predictions[{chrom}]"
                    )
                if p_chrom != P_pred:
                    raise ValueError(
                        f"All step1_predictions arrays must have same P; got {P_pred} "
                        f"vs {p_chrom} in step1_predictions[{chrom}]"
                    )
            step1_predictions_np[chrom] = step1_predictions[chrom][phenotypes].to_numpy(
                dtype=Y.dtype
            )

        if N_pred != N:
            raise ValueError(f"step1_predictions arrays have N={N_pred} but Y has N={N}")
    if B is not None:
        _validate_b(B)
    _validate_variants(variants)
    N_pgen = datasets[0].pgen.get_raw_sample_ct()
    if idx_sample is not None:
        idx_sample = _prepare_idx_sample(idx_sample, N_pgen)
    _validate_sample_count(idx_sample, N_pgen, N)

    return (
        Y,
        X,
        step1_predictions_np,
        idx_sample,
        TestType(test_type),
        TraitType(trait_type),
    )
