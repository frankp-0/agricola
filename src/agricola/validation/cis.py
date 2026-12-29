# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Input validation for cis-eQTL mapping."""

import jax.numpy as jnp
import pandas as pd
from jaxtyping import Array, ArrayLike
from lanctools import LancData

from ..types import TestType, TraitType
from .step2 import validate_step2_inputs


def validate_cis_inputs(
    datasets: list[LancData],
    Y: ArrayLike,
    X: ArrayLike | None,
    genes: pd.DataFrame,
    window: int,
    B: int | None,
    idx_sample: ArrayLike | None,
    variants: list[str] | None,
    test_type: str | TestType,
    min_ac_g: int,
    min_ac_h: int,
) -> tuple[Array, Array, pd.DataFrame, Array | None, TestType]:
    """Validate and prepare the inputs of cis mapping.

    Returns:
        The expression, the prepared covariates (see `_prepare_x`), the genes (`gene_id`,
        `chrom` as a string, `tss` as an integer), the sample indices and the test type.
    """
    if not isinstance(genes, pd.DataFrame) or not {"gene_id", "chrom", "tss"} <= set(genes):
        raise ValueError("genes must be a DataFrame with columns gene_id, chrom and tss")
    if genes["gene_id"].duplicated().any():
        raise ValueError("gene_id values must be unique")
    if not isinstance(window, int) or window < 0:
        raise ValueError(f"window must be a non-negative integer, got {window}")
    if min_ac_g < 0 or min_ac_h < 0:
        raise ValueError("min_ac_g and min_ac_h must be non-negative.")
    if jnp.isnan(jnp.asarray(Y, dtype=float)).any():
        raise ValueError("Y must not contain missing values (normalize expression first)")

    Y, X, _, idx_sample, test_type_enum, _ = validate_step2_inputs(
        datasets,
        Y,
        X,
        genes["gene_id"].astype(str).tolist(),
        None,
        B,
        idx_sample,
        variants,
        test_type,
        TraitType.QT,
    )
    genes = pd.DataFrame(
        {
            "gene_id": genes["gene_id"].astype(str).to_numpy(),
            "chrom": genes["chrom"].astype(str).to_numpy(),
            "tss": genes["tss"].astype("int64").to_numpy(),
        }
    )
    return Y, X, genes, idx_sample, test_type_enum
