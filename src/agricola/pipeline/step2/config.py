# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Settings for one step 2 run."""

from dataclasses import dataclass

from ...types import TestType, TraitType


@dataclass(frozen=True)
class Step2Config:
    """Settings for one step 2 run, fixed once the inputs are validated.

    `step2` builds this from its arguments, after resolving defaults and validating
    inputs, and passes it to the internal functions instead of separate arguments.

    Attributes:
        trait_type: Quantitative (qt) or binary (bt) traits.
        test_type: Score or Wald tests.
        adjust_lanc: Whether tests adjust for local ancestry.
        impute: Whether missing phenotypes are mean-imputed (quantitative traits only).
            Set automatically when no phenotype values are missing.
        p_het_threshold: Report the het-vs-hom test only where P_HET is at most this
            value; 0 never reports it and 1 always does.
        min_ac_g: Minimum minor allele count for ancestry-specific genotype columns.
        min_ac_h: Minimum minor allele count for the homogeneous genotype column.
        block_size: Maximum number of variants read and tested at once.
        chrom: Test only this chromosome, or None for all.
        variants: Test only these variant IDs, or None for all.
        n_devices: Number of devices each block's variants are split across.
    """

    trait_type: TraitType
    test_type: TestType
    adjust_lanc: bool
    impute: bool
    p_het_threshold: float
    min_ac_g: int
    min_ac_h: int
    block_size: int
    chrom: str | None = None
    variants: list[str] | None = None
    n_devices: int = 1
