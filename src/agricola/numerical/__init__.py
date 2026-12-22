# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Numerical preprocessing and linear-algebra helpers."""

from .linear_algebra import assert_covar_full_rank, stdize
from .rank import rank_aware_basis, rank_rtol, retains_variation

__all__ = [
    "assert_covar_full_rank",
    "rank_aware_basis",
    "rank_rtol",
    "retains_variation",
    "stdize",
]
