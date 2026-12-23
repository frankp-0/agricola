# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Shared public and internal types."""

from enum import Enum


class TestType(Enum):
    """Step 2 association test: score or Wald."""

    SCORE = "score"
    WALD = "wald"


class TraitType(Enum):
    """Trait type: quantitative (qt) or binary (bt)."""

    QT = "qt"
    BT = "bt"


__all__ = ["TestType", "TraitType"]
