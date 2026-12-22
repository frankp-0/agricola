# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Pin step 2 outputs across all supported configurations.

These tests compare step 2 output on the toy data against stored reference output in
`tests/data/step2_golden/` (one file per configuration, so each keeps its own columns),
for every combination of trait type, test type,
local-ancestry adjustment, impute mode and het-vs-hom threshold. They guard refactors:
a change that alters any number here changes results and must be a deliberate fix.

Step 2 runs in double precision here. In single precision, rounding differs between
platforms (e.g. macOS on ARM vs Linux on x86) by more than these tests can tolerate,
notably in the Wald het-vs-hom statistic for p-values near 1.

The reference files record current behavior, not verified-correct values. To regenerate
them deliberately (and say so in the commit), run from the repository root:

    uv run python tests/test_step2_golden.py
"""

import itertools
import tempfile
from pathlib import Path
from typing import NamedTuple

import jax
import numpy as np
import pandas as pd
import pytest
from lanctools import LancData

from agricola import step2

GOLDEN_DIR = Path("tests/data/step2_golden")
KEY_COLUMNS = ["phenotype", "CHR", "BP", "ID", "REF", "ALT"]
PHENOTYPES = ["trait0", "trait1"]
N_SAMPLES = 20
# trait1 has missing values so the masked (non-imputed) path is exercised; trait0 is complete
MISSING_SAMPLES = [3, 11, 17]


class Config(NamedTuple):
    trait_type: str
    test_type: str
    adjust_lanc: bool
    impute: bool
    p_het_threshold: float

    @property
    def id(self) -> str:
        lanc = "lanc" if self.adjust_lanc else "nolanc"
        impute = "impute" if self.impute else "mask"
        return f"{self.trait_type}-{self.test_type}-{lanc}-{impute}-p{self.p_het_threshold:g}"


# Binary traits cannot be imputed. A threshold of 0.5 selects some but not all variants
# for the selective het-vs-hom pass on the toy data.
CONFIGS = [
    Config(trait, test, lanc, impute, threshold)
    for trait, test, lanc, impute, threshold in itertools.product(
        ["qt", "bt"], ["score", "wald"], [True, False], [True, False], [1.0, 0.5, 0.0]
    )
    if not (trait == "bt" and impute)
]


def _datasets() -> list[LancData]:
    return [
        LancData(plink_prefix=f"tests/data/chr{c}", lanc_file=f"tests/data/chr{c}.lanc")
        for c in (20, 21, 22)
    ]


def _inputs(trait_type: str):
    """Deterministic phenotypes, covariates and step 1 predictions for the toy data."""
    rng = np.random.default_rng(20261221)
    X = rng.normal(size=(N_SAMPLES, 1))
    latent = rng.normal(size=(N_SAMPLES, len(PHENOTYPES)))
    Y = latent if trait_type == "qt" else (latent > 0).astype(float)
    Y[MISSING_SAMPLES, 1] = np.nan
    scale = 1.0 if trait_type == "qt" else 0.1  # binary predictions are on the logit scale
    step1_predictions = {
        str(c): pd.DataFrame(
            scale * rng.normal(size=(N_SAMPLES, len(PHENOTYPES))), columns=PHENOTYPES
        )
        for c in (20, 21, 22)
    }
    return Y, X, step1_predictions


def run_config(config: Config, outdir: Path) -> pd.DataFrame:
    """Run step 2 for one configuration and return its output in a canonical order."""
    Y, X, step1_predictions = _inputs(config.trait_type)
    with jax.enable_x64(True):
        step2(
            _datasets(),
            Y,
            X,
            step1_predictions,
            outdir,
            PHENOTYPES,
            trait_type=config.trait_type,
            test_type=config.test_type,
            adjust_lanc=config.adjust_lanc,
            impute=config.impute,
            partition_phenotype=False,
            p_het_threshold=config.p_het_threshold,
        )
    result = pd.read_parquet(outdir)
    return result.sort_values(KEY_COLUMNS).reset_index(drop=True)


def regenerate() -> None:
    """Rewrite the reference files from the current code."""
    GOLDEN_DIR.mkdir(exist_ok=True)
    for old in GOLDEN_DIR.glob("*.parquet"):
        old.unlink()
    with tempfile.TemporaryDirectory() as tmp:
        for config in CONFIGS:
            result = run_config(config, Path(tmp) / config.id)
            result.to_parquet(GOLDEN_DIR / f"{config.id}.parquet", index=False)
    print(f"Wrote {len(CONFIGS)} reference files to {GOLDEN_DIR}")


@pytest.mark.parametrize("config", CONFIGS, ids=[c.id for c in CONFIGS])
def test_step2_matches_golden_output(config, tmp_path):
    expected = pd.read_parquet(GOLDEN_DIR / f"{config.id}.parquet")
    actual = run_config(config, tmp_path / "out")

    assert not expected.empty
    # Same output schema: column names, order and types
    pd.testing.assert_series_equal(actual.dtypes, expected.dtypes)
    # Same variants and phenotypes tested, in the same order
    pd.testing.assert_frame_equal(actual[KEY_COLUMNS], expected[KEY_COLUMNS])

    for column in actual.columns.difference(KEY_COLUMNS):
        np.testing.assert_allclose(
            actual[column].to_numpy(dtype=float),
            expected[column].to_numpy(dtype=float),
            rtol=1e-5,
            atol=1e-6,
            equal_nan=True,
            err_msg=f"{config.id}: column {column}",
        )


def test_converged_is_boolean_when_blocks_differ_in_selection(tmp_path):
    """Regression: CONVERGED must have one type across blocks.

    With a binary score test without local-ancestry adjustment and a threshold below 1,
    blocks with no variants selected for the het-vs-hom test used to drop CONVERGED while
    other blocks wrote it as float, and the Parquet writer failed on the mixed schemas.
    """
    Y, X, step1_predictions = _inputs("bt")
    outdir = tmp_path / "out"
    step2(
        _datasets(),
        Y,
        X,
        step1_predictions,
        outdir,
        PHENOTYPES,
        trait_type="bt",
        test_type="score",
        adjust_lanc=False,
        p_het_threshold=0.02,
        B=10,
        partition_phenotype=False,
    )
    result = pd.read_parquet(outdir)
    # Some variants were selected for the het-vs-hom test and some were not
    assert 0 < result["LOG10P_HET_VS_HOM"].notna().sum() < len(result)
    assert result["CONVERGED"].dtype == bool


if __name__ == "__main__":
    regenerate()
