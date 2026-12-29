# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Tests for cis-eQTL mapping (`agricola.pipeline.cis`).

- cis results equal step 2's for the same genes, restricted to each gene's window, so
  cis mapping inherits step 2's tested statistics (pairing and padding change nothing).
- Each gene's lead variant is its smallest CCT p-value, and genes with no variants in
  their window are listed with none.
- Input validation: a table of invalid inputs and the expected error.
"""

import jax
import numpy as np
import pandas as pd
import pytest

from agricola import step2
from agricola.pipeline.cis import cis

WINDOW = 8_000_000

# Genes on the toy chromosomes, and one on a chromosome with no variants
GENES = pd.DataFrame(
    {
        "gene_id": ["GENE_A", "GENE_B", "GENE_C", "GENE_D"],
        "chrom": ["22", "22", "20", "1"],
        "tss": [30_000_000, 35_000_000, 10_000_000, 1_000_000],
    }
)


def _inputs():
    """Random expression and one covariate for the 20 toy samples."""
    rng = np.random.default_rng(11)
    return rng.normal(size=(20, len(GENES))), rng.normal(size=(20, 1))


@pytest.mark.parametrize("test_type", ["score", "wald"])
def test_cis_matches_step2_within_each_window(tmp_path, toy_lanc_datasets, test_type):
    """Blocks of 5 (cis) and 7 (step 2) variants, in float64."""
    Y, X = _inputs()
    with jax.enable_x64(True):
        cis(toy_lanc_datasets, Y, X, GENES, tmp_path / "cis", WINDOW, test_type, B=5)
        step2(
            toy_lanc_datasets,
            Y,
            X,
            None,
            tmp_path / "step2",
            GENES["gene_id"].tolist(),
            "qt",
            test_type,
            B=7,
            partition_phenotype=False,
        )
    nominal = pd.read_parquet(tmp_path / "cis" / "nominal")
    reference = pd.read_parquet(tmp_path / "step2").rename(columns={"phenotype": "gene_id"})
    reference = reference.merge(GENES, on="gene_id")
    in_window = (reference["CHR"] == reference["chrom"]) & (
        (reference["BP"].astype(np.int64) - reference["tss"]).abs() <= WINDOW
    )
    reference = pd.DataFrame(reference.loc[in_window])

    keys = ["gene_id", "ID"]
    nominal = nominal.sort_values(by=keys).reset_index(drop=True)
    reference = reference.sort_values(by=keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(nominal[keys], reference[keys])
    numbers = [c for c in reference.columns if c.startswith(("LOG10P", "BETA", "AF", "LA_"))]
    np.testing.assert_allclose(
        nominal[numbers], reference[numbers], rtol=1e-10, atol=1e-12, equal_nan=True
    )
    tss = dict(zip(GENES["gene_id"], GENES["tss"], strict=True))
    distance = np.asarray(nominal["BP"], dtype=np.int64) - [tss[g] for g in nominal["gene_id"]]
    np.testing.assert_array_equal(nominal["TSS_DISTANCE"], distance)


def test_cis_lead_variant_is_each_genes_smallest_cct(tmp_path, toy_lanc_datasets):
    Y, X = _inputs()
    cis(toy_lanc_datasets, Y, X, GENES, tmp_path, WINDOW, B=5)
    nominal = pd.read_parquet(tmp_path / "nominal")
    genes = pd.read_parquet(tmp_path / "genes.parquet").set_index("gene_id")

    expected = nominal.loc[nominal.groupby("gene_id")["LOG10P_CCT"].idxmin()].set_index("gene_id")
    tested = ["GENE_A", "GENE_B", "GENE_C"]
    assert genes.loc[tested, "ID"].tolist() == expected.loc[tested, "ID"].tolist()
    assert (
        genes.loc[tested, "N_VARIANTS"].tolist()
        == nominal.groupby("gene_id").size()[tested].tolist()
    )
    # A gene with no variants in its window is listed, with nothing tested
    assert genes.loc["GENE_D", "N_VARIANTS"] == 0
    assert pd.isna(genes.loc["GENE_D", "LOG10P_CCT"])


CIS_INVALID_INPUTS = {
    "missing expression": ({"Y": np.full((20, 4), np.nan)}, ValueError, "missing values"),
    "genes lack tss": ({"genes": GENES.drop(columns="tss")}, ValueError, "gene_id, chrom and tss"),
    "duplicate gene_id": (
        {"genes": GENES.assign(gene_id=["G"] * 4)},
        ValueError,
        "must be unique",
    ),
    "negative window": ({"window": -1}, ValueError, "non-negative"),
    "too few genes for Y": ({"genes": GENES.iloc[:2]}, ValueError, "phenotype has length"),
}


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    CIS_INVALID_INPUTS.values(),
    ids=CIS_INVALID_INPUTS.keys(),
)
def test_cis_rejects_invalid_inputs(tmp_path, toy_lanc_datasets, overrides, error, match):
    Y, X = _inputs()
    args = dict(datasets=toy_lanc_datasets, Y=Y, X=X, genes=GENES, outdir=tmp_path, window=WINDOW)
    with pytest.raises(error, match=match):
        cis(**{**args, **overrides})
