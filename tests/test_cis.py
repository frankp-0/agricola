# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Tests for cis-eQTL mapping (`agricola.pipeline.cis`).

- cis results equal step 2's for the same genes, restricted to each gene's window, so
  cis mapping inherits step 2's tested statistics (pairing and padding change nothing).
- Each gene's lead variant is its smallest CCT p-value, each ancestry's own lead its
  smallest per-ancestry p-value, and genes with no variants in their window are listed
  with none.
- Permutations: each permutation's minimum of the CCT and of each ancestry's test (from
  the permutation kernels) equals the lead p-value of cis mapping on that permutation of
  the residualized expression
  (from the step 2 kernels), for score and Wald tests with and without the
  local-ancestry adjustment, also when permutations are tested in padded chunks. The
  beta p-value's small-p asymptote continues the exact CDF, and the q-values are
  Storey's (pi0 times Benjamini-Hochberg). Permutation chunks count a copy of the
  permuted expression per device. The empirical p-value counts permutations
  at least as extreme. The permutation kernels' float32 CCT matches
  step 2's, including at p = 1, and its closed-form chi-square tails match scipy.
- Independent signals: the forward-backward selection on scripted scans, and a rescan
  conditioned on a variant equals cis of that gene with the variant as a covariate.
- Input validation: a table of invalid inputs and the expected error.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2, false_discovery_control

from agricola import step2
from agricola.io.genotypes import condition_dosages
from agricola.pipeline.cis import cis, independent, permutations, run
from agricola.pipeline.cis.permutations import (
    _log10p_beta,
    _log10q_storey,
    gene_pvalues,
    permutation_indices,
)
from agricola.pipeline.step2.block import _log10p_cct as _step2_log10p_cct
from agricola.statistics.permutation import _chi2_tails
from agricola.statistics.permutation import _log10p_cct as _permutation_log10p_cct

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
    # Each ancestry's own lead is its smallest per-ancestry p-value, across blocks
    for anc in toy_lanc_datasets[0].ancestries:
        column = f"LOG10P_{anc}"
        tested_pairs = nominal.loc[nominal[column].notna()]
        best = tested_pairs.loc[tested_pairs.groupby("gene_id")[column].idxmin()]
        best = best.set_index("gene_id")
        assert genes.loc[tested, f"LEAD_{anc}_ID"].tolist() == best.loc[tested, "ID"].tolist()
        np.testing.assert_array_equal(
            genes.loc[tested, f"LEAD_{anc}_LOG10P"], best.loc[tested, column]
        )
    # A gene with no variants in its window is listed, with nothing tested
    assert genes.loc["GENE_D", "N_VARIANTS"] == 0
    assert pd.isna(genes.loc["GENE_D", "LOG10P_CCT"])


@pytest.mark.parametrize("test_type", ["score", "wald"])
@pytest.mark.parametrize("adjust_lanc", [True, False])
def test_permutation_minima_match_cis_on_permuted_expression(
    tmp_path, toy_lanc_datasets, monkeypatch, test_type, adjust_lanc
):
    """Minima of the CCT and per-ancestry tests from cis with 3 permutations (the
    permutation kernels), against the step 2 kernels in cis run on each permuted copy of
    the expression residualized on the covariates (which cis residualizes again). Chunks
    are patched to 2 permutations on chr22 (2 genes, so one chunk is padded) and all 3 on
    chr20 (1 gene)."""
    Y, X = _inputs()
    options: dict[str, Any] = dict(window=WINDOW, test_type=test_type, B=5, adjust_lanc=adjust_lanc)
    calls = []

    def capture(observed, minima):
        calls.append(minima)
        columns = ["LOG10P_PERM", "LOG10P_BETA", "LOG10Q"]
        return pd.DataFrame(np.nan, index=range(len(observed)), columns=columns)

    monkeypatch.setattr(run, "gene_pvalues", capture)
    monkeypatch.setattr(run, "permutation_chunk", lambda R, n_genes, *_: 2 if n_genes > 1 else R)
    with jax.enable_x64(True):
        cis(toy_lanc_datasets, Y, X, GENES, tmp_path / "perm", permutations=3, seed=4, **options)
        X1 = np.column_stack([np.ones(len(X)), X])
        resid = Y - X1 @ np.linalg.lstsq(X1, Y, rcond=None)[0]
        for k, order in enumerate(permutation_indices(3, len(Y), seed=4)):
            cis(toy_lanc_datasets, resid[order], X, GENES, tmp_path / f"{k}", **options)
            leads = pd.read_parquet(tmp_path / f"{k}" / "genes.parquet")
            ancestries = toy_lanc_datasets[0].ancestries
            # One call for the CCT, then one per ancestry
            for minima, column in zip(
                calls, ["LOG10P_CCT", *[f"LEAD_{anc}_LOG10P" for anc in ancestries]], strict=True
            ):
                expected = leads[column].fillna(np.inf).to_numpy()
                np.testing.assert_allclose(minima[:, k], expected, rtol=1e-8)


def test_float32_permutation_cct_matches_step2_cct():
    """The permutation kernels' CCT, in float32, against step 2's float64 CCT over chi-square
    values from 0 (p = 1) to p-values near 1e-12, including het and hom terms that nearly
    cancel (one p-value near 1, the other small)."""
    chisq = np.concatenate([[0.0, 1e-9, 1e-6], np.linspace(0.01, 50.0, 400)])
    het, hom = np.meshgrid(chisq, chisq)
    expected = _step2_log10p_cct(chi2.logsf(het, 2) / np.log(10), chi2.logsf(hom, 1) / np.log(10))
    got = _permutation_log10p_cct(jnp.float32(het), 2, jnp.float32(hom), max_df=3)
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-6)


def test_chi2_tails_match_scipy():
    """Closed-form chi-square tails for df 1 to 6, against scipy, in float64."""
    x = np.concatenate([[0.0, 1e-9, 1e-4], np.linspace(0.01, 80.0, 500)])
    with jax.enable_x64(True):
        for df in range(1, 7):
            p, q = _chi2_tails(jnp.asarray(x), df, 6)
            np.testing.assert_allclose(p, chi2.sf(x, df), rtol=1e-10, atol=1e-300)
            if df <= 2:
                np.testing.assert_allclose(q, chi2.cdf(x, df), rtol=1e-10, atol=1e-300)
        assert np.isnan(_chi2_tails(jnp.asarray(x), 0, 6)[0]).all()


def test_empirical_pvalue_counts_permutations_at_least_as_extreme():
    """Two of four permutation minima are at least as small as -2 (one ties), so
    LOG10P_PERM is log10(3 / 5); a gene with no tested pair gets NaN."""
    minima = np.array([[-3.0, -1.0, -2.0, -0.5], [np.inf] * 4])
    genes = gene_pvalues(np.array([-2.0, np.nan]), minima)
    np.testing.assert_allclose(genes["LOG10P_PERM"][0], np.log10(3 / 5))
    assert genes.iloc[1].isna().all()


def test_permutation_chunk_counts_a_copy_of_the_expression_per_device(monkeypatch):
    """Each device holds the permuted expression in full and a share of the variants, so
    with the memory split across more devices, fewer permutations fit at once."""
    monkeypatch.setattr(permutations, "available_bytes", lambda: 64_000_000_000)
    N, B, K, G = 5000, 1000, 3, 40

    def expected(devices):
        per_column = 16 * (2 * N + 2 * -(-B // devices) * (K + 1))
        return 64_000_000_000 // devices // (per_column * G)

    for devices in (1, 8, 32):
        chunk = permutations.permutation_chunk(10_000, G, N, B, K, devices)
        assert chunk == min(10_000, max(1, expected(devices)))
    one, many = (permutations.permutation_chunk(10_000, G, N, B, K, d) for d in (1, 32))
    assert many < one
    assert permutations.permutation_chunk(3, G, N, B, K, 1) == 3  # never more than R


def test_beta_pvalue_asymptote_continues_the_exact_cdf():
    """Below 1e-300 the asymptote takes over; on a log scale the CDF there is linear with
    slope a, so the exact values at -299 and -300 extrapolate to it."""
    a, b = np.array([1.05]), np.array([2000.0])
    exact = _log10p_beta(np.array([-299.0, -300.0]), a, b)
    asymptote = _log10p_beta(np.array([-310.0]), a, b)
    np.testing.assert_allclose(asymptote, exact[1] + 10 * (exact[1] - exact[0]), rtol=1e-10)


def test_storey_qvalues_are_pi0_times_benjamini_hochberg():
    """Storey's q-values are pi0 times Benjamini-Hochberg, and plain Benjamini-Hochberg
    when no p-value exceeds lambda (pi0 would be 0)."""
    rng = np.random.default_rng(5)
    p = np.concatenate([rng.uniform(size=80), rng.uniform(0, 1e-4, size=20), [np.nan]])
    pi0 = np.mean(p[:-1] > 0.5) / 0.5
    expected = np.log10(pi0 * false_discovery_control(p[:-1]))
    log10q = _log10q_storey(np.log10(p))
    np.testing.assert_allclose(log10q[:-1], expected, rtol=1e-12)
    assert np.isnan(log10q[-1])
    # With no p-value above lambda = 0.5, pi0 would be 0: Benjamini-Hochberg instead
    small = rng.uniform(0, 0.4, size=10)
    expected = np.log10(false_discovery_control(small))
    np.testing.assert_allclose(_log10q_storey(np.log10(small)), expected, rtol=1e-12)


def test_signals_forward_selection_then_backward_elimination():
    """Scans are scripted by the conditioning set: the forward pass adds B and stops at C,
    which fails; the backward pass reports each scan's lead (B for A's slot, A2 for B's)
    and drops a signal that no longer passes. A gene whose first rescan fails keeps its
    lead only."""
    row = lambda variant, log10p: pd.Series({"ID": variant, "LOG10P_BETA": log10p})  # noqa: E731
    scripted = {
        ("A",): row("B", -5.0),
        ("A", "B"): row("C", -1.0),
        ("B",): row("A2", -4.0),
        ("A",) * 2: None,
    }
    calls = []

    def scan(conditioning):
        calls.append(tuple(conditioning))
        return scripted[tuple(conditioning)]

    signals = independent._signals(scan, row("A", -10.0), threshold=-3.0)
    assert [r["ID"] for r in signals] == ["A2", "B"]
    assert calls == [("A",), ("A", "B"), ("B",), ("A",)]

    scripted[("B",)] = row("A2", -2.0)  # no longer passes without A
    assert [r["ID"] for r in independent._signals(scan, row("A", -10.0), -3.0)] == ["B"]
    assert [
        r["ID"] for r in independent._signals(lambda c: row("B", -1.0), row("A", -10.0), -3.0)
    ] == ["A"]


def test_rescan_equals_cis_with_the_variant_as_a_covariate(
    tmp_path, toy_lanc_datasets, monkeypatch
):
    """A rescan of GENE_A conditioned on one variant gives the same lead and gene-level
    p-values as cis of GENE_A alone with that variant's dosage among the covariates, with
    the same permutations, in float64."""
    variant = "22:26944547:A:C"
    Y, X = _inputs()
    rescans = {}

    def one_rescan(scan, lead, threshold):
        rescans[lead["gene_id"]] = scan([variant])
        return []

    monkeypatch.setattr(independent, "_signals", one_rescan)
    options: dict[str, Any] = dict(window=WINDOW, B=5, permutations=50, seed=3)
    with jax.enable_x64(True):
        cis(toy_lanc_datasets, Y, X, GENES, tmp_path / "all", independent=True, fdr=1.0, **options)
        X_cond = np.column_stack([X, condition_dosages(toy_lanc_datasets, [variant])])
        cis(toy_lanc_datasets, Y[:, :1], X_cond, GENES.iloc[:1], tmp_path / "ref", **options)
    reference = pd.read_parquet(tmp_path / "ref" / "genes.parquet").iloc[0]
    rescan = rescans["GENE_A"]
    assert rescan["ID"] == reference["ID"]
    columns = [c for c in reference.index if c.startswith(("LOG10P_CCT", "LOG10P_BETA"))]
    np.testing.assert_allclose(
        rescan[columns].astype(float), reference[columns].astype(float), rtol=1e-8
    )


CIS_INVALID_INPUTS = {
    "missing expression": ({"Y": np.full((20, 4), np.nan)}, ValueError, "missing values"),
    "genes lack tss": ({"genes": GENES.drop(columns="tss")}, ValueError, "gene_id, chrom and tss"),
    "duplicate gene_id": (
        {"genes": GENES.assign(gene_id=["G"] * 4)},
        ValueError,
        "must be unique",
    ),
    "negative window": ({"window": -1}, ValueError, "non-negative"),
    "independent without permutations": ({"independent": True}, ValueError, "requires"),
    "fdr above 1": ({"fdr": 1.5}, ValueError, "fdr"),
    "negative permutations": ({"permutations": -1}, ValueError, "permutations"),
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
