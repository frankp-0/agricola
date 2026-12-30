# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Tests for step 2 behavior beyond its numbers, and the pieces it is built from.

Step 2's numbers are pinned by test_step2_golden.py; the kernels are tested in
test_statistics.py. This file covers:

- Input validation: a table of invalid inputs and the expected error.
- Splitting blocks across devices, and the block size, change results only by rounding.
- A variant explained by the covariates (one conditioned on) gets no hom test, in every
  kernel.
- The automatic block size fits half the memory limit, including a job's cgroup limit.
- Missing genotype calls are imputed from their haplotype's ancestry.
- Behaviors behind fixed bugs: allele-count filters, the selection for the binary
  het-vs-hom pass, empty blocks, and earlier results kept on an invalid call but
  replaced by a valid one with overwrite.
- The Cauchy combination test (CCT) against its direct formula and its asymptote.
- The Parquet writer: success marker, nothing written on error, row order.
"""

from importlib import import_module
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from jax.scipy.special import expit

from agricola import step2
from agricola.io.genotypes import condition_dosages, deconvolve
from agricola.pipeline.step2.block import _log10p_cct, _prep_block
from agricola.pipeline.writer import SUCCESS_MARKER, ParquetRotatingWriter

memory = import_module("agricola.pipeline.step2.memory")


def _step2_inputs(P=3, C=1):
    """Random phenotypes, covariates and step 1 predictions for the 20 toy samples."""
    key0 = jax.random.key(8899134)
    key1 = jax.random.key(471464)
    key2 = jax.random.key(7314120)
    N = 20
    step1_predictions = {}
    for i in range(20, 23):
        arr = jax.random.normal(jax.random.split(key0, 3)[i - 21], shape=(N, P))
        df = pd.DataFrame(arr, columns=pd.Index([str(i) for i in range(3)]))
        step1_predictions[str(i)] = df

    Y = jax.random.normal(key1, shape=(N, P))
    X = jax.random.normal(key2, shape=(N, C))
    return Y, X, step1_predictions


STEP2_INVALID_INPUTS = {
    "dataset is not LancData": ({"datasets": [object()]}, TypeError, "must be LancData"),
    "Y is 1D": ({"Y": jnp.zeros(5)}, ValueError, "Y must be 2D"),
    "X is 1D": ({"X": jnp.zeros(10)}, ValueError, "X must be 2D"),
    "X has wrong N": ({"X": jnp.zeros((5, 2))}, ValueError, r"must match Y\.shape"),
    "too few phenotype names": ({"phenotypes": ["0"]}, ValueError, "phenotype has length"),
    "step 1 predictions not a DataFrame": (
        {"step1_predictions": {"20": np.ones((20, 3))}},
        TypeError,
        "must be a pandas DataFrame",
    ),
    "step 1 predictions miss a phenotype": ("drop_prediction_column", KeyError, None),
    "unknown trait type": ({"trait_type": "invalid"}, ValueError, None),
    "unknown test type": ({"test_type": "invalid"}, ValueError, None),
    "B is zero": ({"B": 0}, ValueError, "B must be a positive integer"),
    "p_het_threshold below 0": (
        {"p_het_threshold": -0.1},
        ValueError,
        r"p_het_threshold must be in \[0, 1\]",
    ),
    "variants are not strings": ({"variants": [1]}, TypeError, "variants must be a list"),
    "negative min_ac_g": ({"min_ac_g": -1}, ValueError, "must be non-negative"),
    "sample indices do not match Y": (
        {"idx_sample": np.arange(10, dtype=np.uint32)},
        ValueError,
        "does not match number of rows",
    ),
}


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    STEP2_INVALID_INPUTS.values(),
    ids=STEP2_INVALID_INPUTS.keys(),
)
def test_step2_rejects_invalid_inputs(tmp_path, toy_lanc_datasets, overrides, error, match):
    Y, X, step1_predictions = _step2_inputs()
    if overrides == "drop_prediction_column":
        step1_predictions["20"] = step1_predictions["20"].drop(columns=["1"])
        overrides = {}
    args = dict(
        datasets=toy_lanc_datasets,
        Y=Y,
        X=X,
        step1_predictions=step1_predictions,
        outdir=tmp_path / "result",
        phenotypes=["0", "1", "2"],
        trait_type="qt",
    )
    with pytest.raises(error, match=match):
        step2(**{**args, **overrides})


@pytest.mark.parametrize(("trait_type", "test_type"), [("qt", "wald"), ("bt", "score")])
def test_step2_results_do_not_depend_on_block_size_or_device_count(
    tmp_path, toy_lanc_datasets, trait_type, test_type
):
    """Blocks of 7 variants on one device, the same on three (see conftest.py), and the
    automatic block size on three give the same rows and, up to rounding, the same
    numbers. Blocks of 7 are padded to 9 for three devices. Runs in float64, because in
    float32 rounding can move log10 p-values near 0 by more than a tolerance."""
    Y, X, step1_predictions = _step2_inputs()
    if trait_type == "bt":
        Y = jnp.round(expit(Y))
    results = {}
    for B, devices in ((7, 1), (7, 3), (None, 3)):
        outdir = tmp_path / f"{B}_{devices}"
        with jax.enable_x64(True):
            step2(
                toy_lanc_datasets,
                Y,
                X,
                step1_predictions,
                outdir,
                ["0", "1", "2"],
                trait_type,
                test_type,
                B=B,
                partition_phenotype=False,
                devices=devices,
            )
        results[B, devices] = pd.read_parquet(outdir)

    # Rows are written block by block, so the block size changes their order
    numbers = [c for c in results[7, 1].columns if results[7, 1][c].dtype.kind == "f"]
    labels = [c for c in results[7, 1].columns if c not in numbers]
    results = {k: v.sort_values(labels, ignore_index=True) for k, v in results.items()}
    reference = results[7, 1]
    for other in (results[7, 3], results[None, 3]):
        pd.testing.assert_frame_equal(reference.drop(columns=numbers), other.drop(columns=numbers))
        np.testing.assert_allclose(
            reference[numbers], other[numbers], rtol=1e-10, atol=1e-12, equal_nan=True
        )


@pytest.mark.parametrize("adjust_lanc", [True, False])
@pytest.mark.parametrize("test_type", ["score", "wald"])
@pytest.mark.parametrize("trait_type", ["qt", "bt"])
def test_variant_explained_by_covariates_has_no_hom_test(
    tmp_path, toy_lanc_datasets, trait_type, test_type, adjust_lanc
):
    """With a variant's dosage among the covariates (conditioning on it), its homogeneous
    column is collinear with them, so its hom test is NaN rather than a test of rounding
    noise. In float32, where that noise is largest."""
    variant = "22:17559085:A:G"
    Y, X, step1_predictions = _step2_inputs()
    if trait_type == "bt":
        Y = jnp.round(expit(Y))
    X = np.column_stack([X, condition_dosages(toy_lanc_datasets, [variant])])
    step2(
        toy_lanc_datasets,
        Y,
        X,
        step1_predictions,
        tmp_path,
        ["0", "1", "2"],
        trait_type,
        test_type,
        min_ac=1,
        adjust_lanc=adjust_lanc,
        partition_phenotype=False,
    )
    results = pd.read_parquet(tmp_path)
    assert (results["ID"] == variant).sum() == 3
    assert results.loc[results["ID"] == variant, "LOG10P_HOM"].isna().all()
    assert results.loc[results["ID"] != variant, "LOG10P_HOM"].notna().any()


@pytest.mark.parametrize(
    ("limit", "n_samples", "n_phenotypes", "n_ancestries", "n_devices", "expected"),
    [
        (16e9, 10_000, 3, 3, 3, 999),  # plentiful: the maximum, a multiple of the devices
        (16e9, 500_000, 10, 3, 8, 8),  # 0.5 * 16e9 / (65 * 3 * 500,000 * 10) = 8.2
        (16e9, 500_000, 10, 3, 3, 6),  # 8 fit, rounded down to a multiple of 3
        (16e9, 500_000, 10, 2, 1, 12),  # fewer ancestries, more variants: 12.3
        (16e9, 500_000, 10, 6, 1, 4),  # more ancestries, fewer variants: 4.1
        (6e9, 500_000, 10, 3, 8, 3),  # fewer fit than devices: no rounding
        (1e9, 500_000, 10, 3, 8, 1),  # not even one fits: still one variant
    ],
)
def test_auto_block_size_fits_half_the_memory_limit(
    monkeypatch, limit, n_samples, n_phenotypes, n_ancestries, n_devices, expected
):
    monkeypatch.setattr(memory, "_memory_limit", lambda: int(limit))
    assert memory.auto_block_size(n_samples, n_phenotypes, n_ancestries, n_devices) == expected


def test_cgroup_memory_limit_reads_the_smallest_limit_on_any_ancestor(tmp_path):
    """A job scheduler or container may set the limit on an ancestor of the process's
    cgroup (v2), or in the separate memory hierarchy (v1). "max" means no limit."""
    v2 = tmp_path / "v2"
    (v2 / "jobs/job_1/step_0").mkdir(parents=True)
    (v2 / "memory.max").write_text("max\n")
    (v2 / "jobs/job_1/memory.max").write_text("8000000000\n")
    (v2 / "jobs/job_1/step_0/memory.max").write_text("max\n")
    proc = tmp_path / "cgroup_v2"
    proc.write_text("0::/jobs/job_1/step_0\n")
    assert memory._cgroup_memory_limit(proc, v2) == 8_000_000_000

    v1 = tmp_path / "v1"
    (v1 / "memory/jobs/job_1").mkdir(parents=True)
    (v1 / "memory/jobs/job_1/memory.limit_in_bytes").write_text("4000000000\n")
    proc = tmp_path / "cgroup_v1"
    proc.write_text("4:cpu,cpuacct:/jobs/job_1\n5:memory:/jobs/job_1\n")
    assert memory._cgroup_memory_limit(proc, v1) == 4_000_000_000

    assert memory._cgroup_memory_limit(tmp_path / "missing", v1) is None


def test_step2_applies_independent_g_and_h_allele_thresholds(tmp_path, toy_lanc_datasets):
    Y, X, step1_predictions = _step2_inputs()
    phenotypes = [str(i) for i in range(3)]
    outdir = tmp_path / "result"

    step2(
        toy_lanc_datasets,
        Y,
        X,
        step1_predictions,
        outdir,
        phenotypes,
        "qt",
        min_ac_g=0,
        min_ac_h=10_000,
    )

    output_files = list(outdir.glob("*/*.parquet"))
    assert output_files
    result = pd.read_parquet(output_files[0])
    assert not result.empty
    assert result["BETA_HOM"].isna().to_numpy().all()
    assert result["LOG10P_HOM"].isna().to_numpy().all()


def test_step2_empty_blocks_use_string_phenotype_schema(tmp_path, toy_lanc_datasets, monkeypatch):
    """Empty result tables must keep the partition column compatible with non-empty tables."""
    tables = []

    def capture_table(_, table):
        tables.append(table)

    monkeypatch.setattr(ParquetRotatingWriter, "write", capture_table)

    Y, X, step1_predictions = _step2_inputs()
    step2(
        toy_lanc_datasets,
        Y,
        X,
        step1_predictions,
        tmp_path / "result",
        [str(i) for i in range(3)],
        "qt",
        chrom="20",
        min_ac_g=10_000,
        min_ac_h=10_000,
    )

    assert tables
    assert all(table.schema.field("phenotype").type == pa.string() for table in tables)


def test_deconvolve_imputes_missing_alleles_from_their_ancestry():
    """A missing allele (-9) becomes the allele frequency of its haplotype's ancestry
    among the observed haplotypes: 2/3 for ancestry 0 and 1/3 for ancestry 1 here."""
    geno = jnp.array([[1, 0], [0, -9], [-9, 1], [1, 0]])[:, None, :]
    lanc = jnp.array([[0, 1], [0, 0], [1, 1], [0, 1]])[:, None, :]

    with jax.enable_x64(True):
        G, L = deconvolve(geno, lanc, 2)

    np.testing.assert_allclose(G[:, 0, :], [[1, 0], [2 / 3, 0], [0, 4 / 3], [1, 0]])
    np.testing.assert_array_equal(L[:, 0, :], [[1, 1], [2, 0], [0, 2], [1, 1]])


def test_deconvolve_counts_int8_genotypes_without_overflow():
    """int8 genotypes (as lanctools returns them) are counted in a wider type: 200
    samples have 399 observed haplotypes, more than int8 can hold."""
    geno = jnp.ones((200, 1, 2), dtype=jnp.int8).at[0, 0, 0].set(-9)
    lanc = jnp.zeros((200, 1, 2), dtype=jnp.uint8)

    G, L = deconvolve(geno, lanc, 2)

    np.testing.assert_array_equal(G[:, 0, :], np.tile([2, 0], (200, 1)))
    np.testing.assert_array_equal(L[:, 0, :], np.tile([2, 0], (200, 1)))


def test_prep_block_filters_on_minor_allele_count():
    """Major-allele counts must not bypass G or H allele-count filters."""
    G = jnp.array([[[1, 1]], [[1, 1]], [[1, 1]], [[0, 0]]])
    L = jnp.ones_like(G)
    M = jnp.ones((4, 1))

    *_, allele_G_mask, allele_H_mask = _prep_block(G, L, M, 2, 3)

    # The coded allele counts are 3 (per ancestry) and 6 (total), but their
    # corresponding minor allele counts are 1 and 2.
    np.testing.assert_array_equal(allele_G_mask, [[[False], [False]]])
    np.testing.assert_array_equal(allele_H_mask, [[False]])


def _naive_log10p_cct(log10p_het, log10p_hom):
    """The direct float64 CCT formula, accurate for moderate p-values."""
    T = 0.5 * np.tan(np.pi * (0.5 - 10**log10p_het)) + 0.5 * np.tan(np.pi * (0.5 - 10**log10p_hom))
    return np.log10(0.5 - np.arctan(T) / np.pi)


def test_cct_equal_p_values_return_that_p_value():
    """CCT(p, p) == p exactly, including far below the float64 range."""
    log10p = np.array([-0.01, -1.0, -5.0, -15.0, -16.0, -17.0, -30.0, -300.0, -400.0, -5000.0])
    np.testing.assert_allclose(_log10p_cct(log10p, log10p), log10p, rtol=1e-12, atol=1e-12)


def test_cct_matches_direct_formula_for_moderate_p_values():
    rng = np.random.default_rng(0)
    log10p_het = -rng.uniform(0, 10, size=(50, 3))
    log10p_hom = -rng.uniform(0, 10, size=(50, 3))
    np.testing.assert_allclose(
        _log10p_cct(log10p_het, log10p_hom),
        _naive_log10p_cct(log10p_het, log10p_hom),
        rtol=1e-6,
    )


def test_cct_small_p_values_use_harmonic_asymptote():
    """For tiny p, CCT(p1, p2) -> 1 / (0.5 / p1 + 0.5 / p2), with no -inf."""
    log10p_het = np.array([-20.0, -300.0, -1000.0])
    log10p_hom = np.array([-5.0, np.log10(0.5), -1000.0])
    expected = -np.log10(0.5 * 10.0 ** -log10p_het[:2] + 0.5 * 10.0 ** -log10p_hom[:2])
    result = _log10p_cct(log10p_het, log10p_hom)
    np.testing.assert_allclose(result[:2], expected, rtol=1e-9)
    assert result[2] == pytest.approx(-1000.0)
    assert np.all(np.isfinite(result))


def test_cct_propagates_nan_and_zero_p_values():
    result = _log10p_cct(np.array([np.nan, -np.inf, -2.0]), np.array([-2.0, -2.0, np.nan]))
    assert np.isnan(result[0])
    assert result[1] == -np.inf
    assert np.isnan(result[2])


def test_step2_skips_diff_for_unconverged_binary_first_pass(
    tmp_path, toy_lanc_datasets, monkeypatch
):
    """Check that failed first-pass binary fits do not run difference tests."""
    # The kernels are looked up in the block module, so they are patched there
    step2_module = import_module("agricola.pipeline.step2.block")
    original_no_diff = step2_module.bt_score_lanc_no_diff

    def unconverged_first_pass(*args):
        result = original_no_diff(*args)
        return result._replace(converged=jnp.zeros_like(result.converged, dtype=bool))

    def unexpected_diff_test(*args):
        raise AssertionError("difference test ran after first-pass non-convergence")

    monkeypatch.setattr(step2_module, "bt_score_lanc_no_diff", unconverged_first_pass)
    monkeypatch.setitem(
        step2_module._BT_FUNCTIONS,
        (step2_module.TestType.SCORE, True),
        unexpected_diff_test,
    )

    Y, X, step1_predictions = _step2_inputs()
    phenotypes = [str(i) for i in range(3)]
    outdir = tmp_path / "result"
    step2(
        toy_lanc_datasets,
        jnp.round(expit(Y)),
        X,
        step1_predictions,
        outdir,
        phenotypes,
        "bt",
        p_het_threshold=0.999999,
        devices=1,  # the stand-in kernel cannot be split across devices
    )

    output_files = list(outdir.glob("*/*.parquet"))
    assert output_files
    result = pd.read_parquet(output_files[0])
    assert not result["CONVERGED"].to_numpy().any()
    assert result["LOG10P_HET_VS_HOM"].isna().to_numpy().all()


def _toy_table(n: int = 3) -> pa.Table:
    return pa.table({"x": list(range(n)), "phenotype": ["trait0"] * n})


def test_writer_marks_success_and_marker_is_ignored_by_readers(tmp_path):
    outdir = tmp_path / "out"
    with ParquetRotatingWriter(outdir, partition_phenotype=False) as writer:
        writer.write(_toy_table())
    assert (outdir / SUCCESS_MARKER).exists()
    assert pq.read_table(outdir).num_rows == 3
    assert len(pd.read_parquet(outdir)) == 3


def test_writer_does_not_flush_or_mark_success_on_error(tmp_path):
    outdir = tmp_path / "out"
    with pytest.raises(RuntimeError), ParquetRotatingWriter(outdir) as writer:
        writer.write(_toy_table())
        raise RuntimeError("boom")
    assert not (outdir / SUCCESS_MARKER).exists()
    assert not list(outdir.rglob("*.parquet"))


@pytest.mark.parametrize("partition_phenotype", [True, False])
def test_writer_keeps_rows_in_write_order(tmp_path, partition_phenotype):
    # Regression: Parquet output rows used to come out in a different order on each run
    n_tables, rows_per_table = 200, 50
    tables = [
        pa.table(
            {
                "row": pa.array(np.arange(i * rows_per_table, (i + 1) * rows_per_table)),
                "phenotype": pa.array(["y0", "y1"] * (rows_per_table // 2), type=pa.string()),
            }
        )
        for i in range(n_tables)
    ]
    outdir = tmp_path / "out"
    with ParquetRotatingWriter(outdir, partition_phenotype=partition_phenotype) as writer:
        for table in tables:
            writer.write(table)

    expected = pa.concat_tables(tables).to_pandas()
    files = sorted(outdir.rglob("*.parquet"))
    if partition_phenotype:
        for file in files:
            rows = pd.read_parquet(file)["row"].to_numpy()
            phenotype = file.parent.name
            np.testing.assert_array_equal(rows, expected["row"][expected["phenotype"] == phenotype])
    else:
        (file,) = files
        np.testing.assert_array_equal(pd.read_parquet(file)["row"].to_numpy(), expected["row"])


@pytest.mark.parametrize(
    ("invalid_call", "error"),
    [
        ("binary trait with impute", ValueError),
        ("dataset that is not LancData", TypeError),
    ],
)
def test_invalid_call_leaves_existing_results_untouched(
    tmp_path, toy_lanc_datasets, invalid_call, error
):
    # Regression: step2 used to delete the output folder (overwrite=True) before
    # validating its inputs, so an invalid call wiped earlier results.
    outdir = tmp_path / "result"
    outdir.mkdir()
    previous = outdir / "previous_results.parquet"
    previous.write_text("earlier results")
    Y, X, step1_predictions = _step2_inputs()
    phenotypes = [str(i) for i in range(3)]
    datasets: list[Any]
    kwargs: dict[str, Any]
    if invalid_call == "binary trait with impute":
        datasets, Y, kwargs = (
            toy_lanc_datasets,
            jnp.round(expit(Y)),
            {"trait_type": "bt", "impute": True},
        )
    else:
        datasets, kwargs = [object()], {"trait_type": "qt"}

    with pytest.raises(error):
        step2(datasets, Y, X, step1_predictions, outdir, phenotypes, overwrite=True, **kwargs)

    assert previous.read_text() == "earlier results"


def test_valid_call_with_overwrite_replaces_earlier_results(tmp_path, toy_lanc_datasets):
    outdir = tmp_path / "result"
    outdir.mkdir()
    previous = outdir / "previous_results.parquet"
    previous.write_text("earlier results")
    Y, X, step1_predictions = _step2_inputs()

    step2(toy_lanc_datasets, Y, X, step1_predictions, outdir, ["0", "1", "2"], "qt", overwrite=True)

    assert not previous.exists()
    assert (outdir / SUCCESS_MARKER).exists()
