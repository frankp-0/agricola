# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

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
from lanctools import LancData

from agricola import step2
from agricola.pipeline.step2.block import _log10p_cct, _prep_block
from agricola.pipeline.step2.het_vs_hom import _fixed_size_chunks
from agricola.pipeline.writer import SUCCESS_MARKER, ParquetRotatingWriter
from agricola.validation.inputs import validate_step2_inputs


@pytest.fixture
def toy_data():
    data = [
        LancData(
            plink_prefix="tests/data/chr" + str(chr),
            lanc_file="tests/data/chr" + str(chr) + ".lanc",
        )
        for chr in range(20, 23)
    ]
    return data


def valid_inputs(P=3, C=1):
    """Utility for constructing minimal valid inputs."""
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


def test_step2_dataset_elements_type_error(tmp_path):
    """Check that bad datasets throws error"""
    Y, X, step1_predictions = valid_inputs()
    phenotypes = [str(i) for i in range(3)]
    outdir = tmp_path / "result"
    with pytest.raises(TypeError, match="must be LancData"):
        step2([object()], Y, X, step1_predictions, outdir, phenotypes, "qt")  # pyright: ignore

    Y = jnp.round(expit(Y))
    with pytest.raises(TypeError, match="must be LancData"):
        step2([object()], Y, X, step1_predictions, outdir, phenotypes, "bt")  # pyright: ignore


def test_step2_pred_dim_error(tmp_path):
    """Check that bad Z dimensions throws error"""
    Y, X, step1_predictions = valid_inputs()
    step1_predictions["21"] = np.ones(shape=(1, 6, 4))
    phenotypes = [i for i in range(3)]
    outdir = tmp_path / "result"
    with pytest.raises(TypeError, match="must be LancData"):
        step2([object()], Y, X, step1_predictions, outdir, phenotypes, "qt")  # pyright: ignore

    Y = jnp.round(expit(Y))
    with pytest.raises(TypeError, match="must be LancData"):
        step2([object()], Y, X, step1_predictions, outdir, phenotypes, "bt")  # pyright: ignore


def test_step2_Y_dim_error(tmp_path, toy_data):
    """Check that 1D Y throws error"""
    _, X, step1_predictions = valid_inputs()
    phenotypes = [str(i) for i in range(3)]
    outdir = tmp_path / "result"
    with pytest.raises(ValueError, match="Y must be 2D"):
        step2(toy_data, jnp.zeros(5), X, step1_predictions, outdir, phenotypes, "qt")  # pyright: ignore

    with pytest.raises(ValueError, match="Y must be 2D"):
        step2(toy_data, jnp.zeros(5), X, step1_predictions, outdir, phenotypes, "bt")  # pyright: ignore


def test_step2_X_dim_error(tmp_path, toy_data):
    """Check that 1D X throws error"""
    Y, _, step1_predictions = valid_inputs()
    phenotypes = [str(i) for i in range(3)]
    outdir = tmp_path / "result"
    with pytest.raises(ValueError, match="X must be 2D"):
        step2(
            toy_data,
            Y,
            jnp.zeros(10),
            step1_predictions,
            outdir,
            phenotypes,
            "qt",
        )  # pyright: ignore

    Y = jnp.round(expit(Y))
    with pytest.raises(ValueError, match="X must be 2D"):
        step2(
            toy_data,
            Y,
            jnp.zeros(10),
            step1_predictions,
            outdir,
            phenotypes,
            "bt",
        )  # pyright: ignore


def test_step2_X_matches_N_error(tmp_path, toy_data):
    """Check that N mis-match with X throws error"""
    Y, _, step1_predictions = valid_inputs()
    phenotypes = [str(i) for i in range(3)]
    outdir = tmp_path / "result"
    with pytest.raises(ValueError, match="must match Y\\.shape"):
        step2(
            toy_data,
            Y,
            jnp.zeros((5, 2)),
            step1_predictions,
            outdir,
            phenotypes,
            "qt",
        )  # pyright: ignore


def test_step2_phenotype_and_prediction_validation(tmp_path, toy_data):
    Y, X, step1_predictions = valid_inputs()
    outdir = tmp_path / "result"

    with pytest.raises(ValueError, match="phenotype has length"):
        step2(toy_data, Y, X, step1_predictions, outdir, ["0"], "qt")

    missing = dict(step1_predictions)
    missing["20"] = missing["20"].drop(columns=["1"])
    with pytest.raises(KeyError):
        step2(toy_data, Y, X, missing, outdir, ["0", "1", "2"], "qt")


def test_step2_predictions_match_jax_dtype(toy_data):
    """Step-1 predictions retain the precision used by JAX computations."""
    Y, X, step1_predictions = valid_inputs()
    step1_predictions = {
        chrom: prediction.astype(np.float64) for chrom, prediction in step1_predictions.items()
    }
    phenotypes = [str(i) for i in range(3)]

    _, _, predictions, _, _, _ = validate_step2_inputs(
        toy_data,
        Y,
        X,
        phenotypes,
        step1_predictions,
        1000,
        None,
        None,
        "score",
        "qt",
    )

    assert predictions is not None
    assert all(prediction.dtype == Y.dtype for prediction in predictions.values())


def test_step2_enum_batch_and_variant_validation(tmp_path, toy_data):
    Y, X, step1_predictions = valid_inputs()
    phenotypes = [str(i) for i in range(3)]
    outdir = tmp_path / "result"

    with pytest.raises(ValueError):
        step2(toy_data, Y, X, step1_predictions, outdir, phenotypes, "invalid")
    with pytest.raises(ValueError):
        step2(toy_data, Y, X, step1_predictions, outdir, phenotypes, "qt", test_type="invalid")
    with pytest.raises(ValueError, match="B must be a positive integer"):
        step2(toy_data, Y, X, step1_predictions, outdir, phenotypes, "qt", B=0)
    with pytest.raises(ValueError, match=r"p_het_threshold must be in \[0, 1\]"):
        step2(
            toy_data,
            Y,
            X,
            step1_predictions,
            outdir,
            phenotypes,
            "qt",
            p_het_threshold=-0.1,
        )
    with pytest.raises(TypeError, match="variants must be a list of strings"):
        step2(toy_data, Y, X, step1_predictions, outdir, phenotypes, "qt", variants=[1])  # pyright: ignore
    with pytest.raises(ValueError, match="min_ac_g and min_ac_h must be non-negative"):
        step2(
            toy_data,
            Y,
            X,
            step1_predictions,
            outdir,
            phenotypes,
            "qt",
            min_ac_g=-1,
        )

    Y = jnp.round(expit(Y))
    with pytest.raises(ValueError, match="must match Y\\.shape"):
        step2(
            toy_data,
            Y,
            jnp.zeros((5, 2)),
            step1_predictions,
            outdir,
            phenotypes,
            "bt",
        )  # pyright: ignore


### ─────────────────────────────────────────────────────────────
### Other
### ─────────────────────────────────────────────────────────────


def test_step2_valid_input_qt(tmp_path, toy_data):
    """Check that valid data throws no type errors"""
    Y, X, step1_predictions = valid_inputs()
    phenotypes = [str(i) for i in range(3)]
    outdir = tmp_path / "result"
    step2(toy_data, Y, X, step1_predictions, outdir, phenotypes, "qt")
    step2(
        toy_data,
        Y,
        X,
        step1_predictions,
        outdir,
        phenotypes,
        "qt",
        adjust_lanc=True,
    )


def test_step2_zero_p_het_threshold(tmp_path, toy_data):
    """Check that a zero heterogeneity threshold suppresses difference tests."""
    Y, X, step1_predictions = valid_inputs()
    phenotypes = [str(i) for i in range(3)]
    outdir = tmp_path / "result"

    step2(
        toy_data,
        Y,
        X,
        step1_predictions,
        outdir,
        phenotypes,
        "qt",
        p_het_threshold=0,
    )

    output_files = list(outdir.glob("*/*.parquet"))
    assert output_files
    result = pd.read_parquet(output_files[0])
    assert result["LOG10P_HET_VS_HOM"].isna().to_numpy().all()


def test_step2_applies_independent_g_and_h_allele_thresholds(tmp_path, toy_data):
    Y, X, step1_predictions = valid_inputs()
    phenotypes = [str(i) for i in range(3)]
    outdir = tmp_path / "result"

    step2(
        toy_data,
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


def test_step2_empty_blocks_use_string_phenotype_schema(tmp_path, toy_data, monkeypatch):
    """Empty result tables must keep the partition column compatible with non-empty tables."""
    tables = []

    def capture_table(_, table):
        tables.append(table)

    monkeypatch.setattr(ParquetRotatingWriter, "write", capture_table)

    Y, X, step1_predictions = valid_inputs()
    step2(
        toy_data,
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


def test_step2_skips_diff_for_unconverged_binary_first_pass(tmp_path, toy_data, monkeypatch):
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

    Y, X, step1_predictions = valid_inputs()
    phenotypes = [str(i) for i in range(3)]
    outdir = tmp_path / "result"
    step2(
        toy_data,
        jnp.round(expit(Y)),
        X,
        step1_predictions,
        outdir,
        phenotypes,
        "bt",
        p_het_threshold=0.999999,
    )

    output_files = list(outdir.glob("*/*.parquet"))
    assert output_files
    result = pd.read_parquet(output_files[0])
    assert not result["CONVERGED"].to_numpy().any()
    assert result["LOG10P_HET_VS_HOM"].isna().to_numpy().all()


def test_step2_valid_input_bt(tmp_path, toy_data):
    """Check that valid data throws no type errors"""
    Y, X, step1_predictions = valid_inputs()
    Y = jnp.round(expit(Y))
    phenotypes = [str(i) for i in range(3)]
    outdir = tmp_path / "result"
    step2(toy_data, Y, X, step1_predictions, outdir, phenotypes, "bt")
    step2(
        toy_data,
        Y,
        X,
        step1_predictions,
        outdir,
        phenotypes,
        "bt",
        adjust_lanc=True,
    )


def test_step2_sample_count_mismatch_error(toy_data):
    """Genotype samples selected by idx_sample must line up with the rows of Y."""
    Y, X, step1_predictions = valid_inputs()
    phenotypes = [str(i) for i in range(3)]
    idx_sample = np.arange(Y.shape[0] - 1, dtype=np.uint32)
    with pytest.raises(ValueError, match="does not match number of rows in Y"):
        validate_step2_inputs(
            toy_data, Y, X, phenotypes, step1_predictions, 1000, idx_sample, None, "score", "qt"
        )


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


def test_fixed_size_chunks_pad_last_chunk_and_report_real_entries():
    chunks = list(_fixed_size_chunks(np.array([3, 5, 8, 9, 12]), size=2))

    assert [n_real for _, n_real in chunks] == [2, 2, 1]
    np.testing.assert_array_equal(chunks[0][0], [3, 5])
    np.testing.assert_array_equal(chunks[2][0], [12, 12])  # padded by repeating


def test_fixed_size_chunks_of_nothing_is_empty():
    assert list(_fixed_size_chunks(np.array([], dtype=int), size=4)) == []


@pytest.mark.parametrize(
    ("invalid_call", "error"),
    [
        ("binary trait with impute", ValueError),
        ("dataset that is not LancData", TypeError),
    ],
)
def test_invalid_call_leaves_existing_results_untouched(tmp_path, toy_data, invalid_call, error):
    # Regression: step2 used to delete the output folder (overwrite=True) before
    # validating its inputs, so an invalid call wiped earlier results.
    outdir = tmp_path / "result"
    outdir.mkdir()
    previous = outdir / "previous_results.parquet"
    previous.write_text("earlier results")
    Y, X, step1_predictions = valid_inputs()
    phenotypes = [str(i) for i in range(3)]
    datasets: list[Any]
    kwargs: dict[str, Any]
    if invalid_call == "binary trait with impute":
        datasets, Y, kwargs = toy_data, jnp.round(expit(Y)), {"trait_type": "bt", "impute": True}
    else:
        datasets, kwargs = [object()], {"trait_type": "qt"}

    with pytest.raises(error):
        step2(datasets, Y, X, step1_predictions, outdir, phenotypes, overwrite=True, **kwargs)

    assert previous.read_text() == "earlier results"
