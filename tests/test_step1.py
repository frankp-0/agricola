# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import expit

from agricola.io.genotypes import PgenData
from agricola.pipeline.step1.level0 import level0
from agricola.pipeline.step1.level1 import _bt_cv_loglik, level1


@pytest.fixture
def toy_data():
    data = [PgenData("tests/data/chr" + str(chr)) for chr in range(20, 23)]
    return data


def valid_inputs_0(P=3, K=5, C=1, H=4):
    """Utility for constructing minimal valid inputs for step 0."""
    N = 20
    key0 = jax.random.key(30091324)
    key = jax.random.key(8899134)
    Y = jax.random.normal(key0, shape=(N, P))
    X = jax.random.normal(key, shape=(N, C))
    train_mask = jnp.ones((N, K))
    test_mask = jnp.ones((N, K))
    h2_prior = jnp.linspace(0.1, 0.9, H)
    phenotypes = [str(i) for i in range(Y.shape[1])]
    return Y, X, phenotypes, train_mask, test_mask, h2_prior


def valid_inputs_1(P=3, C=1, H=4):
    """Utility for constructing minimal valid inputs."""
    pref = "tests/data/level0/"
    level0_dicts = [
        {
            "20": f"{pref}{i}_20.npy",
            "21": f"{pref}{i}_21.npy",
            "22": f"{pref}{i}_22.npy",
        }
        for i in range(3)
    ]
    level0_files = dict(zip([str(i) for i in range(3)], level0_dicts, strict=True))
    Y, X, phenotypes, train_mask, test_mask, h2_prior = valid_inputs_0(P, C, H)
    h2_prior = jnp.linspace(0.1, 0.9, H)
    return level0_files, Y, X, phenotypes, train_mask, test_mask, h2_prior


### ─────────────────────────────────────────────────────────────
### Level 0
### ─────────────────────────────────────────────────────────────


def test_step0_dataset_elements_type_error():
    """Check that bad datasets throws error"""
    Y, X, phenotypes, train_mask, test_mask, h2 = valid_inputs_0()
    with pytest.raises(TypeError, match="must be PgenData"):
        level0([object()], Y, X, phenotypes, train_mask, test_mask, h2)  # pyright: ignore


def test_level0_Y_dim_error(
    toy_data,
):
    """Check that 1D Y throws error"""
    _, X, phenotypes, train_mask, test_mask, h2 = valid_inputs_0()
    with pytest.raises(ValueError, match="Y must be 2D"):
        level0(toy_data, jnp.zeros(5), X, phenotypes, train_mask, test_mask, h2)


def test_level0_X_dim_error(
    toy_data,
):
    """Check that 1D X throws error"""
    Y, _, phenotypes, train_mask, test_mask, h2 = valid_inputs_0()
    with pytest.raises(ValueError, match="X must be 2D"):
        level0(toy_data, Y, jnp.zeros((10,)), phenotypes, train_mask, test_mask, h2)


def test_level0_X_matches_N_error(
    toy_data,
):
    """Check that N mis-match with X throws error"""
    Y, _, phenotypes, train_mask, test_mask, h2 = valid_inputs_0()
    wrong_X = jnp.zeros((5, 2))
    with pytest.raises(ValueError, match="must match Y\\.shape"):
        level0(toy_data, Y, wrong_X, phenotypes, train_mask, test_mask, h2)


def test_level0_h2_prior_dim_error(
    toy_data,
):
    """Check that h2_prior with wrong dimension throws error"""
    Y, X, phenotypes, train_mask, test_mask, _ = valid_inputs_0()
    with pytest.raises(ValueError, match="h2_prior must be 1D"):
        level0(toy_data, Y, X, phenotypes, train_mask, test_mask, jnp.ones((3, 2)))


def test_level0_h2_prior_domain_error(
    toy_data,
):
    """Check that h2_prior outside (0,1) throws error"""
    Y, X, phenotypes, train_mask, test_mask, _ = valid_inputs_0()
    with pytest.raises(ValueError, match="in the open interval"):
        level0(
            toy_data,
            Y,
            X,
            phenotypes,
            train_mask,
            test_mask,
            jnp.array([0.5, 0.0, 0.7]),
        )


@pytest.mark.parametrize("B", [0, -5, 3.14, "foo"])
def test_level0_B_error(
    B,
    toy_data,
):
    """Check that bad B throws error"""
    Y, X, phenotypes, train_mask, test_mask, h2 = valid_inputs_0()
    with pytest.raises(ValueError, match="B must be a positive integer"):
        level0(toy_data, Y, X, phenotypes, train_mask, test_mask, h2, B=B)


def test_level0_variants_type_error(
    toy_data,
):
    """Check that bad variants type throws error"""
    Y, X, phenotypes, train_mask, test_mask, h2 = valid_inputs_0()
    with pytest.raises(TypeError, match="variants must be a list of strings"):
        level0(
            toy_data,
            Y,
            X,
            phenotypes,
            train_mask,
            test_mask,
            h2,
            variants=[1, 2, 3],  # pyright: ignore
        )


def test_level0_validation(toy_data, tmp_path: Path):
    """Check valid results"""
    Y, X, phenotypes, train_mask, test_mask, h2 = valid_inputs_0()
    level0_files = level0(
        toy_data,
        Y,
        X,
        phenotypes,
        train_mask,
        test_mask,
        h2,
        B=100,
        level0_dir=str(tmp_path),
    )
    for pheno in ["1", "2"]:
        for chrom in ["20", "21", "22"]:
            expected = np.load(f"tests/data/level0/{pheno}_{chrom}.npy")
            actual = np.load(level0_files[pheno][chrom])
            assert actual.dtype == Y.dtype
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


### ─────────────────────────────────────────────────────────────
### Level 1
### ─────────────────────────────────────────────────────────────


def test_level1_Y_dim_error():
    """Check that 1D Y throws error"""
    level0_files, _, X, phenos, train, test, h2 = valid_inputs_1()
    with pytest.raises(ValueError, match="Y must be 2D"):
        level1(level0_files, jnp.zeros(5), X, phenos, train, test, h2, "qt")

    with pytest.raises(ValueError, match="Y must be 2D"):
        level1(level0_files, jnp.zeros(5), X, phenos, train, test, h2, "bt")


def test_level1_X_dim_error():
    """Check that 1D X throws error"""
    level0_files, Y, _, phenos, train, test, h2 = valid_inputs_1()
    with pytest.raises(ValueError, match="X must be 2D"):
        level1(level0_files, Y, jnp.zeros((10,)), phenos, train, test, h2, "qt")

    Y = jnp.round(expit(Y))
    with pytest.raises(ValueError, match="X must be 2D"):
        level1(level0_files, Y, jnp.zeros((10,)), phenos, train, test, h2, "bt")


def test_level1_X_matches_N_error():
    """Check that N mis-match with X throws error"""
    level0_files, Y, _, phenos, train, test, h2 = valid_inputs_1()
    with pytest.raises(ValueError, match="must match Y\\.shape"):
        level1(level0_files, Y, jnp.zeros((5, 2)), phenos, train, test, h2, "qt")

    Y = jnp.round(expit(Y))
    with pytest.raises(ValueError, match="must match Y\\.shape"):
        level1(level0_files, Y, jnp.zeros((5, 2)), phenos, train, test, h2, "bt")


def test_level1_mask_dim_error():
    """Check that 1D train/test mask throws error"""
    level0_files, Y, X, phenos, _, _, h2 = valid_inputs_1()
    with pytest.raises(ValueError, match=r"train_mask.*must be 2D"):
        level1(level0_files, Y, X, phenos, jnp.ones((10,)), jnp.ones((10, 2)), h2, "qt")

    Y = jnp.round(expit(Y))
    with pytest.raises(ValueError, match=r"train_mask.*must be 2D"):
        level1(level0_files, Y, X, phenos, jnp.ones((10,)), jnp.ones((10, 2)), h2, "bt")


def test_level1_mask_shape_mismatch_error():
    """Check that train/test mask shape mis-match throws error"""
    level0_files, Y, X, phenos, _, _, h2 = valid_inputs_1()
    with pytest.raises(ValueError, match=r"same shape|train_mask.*must be 2D"):
        level1(level0_files, Y, X, phenos, jnp.ones((10, 2)), jnp.ones((10, 3)), h2, "qt")

    Y = jnp.round(expit(Y))
    with pytest.raises(ValueError, match=r"same shape|train_mask.*must be 2D"):
        level1(level0_files, Y, X, phenos, jnp.ones((10, 2)), jnp.ones((10, 3)), h2, "bt")


def test_level1_single_mask_shape_error():
    level0_files, Y, X, phenos, _, _, h2 = valid_inputs_1()
    with pytest.raises(ValueError, match=r"test_mask.*must be 2D"):
        level1(level0_files, Y, X, phenos, None, jnp.ones(10), h2, "qt")  # pyright: ignore


def test_level1_h2_prior_dim_error():
    """Check that h2_prior with wrong dimension throws error"""
    level0_files, Y, X, phenos, train, test, _ = valid_inputs_1()
    with pytest.raises(ValueError, match="h2_prior must be 1D"):
        level1(level0_files, Y, X, phenos, train, test, jnp.ones((3, 2)), "qt")

    Y = jnp.round(expit(Y))
    with pytest.raises(ValueError, match="h2_prior must be 1D"):
        level1(level0_files, Y, X, phenos, train, test, jnp.ones((3, 2)), "bt")


def test_level1_h2_prior_domain_error():
    """Check that h2_prior outside (0,1) throws error"""
    level0_files, Y, X, phenos, train, test, _ = valid_inputs_1()
    with pytest.raises(ValueError, match="in the open interval"):
        level1(level0_files, Y, X, phenos, train, test, jnp.array([0.5, 0.0, 0.7]), "qt")

    Y = jnp.round(expit(Y))
    with pytest.raises(ValueError, match="in the open interval"):
        level1(level0_files, Y, X, phenos, train, test, jnp.array([0.5, 0.0, 0.7]), "bt")


def test_level1_qt_validation():
    """Check valid level 1 qt"""
    level0_files, Y, X, phenos, train, test, h2 = valid_inputs_1()
    result = level1(level0_files, Y, X, phenos, train, test, h2, "qt")
    for prediction in result.values():
        assert all(dtype == Y.dtype for dtype in prediction.dtypes)

    for pheno in ["0", "1", "2"]:
        for chrom in ["20", "21", "22"]:
            actual = result[chrom][pheno]
            expected = np.load("tests/data/level1/qt_level1.npz")[f"{chrom}_{pheno}"]
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


def test_level1_bt_valid_input():
    """Check valid level 1 bt"""
    ## cross-validation
    level0_files, Y, X, phenos, train, test, h2 = valid_inputs_1()
    Y = jnp.round(expit(Y))
    result = level1(level0_files, Y, X, phenos, train, test, h2, "bt", False)

    for pheno in ["0", "1", "2"]:
        for chrom in ["20", "21", "22"]:
            actual = result[chrom][pheno]
            expected = np.load("tests/data/level1/bt_level1.npz")[f"{chrom}_{pheno}"]
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)

    ## loco
    result = level1(level0_files, Y, X, phenos, train, test, h2, "bt", True)

    for pheno in ["0", "1", "2"]:
        for chrom in ["20", "21", "22"]:
            actual = result[chrom][pheno]
            expected = np.load("tests/data/level1/bt_loco_level1.npz")[f"{chrom}_{pheno}"]
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


def test_bt_cv_loglik_matches_bernoulli_loglik_with_offset():
    rng = np.random.default_rng(0)
    Y = rng.integers(0, 2, size=200).astype(float)
    eta = rng.normal(size=(200, 4))
    offset = rng.normal(-2, 1, size=200)
    mu = expit(eta + offset[:, None])
    expected = np.sum(Y[:, None] * np.log(mu) + (1 - Y[:, None]) * np.log1p(-mu), axis=0)
    np.testing.assert_allclose(_bt_cv_loglik(jnp.asarray(Y), eta, offset), expected, rtol=1e-6)


def test_bt_cv_loglik_selects_best_fit_for_rare_trait():
    """With a strongly negative offset, ignoring the offset in softplus favours
    predictions that are too low."""
    N = 1000
    Y = jnp.zeros(N).at[:50].set(1.0)  # prevalence ~ expit(-3)
    offset = jnp.full(N, -3.0)
    eta = jnp.stack([jnp.zeros(N), jnp.full(N, -1.0)], axis=1)
    assert np.argmax(_bt_cv_loglik(Y, eta, offset)) == 0


@pytest.mark.parametrize("memory_mode", ["standard", "low", "lowest"])
@pytest.mark.parametrize("loocv", [False, True])
def test_level1_bt_missing_phenotypes_match_complete_case_fit(tmp_path, loocv, memory_mode):
    """Samples with a missing binary phenotype must not influence the level 1 fit.

    Fitting with NaNs for some samples should give the same predictions for the
    observed samples as fitting on the observed samples alone.
    """
    level0_files, Y, X, phenos, train, test, h2 = valid_inputs_1()
    Y = jnp.round(expit(Y))
    missing = np.array([2, 9, 15])
    observed = np.setdiff1d(np.arange(Y.shape[0]), missing)
    Y_missing = Y.at[missing, :].set(jnp.nan)

    # Level 0 predictions for the observed samples only
    level0_subset = {}
    for pheno, files in level0_files.items():
        level0_subset[pheno] = {}
        for chrom, path in files.items():
            subset_path = tmp_path / f"{pheno}_{chrom}.npy"
            np.save(subset_path, np.load(path)[observed])
            level0_subset[pheno][chrom] = str(subset_path)

    result = level1(level0_files, Y_missing, X, phenos, train, test, h2, "bt", loocv, memory_mode)
    expected = level1(
        level0_subset,
        Y[observed],
        X[observed],
        phenos,
        train[observed],
        test[observed],
        h2,
        "bt",
        loocv,
        memory_mode,
    )
    for chrom in ["20", "21", "22", "all"]:
        np.testing.assert_allclose(
            result[chrom].to_numpy()[observed], expected[chrom].to_numpy(), rtol=1e-4, atol=1e-5
        )
