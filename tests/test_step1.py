# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Tests for step 1: level 0, level 1 and the cross-validation masks.

- Stored outputs: level 0 and level 1 predictions on the toy data are compared with
  files in tests/data/level0 and tests/data/level1. They catch any change in results.
- Independent references: fold-sum ridge predictions (level 0 and level 1) against
  direct fits on each fold's training samples, missing genotype calls against the
  same block with them mean-imputed by hand, the level 1 penalties against regenie's
  formulas, the binary cross-validation criterion against the Bernoulli log-likelihood,
  and missing binary phenotypes against a complete-case fit.
- Input validation: one table per level of invalid inputs and the expected error.
"""

from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import expit

from agricola.io.genotypes import PgenData
from agricola.numerical.linear_algebra import stdize
from agricola.pipeline.step1.cross_validation import fold_rows, get_cv_mask, split_folds
from agricola.pipeline.step1.level0 import _level0_block, _level0_ridge, level0
from agricola.pipeline.step1.level1 import (
    _bt_cv_loglik,
    _cv_chromosome_contributions,
    _ridge_penalties,
    level1,
)


def _level0_inputs(P=3, K=5, C=1, H=4):
    """Random phenotypes and covariates for the 20 toy samples, and K-fold CV masks."""
    N = 20
    key0 = jax.random.key(30091324)
    key = jax.random.key(8899134)
    Y = jax.random.normal(key0, shape=(N, P))
    X = jax.random.normal(key, shape=(N, C))
    train_mask, test_mask = get_cv_mask(N, K, jax.random.key(5))
    h2_prior = jnp.linspace(0.1, 0.9, H)
    phenotypes = [str(i) for i in range(Y.shape[1])]
    return Y, X, phenotypes, train_mask, test_mask, h2_prior


def _level1_inputs():
    """Level 0 prediction files from tests/data/level0 and matching level 1 inputs.

    The stored level 1 outputs were generated with four folds and four covariates, so
    these are fixed here.
    """
    pref = "tests/data/level0/"
    level0_files = {
        str(i): {chrom: f"{pref}{i}_{chrom}.npy" for chrom in ("20", "21", "22")} for i in range(3)
    }
    Y, X, phenotypes, train_mask, test_mask, h2_prior = _level0_inputs(P=3, K=4, C=4)
    return level0_files, Y, X, phenotypes, train_mask, test_mask, h2_prior


### ─────────────────────────────────────────────────────────────
### Level 0
### ─────────────────────────────────────────────────────────────


def test_level0_matches_stored_output(toy_pgen_datasets, tmp_path: Path):
    Y, X, phenotypes, train_mask, test_mask, h2 = _level0_inputs()
    level0_files = level0(
        toy_pgen_datasets,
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


def _direct_fold_fit(X, Y, train, alpha):
    """Ridge coefficients from the training samples alone, (B, P)."""
    X_train, Y_train = X[train], Y[train]
    return np.linalg.solve(X_train.T @ X_train + alpha * np.eye(X.shape[1]), X_train.T @ Y_train)


def test_level0_ridge_matches_direct_fits_per_fold():
    """Each sample's prediction comes from a ridge fit on the other folds' samples, with
    23 samples in 5 folds so the folds differ in size."""
    rng = np.random.default_rng(1)
    N, B, P, C, M = 23, 6, 2, 2, 40
    G = rng.integers(0, 3, size=(N, B)).astype(float)
    Y = rng.normal(size=(N, P))
    Q, _ = np.linalg.qr(rng.normal(size=(N, C)))
    h2 = np.array([0.2, 0.7])
    _, test_mask = get_cv_mask(N, 5, jax.random.key(2))
    test_mask = np.asarray(test_mask)

    with jax.enable_x64(True):
        actual = np.asarray(_level0_ridge(G, Y, Q, fold_rows(test_mask), M, jnp.asarray(h2)))

        X = np.asarray(stdize(jnp.asarray(G - Q @ (Q.T @ G))))
        expected = np.zeros((N, P, len(h2)))
        for a, alpha in enumerate(M * (1 - h2) / h2):
            for held_out in test_mask.T:
                beta = _direct_fold_fit(X, Y, ~held_out, alpha)
                expected[held_out, :, a] = X[held_out] @ beta
        expected = np.asarray(stdize(jnp.asarray(expected)))
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


class _DosageDataset:
    """Stand-in for PgenData that returns fixed dosages."""

    def __init__(self, dosages):
        self.dosages = dosages

    def get_dosages(self, block):
        return self.dosages[:, block]


def test_level0_block_mean_imputes_missing_calls():
    """Missing calls (-9) give the same predictions as replacing them with the variant's
    mean dosage over the samples in the analysis (not the samples left out)."""
    rng = np.random.default_rng(6)
    N, B, P = 15, 4, 2
    dosages = rng.integers(0, 3, size=(N + 3, B)).astype(np.int8)
    dosages[[0, 3, 7], [0, 0, 2]] = -9
    idx_sample = np.arange(3, N + 3)  # samples 0-2 are not in the analysis
    Y = rng.normal(size=(N, P))
    Q, _ = np.linalg.qr(rng.normal(size=(N, 2)))
    h2 = jnp.array([0.3, 0.6])
    _, test_mask = get_cv_mask(N, 3, jax.random.key(7))
    rows = fold_rows(test_mask)

    imputed = dosages[idx_sample].astype(float)
    for b in range(B):
        missing = imputed[:, b] < 0
        imputed[missing, b] = imputed[~missing, b].mean()

    with jax.enable_x64(True):
        block = np.arange(B)
        dataset = cast(PgenData, _DosageDataset(dosages))
        Y_, Q_, idx = jnp.asarray(Y), jnp.asarray(Q), jnp.asarray(idx_sample)
        actual = _level0_block(dataset, Y_, Q_, rows, idx, block, h2, 50, B)
        expected = _level0_ridge(imputed, Y, Q, rows, 50, h2)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


LEVEL0_INVALID_INPUTS = {
    "dataset is not PgenData": ({"datasets": [object()]}, TypeError, "must be PgenData"),
    "Y is 1D": ({"Y": jnp.zeros(5)}, ValueError, "Y must be 2D"),
    "X is 1D": ({"X": jnp.zeros(10)}, ValueError, "X must be 2D"),
    "X has wrong N": ({"X": jnp.zeros((5, 2))}, ValueError, r"must match Y\.shape"),
    "h2_prior is 2D": ({"h2_prior": jnp.ones((3, 2))}, ValueError, "h2_prior must be 1D"),
    "h2_prior outside (0, 1)": (
        {"h2_prior": jnp.array([0.5, 0.0, 0.7])},
        ValueError,
        "in the open interval",
    ),
    "B is zero": ({"B": 0}, ValueError, "B must be a positive integer"),
    "B is negative": ({"B": -5}, ValueError, "B must be a positive integer"),
    "B is not an integer": ({"B": 3.14}, ValueError, "B must be a positive integer"),
    "variants are not strings": (
        {"variants": [1, 2, 3]},
        TypeError,
        "variants must be a list of strings",
    ),
    "only one fold": (
        {"train_mask": jnp.zeros((20, 1)), "test_mask": jnp.ones((20, 1))},
        ValueError,
        "at least 2 folds",
    ),
    "a sample held out twice": (
        {"train_mask": jnp.zeros((20, 2)), "test_mask": jnp.ones((20, 2))},
        ValueError,
        "exactly one fold",
    ),
    "train_mask overlaps test_mask": (
        {"train_mask": jnp.ones((20, 2)), "test_mask": jnp.eye(20, 2)[jnp.arange(20) % 2]},
        ValueError,
        "trained on in the others",
    ),
}


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    LEVEL0_INVALID_INPUTS.values(),
    ids=LEVEL0_INVALID_INPUTS.keys(),
)
def test_level0_rejects_invalid_inputs(toy_pgen_datasets, overrides, error, match):
    Y, X, phenotypes, train_mask, test_mask, h2 = _level0_inputs()
    args = dict(
        datasets=toy_pgen_datasets,
        Y=Y,
        X=X,
        phenotypes=phenotypes,
        train_mask=train_mask,
        test_mask=test_mask,
        h2_prior=h2,
    )
    with pytest.raises(error, match=match):
        level0(**{**args, **overrides})


### ─────────────────────────────────────────────────────────────
### Level 1
### ─────────────────────────────────────────────────────────────


def test_level1_qt_matches_stored_output():
    level0_files, Y, X, phenos, train, test, h2 = _level1_inputs()
    result = level1(level0_files, Y, X, phenos, train, test, h2, "qt")
    for prediction in result.values():
        assert all(dtype == Y.dtype for dtype in prediction.dtypes)

    for pheno in ["0", "1", "2"]:
        for chrom in ["20", "21", "22"]:
            actual = result[chrom][pheno]
            expected = np.load("tests/data/level1/qt_level1.npz")[f"{chrom}_{pheno}"]
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    ("loocv", "stored"), [(False, "bt_level1.npz"), (True, "bt_loco_level1.npz")]
)
def test_level1_bt_matches_stored_output(loocv, stored):
    level0_files, Y, X, phenos, train, test, h2 = _level1_inputs()
    Y = jnp.round(expit(Y))
    result = level1(level0_files, Y, X, phenos, train, test, h2, "bt", loocv)

    for pheno in ["0", "1", "2"]:
        for chrom in ["20", "21", "22"]:
            actual = result[chrom][pheno]
            expected = np.load(f"tests/data/level1/{stored}")[f"{chrom}_{pheno}"]
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


def test_cv_chromosome_contributions_use_each_samples_own_fold():
    """Each sample's prediction uses the coefficients fitted without its fold, split by
    chromosome."""
    rng = np.random.default_rng(3)
    N, B, A, K = 13, 5, 2, 3
    Z = rng.normal(size=(N, B))
    beta = rng.normal(size=(A, K, B))
    chromosome_mask = np.eye(2)[[0, 0, 1, 1, 1]]
    _, test_mask = get_cv_mask(N, K, jax.random.key(4))
    fold = np.argmax(np.asarray(test_mask), axis=1)

    rows = fold_rows(test_mask)
    Z_folds = split_folds(jnp.asarray(Z), rows)
    actual = _cv_chromosome_contributions(Z_folds, jnp.asarray(beta), chromosome_mask, rows, N)
    expected = np.einsum("nb,anb,bc->nac", Z, beta[:, fold, :], chromosome_mask)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_level1_penalties_follow_regenie():
    """Penalties as in regenie's Step1_Models.cpp: m * (1 - h2) / h2 for ridge, scaled by
    3 / pi^2 for logistic ridge, where the logit-scale residual variance is pi^2 / 3."""
    h2 = jnp.array([0.01, 0.255, 0.5, 0.745, 0.99])
    m = 415
    expected_ridge = m * (1 - np.asarray(h2)) / np.asarray(h2)

    np.testing.assert_allclose(_ridge_penalties(h2, m), expected_ridge, rtol=1e-6)
    np.testing.assert_allclose(
        _ridge_penalties(h2, m, logistic=True), expected_ridge * 3 / np.pi**2, rtol=1e-6
    )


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
    level0_files, Y, X, phenos, train, test, h2 = _level1_inputs()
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


LEVEL1_INVALID_INPUTS = {
    "Y is 1D": ({"Y": jnp.zeros(5)}, ValueError, "Y must be 2D"),
    "X is 1D": ({"X": jnp.zeros(10)}, ValueError, "X must be 2D"),
    "X has wrong N": ({"X": jnp.zeros((5, 2))}, ValueError, r"must match Y\.shape"),
    "train_mask is 1D": (
        {"train_mask": jnp.ones(10), "test_mask": jnp.ones((10, 2))},
        ValueError,
        r"train_mask.*must be 2D",
    ),
    "test_mask is 1D": (
        {"train_mask": None, "test_mask": jnp.ones(10)},
        ValueError,
        r"test_mask.*must be 2D",
    ),
    "masks differ in shape": (
        {"train_mask": jnp.ones((10, 2)), "test_mask": jnp.ones((10, 3))},
        ValueError,
        r"same shape|train_mask.*must be 2D",
    ),
    "h2_prior is 2D": ({"h2_prior": jnp.ones((3, 2))}, ValueError, "h2_prior must be 1D"),
    "h2_prior outside (0, 1)": (
        {"h2_prior": jnp.array([0.5, 0.0, 0.7])},
        ValueError,
        "in the open interval",
    ),
}


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    LEVEL1_INVALID_INPUTS.values(),
    ids=LEVEL1_INVALID_INPUTS.keys(),
)
def test_level1_rejects_invalid_inputs(overrides, error, match):
    level0_files, Y, X, phenos, train, test, h2 = _level1_inputs()
    args = dict(
        level0_files=level0_files,
        Y=Y,
        X=X,
        phenotypes=phenos,
        train_mask=train,
        test_mask=test,
        h2_prior=h2,
        trait_type="qt",
    )
    with pytest.raises(error, match=match):
        level1(**{**args, **overrides})


### ─────────────────────────────────────────────────────────────
### Cross-validation masks
### ─────────────────────────────────────────────────────────────


def test_cv_masks_hold_out_each_sample_in_exactly_one_fold():
    n, k = 12, 5
    train_mask, test_mask = get_cv_mask(n, k, jax.random.PRNGKey(0))

    assert train_mask.shape == test_mask.shape == (n, k)
    # In every fold, each sample is either trained on or held out, never both
    assert (train_mask | test_mask).all()
    assert not (train_mask & test_mask).any()
    # Each sample is held out exactly once
    assert jnp.all(test_mask.sum(axis=1) == 1)
