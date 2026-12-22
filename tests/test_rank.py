# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Tests for the rank rule in agricola.numerical.rank.

References are independent of the implementation: numpy's matrix_rank on clear-cut
designs, exact residuals in float64, and designs whose rank is known by construction.
The large-N tests run in float32 (the default) at biobank sample sizes, where tolerances
that grow with N used to discard real columns.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agricola.numerical.linear_algebra import assert_covar_full_rank, stdize
from agricola.numerical.rank import (
    project_out,
    rank_aware_basis,
    rank_rtol,
    retains_variation,
)
from agricola.statistics.common import adj_by_lanc

LARGE_N = 2_000_000


def _ancestry_dosages(n, proportions, af, rng):
    """Allele dosage on each ancestry for two haplotypes per sample, (n, K) float32."""
    ancestry = rng.choice(len(proportions), size=(n, 2), p=proportions)
    allele = rng.random((n, 2)) < af
    return np.stack(
        [((ancestry == k) & allele).sum(1) for k in range(len(proportions))], axis=1
    ).astype(np.float32)


def _spans(Q, mask, X):
    """Largest residual of X's kept columns after projecting onto the kept basis."""
    Qk = np.asarray(Q, dtype=np.float64) * np.asarray(mask)
    Xk = np.asarray(X, dtype=np.float64)[:, np.asarray(mask)]
    return np.abs(Xk - Qk @ (Qk.T @ Xk)).max() / np.abs(Xk).max()


def test_rank_rtol_is_sqrt_eps():
    assert rank_rtol(jnp.float32) == pytest.approx(np.sqrt(np.finfo(np.float32).eps))
    assert rank_rtol(np.float64) == pytest.approx(np.sqrt(np.finfo(np.float64).eps))


def test_project_out_passes_depend_on_precision():
    rng = np.random.default_rng(7)
    Q32 = jnp.linalg.qr(jnp.asarray(rng.normal(size=(200, 2)), dtype=jnp.float32))[0]
    x32 = jnp.asarray(rng.normal(size=200), dtype=jnp.float32)
    once32 = x32 - Q32 @ (Q32.T @ x32)
    np.testing.assert_array_equal(
        np.asarray(project_out(x32, Q32)), np.asarray(once32 - Q32 @ (Q32.T @ once32))
    )

    with jax.enable_x64(True):
        Q64, x64 = Q32.astype(jnp.float64), x32.astype(jnp.float64)
        np.testing.assert_array_equal(
            np.asarray(project_out(x64, Q64)), np.asarray(x64 - Q64 @ (Q64.T @ x64))
        )


def test_basis_matches_numpy_matrix_rank_and_spans_kept_columns():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 3))
    # Columns 3 and 4 are linear combinations of the first three
    X = jnp.asarray(np.column_stack([A, A[:, 0] + A[:, 1], 2 * A[:, 2]]), dtype=jnp.float32)

    Q, mask = rank_aware_basis(X)

    assert int(mask.sum()) == np.linalg.matrix_rank(np.asarray(X)) == 3
    np.testing.assert_array_equal(np.asarray(mask), [True, True, True, False, False])
    # Kept vectors are orthonormal, dropped ones are exactly zero
    np.testing.assert_allclose(np.asarray(Q.T @ Q), np.diag([1, 1, 1, 0, 0]), atol=1e-6)
    assert _spans(Q, mask, X) < 1e-6


def test_basis_spans_kept_columns_after_a_dropped_leading_column():
    # A centered intercept is exactly zero and comes first. An unpivoted Householder QR
    # gives it an arbitrary unit vector, so the basis for the later columns misses part
    # of them; here the kept vectors must span the kept columns exactly.
    rng = np.random.default_rng(1)
    X = jnp.asarray(np.column_stack([np.zeros(1000), rng.normal(size=(1000, 2))]))

    Q, mask = rank_aware_basis(X)

    np.testing.assert_array_equal(np.asarray(mask), [False, True, True])
    assert not np.asarray(Q[:, 0]).any()
    assert _spans(Q, mask, X) < 1e-6


def test_basis_of_all_zero_design_is_empty():
    Q, mask = rank_aware_basis(jnp.zeros((10, 2)))

    assert not np.asarray(mask).any()
    assert not np.asarray(Q).any()


def test_basis_with_no_columns():
    Q, mask = rank_aware_basis(jnp.zeros((10, 0)))

    assert Q.shape == (10, 0)
    assert mask.shape == (0,)


def test_basis_keeps_a_small_but_independent_column():
    # Each column is judged against its own norm, so scale alone never drops a column
    rng = np.random.default_rng(2)
    X = jnp.asarray(rng.normal(size=(500, 2)) * np.array([1.0, 1e-3]), dtype=jnp.float32)

    _, mask = rank_aware_basis(X)

    assert np.asarray(mask).all()


def test_basis_keeps_rare_ancestry_and_drops_duplicate_at_large_n():
    # A 3% ancestry is about 0.2 of the largest column's norm: a tolerance of
    # eps * N (0.24 here) used to drop it.
    rng = np.random.default_rng(3)
    G = _ancestry_dosages(LARGE_N, [0.70, 0.27, 0.03], af=0.2, rng=rng)
    G = G - G.mean(0)
    X = jnp.asarray(np.column_stack([G, G[:, 0]]))

    _, mask = rank_aware_basis(X)

    np.testing.assert_array_equal(np.asarray(mask), [True, True, True, False])


def test_retains_variation_matches_its_definition():
    rtol = rank_rtol(jnp.float32)
    before = jnp.ones(4, dtype=jnp.float32)
    after = jnp.array([0.0, 0.5 * rtol**2, 2.0 * rtol**2, 0.05], dtype=jnp.float32)

    np.testing.assert_array_equal(
        np.asarray(retains_variation(after, before)), [False, False, True, True]
    )
    # A column that was zero to begin with is never kept
    assert not bool(retains_variation(jnp.float32(0), jnp.float32(0)))


def test_genotype_highly_correlated_with_local_ancestry_is_still_tested_at_large_n():
    # Genotype explained by local ancestry with R^2 = 0.95 still carries information.
    # A tolerance of eps * N on the squared norms (0.24 here) used to drop it.
    rng = np.random.default_rng(4)
    L = rng.normal(size=(LARGE_N, 1)).astype(np.float32)
    noise = rng.normal(size=LARGE_N).astype(np.float32)
    g = np.sqrt(0.95) * L[:, 0] + np.sqrt(0.05) * noise
    G = jnp.asarray(np.column_stack([g, L[:, 0]]))  # second column lies in span(L)
    H = jnp.asarray(G.sum(1))

    _, _, _, G_mask, _, _, H_mask = adj_by_lanc(G, H, jnp.asarray(L))

    np.testing.assert_array_equal(np.asarray(G_mask), [True, False])
    assert bool(H_mask)


def test_valid_covariates_pass_full_rank_check_at_large_n():
    # Intercept, age, age^2 and sex: valid, but matrix_rank's default tolerance
    # (eps * N in float32) used to report them as collinear from about N = 1M.
    rng = np.random.default_rng(5)
    age = rng.normal(55, 8, LARGE_N)
    sex = rng.random(LARGE_N) < 0.5
    X = stdize(
        jnp.asarray(np.column_stack([np.ones(LARGE_N), age, age**2, sex]), dtype=jnp.float32)
    )

    assert_covar_full_rank(X)


def test_constant_covariate_fails_full_rank_check():
    rng = np.random.default_rng(6)
    X = np.column_stack([np.ones(100), rng.normal(size=100), np.full(100, 3.0)])

    with pytest.raises(ValueError, match="Covariates are collinear"):
        assert_covar_full_rank(stdize(jnp.asarray(X)))
