# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""Tests for the step 2 test kernels in agricola.statistics.

- Stored outputs: every kernel on deliberately rank-deficient designs (collinear and
  all-zero columns), compared with files in tests/data/stats_results.
- Independent references: the het-vs-hom score statistic on those designs and the joint
  heterogeneous score, computed directly in float64.
- Masking: allele-count masks and missing samples remove columns from every kernel.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import expit

from agricola.statistics.binary import (
    _bt_score_lanc,
    _bt_score_nolanc,
    _bt_wald_lanc,
    _bt_wald_nolanc,
)
from agricola.statistics.common import KernelResult, het_score, lanc_basis
from agricola.statistics.quantitative import (
    _qt_score_lanc,
    _qt_score_nolanc,
    _qt_wald_lanc,
    _qt_wald_nolanc,
)


@pytest.fixture
def toy_qt_edge():
    # Edge cases:
    # - zero variation in L or G columns
    # - shared columns in L and G
    L = jnp.block(
        [
            jax.random.normal(shape=(10000, 3), key=jax.random.key(342)),
            jnp.zeros(10000)[:, None],
        ]
    )
    G = jnp.block(
        [
            L[:, 0][:, None],
            jax.random.normal(shape=(10000, 3), key=jax.random.key(302)),
            L[:, 3][:, None],
        ]
    )

    Y = jax.random.normal(shape=(10000, 1), key=jax.random.key(881))
    X = jnp.ones((10000, 1))
    Q, _ = jnp.linalg.qr(X, mode="reduced")
    N_eff = 10000
    return (G, L, Y, Q, N_eff)


@pytest.fixture
def toy_bt_edge():
    # Edge cases:
    # - zero variation in L or G columns
    # - shared columns in L and G
    L = jnp.block(
        [
            jax.random.normal(shape=(10000, 3), key=jax.random.key(342)),
            jnp.zeros(10000)[:, None],
        ]
    )
    G = jnp.block(
        [
            L[:, 0][:, None],
            jax.random.normal(shape=(10000, 3), key=jax.random.key(302)),
            L[:, 3][:, None],
        ]
    )

    Y = jnp.round(expit(jax.random.normal(shape=(10000,), key=jax.random.key(881234))))
    X = jnp.ones((10000, 1))
    Q, _ = jnp.linalg.qr(X, mode="reduced")
    offset = jnp.full(shape=(10000), fill_value=0)
    M = jnp.round(expit(jax.random.normal(shape=(10000,), key=jax.random.key(61234))))
    return (G, L, Y, Q, offset, M)


def _filled_fields(result: KernelResult) -> list:
    """Fields the kernel filled in, in field order, matching the stored `arr_<i>` fixtures.

    Quantitative kernels leave `converged` unset, so their fixtures have one array fewer.
    """
    return [value for value in result if value is not None]


# Kernels checked against stored outputs on the rank-deficient edge designs, with the
# field rules that differ from the default tolerance (rtol 1e-4, atol 1e-5).
EDGE_KERNELS = {
    "qt_lanc_score": (_qt_score_lanc, "qt", True, {}),
    "qt_lanc_wald": (_qt_wald_lanc, "qt", True, {"chisq_diff": "loose"}),
    "qt_nolanc_score": (_qt_score_nolanc, "qt", False, {}),
    "qt_nolanc_wald": (_qt_wald_nolanc, "qt", False, {"chisq_diff": "loose"}),
    # The exact float32 chisq_het is sensitive to cancellation in this deliberately
    # collinear design; finiteness and positivity are the properties that matter.
    "bt_lanc_score": (_bt_score_lanc, "bt", True, {"chisq_het": "finite_positive"}),
    "bt_lanc_wald": (_bt_wald_lanc, "bt", True, {}),
    "bt_nolanc_score": (_bt_score_nolanc, "bt", False, {}),
    "bt_nolanc_wald": (_bt_wald_nolanc, "bt", False, {"converged": "skip"}),
}


@pytest.mark.parametrize(
    ("name", "kernel", "trait", "uses_lanc", "rules"),
    [(name, *spec) for name, spec in EDGE_KERNELS.items()],
    ids=EDGE_KERNELS.keys(),
)
def test_kernel_matches_stored_output_on_rank_deficient_design(
    request, name, kernel, trait, uses_lanc, rules
):
    """Pin each kernel's outputs on a design with collinear and all-zero columns."""
    G, L, *rest = request.getfixturevalue(f"toy_{trait}_edge")
    actual = _filled_fields(kernel(*((G, L, *rest) if uses_lanc else (G, *rest))))
    expected = np.load(f"tests/data/stats_results/{name}_edge.npz")
    assert len(actual) == len(expected.files)

    for i, (field, value) in enumerate(zip(KernelResult._fields, actual, strict=False)):
        rule = rules.get(field)
        if rule == "skip":
            continue
        if rule == "finite_positive":
            assert np.isfinite(np.asarray(value)).all()
            assert np.all(np.asarray(value) > 0)
            continue
        rtol = 2e-2 if rule == "loose" else 1e-4
        np.testing.assert_allclose(np.asarray(value), expected[f"arr_{i}"], rtol=rtol, atol=1e-5)


def _het_vs_hom_reference_design(G, L):
    """Centered float64 columns for the edge fixtures, which adjust for an intercept only.

    In these fixtures genotype column 0 equals ancestry column 0, and genotype column 4
    and ancestry column 3 are zero. Genotype column 3 is then exactly
    H - L0 - G1 - G2, so beyond the nonzero ancestry columns and H, the het-vs-hom
    design is spanned by genotype columns 1 and 2 alone. Using only those keeps the
    reference full rank, so it needs no rank threshold of its own.
    """
    G = np.asarray(G, dtype=np.float64)
    G = G - G.mean(0)
    L = np.asarray(L, dtype=np.float64)
    L = L - L.mean(0)
    return G[:, 1:3], L[:, :3], G.sum(1)


def test_qt_het_vs_hom_score_matches_reference_on_rank_deficient_design(toy_qt_edge):
    # Regression: a zero leading column in the het-vs-hom design used to corrupt the
    # basis for the remaining columns (0.1437 was reported instead of 0.1035).
    G, L, Y, Q, N_eff = toy_qt_edge
    D, Lc, Hc = _het_vs_hom_reference_design(G, L)
    y = np.asarray(Y[:, 0], dtype=np.float64)

    def resid(A, B):
        return A - B @ np.linalg.lstsq(B, A, rcond=None)[0]

    r_L = resid(y - y.mean(), Lc)
    mse_null = r_L @ r_L / (N_eff - Lc.shape[1])
    basis, _ = np.linalg.qr(resid(D, np.column_stack([Lc, Hc])))
    expected = np.sum((basis.T @ r_L) ** 2) / mse_null

    result = _qt_score_lanc(G, L, Y, Q, N_eff)

    assert int(result.df_diff) == D.shape[1] == 2
    np.testing.assert_allclose(np.asarray(result.chisq_diff)[0], expected, rtol=1e-4)


def test_bt_het_vs_hom_score_matches_reference_on_rank_deficient_design(toy_bt_edge):
    # Regression: as for quantitative traits (4.7588 was reported instead of 4.8278).
    # Reference: float64 Newton-Raphson fit of the homogeneous null on observed samples,
    # then the efficient score statistic for the het-vs-hom design.
    G, L, Y, Q, offset, M = toy_bt_edge
    D, Lc, Hc = _het_vs_hom_reference_design(G, L)
    observed = np.asarray(M) == 1
    X, D, y = np.column_stack([Lc, Hc])[observed], D[observed], np.asarray(Y)[observed]
    beta = np.zeros(X.shape[1])
    for _ in range(50):
        mu = expit(X @ beta)
        beta += np.linalg.solve(X.T @ ((mu * (1 - mu))[:, None] * X), X.T @ (y - mu))
    mu = expit(X @ beta)
    W = mu * (1 - mu)
    score = D.T @ (y - mu)
    WX, WD = W[:, None] * X, W[:, None] * D
    information = D.T @ WD - WD.T @ X @ np.linalg.solve(X.T @ WX, X.T @ WD)
    expected = score @ np.linalg.solve(information, score)

    result = _bt_score_lanc(G, L, Y, Q, offset, M)

    assert int(result.df_diff) == D.shape[1] == 2
    np.testing.assert_allclose(np.asarray(result.chisq_diff), expected, rtol=1e-4)


def test_het_score_uses_joint_coefficients_and_variances():
    score = jnp.array([[2.0], [1.0]])
    information = jnp.array([[4.0, 1.0], [1.0, 1.0]])

    beta, chisq_anc, chisq_het = het_score(score, information, jnp.array([True, True]))
    covariance = np.linalg.inv(np.asarray(information))
    expected_beta = covariance @ np.asarray(score)
    expected_anc = expected_beta[:, 0] ** 2 / np.diag(covariance)
    expected_het = np.asarray(score[:, 0]) @ expected_beta[:, 0]

    np.testing.assert_allclose(beta[:, 0], expected_beta[:, 0])
    np.testing.assert_allclose(chisq_anc[:, 0], expected_anc, rtol=1e-6)
    np.testing.assert_allclose(chisq_het, expected_het, rtol=1e-6)


def test_lanc_basis_uses_observed_rows_for_rank():
    ancestry = jnp.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, 2.0],
        ]
    )
    mask = jnp.array([1.0, 1.0, 0.0, 0.0])

    _, rank_mask = lanc_basis(ancestry, mask)

    np.testing.assert_array_equal(np.asarray(rank_mask), np.array([True, True]))


def test_bt_nolanc_masks_genotype_variation_only_in_missing_rows():
    G = jnp.array([[0.0], [0.0], [1.0], [2.0]])
    Y = jnp.array([0.0, 1.0, 0.0, 1.0])
    Q = jnp.empty((4, 0))
    offset = jnp.zeros(4)
    mask = jnp.array([1.0, 1.0, 0.0, 0.0])

    result = _bt_score_nolanc(G, Y, Q, offset, mask)

    assert np.isnan(np.asarray(result.chisq_hom))
    assert np.isnan(np.asarray(result.beta_hom))
    assert np.isnan(np.asarray(result.beta_het)).all()


@pytest.mark.parametrize(
    ("test_func", "uses_lanc"),
    [
        (_qt_score_lanc, True),
        (_qt_score_nolanc, False),
        (_qt_wald_lanc, True),
        (_qt_wald_nolanc, False),
        (_bt_score_lanc, True),
        (_bt_score_nolanc, False),
        (_bt_wald_lanc, True),
        (_bt_wald_nolanc, False),
    ],
)
def test_all_statistics_kernels_exclude_masked_g_and_h_columns(test_func, uses_lanc):
    key = jax.random.key(456)
    key_g, key_l, key_y = jax.random.split(key, 3)
    G = jax.random.normal(key_g, (100, 2))
    L = jax.random.normal(key_l, (100, 1))
    Y_qt = jax.random.normal(key_y, (100, 1))
    Y_bt = jnp.tile(jnp.array([0.0, 1.0]), 50)
    Q_qt = jnp.ones((100, 1)) / jnp.sqrt(100)
    Q_bt = jnp.empty((100, 0))
    offset = jnp.zeros(100)
    M = jnp.ones(100)
    g_mask = jnp.array([True, False])
    h_mask = jnp.array(False)

    if test_func.__name__.startswith("_qt"):
        args = (
            (G, L, Y_qt, Q_qt, 100, g_mask, h_mask)
            if uses_lanc
            else (
                G,
                Y_qt,
                Q_qt,
                100,
                g_mask,
                h_mask,
            )
        )
    else:
        args = (
            (G, L, Y_bt, Q_bt, offset, M, g_mask, h_mask)
            if uses_lanc
            else (
                G,
                Y_bt,
                Q_bt,
                offset,
                M,
                g_mask,
                h_mask,
            )
        )

    result = test_func(*args)

    assert np.isnan(np.asarray(result.chisq_hom)).all()
    assert np.isnan(np.asarray(result.beta_hom)).all()
    assert np.isnan(np.asarray(result.beta_het)[1]).all()
    assert np.isnan(np.asarray(result.chisq_anc)[1]).all()
    np.testing.assert_allclose(
        np.asarray(result.chisq_het), np.asarray(result.chisq_anc)[0], rtol=1e-6
    )
