# MIT License
# Copyright (c) 2026 Franklin Ockerman
# See LICENSE.txt file for full license text

"""How agricola detects rank deficiency.

Designs in agricola can lose rank for ordinary reasons: an ancestry absent from a
region, a covariate that is constant among the samples observed for one phenotype, a
genotype that local ancestry fully determines. Every such decision uses the rule
below, so it behaves the same everywhere and does not depend on sample size.

The rule
--------
A column is *linearly dependent* on a set of other columns when what remains of it
after projecting them out is at most `rank_rtol` times its own norm:

    ||x - P x|| <= sqrt(eps) * ||x||

where eps is the machine epsilon of the array's dtype (about 1.2e-7 for float32,
2.2e-16 for float64). Equivalently, a column is dropped only when the other columns
explain all but a fraction eps of its variation (R^2 > 1 - eps).

Why this rule
-------------
- It does not grow with the number of samples N. Textbook tolerances such as
  eps * max(N, K) do, and in float32 they reach 0.1 to 0.2 at biobank scale, enough
  to discard real columns (for example a rare ancestry, or age next to age^2).
- Each column is compared to its own norm, not to the largest column, so a small
  but genuine column (a rare ancestry, a rare covariate level) is not penalized for
  its scale.
- sqrt(eps) sits far above the rounding error left by exact dependence (a few eps)
  and far below any variation that can be distinguished from it at that precision.
  R's `lm` uses the same kind of rule (a column's residual norm against its own
  original norm, with a fixed tolerance of 1e-7).

Errors in the two directions are not equally costly. Keeping a dependent column only
projects out one extra direction of rounding noise (one degree of freedom out of N).
Dropping a real column leaves part of the design unadjusted. The rule therefore
drops a column only when its remaining variation is at rounding level.

In single precision, projections are done twice
------------------------------------------------
Deciding that a column is dependent means seeing that its projection residual is
at rounding level, so the residual must be computed accurately. One projection,
x - Q (Q^T x), leaves an error proportional to the rounding in Q^T x, which in
float32 over millions of samples can exceed sqrt(eps) (about 1e-3 was measured at
N = 2M). Projecting a second time squares that error, which is the classical
"twice is enough" result for Gram-Schmidt (reorthogonalization).

In double precision one projection is enough: its error (around 1e-13 at these
sample sizes) is far below sqrt(eps) = 1.5e-8, so a second pass would only cost time.

`project_out` applies this choice, and `rank_aware_basis` uses `project_out`.
Residuals that feed a rank decision must come from one of them.

The reference norm is the norm before projection
------------------------------------------------
When a design is checked after other columns have been projected out of it (for
example the het-vs-hom design after removing the homogeneous genotype), each column
is compared to its norm *before* that projection. Comparing it to its norm after
projection would judge rounding noise against itself and keep it.

Where the rule is applied
-------------------------
1. `rank_aware_basis`: an orthonormal basis for a design, built column by column,
   dropping dependent columns, optionally after projecting out an existing basis.
   Used for the covariates (input validation, and in step 2 the per-phenotype basis
   of covariates beyond the intercept among observed samples), the local-ancestry
   basis, and the het-vs-hom designs in the step 2 kernels (after projecting out the
   homogeneous design).
2. `retains_variation`, with residuals from `project_out`: whether a column keeps
   independent variation after projecting out a fixed basis. Used for genotypes after
   adjusting for local ancestry, and in step 2 for each block's genotypes against the
   covariates (a variant is among them when it is conditioned on; failing columns are
   masked through the allele masks, see `_mask_explained_by_covariates`).
3. Exact-zero checks, `sum(x**2) > 0`, in the kernels without local-ancestry
   adjustment. These only ask whether a genotype column varies at all among the
   observed samples. They are exact because a column with no variation there is
   exactly zero: it either has no alleles, or its alleles are only in unobserved
   rows, which are zeroed exactly.

Variants with too few alleles are removed before any of this by the minor allele
count filters (`min_ac_g`, `min_ac_h`).
"""

import math

import jax.numpy as jnp
from jaxtyping import Array


def rank_rtol(dtype) -> float:
    """Relative tolerance below which a column counts as linearly dependent: sqrt(eps)."""
    return math.sqrt(float(jnp.finfo(dtype).eps))


def project_out(X: Array, Q: Array) -> Array:
    """Residual of X after projecting out the orthonormal columns of Q.

    In single precision the projection is applied twice, the second pass removing the
    error left by the first; in double precision once (see "In single precision,
    projections are done twice" in this module's docstring). Zero columns of Q are
    ignored.

    Args:
        X: Columns to project, (N, K) or (N,).
        Q: Orthonormal basis, possibly with zero columns, (N, J).

    Returns:
        X - Q Q^T X, same shape as X.
    """
    residual = X - Q @ (Q.T @ X)
    if residual.dtype == jnp.float64:
        return residual
    return residual - Q @ (Q.T @ residual)


def retains_variation(norm_sq_after: Array, norm_sq_before: Array) -> Array:
    """Whether columns keep independent variation after a projection.

    Applies the rule in this module's docstring to squared norms: a column is kept if
    ||x - P x||^2 > rank_rtol^2 * ||x||^2. A column that was zero to begin with is
    never kept.

    Args:
        norm_sq_after: Squared norms of the projected-out columns, (K,) or ().
        norm_sq_before: Squared norms of the original columns, same shape.

    Returns:
        Boolean mask of columns with independent variation, same shape.
    """
    rtol = rank_rtol(norm_sq_after.dtype)
    return norm_sq_after > rtol**2 * norm_sq_before


def rank_aware_basis(X: Array, against: Array | None = None) -> tuple[Array, Array]:
    """Orthonormal basis for the column space of X, dropping dependent columns.

    Columns are processed in order. Each is orthogonalized against `against` and the
    basis vectors kept so far, twice for numerical orthogonality (classical
    Gram-Schmidt with reorthogonalization), and kept if what remains passes the rule
    in this module's docstring, measured against the column's norm in X. A column is
    also dropped if its own norm is negligible (at most rank_rtol times) next to the
    largest column of X, which catches columns that are zero up to rounding.

    With `against`, the result is a basis for the part of X's column space beyond the
    span of `against`. The decisions use X's norms before that projection, so columns
    that `against` fully explains are dropped rather than kept as rounding noise.

    A dropped column gets a basis vector of exactly zero. This keeps array shapes fixed
    for JAX and guarantees that the kept vectors span exactly the kept columns (an
    unpivoted Householder QR instead assigns an arbitrary unit vector to a dropped
    column, which corrupts the basis for the columns after it).

    Args:
        X: Design matrix, (N, K).
        against: Orthonormal basis to project out first, possibly with zero columns,
            (N, J), or None.

    Returns:
        Q, (N, K), with orthonormal columns for the kept columns and zero columns for
        the dropped ones, and the mask of kept columns, (K,) bool, in the column order
        of X.
    """
    rtol = rank_rtol(X.dtype)
    col_norm = jnp.linalg.norm(X, axis=0)
    norm_floor = rtol * jnp.max(col_norm, initial=0)

    J = 0 if against is None else against.shape[1]
    K = X.shape[1]
    Q = jnp.zeros((X.shape[0], J + K), dtype=X.dtype)
    if against is not None:
        Q = Q.at[:, :J].set(against.astype(X.dtype))
    kept = []
    # K is small and static, so this loop unrolls under jit.
    for k in range(K):
        v = project_out(X[:, k], Q)
        v_norm = jnp.linalg.norm(v)
        keep = (v_norm > rtol * col_norm[k]) & (col_norm[k] > norm_floor)
        Q = Q.at[:, J + k].set(jnp.where(keep, v / jnp.where(keep, v_norm, 1), 0))
        kept.append(keep)
    mask = jnp.stack(kept) if kept else jnp.zeros((0,), dtype=bool)
    return Q[:, J:], mask
