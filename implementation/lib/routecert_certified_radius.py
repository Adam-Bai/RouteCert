#!/usr/bin/env python3
"""
Certified transport-radius utilities for RouteCert.

The mathematical target for a Hilbert--Schmidt transport ball is

    rho = epsilon * ||J||_op,

where

    J(E) = nu * L_plus^* Pi (L_plus E X_hist - E Q_minus).

A finite power iterate generally provides only a lower estimate of ||J||_op.
It must not enter a formal certificate unless accompanied by a certified
upper bracket.

This module provides two always-valid upper bounds:

1. Exact Hilbert--Schmidt norm of the linear operator J:
       ||J||_op <= ||J||_HS.

2. Product/operator-norm envelope:
       ||J||_op
       <= nu ||L_plus^* Pi||_op
          (||L_plus||_op ||X_hist||_op + ||Q_minus||_op).

The first is normally tighter and can be evaluated without explicitly forming
the Kronecker representation of J.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np
import numpy.typing as npt


Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class CertifiedRadiusResult:
    """A fail-closed radius result."""

    lower: Optional[float]
    upper: Optional[float]
    method: str
    certified: bool
    used_fallback: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _matrix(name: str, value: npt.ArrayLike) -> Array:
    arr = np.asarray(value, dtype=np.float64)

    if arr.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix")

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")

    return arr


def _nonnegative_scalar(name: str, value: float) -> float:
    value = float(value)

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")

    if value < 0.0:
        raise ValueError(f"{name} must be nonnegative")

    return value


def validate_routecert_shapes(
    l_plus: npt.ArrayLike,
    pi: npt.ArrayLike,
    x_hist: npt.ArrayLike,
    q_minus: npt.ArrayLike,
) -> tuple[Array, Array, Array, Array]:
    """
    Validate dimensions for

        J(E) = nu L_plus^T Pi (L_plus E X_hist - E Q_minus).

    Shapes:
        L_plus : (n_plus, n_plus)
        Pi     : (n_plus, n_plus)
        X_hist : (n_minus, d)
        Q_minus: (n_minus, d)
        E      : (n_plus, n_minus)
    """

    l_plus_arr = _matrix("l_plus", l_plus)
    pi_arr = _matrix("pi", pi)
    x_hist_arr = _matrix("x_hist", x_hist)
    q_minus_arr = _matrix("q_minus", q_minus)

    n_plus = l_plus_arr.shape[0]

    if l_plus_arr.shape != (n_plus, n_plus):
        raise ValueError("l_plus must be square")

    if pi_arr.shape != (n_plus, n_plus):
        raise ValueError(
            "pi must have the same square shape as l_plus"
        )

    if x_hist_arr.shape != q_minus_arr.shape:
        raise ValueError(
            "x_hist and q_minus must have identical shapes"
        )

    return l_plus_arr, pi_arr, x_hist_arr, q_minus_arr


def hs_operator_frobenius_norm(
    *,
    nu: float,
    l_plus: npt.ArrayLike,
    pi: npt.ArrayLike,
    x_hist: npt.ArrayLike,
    q_minus: npt.ArrayLike,
) -> float:
    r"""
    Compute the exact Hilbert--Schmidt norm of the linear map J.

    Define

        A = L_plus^T Pi,
        M = A L_plus,
        N = A.

    Vectorization gives

        vec J(E)
        =
        nu [X_hist^T \otimes M - Q_minus^T \otimes N] vec E.

    Therefore

        ||J||_HS^2
        =
        nu^2 [
            ||X_hist||_F^2 ||M||_F^2
          + ||Q_minus||_F^2 ||N||_F^2
          - 2 <X_hist,Q_minus>_F <M,N>_F
        ].

    The expression is mathematically nonnegative. Tiny negative floating-point
    values are clipped only within a scale-aware tolerance.
    """

    nu_value = _nonnegative_scalar("nu", nu)

    (
        l_plus_arr,
        pi_arr,
        x_hist_arr,
        q_minus_arr,
    ) = validate_routecert_shapes(
        l_plus=l_plus,
        pi=pi,
        x_hist=x_hist,
        q_minus=q_minus,
    )

    a_mat = l_plus_arr.T @ pi_arr
    m_mat = a_mat @ l_plus_arr
    n_mat = a_mat

    x_norm_sq = float(np.vdot(x_hist_arr, x_hist_arr).real)
    q_norm_sq = float(np.vdot(q_minus_arr, q_minus_arr).real)
    m_norm_sq = float(np.vdot(m_mat, m_mat).real)
    n_norm_sq = float(np.vdot(n_mat, n_mat).real)

    xq_inner = float(np.vdot(x_hist_arr, q_minus_arr).real)
    mn_inner = float(np.vdot(m_mat, n_mat).real)

    raw_sq = (nu_value ** 2) * (
        x_norm_sq * m_norm_sq
        + q_norm_sq * n_norm_sq
        - 2.0 * xq_inner * mn_inner
    )

    scale = (nu_value ** 2) * (
        x_norm_sq * m_norm_sq
        + q_norm_sq * n_norm_sq
        + 2.0 * abs(xq_inner * mn_inner)
    )

    tolerance = 1e-12 * max(1.0, scale)

    if raw_sq < -tolerance:
        raise FloatingPointError(
            "Computed Hilbert--Schmidt norm squared is materially "
            f"negative: {raw_sq}"
        )

    return float(np.sqrt(max(raw_sq, 0.0)))


def hs_ball_frobenius_upper(
    *,
    epsilon: float,
    nu: float,
    l_plus: npt.ArrayLike,
    pi: npt.ArrayLike,
    x_hist: npt.ArrayLike,
    q_minus: npt.ArrayLike,
) -> float:
    """
    Certified upper bound for a Frobenius/Hilbert--Schmidt transport ball.

        U = {P : ||P - P_hat||_F <= epsilon}

    Then

        rho(U,P_hat)
        =
        epsilon ||J||_op
        <=
        epsilon ||J||_HS.
    """

    epsilon_value = _nonnegative_scalar("epsilon", epsilon)

    return epsilon_value * hs_operator_frobenius_norm(
        nu=nu,
        l_plus=l_plus,
        pi=pi,
        x_hist=x_hist,
        q_minus=q_minus,
    )


def hs_ball_product_upper(
    *,
    epsilon: float,
    nu: float,
    l_plus: npt.ArrayLike,
    pi: npt.ArrayLike,
    x_hist: npt.ArrayLike,
    q_minus: npt.ArrayLike,
) -> float:
    """
    Simpler certified product-norm fallback.

    It can be looser than hs_ball_frobenius_upper.
    """

    epsilon_value = _nonnegative_scalar("epsilon", epsilon)
    nu_value = _nonnegative_scalar("nu", nu)

    (
        l_plus_arr,
        pi_arr,
        x_hist_arr,
        q_minus_arr,
    ) = validate_routecert_shapes(
        l_plus=l_plus,
        pi=pi,
        x_hist=x_hist,
        q_minus=q_minus,
    )

    a_mat = l_plus_arr.T @ pi_arr

    a_norm = float(np.linalg.norm(a_mat, ord=2))
    l_norm = float(np.linalg.norm(l_plus_arr, ord=2))
    x_norm = float(np.linalg.norm(x_hist_arr, ord=2))
    q_norm = float(np.linalg.norm(q_minus_arr, ord=2))

    return (
        epsilon_value
        * nu_value
        * a_norm
        * (l_norm * x_norm + q_norm)
    )


def explicit_j_matrix(
    *,
    nu: float,
    l_plus: npt.ArrayLike,
    pi: npt.ArrayLike,
    x_hist: npt.ArrayLike,
    q_minus: npt.ArrayLike,
) -> Array:
    """
    Explicit Kronecker representation of J.

    This is for controlled small-system audits only. Do not use it for
    large production systems.
    """

    nu_value = _nonnegative_scalar("nu", nu)

    (
        l_plus_arr,
        pi_arr,
        x_hist_arr,
        q_minus_arr,
    ) = validate_routecert_shapes(
        l_plus=l_plus,
        pi=pi,
        x_hist=x_hist,
        q_minus=q_minus,
    )

    a_mat = l_plus_arr.T @ pi_arr
    m_mat = a_mat @ l_plus_arr
    n_mat = a_mat

    return nu_value * (
        np.kron(x_hist_arr.T, m_mat)
        - np.kron(q_minus_arr.T, n_mat)
    )


def power_singular_lower_bound(
    operator: npt.ArrayLike,
    *,
    iterations: int,
    seed: int,
) -> float:
    """
    Return a lower estimate of the largest singular value.

    This is diagnostic only. It is not a certified upper bound.
    """

    matrix = _matrix("operator", operator)

    if iterations <= 0:
        raise ValueError("iterations must be positive")

    rng = np.random.default_rng(seed)
    vector = rng.normal(size=matrix.shape[0])

    vector_norm = float(np.linalg.norm(vector))

    if vector_norm == 0.0:
        raise RuntimeError("Random initialization produced a zero vector")

    vector /= vector_norm

    for _ in range(iterations):
        next_vector = matrix @ (matrix.T @ vector)
        next_norm = float(np.linalg.norm(next_vector))

        if next_norm == 0.0:
            return 0.0

        vector = next_vector / next_norm

    singular_sq = float(
        np.vdot(vector, matrix @ (matrix.T @ vector)).real
    )

    return float(np.sqrt(max(singular_sq, 0.0)))


def certified_hs_ball_radius(
    *,
    epsilon: float,
    nu: float,
    l_plus: npt.ArrayLike,
    pi: npt.ArrayLike,
    x_hist: npt.ArrayLike,
    q_minus: npt.ArrayLike,
    lower_estimate: Optional[float] = None,
    width_ceiling: Optional[float] = None,
) -> CertifiedRadiusResult:
    """
    Produce a fail-closed certified radius result.

    The formal upper endpoint is epsilon * ||J||_HS.
    A power estimate may be supplied only as a lower diagnostic endpoint.
    """

    upper = hs_ball_frobenius_upper(
        epsilon=epsilon,
        nu=nu,
        l_plus=l_plus,
        pi=pi,
        x_hist=x_hist,
        q_minus=q_minus,
    )

    lower: Optional[float]

    if lower_estimate is None:
        lower = None
    else:
        lower = _nonnegative_scalar(
            "lower_estimate",
            lower_estimate,
        )

        tolerance = 1e-10 * max(1.0, upper)

        if lower > upper + tolerance:
            return CertifiedRadiusResult(
                lower=lower,
                upper=None,
                method="hs_operator_frobenius_upper",
                certified=False,
                used_fallback=True,
                reason=(
                    "diagnostic lower estimate exceeds the certified "
                    "upper bound; refuse and audit implementation"
                ),
            )

    if width_ceiling is not None:
        ceiling = _nonnegative_scalar(
            "width_ceiling",
            width_ceiling,
        )

        if upper > ceiling:
            return CertifiedRadiusResult(
                lower=lower,
                upper=upper,
                method="hs_operator_frobenius_upper",
                certified=False,
                used_fallback=True,
                reason="certified upper bound exceeds frozen width ceiling",
            )

    return CertifiedRadiusResult(
        lower=lower,
        upper=upper,
        method="hs_operator_frobenius_upper",
        certified=True,
        used_fallback=True,
        reason="certified Hilbert--Schmidt operator-norm envelope",
    )
