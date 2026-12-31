"""G2++ zero-coupon pricing with an implicitly fitted initial curve."""

from typing import Protocol

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from openxva.models.g2pp import G2ppModel, _b, _factor_mean, _integrated_variance
from openxva.simulation.results import SimulationResult


class DiscountCurve(Protocol):
    """Local structural curve interface; no base-class inheritance is required."""

    def discount(self, maturity: ArrayLike) -> Array:
        """Return discount factors with the same shape as maturity."""
        ...


def _state(factors: ArrayLike, valuation_time: ArrayLike) -> tuple[Array, Array]:
    factors, time = jnp.asarray(factors), jnp.asarray(valuation_time)
    if factors.shape != (2,) or time.ndim != 0:
        raise ValueError(
            "Require factors shape (2,) and scalar valuation_time; batch with vmap"
        )
    return factors, time


def g2pp_discount_factor(
    model: G2ppModel,
    initial_curve: DiscountCurve,
    valuation_time: ArrayLike,
    maturity: ArrayLike,
    factors: ArrayLike,
) -> Array:
    """Return P(t,T) for scalar t, factors (2,), and scalar/array maturities.

    Require finite 0 <= t <= T; values are not checked inside this numerical
    kernel. Batch paths or valuation times explicitly with ``jax.vmap``.
    Only ``initial_curve.discount`` is used. The curve stays external and its
    parameters remain connected to the implicitly fitted shift. Maturities
    need not occur on, or lie within, a simulation grid.
    """
    factors, t = _state(factors, valuation_time)
    maturity = jnp.asarray(maturity)
    tau = maturity - t
    centred = factors - _factor_mean(model, t)
    log_price = (
        jnp.log(initial_curve.discount(maturity))
        - jnp.log(initial_curve.discount(t))
        + 0.5
        * (
            _integrated_variance(model, tau)
            - _integrated_variance(model, maturity)
            + _integrated_variance(model, t)
        )
        - _b(model.alpha1, tau) * centred[0]
        - _b(model.alpha2, tau) * centred[1]
    )
    return jnp.exp(log_price)


def _bond_log_variance(model: G2ppModel, horizon: Array, tenor: Array) -> Array:
    """Conditional variance of log P(E,M) with horizon E-t and tenor M-E.

    Changing to the expiry forward measure shifts only the factor means.
    Contract the two bond loadings with the exact OU innovation covariance.
    """
    a, b = model.alpha1, model.alpha2
    x = model.sigma1 * _b(a, tenor)
    y = model.sigma2 * _b(b, tenor)
    return (
        x**2 * _b(2 * a, horizon)
        + y**2 * _b(2 * b, horizon)
        + 2 * model.rho * x * y * _b(a + b, horizon)
    )


def g2pp_short_rate(
    model: G2ppModel,
    initial_curve: DiscountCurve,
    valuation_time: ArrayLike,
    factors: ArrayLike,
) -> Array:
    """Reconstruct r(t) = sum(g(t)-E[g(t)]) + f(0,t) + V'(t)/2.

    The initial curve must have a differentiable scalar log discount at t;
    f(0,t) = -d log(P(0,t))/dt. V'(t) is the variance-integral integrand.
    This pure scalar-state helper is intended for smooth-curve validation.
    Batch explicitly with ``vmap``. No shift is cached or detached.
    """
    factors, t = _state(factors, valuation_time)
    t = t.astype(jnp.result_type(t, 1.0))
    forward = -jax.grad(lambda u: jnp.log(initial_curve.discount(u)))(t)
    b1, b2 = _b(model.alpha1, t), _b(model.alpha2, t)
    variance_derivative = (
        model.sigma1**2 * b1**2
        + model.sigma2**2 * b2**2
        + 2 * model.rho * model.sigma1 * model.sigma2 * b1 * b2
    )
    return (
        jnp.sum(factors - _factor_mean(model, t)) + forward + 0.5 * variance_derivative
    )


def g2pp_path_discounts(
    model: G2ppModel, initial_curve: DiscountCurve, paths: SimulationResult
) -> Array:
    """Money-market discounts (paths, times) from zero on a simulation grid.

    Integrate the deterministic shift exactly and trapezoidally integrate the
    centered stochastic factors along each path.
    """
    return _path_discounts(model, initial_curve, paths, from_zero=True)


def _path_discounts(model, initial_curve, paths, *, from_zero=False):
    """Discount from the first absolute grid time on each path."""
    times = paths.times
    means = jax.vmap(lambda t: _factor_mean(model, t))(times)
    centered = (paths.factors - means).sum(axis=-1)
    increments = (centered[:, 1:] + centered[:, :-1]) * jnp.diff(times) / 2
    integral = jnp.cumsum(increments, axis=1)
    variance = jax.vmap(lambda t: _integrated_variance(model, t))(times[1:])
    curve_discounts = initial_curve.discount(times[1:])
    if not from_zero:
        curve_discounts = curve_discounts / initial_curve.discount(times[0])
        variance = variance - _integrated_variance(model, times[0])
    discounts = curve_discounts * jnp.exp(-integral - variance / 2)
    return jnp.concatenate((jnp.ones_like(centered[:, :1]), discounts), axis=1)
