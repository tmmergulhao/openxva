"""G2++ zero-coupon pricing with an implicitly fitted initial curve."""

from typing import Protocol

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from openxva.models.g2pp import G2ppModel, _b, _factor_mean, _integrated_variance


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
