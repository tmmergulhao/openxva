"""Conditional single-curve G2++ prices after same-date fixings and payments."""

import jax.numpy as jnp
from jax import Array
from jax.scipy.special import ndtr
from jax.typing import ArrayLike

from openxva.market import DiscountCurve, ScenarioDiscountCurve
from openxva.models import G2ppModel
from openxva.models.g2pp_pricing import _bond_log_variance
from openxva.pricing.rates import _payment_factors, _time, _validate_concrete_fixings
from openxva.products import CapFloor, Fixings, ZeroCouponBondOption


def _bond_option_value(
    bond_pv: Array, strike_pv: Array, variance: Array, *, call: bool
) -> Array:
    """Black formula using today's values of both sides of the exchange."""
    sign = 1 if call else -1
    # A nonpositive bond multiplier gives a linear put and a worthless call.
    # Keep sqrt and log finite even in inactive branches for reverse-mode AD.
    stochastic = (variance > 0) & (bond_pv > 0)
    sd = jnp.sqrt(jnp.where(stochastic, variance, 1.0))
    ratio = jnp.where(stochastic, bond_pv, strike_pv) / strike_pv
    d = jnp.log(ratio) / sd
    value = sign * (
        bond_pv * ndtr(sign * (d + 0.5 * sd)) - strike_pv * ndtr(sign * (d - 0.5 * sd))
    )
    intrinsic = jnp.maximum(sign * (bond_pv - strike_pv), 0.0)
    return jnp.where(stochastic, jnp.maximum(value, 0.0), intrinsic)


def zero_coupon_bond_option_present_value(
    option: ZeroCouponBondOption,
    model: G2ppModel,
    initial_curve: DiscountCurve,
    valuation_time: ArrayLike,
    factors: ArrayLike,
) -> Array:
    """Signed cash-settled option PV at one two-factor state, zero from expiry."""
    time = _time(valuation_time)
    curve = ScenarioDiscountCurve(model, initial_curve, time, factors)
    live = time < option.expiry
    expiry = jnp.where(live, option.expiry, time)
    maturity = jnp.where(live, option.bond_maturity, time)
    value = _bond_option_value(
        curve.discount(maturity),
        option.strike * curve.discount(expiry),
        _bond_log_variance(model, expiry - time, maturity - expiry),
        call=option.kind == "call",
    )
    return jnp.where(live, option.direction * option.notional * value, 0.0)


def cap_floor_present_value(
    option: CapFloor,
    model: G2ppModel,
    initial_curve: DiscountCurve,
    valuation_time: ArrayLike,
    factors: ArrayLike,
    fixings: Fixings,
) -> Array:
    """Signed cap or floor PV at one state using coupon-aligned simple rates.

    Supply observed fixings through valuation_time for unpaid coupons. Hold
    these fixed for local curve sensitivities. Future entries are ignored.
    """
    time = _time(valuation_time)
    _validate_concrete_fixings(option, time, fixings)
    curve = ScenarioDiscountCurve(model, initial_curve, time, factors)
    schedule = option.schedule
    unpaid, discount = _payment_factors(schedule.payment_times, time, curve)
    future = option.fixing_times > time
    expiry = jnp.where(future, option.fixing_times, time)
    accrual = schedule.accrual_fractions
    # At reset S the unit caplet is [1 - (1 + delta K) P(S,T)]+.
    # Scale the bond directly to avoid dividing by a near-zero multiplier.
    projected = _bond_option_value(
        (1 + accrual * option.strike) * discount,
        curve.discount(expiry),
        _bond_log_variance(
            model, expiry - time, schedule.accrual_ends - option.fixing_times
        ),
        call=option.kind == "floor",
    )
    sign = 1 if option.kind == "cap" else -1
    amount = accrual * jnp.maximum(sign * (fixings.rates - option.strike), 0.0)
    fixed = jnp.where(fixings.available, discount * amount, jnp.nan)
    values = jnp.where(unpaid, jnp.where(future, projected, fixed), 0.0)
    return option.direction * option.notional * jnp.sum(values, axis=-1)
