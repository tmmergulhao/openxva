"""Single-curve valuation of year-fraction interest-rate products."""

from typing import Protocol

import jax.numpy as jnp
import numpy as np
from jax import Array, core
from jax.typing import ArrayLike

from openxva.products import (
    CapFloor,
    FixedCouponBond,
    FixedLeg,
    Fixings,
    FloatingLeg,
    InterestRateSwap,
    ZeroCouponBond,
)


class DiscountCurve(Protocol):
    """A curve bound to the valuation time, returning $P(t,T)$."""

    def discount(self, maturity: ArrayLike) -> Array: ...


def _time(value: ArrayLike) -> Array:
    time = jnp.asarray(value)
    if time.ndim != 0:
        raise ValueError("valuation time must be scalar")
    if not isinstance(time, core.Tracer) and (
        not np.isfinite(float(time)) or float(time) < 0
    ):
        raise ValueError("valuation time must be finite and nonnegative")
    return time


def _payment_factors(
    payment_times: Array, valuation_time: Array, curve: DiscountCurve
) -> tuple[Array, Array]:
    remaining = payment_times > valuation_time
    safe_times = jnp.where(remaining, payment_times, valuation_time)
    return remaining, curve.discount(safe_times)


def fixed_leg_present_value(
    leg: FixedLeg, valuation_time: ArrayLike, discount_curve: DiscountCurve
) -> Array:
    """Discount unpaid signed fixed coupons; no principal is exchanged."""
    time = _time(valuation_time)
    remaining, discounts = _payment_factors(
        leg.schedule.payment_times, time, discount_curve
    )
    coupons = (
        leg.direction * leg.notional * leg.fixed_rate * leg.schedule.accrual_fractions
    )
    return jnp.sum(jnp.where(remaining, coupons * discounts, 0.0))


def validate_required_fixings(
    leg: FloatingLeg | CapFloor, valuation_time: ArrayLike, fixings: Fixings
) -> None:
    """Validate coupon-aligned known fixings using concrete host inputs.

    Call before entering a jitted pricing kernel. Traced inputs cannot be
    checked by Python and are rejected here.
    """
    time = _time(valuation_time)
    n = leg.schedule.accrual_starts.shape[0]
    if fixings.rates.shape[-1] != n:
        raise ValueError("fixings coupon axis must match schedule")
    if any(
        isinstance(value, core.Tracer)
        for value in (
            time,
            fixings.available,
            leg.fixing_times,
            leg.schedule.payment_times,
        )
    ):
        raise TypeError("required fixings must be validated with concrete host inputs")
    needed = (np.asarray(leg.fixing_times) <= float(time)) & (
        np.asarray(leg.schedule.payment_times) > float(time)
    )
    if np.any(needed & ~np.asarray(fixings.available)):
        raise ValueError("missing required fixing for an unpaid coupon")


def _validate_concrete_fixings(
    leg: FloatingLeg | CapFloor, time: Array, fixings: Fixings
) -> None:
    if fixings.rates.shape[-1] != leg.schedule.accrual_starts.shape[0]:
        raise ValueError("fixings coupon axis must match schedule")
    if not any(
        isinstance(value, core.Tracer)
        for value in (
            time,
            fixings.available,
            leg.fixing_times,
            leg.schedule.payment_times,
        )
    ):
        validate_required_fixings(leg, time, fixings)


def _floating_rates(
    leg: FloatingLeg, time: Array, curve: DiscountCurve, fixings: Fixings
) -> tuple[Array, Array, Array]:
    _validate_concrete_fixings(leg, time, fixings)
    remaining, end_discounts = _payment_factors(leg.schedule.payment_times, time, curve)
    future = leg.fixing_times > time
    safe_starts = jnp.where(future & remaining, leg.schedule.accrual_starts, time)
    start_discounts = curve.discount(safe_starts)
    forwards = (start_discounts / end_discounts - 1.0) / leg.schedule.accrual_fractions
    missing = remaining & ~future & ~fixings.available
    rates = jnp.where(missing, jnp.nan, jnp.where(future, forwards, fixings.rates))
    return rates, remaining, end_discounts


def floating_leg_present_value(
    leg: FloatingLeg,
    valuation_time: ArrayLike,
    discount_curve: DiscountCurve,
    fixings: Fixings,
) -> Array:
    """Use stored rates after reset and current forwards before reset."""
    time = _time(valuation_time)
    rates, remaining, discounts = _floating_rates(leg, time, discount_curve, fixings)
    coupons = (
        leg.direction
        * leg.notional
        * leg.schedule.accrual_fractions
        * (rates + leg.spread)
    )
    return jnp.sum(jnp.where(remaining, coupons * discounts, 0.0), axis=-1)


def swap_present_value(
    swap: InterestRateSwap,
    valuation_time: ArrayLike,
    discount_curve: DiscountCurve,
    fixings: Fixings,
) -> Array:
    """Sum the two coupon legs without principal exchange."""
    return fixed_leg_present_value(
        swap.fixed_leg, valuation_time, discount_curve
    ) + floating_leg_present_value(
        swap.floating_leg, valuation_time, discount_curve, fixings
    )


def par_swap_rate(
    swap: InterestRateSwap,
    valuation_time: ArrayLike,
    discount_curve: DiscountCurve,
    fixings: Fixings,
) -> Array:
    """Fixed rate making the remaining swap value zero."""
    time = _time(valuation_time)
    remaining, discounts = _payment_factors(
        swap.fixed_leg.schedule.payment_times, time, discount_curve
    )
    annuity = jnp.sum(
        jnp.where(remaining, swap.fixed_leg.schedule.accrual_fractions * discounts, 0.0)
    )
    if not isinstance(annuity, core.Tracer) and float(annuity) == 0:
        raise ValueError("par rate requires a nonzero remaining fixed-leg annuity")
    floating = floating_leg_present_value(
        swap.floating_leg, time, discount_curve, fixings
    )
    return -floating / (swap.fixed_leg.direction * swap.fixed_leg.notional * annuity)


def bond_present_value(
    bond: ZeroCouponBond | FixedCouponBond,
    valuation_time: ArrayLike,
    discount_curve: DiscountCurve,
) -> Array:
    """Value a zero-coupon or fixed-coupon bond after time-$t$ events."""
    time = _time(valuation_time)
    if isinstance(bond, ZeroCouponBond):
        remaining = bond.maturity > time
        maturity = jnp.where(remaining, bond.maturity, time)
        return jnp.where(
            remaining, bond.notional * discount_curve.discount(maturity), 0.0
        )
    if isinstance(bond, FixedCouponBond):
        payments = bond.fixed_leg.schedule.payment_times
        remaining = payments[-1] > time
        maturity = jnp.where(remaining, payments[-1], time)
        coupons = fixed_leg_present_value(bond.fixed_leg, time, discount_curve)
        return coupons + jnp.where(
            remaining, bond.redemption * discount_curve.discount(maturity), 0.0
        )
    raise TypeError("bond must be ZeroCouponBond or FixedCouponBond")


def coupon_summary(
    product: FixedLeg | FloatingLeg | InterestRateSwap,
    valuation_time: float,
    fixings: Fixings | None = None,
    discount_curve: DiscountCurve | None = None,
    *,
    scenario: int = 0,
) -> str:
    """Describe one scenario's coupons at a valuation time (outside JIT).

    A curve is needed to quantify future floating projections. Without one,
    future coupons are marked projected with no amount.
    """
    if isinstance(product, InterestRateSwap):
        return (
            f"Swap at t={valuation_time:g}\n"
            + coupon_summary(product.fixed_leg, valuation_time, scenario=scenario)
            + "\n"
            + coupon_summary(
                product.floating_leg,
                valuation_time,
                fixings,
                discount_curve,
                scenario=scenario,
            )
        )
    if not isinstance(product, (FixedLeg, FloatingLeg)):
        raise TypeError("coupon summary requires a fixed leg, floating leg or swap")
    if isinstance(product, FloatingLeg) and fixings is None:
        raise ValueError("floating coupon summary requires fixings")
    rows = [f"{type(product).__name__} at t={valuation_time:g}, scenario={scenario}"]
    if fixings is not None and isinstance(product, FloatingLeg):
        rates = jnp.asarray(fixings.rates)
        availability = jnp.asarray(fixings.available)
        if rates.shape[-1] != len(product.fixing_times):
            raise ValueError("fixings coupon axis must match floating leg")
        if rates.ndim == 2:
            rates, availability = rates[scenario], availability[scenario]
        elif scenario != 0:
            raise IndexError("single-scenario fixings require scenario=0")
        validate_required_fixings(product, valuation_time, Fixings(rates, availability))
    for i, (start, end, payment, fraction) in enumerate(
        zip(
            product.schedule.accrual_starts,
            product.schedule.accrual_ends,
            product.schedule.payment_times,
            product.schedule.accrual_fractions,
            strict=True,
        )
    ):
        start, end, payment, fraction = map(float, (start, end, payment, fraction))
        status = "paid" if payment <= valuation_time else "remaining"
        entry = (
            f"  {i}: start={start:g}, end={end:g}, pay={payment:g}, "
            f"fraction={fraction:g}, status={status}"
        )
        if isinstance(product, FixedLeg):
            amount = float(
                product.direction * product.notional * product.fixed_rate * fraction
            )
            entry += f", coupon={amount:g}"
        else:
            entry += f", fixing={float(product.fixing_times[i]):g}"
            if start <= valuation_time and availability[i]:
                rate = float(rates[i])
                amount = float(
                    product.direction
                    * product.notional
                    * fraction
                    * (rate + product.spread)
                )
                entry += f", known fixing={rate:g}, coupon={amount:g}"
            elif payment > valuation_time and start > valuation_time:
                entry += ", projected"
                if discount_curve is not None:
                    forward = float(
                        (
                            discount_curve.discount(start)
                            / discount_curve.discount(end)
                            - 1
                        )
                        / fraction
                    )
                    amount = float(
                        product.direction
                        * product.notional
                        * fraction
                        * (forward + product.spread)
                    )
                    entry += f" forward={forward:g}, projected coupon={amount:g}"
        rows.append(entry)
    return "\n".join(rows)
