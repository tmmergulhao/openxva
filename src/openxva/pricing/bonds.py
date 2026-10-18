"""Deterministic bond pricing primitives."""

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from openxva.pricing.cashflows import present_value


def zero_coupon_bond_present_value(
    notional: ArrayLike, discount_factor: ArrayLike
) -> Array:
    """Return the present value of a zero-coupon bond.

    Calculates ``notional * discount_factor``, corresponding to
    ``N * P(t, T)``. The valuation time ``t`` is implicit in the supplied
    discount factor.

    Args:
        notional: Currency amount repaid at maturity under the portfolio
            holder's sign convention.
        discount_factor: Dimensionless discount factor ``P(t, T)``.

    Returns:
        Present values with the broadcast shape of ``notional`` and
        ``discount_factor``.
    """
    return jnp.asarray(notional) * jnp.asarray(discount_factor)


def fixed_coupon_bond_present_value(
    coupon_cash_flows: ArrayLike,
    notional: ArrayLike,
    discount_factors: ArrayLike,
) -> Array:
    """Return the present value of a fixed-coupon bond.

    Calculates ``sum_i C_i * P(t, T_i) + N * P(t, T_n)``. The final axis of
    ``coupon_cash_flows`` and ``discount_factors`` represents corresponding
    payment dates. Leading dimensions are broadcast according to JAX rules.

    Args:
        coupon_cash_flows: Currency coupon amounts. Its final axis must
            contain at least one payment date.
        notional: Currency amount repaid with the final coupon.
        discount_factors: Dimensionless factors ``P(t, T_i)``. Its final axis
            must have the same length as ``coupon_cash_flows``.

    Returns:
        Present values with the broadcast batch shape of the inputs.

    Raises:
        ValueError: If either cash-flow input lacks a payment-date axis, the
            payment-date axes differ in length, or there are no coupon dates.
    """
    coupon_cash_flows = jnp.asarray(coupon_cash_flows)
    discount_factors = jnp.asarray(discount_factors)

    if coupon_cash_flows.ndim == 0:
        raise ValueError("coupon_cash_flows must have a final payment-date axis")
    if discount_factors.ndim == 0:
        raise ValueError("discount_factors must have a final payment-date axis")
    if coupon_cash_flows.shape[-1] == 0:
        raise ValueError("fixed-coupon bonds require at least one coupon date")
    if coupon_cash_flows.shape[-1] != discount_factors.shape[-1]:
        raise ValueError(
            "coupon_cash_flows and discount_factors must have the same number "
            "of payment dates"
        )

    return present_value(coupon_cash_flows, discount_factors) + (
        jnp.asarray(notional) * discount_factors[..., -1]
    )
