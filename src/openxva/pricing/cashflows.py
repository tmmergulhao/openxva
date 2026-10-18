"""Deterministic cash-flow pricing primitives."""

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike


def present_value(cash_flows: ArrayLike, discount_factors: ArrayLike) -> Array:
    """Return the present value of deterministic cash flows.

    Calculates ``sum_i cash_flows[..., i] * discount_factors[..., i]``.
    The final array axis represents corresponding cash flows and discount
    factors; all preceding axes are generic batch dimensions and follow JAX
    broadcasting rules.

    Args:
        cash_flows: Currency amounts under the portfolio holder's sign
            convention. Positive amounts are receivables and negative amounts
            are liabilities.
        discount_factors: Dimensionless discount factors ``P(0, T_i)`` for
            the corresponding cash flows.

    Returns:
        Present values with the broadcast batch shape of the inputs.

    Notes:
        This is a numerical primitive and does not validate inputs. Callers
        are responsible for supplying broadcast-compatible arrays whose final
        axes refer to the same payment times.
    """
    return jnp.sum(jnp.asarray(cash_flows) * jnp.asarray(discount_factors), axis=-1)
