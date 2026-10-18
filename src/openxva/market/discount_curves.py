"""Discount-curve primitives."""

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike


def flat_discount_factor(rate: ArrayLike, maturity: ArrayLike) -> Array:
    """Return ``P(0, T) = exp(-r T)`` for a continuously compounded flat rate.

    Args:
        rate: Continuously compounded zero rate, expressed as a decimal.
        maturity: Finite, non-negative maturity in years.

    Returns:
        The discount factor, with the broadcast shape of ``rate`` and
        ``maturity``.

    Notes:
        This is a numerical primitive and does not validate inputs. Callers are
        responsible for supplying maturities in the documented domain.
    """
    return jnp.exp(-jnp.asarray(rate) * jnp.asarray(maturity))
