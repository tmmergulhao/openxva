"""Discount-curve primitives."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike


@runtime_checkable
class DiscountCurve(Protocol):
    """Structural interface for a curve returning ``P(0,T)``."""

    def discount(self, maturity: ArrayLike) -> Array:
        """Return discount factors with the shape of ``maturity``."""
        ...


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


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PillarCurve:
    """Initial discount curve with log-linear pillar interpolation.

    Times are positive year fractions. Quotes are either discount factors or
    continuously compounded zero rates. The time-zero anchor is fixed at one.
    """

    pillar_times: Array
    quotes: Array
    quote_type: str = "discount_factor"

    def __post_init__(self) -> None:
        if self.quote_type not in ("discount_factor", "zero_rate"):
            raise ValueError("quote_type must be 'discount_factor' or 'zero_rate'")
        times = jnp.asarray(self.pillar_times)
        quotes = jnp.asarray(self.quotes)
        if times.ndim != 1 or quotes.ndim != 1 or times.shape != quotes.shape:
            raise ValueError("pillar_times and quotes must be matching 1D arrays")
        if times.size == 0:
            raise ValueError("at least one pillar is required")
        if not (
            jnp.issubdtype(times.dtype, jnp.integer)
            or jnp.issubdtype(times.dtype, jnp.floating)
        ) or not (
            jnp.issubdtype(quotes.dtype, jnp.integer)
            or jnp.issubdtype(quotes.dtype, jnp.floating)
        ):
            raise ValueError("pillar times and quotes must be real numbers")
        times = times.astype(jnp.result_type(times, 1.0))
        quotes = quotes.astype(jnp.result_type(quotes, 1.0))
        if not isinstance(times, jax.core.Tracer):
            host_times = np.asarray(times)
            if not np.all(np.isfinite(host_times)) or np.any(host_times <= 0):
                raise ValueError("pillar times must be finite and strictly positive")
            if np.any(np.diff(host_times) <= 0):
                raise ValueError("pillar times must be strictly increasing")
        if not isinstance(quotes, jax.core.Tracer):
            host_quotes = np.asarray(quotes)
            if not np.all(np.isfinite(host_quotes)):
                raise ValueError("quotes must be finite")
            if self.quote_type == "discount_factor" and np.any(host_quotes <= 0):
                raise ValueError("discount-factor quotes must be positive")
        object.__setattr__(self, "pillar_times", times)
        object.__setattr__(self, "quotes", quotes)

    def tree_flatten(self) -> tuple[tuple[Array, Array], str]:
        """Keep market quotes as dynamic leaves and the convention static."""
        return (self.pillar_times, self.quotes), self.quote_type

    @classmethod
    def tree_unflatten(
        cls, quote_type: str, children: tuple[Array, Array]
    ) -> "PillarCurve":
        curve = object.__new__(cls)
        object.__setattr__(curve, "pillar_times", children[0])
        object.__setattr__(curve, "quotes", children[1])
        object.__setattr__(curve, "quote_type", quote_type)
        return curve

    def discount(self, maturity: ArrayLike) -> Array:
        """Return ``P(0,T)`` at non-negative year-fraction maturities."""
        maturity = jnp.asarray(maturity)
        if not isinstance(maturity, jax.core.Tracer):
            host_maturity = np.asarray(maturity)
            if not np.all(np.isfinite(host_maturity)) or np.any(host_maturity < 0):
                raise ValueError("maturity must be finite and non-negative")

        times = jnp.concatenate(
            (jnp.zeros((1,), self.pillar_times.dtype), self.pillar_times)
        )
        log_pillars = (
            jnp.log(self.quotes)
            if self.quote_type == "discount_factor"
            else -self.quotes * self.pillar_times
        )
        logs = jnp.concatenate((jnp.zeros((1,), log_pillars.dtype), log_pillars))
        segment = jnp.clip(
            jnp.searchsorted(times, maturity, side="right") - 1,
            0,
            self.pillar_times.size - 1,
        )
        left_time, right_time = times[segment], times[segment + 1]
        left_log, right_log = logs[segment], logs[segment + 1]
        log_discount = left_log + (maturity - left_time) * (right_log - left_log) / (
            right_time - left_time
        )
        return jnp.exp(log_discount)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class CallableCurve:
    """Discount curve defined by ``discount_fn(parameters, maturity)``."""

    parameters: Any
    discount_fn: Callable[[Any, ArrayLike], ArrayLike]

    def __post_init__(self) -> None:
        if not callable(self.discount_fn):
            raise TypeError("discount_fn must be callable")

    def tree_flatten(self) -> tuple[tuple[Any], Callable[[Any, ArrayLike], ArrayLike]]:
        """Keep parameters dynamic and the function identity static."""
        return (self.parameters,), self.discount_fn

    @classmethod
    def tree_unflatten(
        cls, discount_fn: Callable[[Any, ArrayLike], ArrayLike], children: tuple[Any]
    ) -> "CallableCurve":
        curve = object.__new__(cls)
        object.__setattr__(curve, "parameters", children[0])
        object.__setattr__(curve, "discount_fn", discount_fn)
        return curve

    def discount(self, maturity: ArrayLike) -> Array:
        """Return discount factors from the supplied function."""
        maturity = jnp.asarray(maturity)
        if not isinstance(maturity, jax.core.Tracer):
            host_maturity = np.asarray(maturity)
            if not np.all(np.isfinite(host_maturity)) or np.any(host_maturity < 0):
                raise ValueError("maturity must be finite and non-negative")
        return jnp.asarray(self.discount_fn(self.parameters, maturity))
