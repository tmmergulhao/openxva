"""Discount curves bound to simulated G2++ states."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from openxva.models.g2pp import G2ppModel
from openxva.models.g2pp_pricing import g2pp_discount_factor


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ScenarioDiscountCurve:
    """Immutable adapter returning ``P(t,T)`` for one G2++ scenario state."""

    model: G2ppModel
    initial_curve: Any
    valuation_time: ArrayLike
    factors: ArrayLike

    def __post_init__(self) -> None:
        time = jnp.asarray(self.valuation_time)
        factors = jnp.asarray(self.factors)
        if time.ndim != 0 or factors.shape != (2,):
            raise ValueError("require scalar valuation_time and factors shape (2,)")
        # Host validation also runs for concrete arrays closed over by jit.
        if not isinstance(time, jax.core.Tracer) and (
            not np.isfinite(float(time)) or float(time) < 0
        ):
            raise ValueError("valuation_time must be finite and nonnegative")
        if (
            not isinstance(factors, jax.core.Tracer)
            and not np.isfinite(np.asarray(factors)).all()
        ):
            raise ValueError("factors must be finite")
        object.__setattr__(self, "valuation_time", time)
        object.__setattr__(self, "factors", factors)

    def tree_flatten(self) -> tuple[tuple[Any, ...], None]:
        return (
            self.model,
            self.initial_curve,
            self.valuation_time,
            self.factors,
        ), None

    @classmethod
    def tree_unflatten(
        cls, auxiliary: None, children: tuple[Any, ...]
    ) -> "ScenarioDiscountCurve":
        curve = object.__new__(cls)
        for name, value in zip(
            ("model", "initial_curve", "valuation_time", "factors"),
            children,
            strict=True,
        ):
            object.__setattr__(curve, name, value)
        return curve

    def discount(self, maturity: ArrayLike) -> Array:
        """Return scenario discount factors at arbitrary future maturities."""
        return g2pp_discount_factor(
            self.model,
            self.initial_curve,
            self.valuation_time,
            maturity,
            self.factors,
        )
