"""Risk-neutral survival curves and single-currency counterparties."""

from dataclasses import dataclass, field
from typing import Protocol, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from openxva.portfolio import NettingSet


class CreditCurve(Protocol):
    def survival_probability(self, time: ArrayLike) -> Array: ...
    def default_probability(self, start: ArrayLike, end: ArrayLike) -> Array: ...


def _real(value: ArrayLike) -> Array:
    x = jnp.asarray(value)
    if x.dtype.kind not in "iuf":
        raise ValueError("credit inputs must be real")
    x = x.astype(jnp.result_type(x, 1.0))
    if not isinstance(x, jax.core.Tracer) and not np.isfinite(np.asarray(x)).all():
        raise ValueError("credit inputs must be finite")
    return x


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PiecewiseFlatHazardCurve:
    """Annual hazard up to each pillar, with the final hazard extended flat."""

    pillar_times: ArrayLike
    hazard_rates: ArrayLike

    def __post_init__(self) -> None:
        t, h = _real(self.pillar_times), _real(self.hazard_rates)
        if t.ndim != 1 or not t.size or h.shape != t.shape:
            raise ValueError(
                "expected matching nonempty vectors of pillars and hazards"
            )
        if not isinstance(t, jax.core.Tracer):
            host = np.asarray(t)
            if host[0] <= 0 or (np.diff(host) <= 0).any():
                raise ValueError("pillars must be positive and strictly increasing")
        if not isinstance(h, jax.core.Tracer) and (np.asarray(h) < 0).any():
            raise ValueError("hazards must be nonnegative")
        object.__setattr__(self, "pillar_times", t)
        object.__setattr__(self, "hazard_rates", h)

    def tree_flatten(self) -> tuple[tuple[ArrayLike, ArrayLike], None]:
        return (self.pillar_times, self.hazard_rates), None

    @classmethod
    def tree_unflatten(cls, auxiliary: None, children: tuple[Array, Array]) -> Self:
        # JAX reconstructs derivative trees whose leaves need not be valid curves.
        curve = object.__new__(cls)
        object.__setattr__(curve, "pillar_times", children[0])
        object.__setattr__(curve, "hazard_rates", children[1])
        return curve

    @classmethod
    def from_survival_probabilities(
        cls, pillar_times: ArrayLike, probabilities: ArrayLike
    ) -> Self:
        t, s = _real(pillar_times), _real(probabilities)
        if s.ndim != 1 or t.shape != s.shape or not s.size:
            raise ValueError("expected matching nonempty survival pillars")
        if not isinstance(s, jax.core.Tracer):
            host = np.asarray(s)
            if (host <= 0).any() or host[0] > 1 or (np.diff(host) > 0).any():
                raise ValueError(
                    "survival probabilities must decrease weakly within (0,1]"
                )
        return cls(t, -jnp.diff(jnp.log(s), prepend=0.0) / jnp.diff(t, prepend=0.0))

    def _hazard_integral(self, start: Array, end: Array) -> Array:
        edges = self.pillar_times[:-1]
        left = jnp.append(0.0, edges)
        right = jnp.append(edges, jnp.inf)
        lengths = jnp.maximum(
            0.0,
            jnp.minimum(end[..., None], right) - jnp.maximum(start[..., None], left),
        )
        return (lengths * self.hazard_rates).sum(axis=-1)

    def survival_probability(self, time: ArrayLike) -> Array:
        t = _real(time)
        if not isinstance(t, jax.core.Tracer) and (np.asarray(t) < 0).any():
            raise ValueError("time must be nonnegative")
        return jnp.exp(-self._hazard_integral(jnp.asarray(0.0), t))

    def default_probability(self, start: ArrayLike, end: ArrayLike) -> Array:
        a, b = _real(start), _real(end)
        if (
            not any(isinstance(v, jax.core.Tracer) for v in (a, b))
            and (np.asarray(b) < np.asarray(a)).any()
        ):
            raise ValueError("default interval must be ordered")
        return self.survival_probability(a) * -jnp.expm1(-self._hazard_integral(a, b))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Counterparty:
    """Independent default, constant recovery, and distinct legal netting sets."""

    identifier: str = field(metadata={"static": True})
    credit_curve: CreditCurve
    recovery_rate: ArrayLike
    netting_sets: tuple[NettingSet, ...]

    def __post_init__(self) -> None:
        r = _real(self.recovery_rate)
        if r.ndim or (not isinstance(r, jax.core.Tracer) and not 0 <= float(r) <= 1):
            raise ValueError("recovery must be a scalar in [0,1]")
        groups = tuple(self.netting_sets)
        if (
            not isinstance(self.identifier, str)
            or not self.identifier.strip()
            or not groups
            or not all(isinstance(g, NettingSet) for g in groups)
        ):
            raise ValueError("counterparty requires an identifier and netting sets")
        object.__setattr__(self, "netting_sets", groups)
        object.__setattr__(self, "recovery_rate", r)
