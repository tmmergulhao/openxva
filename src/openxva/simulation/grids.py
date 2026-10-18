"""Host-side event-grid construction for portfolio simulation."""

import math
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from itertools import pairwise
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike


class SimulationGrid(NamedTuple):
    """Simulation times and mappings back to requested portfolio events.

    ``fixing_indices`` retains each product's coupon shape. A value of ``-1``
    means that the fixing is after the final requested valuation time and was
    therefore not added to the simulation grid.
    """

    times: Array
    valuation_indices: Array
    fixing_indices: tuple[Array, ...]


def _host_times(values: ArrayLike, name: str, *, allow_empty: bool) -> list[float]:
    array = jnp.asarray(values)
    if isinstance(array, jax.core.Tracer):
        raise TypeError(f"{name} must be concrete host data")
    if array.ndim != 1 or (not allow_empty and array.size == 0):
        qualifier = "nonempty one-dimensional" if not allow_empty else "one-dimensional"
        raise ValueError(f"{name} must be a {qualifier} array")
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    result = [float(value) for value in array.tolist()]
    if not all(math.isfinite(value) and value >= 0 for value in result):
        raise ValueError(f"{name} must contain finite nonnegative times")
    return result


def _canonical_times(values: Iterable[float], tolerance: float) -> list[float]:
    canonical: list[float] = []
    for value in sorted(values):
        if not canonical or value - canonical[-1] > tolerance:
            canonical.append(value)
    return canonical


def _index_of(canonical: Sequence[float], value: float, tolerance: float) -> int:
    position = bisect_left(canonical, value)
    candidates = [
        index for index in (position - 1, position) if 0 <= index < len(canonical)
    ]
    index = min(candidates, key=lambda candidate: abs(canonical[candidate] - value))
    if abs(canonical[index] - value) > tolerance:
        raise RuntimeError("required event time is absent from the canonical grid")
    return index


def build_simulation_grid(
    valuation_times: ArrayLike,
    fixing_times_by_product: Iterable[ArrayLike],
    extra_times: ArrayLike | None = None,
    *,
    tolerance: float = 1e-12,
) -> SimulationGrid:
    """Build the ordered union of zero, valuation, fixing and optional times.

    Fixings strictly after the final valuation time are excluded. Input times
    separated by at most ``tolerance`` are explicitly treated as the same event
    and map to the earliest canonical representative. No regular grid, payment
    date or curve pillar is inserted implicitly.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    valuations = _host_times(valuation_times, "valuation_times", allow_empty=False)
    if any(later <= earlier for earlier, later in pairwise(valuations)):
        raise ValueError("valuation_times must be strictly increasing")
    fixing_groups = [
        _host_times(times, f"fixing_times_by_product[{index}]", allow_empty=True)
        for index, times in enumerate(fixing_times_by_product)
    ]
    extras = (
        []
        if extra_times is None
        else _host_times(extra_times, "extra_times", allow_empty=True)
    )

    horizon = valuations[-1]
    required_fixings = [
        fixing
        for group in fixing_groups
        for fixing in group
        if fixing <= horizon + tolerance
    ]
    canonical = _canonical_times(
        [0.0, *valuations, *required_fixings, *extras], tolerance
    )
    valuation_indices = jnp.asarray(
        [_index_of(canonical, value, tolerance) for value in valuations],
        dtype=jnp.int32,
    )
    fixing_indices = tuple(
        jnp.asarray(
            [
                _index_of(canonical, value, tolerance)
                if value <= horizon + tolerance
                else -1
                for value in group
            ],
            dtype=jnp.int32,
        )
        for group in fixing_groups
    )
    return SimulationGrid(jnp.asarray(canonical), valuation_indices, fixing_indices)
