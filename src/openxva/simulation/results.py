"""Immutable simulation output containers."""

from typing import NamedTuple

from jax import Array


class SimulationResult(NamedTuple):
    """Immutable PyTree: times (n_times,), factors (n_paths, n_times, 2)."""

    times: Array
    factors: Array
