"""Stateless exact G2++ simulation with a host-side time-grid boundary."""

import math
from itertools import pairwise

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from openxva.models.g2pp import G2ppModel, _b
from openxva.simulation.results import SimulationResult


def _time_array(times: ArrayLike) -> Array:
    times = jnp.asarray(times)
    if times.ndim != 1 or times.shape[0] == 0:
        raise ValueError("times must be a nonempty one-dimensional array")
    if times.dtype.kind not in "fiu":
        raise ValueError("times must contain real numbers")
    return times


def validate_simulation_times(times: ArrayLike) -> Array:
    """Validate a concrete time grid on the host and return its JAX array.

    Require a nonempty one-dimensional array of finite nonnegative real times,
    starting exactly at zero and strictly increasing. A single zero is valid.
    No sorting, rounding, or insertion of dates is performed. Call this before
    passing a dynamic grid into ``jit`` or ``vmap``; this validator is host-only.
    """
    times = _time_array(times)
    # Ordinary host operations also handle concrete grids closed over by JIT;
    # JAX reductions here would be traced even when the input is concrete.
    host_times = times.tolist()
    if not all(math.isfinite(time) for time in host_times):
        raise ValueError("times must be finite")
    if not all(time >= 0 for time in host_times):
        raise ValueError("times must be non-negative")
    if host_times[0] != 0:
        raise ValueError("times must start exactly at zero")
    if not all(later > earlier for earlier, later in pairwise(host_times)):
        raise ValueError("times must be strictly increasing")
    return times


def simulate(
    model: G2ppModel, times: ArrayLike, n_paths: int, key: Array
) -> SimulationResult:
    """Simulate exact joint Gaussian OU transitions on the supplied year grid.

    Eager calls validate concrete ``times`` on the host. Transformed calls with
    traced grids require ``validate_simulation_times`` before the transform;
    the numerical kernel performs no data-dependent Python validation.
    ``n_paths`` is a positive static integer under JIT.
    The explicit key is never retained. Paths include deterministic initial
    states. Reusing the key and grid gives common random numbers for Greeks.
    """
    if type(n_paths) is not int or n_paths < 1:
        raise ValueError("n_paths must be a positive static integer")
    times = _time_array(times)
    if not isinstance(times, jax.core.Tracer):
        times = validate_simulation_times(times)
    return _simulate(model, times, n_paths, key, jnp.stack((model.g10, model.g20)))


def _simulate(
    model: G2ppModel, times: Array, n_paths: int, key: Array, initial_state: Array
) -> SimulationResult:
    """Pure numerical kernel; grid values have been validated on the host."""
    dtype = jnp.result_type(times, *jax.tree_util.tree_leaves(model))
    times = times.astype(dtype)
    alpha = jnp.stack((model.alpha1, model.alpha2))
    theta = jnp.stack((model.theta1, model.theta2))
    sigma = jnp.stack((model.sigma1, model.sigma2))
    initial = jnp.broadcast_to(initial_state, (n_paths, 2))
    initial = initial.astype(dtype)

    def step(carry: tuple[Array, Array], dt: Array):
        state, step_key = carry
        next_key, noise_key = jax.random.split(step_key)
        normals = jax.random.normal(noise_key, (n_paths, 2), dtype=dtype)
        q = _b(2 * alpha, dt)
        # Correlate standardized innovations, independent of sigma: no division
        # by zero or singular Cholesky when one or both volatilities vanish.
        sqrt_q = jnp.sqrt(q)
        ratio = _b(alpha[0] + alpha[1], dt) / (sqrt_q[0] * sqrt_q[1])
        # Cauchy-Schwarz bounds the ratio by one; guard rounding at equal alphas.
        correlation = model.rho * jnp.minimum(ratio, 1.0)
        noise = jnp.stack(
            (
                normals[:, 0],
                correlation * normals[:, 0]
                + jnp.sqrt((1 - correlation) * (1 + correlation)) * normals[:, 1],
            ),
            axis=-1,
        )
        state = (
            state + (theta - state) * (-jnp.expm1(-alpha * dt)) + sigma * sqrt_q * noise
        )
        return (state, next_key), state

    _, states = jax.lax.scan(step, (initial, key), jnp.diff(times))
    factors = jnp.concatenate((initial[:, None, :], jnp.swapaxes(states, 0, 1)), axis=1)
    return SimulationResult(times, factors)
