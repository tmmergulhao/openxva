"""Batched G2++ fixing extraction and rates-product mark-to-market paths."""

from typing import Protocol

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from openxva.market.scenario_curves import ScenarioDiscountCurve
from openxva.models.g2pp import G2ppModel
from openxva.pricing.rates import bond_present_value, swap_present_value
from openxva.products import Fixings, FloatingLeg, InterestRateSwap
from openxva.products.rates import FixedCouponBond, ZeroCouponBond
from openxva.simulation.grids import SimulationGrid
from openxva.simulation.results import SimulationResult


class DiscountCurve(Protocol):
    def discount(self, maturity: ArrayLike) -> Array: ...


def _simulation_arrays(
    result: SimulationResult, grid: SimulationGrid
) -> tuple[Array, Array]:
    times, factors = jnp.asarray(result.times), jnp.asarray(result.factors)
    if times.ndim != 1 or factors.ndim != 3 or factors.shape[1:] != (times.size, 2):
        raise ValueError(
            "simulation result requires factors shape (n_paths, n_times, 2)"
        )
    grid_times = jnp.asarray(grid.times)
    if grid_times.shape != times.shape:
        raise ValueError("simulation result and grid times must have matching shapes")
    if not isinstance(times, jax.core.Tracer) and not bool(
        jnp.array_equal(times, grid_times)
    ):
        raise ValueError("simulation result times must equal grid times")
    return times, factors


def simulated_fixings(
    model: G2ppModel,
    initial_curve: DiscountCurve,
    floating_leg: FloatingLeg,
    result: SimulationResult,
    grid: SimulationGrid,
    fixing_indices: ArrayLike,
) -> Fixings:
    """Extract coupon-aligned simple rates from simulated reset states.

    Fixings beyond the valuation horizon remain unavailable with a finite zero
    placeholder. Rates before each valuation are selected later by the product
    pricer, so future simulated rates cannot leak into an earlier MtM.
    """
    times, factors = _simulation_arrays(result, grid)
    indices = jnp.asarray(fixing_indices)
    n_coupons = floating_leg.fixing_times.size
    if indices.shape != (n_coupons,):
        raise ValueError("fixing_indices must match the floating-leg coupon axis")
    if not isinstance(indices, jax.core.Tracer) and bool(
        jnp.any((indices < -1) | (indices >= times.size))
    ):
        raise ValueError("fixing_indices contain an out-of-range grid index")

    available = indices >= 0
    safe_indices = jnp.where(available, indices, 0)
    reset_times = times[safe_indices]
    states = factors[:, safe_indices, :]

    def rate_for_path(path_states: Array) -> Array:
        def rate_for_coupon(
            reset_time: Array,
            start: Array,
            end: Array,
            fraction: Array,
            state: Array,
        ) -> Array:
            curve = ScenarioDiscountCurve(model, initial_curve, reset_time, state)
            return (curve.discount(start) / curve.discount(end) - 1.0) / fraction

        return jax.vmap(rate_for_coupon)(
            reset_times,
            floating_leg.schedule.accrual_starts,
            floating_leg.schedule.accrual_ends,
            floating_leg.schedule.accrual_fractions,
            path_states,
        )

    rates = jax.vmap(rate_for_path)(states)
    availability = jnp.broadcast_to(available, rates.shape)
    return Fixings(jnp.where(availability, rates, 0.0), availability)


def swap_mtm_paths(
    swap: InterestRateSwap,
    model: G2ppModel,
    initial_curve: DiscountCurve,
    result: SimulationResult,
    grid: SimulationGrid,
    fixing_indices: ArrayLike,
) -> Array:
    """Return swap MtM values with shape ``(n_paths, n_valuation_times)``."""
    times, factors = _simulation_arrays(result, grid)
    valuation_times = times[grid.valuation_indices]
    valuation_states = factors[:, grid.valuation_indices, :]
    fixings = simulated_fixings(
        model,
        initial_curve,
        swap.floating_leg,
        result,
        grid,
        fixing_indices,
    )

    def value_path(states: Array, rates: Array, available: Array) -> Array:
        path_fixings = Fixings(rates, available)

        def value_state(time: Array, state: Array) -> Array:
            curve = ScenarioDiscountCurve(model, initial_curve, time, state)
            return swap_present_value(swap, time, curve, path_fixings)

        return jax.vmap(value_state)(valuation_times, states)

    return jax.vmap(value_path)(valuation_states, fixings.rates, fixings.available)


def bond_mtm_paths(
    bond: ZeroCouponBond | FixedCouponBond,
    model: G2ppModel,
    initial_curve: DiscountCurve,
    result: SimulationResult,
    grid: SimulationGrid,
) -> Array:
    """Return bond MtM values with shape ``(n_paths, n_valuation_times)``."""
    times, factors = _simulation_arrays(result, grid)
    valuation_times = times[grid.valuation_indices]
    valuation_states = factors[:, grid.valuation_indices, :]

    def value_path(states: Array) -> Array:
        def value_state(time: Array, state: Array) -> Array:
            curve = ScenarioDiscountCurve(model, initial_curve, time, state)
            return bond_present_value(bond, time, curve)

        return jax.vmap(value_state)(valuation_times, states)

    return jax.vmap(value_path)(valuation_states)
