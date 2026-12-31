"""Undiscounted, uncollateralized exposure profiles."""

from typing import NamedTuple, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from openxva.market import DiscountCurve
from openxva.models import G2ppModel
from openxva.models import simulate as simulate_factors
from openxva.portfolio import NettingSet, _fixing_times
from openxva.pricing import (
    bond_mtm_paths,
    cap_floor_mtm_paths,
    swap_mtm_paths,
    zero_coupon_bond_option_mtm_paths,
)
from openxva.products import CapFloor, InterestRateSwap, ZeroCouponBondOption
from openxva.simulation import SimulationGrid, SimulationResult, build_simulation_grid


class ExposureProfile(NamedTuple):
    """Equally weighted EE and ENE, both positive magnitudes in currency at t."""

    valuation_times: Array
    expected_exposure: Array
    expected_negative_exposure: Array

    def running_epe(self) -> Array:
        """Time average of linearly interpolated EE from zero to each date."""
        times, ee = self.valuation_times, self.expected_exposure
        if times.ndim != 1 or not times.size or ee.shape != times.shape:
            raise ValueError("running EPE requires a nonempty aligned EE profile")
        if not isinstance(times, jax.core.Tracer):
            t = np.asarray(times)
            if t[0] != 0 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
                raise ValueError("EPE dates must start at zero and increase strictly")
        area = jnp.diff(times) * (ee[1:] + ee[:-1]) / 2
        return jnp.concatenate((ee[:1], jnp.cumsum(area) / times[1:]))

    @classmethod
    def from_mtm_paths(cls, valuation_times: ArrayLike, net_mtm: ArrayLike) -> Self:
        """Reduce signed, already netted values with axes (path, valuation date)."""
        times, values = jnp.asarray(valuation_times), jnp.asarray(net_mtm)
        if times.ndim != 1 or not times.size:
            raise ValueError("valuation_times must be a nonempty vector")
        if values.ndim != 2 or not values.shape[0] or values.shape[1] != times.size:
            raise ValueError(
                "expected nonempty paths with one column per valuation time"
            )
        values = values.astype(jnp.result_type(values, 1.0))
        return cls(
            times, jnp.maximum(values, 0).mean(0), -jnp.minimum(values, 0).mean(0)
        )

    @classmethod
    def simulate(
        cls,
        netting_set: NettingSet,
        model: G2ppModel,
        initial_curve: DiscountCurve,
        valuation_times: ArrayLike,
        *,
        n_paths: int,
        key: Array,
    ) -> Self:
        """Price all trades on common risk-neutral paths, after events at each date."""
        resets = (
            times
            for trade in netting_set.trades
            if (times := _fixing_times(trade)) is not None
        )
        grid = build_simulation_grid(valuation_times, resets)
        paths = simulate_factors(model, grid.times, n_paths, key)
        net = netting_set_mtm_paths(netting_set, model, initial_curve, paths, grid)
        return cls.from_mtm_paths(grid.times[grid.valuation_indices], net)


def netting_set_mtm_paths(
    netting_set: NettingSet,
    model: G2ppModel,
    initial_curve: DiscountCurve,
    paths: SimulationResult,
    grid: SimulationGrid,
) -> Array:
    """Sum trades with fixing mappings for swaps, caps and floors in trade order."""
    fixing_indices = iter(grid.fixing_indices)
    net = jnp.zeros(
        (paths.factors.shape[0], grid.valuation_indices.size), dtype=paths.factors.dtype
    )
    for trade in netting_set.trades:
        if isinstance(trade, InterestRateSwap):
            values = swap_mtm_paths(
                trade, model, initial_curve, paths, grid, next(fixing_indices)
            )
        elif isinstance(trade, CapFloor):
            values = cap_floor_mtm_paths(
                trade, model, initial_curve, paths, grid, next(fixing_indices)
            )
        elif isinstance(trade, ZeroCouponBondOption):
            values = zero_coupon_bond_option_mtm_paths(
                trade, model, initial_curve, paths, grid
            )
        else:
            values = bond_mtm_paths(trade, model, initial_curve, paths, grid)
        net = net + values
    return net
