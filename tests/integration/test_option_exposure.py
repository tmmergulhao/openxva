"""Option fixing history, netting and independent-default exposure integration."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openxva.credit import Counterparty, PiecewiseFlatHazardCurve
from openxva.cva import unilateral_cva
from openxva.market import PillarCurve, ScenarioDiscountCurve
from openxva.models import G2ppModel, simulate
from openxva.portfolio import NettingSet
from openxva.pricing import (
    cap_floor_mtm_paths,
    zero_coupon_bond_option_mtm_paths,
    zero_coupon_bond_option_present_value,
)
from openxva.products import (
    CapFloor,
    FixedLeg,
    FloatingLeg,
    InterestRateSwap,
    Schedule,
    ZeroCouponBondOption,
)
from openxva.risk import ExposureProfile, netting_set_mtm_paths
from openxva.simulation import build_simulation_grid


@pytest.fixture
def book():
    model = G2ppModel(0.1, 0.3, 0, 0, 0.01, 0.008, -0.3, 0, 0)
    curve = PillarCurve([0.5, 1.5, 3.0], [0.02, 0.03, 0.031], "zero_rate")
    schedule = Schedule([0.5], [1.0], [1.0], [0.5])
    cap = CapFloor(schedule, 1000.0, 0.03, "cap", 1)
    put = ZeroCouponBondOption(0.75, 3.0, 1000.0, 0.95, "put", 1)
    return model, curve, cap, put


def test_scenario_prices_and_history(book):
    model, curve, cap, put = book
    grid = build_simulation_grid([0.0, 0.25, 0.75, 1.0], [cap.fixing_times])
    paths = simulate(model, grid.times, 8, jax.random.key(5))

    def prices(p):
        return cap_floor_mtm_paths(cap, model, curve, p, grid, grid.fixing_indices[0])

    values = prices(paths)
    assert values.shape == (8, 4)
    np.testing.assert_allclose(jax.jit(prices)(paths), values, atol=1e-12)
    assert jnp.all(values[:, 0] > 0)
    # Change the reset state only. Prices before reset must be invariant.
    changed = paths._replace(factors=paths.factors.at[:, 2, 0].add(0.05))
    moved = prices(changed)
    np.testing.assert_array_equal(values[:, :2], moved[:, :2])
    assert jnp.all(moved[:, 2] > values[:, 2])
    np.testing.assert_array_equal(moved[:, 3], 0.0)
    for state, price in zip(paths.factors, values[:, 2], strict=True):
        reset = ScenarioDiscountCurve(model, curve, 0.5, state[2]).discount(1.0)
        discount = ScenarioDiscountCurve(model, curve, 0.75, state[3]).discount(1.0)
        expected = 1000 * discount * max(1 / reset - 1.015, 0)
        np.testing.assert_allclose(price, expected, atol=1e-12)

    puts = zero_coupon_bond_option_mtm_paths(put, model, curve, paths, grid)
    assert puts.shape == (8, 4)
    np.testing.assert_array_equal(puts[:, 2:], 0.0)

    def price_state(state):
        return zero_coupon_bond_option_present_value(put, model, curve, 0.25, state)

    np.testing.assert_allclose(
        puts[:, 1], jax.jit(jax.vmap(price_state))(paths.factors[:, 1]), atol=1e-12
    )


def test_mixed_portfolio_netting_and_cva_events(book):
    model, curve, cap, put = book
    floor = replace(cap, kind="floor")
    paired = NettingSet(
        tuple(t for opt in (cap, floor, put) for t in (opt, replace(opt, direction=-1)))
    )
    dates = [0.0, 0.25, 0.5, 0.75, 1.0]
    grid = build_simulation_grid(dates, [cap.fixing_times] * 4)
    key = jax.random.key(15)
    paths = simulate(model, grid.times, 8, key)
    net = netting_set_mtm_paths(paired, model, curve, paths, grid)
    np.testing.assert_array_equal(net, 0.0)
    profile = ExposureProfile.simulate(paired, model, curve, dates, n_paths=8, key=key)
    np.testing.assert_array_equal(profile.expected_exposure, 0.0)
    np.testing.assert_array_equal(profile.expected_negative_exposure, 0.0)

    # A spot swap with a different reset schedule tests fixing-map offsets across sets.
    schedule = Schedule([0.0, 0.25], [0.25, 0.5], [0.25, 0.5], [0.25, 0.25])
    swap = InterestRateSwap(
        FixedLeg(schedule, 1000.0, 0.02, -1),
        FloatingLeg(schedule, schedule.accrual_starts, 1000.0, 0.0, 1),
    )
    groups = (paired, NettingSet((swap, cap)), NettingSet((put,)))
    party = Counterparty("A", PiecewiseFlatHazardCurve([2.0], [0.03]), 0.4, groups)
    result = unilateral_cva(
        [party], model, curve, [0, 2], n_paths=8, key=key, max_simulation_step=0.25
    )
    np.testing.assert_array_equal(result.interval_times, dates)
    zero, mixed, bond_option = result.contributions["A"]
    np.testing.assert_array_equal(zero, 0.0)
    assert mixed.sum() > 0
    assert bond_option[:-1].sum() > 0
    assert bond_option[-1] == 0
