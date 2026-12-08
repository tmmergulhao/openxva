from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openxva.market import PillarCurve, ScenarioDiscountCurve
from openxva.models import G2ppModel, simulate
from openxva.pricing import (
    bond_mtm_paths,
    bond_present_value,
    simulated_fixings,
    swap_mtm_paths,
    swap_present_value,
)
from openxva.products import (
    FixedLeg,
    FloatingLeg,
    InterestRateSwap,
    Schedule,
    ZeroCouponBond,
)
from openxva.simulation import SimulationGrid, build_simulation_grid
from openxva.simulation.results import SimulationResult


@pytest.fixture
def model() -> G2ppModel:
    return G2ppModel(0.10, 0.30, 0.0, 0.0, 0.01, 0.015, -0.5, 0.0, 0.0)


@pytest.fixture
def curve() -> PillarCurve:
    return PillarCurve(
        jnp.array([0.5, 1.0, 1.5, 2.0, 3.0]),
        jnp.exp(
            -jnp.array([0.018, 0.020, 0.022, 0.023, 0.024])
            * jnp.array([0.5, 1.0, 1.5, 2.0, 3.0])
        ),
    )


@pytest.fixture
def swap(curve: PillarCurve) -> InterestRateSwap:
    starts = jnp.array([0.0, 0.5, 1.0])
    ends = jnp.array([0.5, 1.0, 1.5])
    fractions = ends - starts
    schedule = Schedule(starts, ends, ends, fractions)
    annuity = jnp.sum(fractions * curve.discount(ends))
    par_rate = (1.0 - curve.discount(ends[-1])) / annuity
    return InterestRateSwap(
        FixedLeg(schedule, 1_000_000.0, par_rate, -1),
        FloatingLeg(schedule, starts, 1_000_000.0, 0.0, 1),
    )


def test_grid_is_ordered_union_with_portfolio_mappings() -> None:
    grid = build_simulation_grid(
        [0.25, 1.0],
        ([0.0, 0.5, 1.0, 1.5], [0.25, 0.75]),
        extra_times=[0.1, 0.3, 1.2],
    )
    np.testing.assert_allclose(grid.times, [0.0, 0.1, 0.25, 0.3, 0.5, 0.75, 1.0, 1.2])
    np.testing.assert_array_equal(grid.valuation_indices, [2, 6])
    np.testing.assert_array_equal(grid.fixing_indices[0], [0, 4, 6, -1])
    np.testing.assert_array_equal(grid.fixing_indices[1], [2, 5])


def test_grid_uses_explicit_tolerance_and_rejects_bad_inputs() -> None:
    grid = build_simulation_grid([0.3], ([0.30000000000000004],), tolerance=1e-12)
    assert len(grid.times) == 2
    assert int(grid.valuation_indices[0]) == int(grid.fixing_indices[0][0])
    with pytest.raises(ValueError, match="strictly increasing"):
        build_simulation_grid([0.5, 0.25], ())
    with pytest.raises(ValueError, match="finite nonnegative"):
        build_simulation_grid([-0.1], ())
    with pytest.raises(ValueError, match="tolerance"):
        build_simulation_grid([0.0], (), tolerance=-1.0)


def _workflow(
    model: G2ppModel,
    curve: PillarCurve,
    swap: InterestRateSwap,
    *,
    n_paths: int = 16,
) -> tuple[SimulationGrid, SimulationResult]:
    valuation_times = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    grid = build_simulation_grid(
        valuation_times,
        (swap.floating_leg.fixing_times,),
        extra_times=jnp.linspace(0.0, 1.5, 16),
    )
    return grid, simulate(model, grid.times, n_paths, jax.random.key(7))


def test_scenario_curve_and_initial_mtm_recover_initial_pricing(
    model: G2ppModel, curve: PillarCurve, swap: InterestRateSwap
) -> None:
    grid, result = _workflow(model, curve, swap)
    scenario_curve = ScenarioDiscountCurve(model, curve, 0.0, result.factors[0, 0])
    maturities = jnp.array([0.5, 1.0, 2.0])
    np.testing.assert_allclose(
        scenario_curve.discount(maturities), curve.discount(maturities), rtol=2e-14
    )

    fixings = simulated_fixings(
        model, curve, swap.floating_leg, result, grid, grid.fixing_indices[0]
    )
    assert fixings.rates.shape == (16, 3)
    assert fixings.available.shape == (16, 3)
    mtm = swap_mtm_paths(swap, model, curve, result, grid, grid.fixing_indices[0])
    expected = swap_present_value(
        swap,
        0.0,
        curve,
        type(fixings)(fixings.rates[0], fixings.available[0]),
    )
    np.testing.assert_allclose(mtm[:, 0], expected, atol=2e-9)
    np.testing.assert_allclose(mtm[:, 0], 0.0, atol=2e-9)
    np.testing.assert_allclose(mtm[:, -1], 0.0, atol=0.0)


def test_fixings_and_values_respect_reset_and_payment_events(
    model: G2ppModel, curve: PillarCurve, swap: InterestRateSwap
) -> None:
    grid, result = _workflow(model, curve, swap)
    fixings = simulated_fixings(
        model, curve, swap.floating_leg, result, grid, grid.fixing_indices[0]
    )
    assert bool(jnp.all(fixings.available))
    assert bool(jnp.all(jnp.isfinite(fixings.rates)))

    mtm = swap_mtm_paths(swap, model, curve, result, grid, grid.fixing_indices[0])
    assert mtm.shape == (16, 7)
    assert bool(jnp.all(jnp.isfinite(mtm)))
    assert bool(jnp.any(jnp.abs(mtm[:, 1] - mtm[:, 2]) > 1e-8))
    np.testing.assert_allclose(mtm[:, -1], 0.0, atol=0.0)


def test_bond_mtm_supports_maturity_beyond_horizon_and_matured_zero(
    model: G2ppModel, curve: PillarCurve
) -> None:
    grid = build_simulation_grid([0.0, 0.5, 1.0], ())
    result = simulate(model, grid.times, 8, jax.random.key(2))
    future_bond = ZeroCouponBond(100.0, 2.0)
    values = bond_mtm_paths(future_bond, model, curve, result, grid)
    assert values.shape == (8, 3)
    np.testing.assert_allclose(values[:, 0], 100.0 * curve.discount(2.0), rtol=2e-14)

    matured = bond_mtm_paths(ZeroCouponBond(100.0, 0.5), model, curve, result, grid)
    np.testing.assert_allclose(matured[:, 1:], 0.0, atol=0.0)


def test_end_to_end_factor_model_and_pillar_gradients_match_bumps(
    model: G2ppModel, curve: PillarCurve, swap: InterestRateSwap
) -> None:
    grid, result = _workflow(model, curve, swap, n_paths=4)

    def objective(
        current_model: G2ppModel,
        current_curve: PillarCurve,
        factors: jax.Array,
    ) -> jax.Array:
        current_result = SimulationResult(grid.times, factors)
        return jnp.mean(
            swap_mtm_paths(
                swap,
                current_model,
                current_curve,
                current_result,
                grid,
                grid.fixing_indices[0],
            )[:, 1:]
        )

    factor_gradient = jax.grad(objective, argnums=2)(model, curve, result.factors)
    factor_bump = 1e-6
    plus = result.factors.at[0, 2, 0].add(factor_bump)
    minus = result.factors.at[0, 2, 0].add(-factor_bump)
    factor_difference = (
        objective(model, curve, plus) - objective(model, curve, minus)
    ) / (2 * factor_bump)
    np.testing.assert_allclose(
        factor_gradient[0, 2, 0], factor_difference, rtol=2e-5, atol=2e-5
    )

    model_gradient = jax.grad(objective, argnums=0)(model, curve, result.factors)
    parameter_bump = 1e-6
    model_difference = (
        objective(
            replace(model, sigma1=model.sigma1 + parameter_bump), curve, result.factors
        )
        - objective(
            replace(model, sigma1=model.sigma1 - parameter_bump), curve, result.factors
        )
    ) / (2 * parameter_bump)
    np.testing.assert_allclose(
        model_gradient.sigma1, model_difference, rtol=2e-4, atol=2e-3
    )

    curve_gradient = jax.grad(objective, argnums=1)(model, curve, result.factors)
    quote_bump = 1e-6
    plus_curve = replace(curve, quotes=curve.quotes.at[2].add(quote_bump))
    minus_curve = replace(curve, quotes=curve.quotes.at[2].add(-quote_bump))
    curve_difference = (
        objective(model, plus_curve, result.factors)
        - objective(model, minus_curve, result.factors)
    ) / (2 * quote_bump)
    np.testing.assert_allclose(
        curve_gradient.quotes[2], curve_difference, rtol=2e-4, atol=2e-3
    )


def test_scenario_curve_prices_one_state_with_jit(
    model: G2ppModel, curve: PillarCurve
) -> None:
    price = jax.jit(
        lambda factors: bond_present_value(
            ZeroCouponBond(100.0, 2.0),
            0.5,
            ScenarioDiscountCurve(model, curve, 0.5, factors),
        )
    )(jnp.array([0.01, -0.005]))
    assert bool(jnp.isfinite(price))


def test_netting_boundaries_and_replay(model, curve, swap):
    from openxva.portfolio import NettingSet
    from openxva.risk import ExposureProfile

    reverse = InterestRateSwap(
        replace(swap.fixed_leg, direction=1), replace(swap.floating_leg, direction=-1)
    )

    def profile(*trades):
        return ExposureProfile.simulate(
            NettingSet(trades),
            model,
            curve,
            [0.0, 0.5, 1.5],
            n_paths=8,
            key=jax.random.key(1),
        )

    single = profile(swap)
    np.testing.assert_array_equal(single, profile(swap))
    assert single.expected_exposure[1] + single.expected_negative_exposure[1] > 0
    np.testing.assert_allclose(
        profile(reverse).expected_exposure, single.expected_negative_exposure
    )
    np.testing.assert_allclose(profile(swap, swap)[1:], 2 * np.asarray(single[1:]))
    offsetting = profile(swap, reverse)
    np.testing.assert_allclose(offsetting[1:], 0, atol=1e-9)
    np.testing.assert_allclose(offsetting.running_epe(), 0, atol=1e-9)


def test_shared_simulation(model, curve, swap, monkeypatch):
    from unittest.mock import Mock

    from openxva import risk
    from openxva.portfolio import NettingSet

    schedule = Schedule([0.25], [1.0], [1.0], [0.75])
    second = InterestRateSwap(
        replace(swap.fixed_leg, schedule=schedule),
        replace(
            swap.floating_leg, schedule=schedule, fixing_times=schedule.accrual_starts
        ),
    )
    bond = ZeroCouponBond(100.0, 1.0)
    dates = [0.0, 0.25, 0.5, 1.0, 1.5]
    grid = build_simulation_grid(
        dates, [swap.floating_leg.fixing_times, second.floating_leg.fixing_times]
    )
    key = jax.random.key(7)
    paths = simulate(model, grid.times, 4, key)
    args = model, curve, paths, grid
    net = (
        swap_mtm_paths(swap, *args, grid.fixing_indices[0])
        + bond_mtm_paths(bond, *args)
        + swap_mtm_paths(second, *args, grid.fixing_indices[1])
    )
    spy = Mock(wraps=simulate)
    monkeypatch.setattr(risk, "simulate_factors", spy)
    profile = risk.ExposureProfile.simulate(
        NettingSet((swap, bond, second)), model, curve, dates, n_paths=4, key=key
    )
    spy.assert_called_once()
    np.testing.assert_array_equal(profile.valuation_times, dates)
    np.testing.assert_allclose(
        profile.expected_exposure, np.maximum(net, 0).mean(axis=0)
    )
    np.testing.assert_allclose(
        profile.expected_negative_exposure, np.maximum(-net, 0).mean(axis=0)
    )
    assert profile.expected_exposure[-1] == profile.expected_negative_exposure[-1] == 0


def test_deterministic_bond_exposure(model, curve):
    from openxva.portfolio import NettingSet
    from openxva.risk import ExposureProfile

    dates = jnp.array([0.0, 0.5, 1.0, 1.5])
    profile = ExposureProfile.simulate(
        NettingSet((ZeroCouponBond(100.0, 1.0),)),
        replace(model, sigma1=0.0, sigma2=0.0),
        curve,
        dates,
        n_paths=3,
        key=jax.random.key(0),
    )
    expected = jnp.where(
        dates < 1.0, 100.0 * curve.discount(1.0) / curve.discount(dates), 0.0
    )
    np.testing.assert_allclose(profile.expected_exposure, expected, rtol=1e-13)
    np.testing.assert_array_equal(profile.expected_negative_exposure, 0.0)
