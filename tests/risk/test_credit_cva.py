from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openxva.credit import Counterparty, PiecewiseFlatHazardCurve
from openxva.cva import unilateral_cva
from openxva.market import PillarCurve
from openxva.models import G2ppModel, g2pp_path_discounts, simulate
from openxva.portfolio import NettingSet
from openxva.products import FixedCouponBond, FixedLeg, Schedule, ZeroCouponBond
from openxva.risk import ExposureProfile
from openxva.simulation import SimulationResult


def test_epe():
    t = jnp.array([0.0, 0.1, 0.7, 2.0])
    for ee, ref in ((3 + 4 * t, 3 + 2 * t), (jnp.ones_like(t) * 4, 4), (0 * t, 0)):
        profile = ExposureProfile.from_mtm_paths(t, ee[None, :])
        np.testing.assert_allclose(jax.jit(lambda p: p.running_epe())(profile), ref)
    np.testing.assert_equal(
        np.asarray(ExposureProfile.from_mtm_paths([0], [[2]]).running_epe()), [2]
    )


@pytest.mark.parametrize("times", [[1.0], [0, 0], [0, -1], [0, np.nan], [0, np.inf]])
def test_epe_invalid(times):
    with pytest.raises(ValueError):
        ExposureProfile.from_mtm_paths(times, np.ones((1, len(times)))).running_epe()


def test_credit_curve():
    t = jnp.array([1.0, 2.0, 5.0])
    s = jnp.array([0.98, 0.98, 0.84])
    curve = PiecewiseFlatHazardCurve.from_survival_probabilities(t, s)
    np.testing.assert_allclose(curve.survival_probability(t), s)
    np.testing.assert_allclose(curve.survival_probability(8.0), s[-1] ** 2 / s[1])
    assert curve.default_probability(1.0, 2.0) == 0
    np.testing.assert_allclose(
        curve.default_probability(0.0, 5.0),
        curve.default_probability(0.0, 2.0) + curve.default_probability(2.0, 5.0),
    )
    flat = PiecewiseFlatHazardCurve([1], [0.03])
    gradient = jax.grad(lambda c: c.survival_probability(2.0))(flat)
    np.testing.assert_allclose(gradient.hazard_rates, [-2 * np.exp(-0.06)])
    a = 2.0
    b = np.nextafter(a, np.inf)
    np.testing.assert_allclose(
        flat.default_probability(a, b),
        np.exp(-0.03 * a) * -np.expm1(-0.03 * (b - a)),
        rtol=2e-15,
        atol=0,
    )

    def pd(quotes):
        return PiecewiseFlatHazardCurve.from_survival_probabilities(
            t, quotes
        ).default_probability(0.5, 3.0)

    quotes = jnp.array([0.98, 0.95, 0.84])
    bumps = jnp.eye(3) * 1e-6
    np.testing.assert_allclose(
        jax.grad(pd)(quotes),
        [(pd(quotes + b) - pd(quotes - b)) / 2e-6 for b in bumps],
        rtol=1e-7,
    )


@pytest.mark.parametrize(
    "t,h",
    [([], []), ([0], [0.1]), ([2, 1], [0.1, 0.2]), ([1], [-0.1]), ([1], [np.inf])],
)
def test_invalid_hazards(t, h):
    with pytest.raises(ValueError):
        PiecewiseFlatHazardCurve(t, h)


@pytest.mark.parametrize("s", [[1.1, 0.9], [0.8, 0.9], [0.9, 0], [np.nan, 0.5]])
def test_invalid_survivals(s):
    with pytest.raises(ValueError):
        PiecewiseFlatHazardCurve.from_survival_probabilities([1, 2], s)


def setup_inputs(vol=0.0):
    model = G2ppModel(0.1, 0.3, 0.0, 0.0, vol, vol * 0.8, -0.4, 0.0, 0.0)
    curve = PillarCurve([0.5, 1.0], [0.02, 0.03], "zero_rate")
    bond = ZeroCouponBond(100.0, 1.0)
    party = Counterparty(
        "A", PiecewiseFlatHazardCurve([0.5], [0.04]), 0.4, (NettingSet((bond,)),)
    )
    return model, curve, party


def test_independent_parties_and_netting():
    model, curve, a = setup_inputs()
    negative = FixedCouponBond(
        FixedLeg(Schedule([0.0], [1.0], [1.0], [1.0]), 100.0, 0.0, -1), -100.0
    )
    bond = a.netting_sets[0].trades[0]
    a = replace(
        a,
        netting_sets=(
            NettingSet((bond, negative)),
            NettingSet((bond,)),
            NettingSet((negative,)),
        ),
    )
    b = Counterparty(
        "B", PiecewiseFlatHazardCurve([1.0], [0.09]), 0.25, (NettingSet((bond,)),)
    )

    def price(other):
        return unilateral_cva(
            [a, other],
            model,
            curve,
            [0, 1],
            n_paths=2,
            key=jax.random.key(5),
            max_simulation_step=0.25,
        )

    result = price(b)
    for p in (a, b):
        expected = (
            100
            * curve.discount(1.0)
            * (1 - p.recovery_rate)
            * p.credit_curve.default_probability(0.0, 1.0)
        )
        np.testing.assert_allclose(result.totals[p.identifier], expected, rtol=2e-14)
    np.testing.assert_allclose(result.contributions["A"][[0, 2], :], 0.0, atol=1e-14)
    for other in (
        replace(b, recovery_rate=1.0),
        replace(b, credit_curve=PiecewiseFlatHazardCurve([1.0], [0.0])),
    ):
        changed = price(other)
        np.testing.assert_array_equal(changed.totals["A"], result.totals["A"])
        assert changed.totals["B"] == 0.0


def test_stochastic_discount_and_cva():
    model, curve, party = setup_inputs(0.015)
    n = 2048
    key = jax.random.key(19)
    # Midpoint dates for two intervals, included in the factor simulation.
    times = jnp.linspace(0.0, 1.0, 17)
    paths = simulate(model, times, n, key)
    fine = g2pp_path_discounts(model, curve, paths)
    coarse = g2pp_path_discounts(
        model, curve, SimulationResult(times[::2], paths.factors[:, ::2])
    )
    np.testing.assert_array_equal(fine[:, 0], 1.0)
    disc = fine[:, -1]
    bias = jnp.mean(jnp.abs(disc - coarse[:, -1]))
    assert bias < 1e-3
    assert abs(disc.mean() - curve.discount(1.0)) < 6 * disc.std() / np.sqrt(n) + bias
    from openxva.models import g2pp_discount_factor

    def discounted_bond(index):
        prices = jax.vmap(
            lambda state: g2pp_discount_factor(model, curve, times[index], 1.0, state)
        )(paths.factors[:, index])
        return fine[:, index] * prices

    pd = party.credit_curve.default_probability(
        jnp.array([0.0, 0.5]), jnp.array([0.5, 1.0])
    )
    losses = 60 * (pd[0] * discounted_bond(4) + pd[1] * discounted_bond(12))
    cva = unilateral_cva(
        [party],
        model,
        curve,
        [0.0, 1.0],
        n_paths=n,
        key=key,
        max_simulation_step=1 / 16,
    ).totals["A"]
    np.testing.assert_allclose(cva, losses.mean(), rtol=1e-13)
    expected = 60 * curve.discount(1.0) * pd.sum()
    assert abs(cva - expected) < 6 * losses.std() / np.sqrt(n) + 60 * pd.sum() * bias
