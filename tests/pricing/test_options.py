"""Independent benchmarks for conditional single-curve G2++ option values."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from openxva.market import PillarCurve, ScenarioDiscountCurve
from openxva.models import G2ppModel
from openxva.pricing import (
    cap_floor_present_value,
    swap_present_value,
    validate_required_fixings,
    zero_coupon_bond_option_present_value,
)
from openxva.products import (
    CapFloor,
    FixedLeg,
    Fixings,
    FloatingLeg,
    InterestRateSwap,
    Schedule,
    ZeroCouponBondOption,
)


@pytest.fixture
def market():
    model = G2ppModel(0.08, 0.4, 0.01, -0.005, 0.012, 0.017, -0.45, 0.003, 0.001)
    curve = PillarCurve([0.5, 1.5, 4.0], [0.024, 0.031, 0.035], "zero_rate")
    return model, curve, jnp.array([0.008, -0.003])


def test_contracts():
    option = ZeroCouponBondOption(1.0, 3.0, 100.0, 0.9, "call", 1)
    for invalid in (
        {"expiry": -1},
        {"bond_maturity": 1},
        {"strike": 0},
        {"kind": "cap"},
    ):
        with pytest.raises(ValueError):
            replace(option, **invalid)
    cap = CapFloor(Schedule([0], [1], [1], [1]), 100, -0.01, "cap", -1)
    for invalid in (
        {"kind": "put"},
        {"notional": 0},
        {"direction": 0},
        {"strike": np.nan},
    ):
        with pytest.raises(ValueError):
            replace(cap, **invalid)


def test_bond_options_against_integrated_variance_and_gaussian_quadrature(market):
    model, curve, state = market
    t, expiry, maturity = 0.3, 1.4, 3.8
    scenario = ScenarioDiscountCurve(model, curve, t, state)
    p, q = map(float, scenario.discount(jnp.array([expiry, maturity])))
    forward = q / p

    # Integrate squared forward-bond diffusion directly over calendar time.
    def variance_rate(u):
        def load(a, sigma):
            return sigma * (np.exp(-a * (expiry - u)) - np.exp(-a * (maturity - u))) / a

        x, y = load(0.08, 0.012), load(0.4, 0.017)
        return x * x + y * y - 2 * 0.45 * x * y

    variance = quad(variance_rate, t, expiry)[0]
    sd = np.sqrt(variance)
    for strike in (0.88, forward, 0.96):
        boundary = (np.log(strike / forward) + 0.5 * variance) / sd
        values = []
        for kind, sign in (("call", 1), ("put", -1)):
            option = ZeroCouponBondOption(expiry, maturity, 1.0, strike, kind, 1)

            def integrand(z, sign=sign, strike=strike):
                bond = forward * np.exp(sd * z - 0.5 * variance)
                return (
                    max(sign * (bond - strike), 0)
                    * np.exp(-0.5 * z * z)
                    / np.sqrt(2 * np.pi)
                )

            expected = p * quad(integrand, -12, 12, points=[boundary], epsabs=1e-14)[0]
            value = zero_coupon_bond_option_present_value(
                option, model, curve, t, state
            )
            np.testing.assert_allclose(value, expected, rtol=1e-11, atol=2e-15)
            values.append(value)
        np.testing.assert_allclose(values[0] - values[1], q - strike * p, atol=1e-15)


@pytest.mark.parametrize(
    "kind,bond_kind,sign", [("cap", "put", 1), ("floor", "call", -1)]
)
def test_coupon_lifecycle(market, kind, bond_kind, sign):
    model, curve, state = market
    schedule = Schedule([1.0], [1.5], [1.5], [0.49])
    option = CapFloor(schedule, 1e6, 0.035, kind, 1)
    c = 1 + 0.49 * 0.035
    bond = ZeroCouponBondOption(1.0, 1.5, 1e6 * c, 1 / c, bond_kind, 1)
    missing = Fixings([0.0], [False])
    known = Fixings([0.035 + sign * 0.01], [True])

    def price(t, fixings):
        return cap_floor_present_value(option, model, curve, t, state, fixings)

    expected = zero_coupon_bond_option_present_value(bond, model, curve, 0.5, state)
    np.testing.assert_allclose(price(0.5, missing), expected, atol=1e-9)
    assert price(0.5, known) == price(0.5, missing)
    assert zero_coupon_bond_option_present_value(bond, model, curve, 1.0, state) == 0
    for t in (1.0, 1.25):
        discount = ScenarioDiscountCurve(model, curve, t, state).discount(1.5)
        np.testing.assert_allclose(price(t, known), 4900 * discount, rtol=1e-13)
        with pytest.raises(ValueError, match="missing required fixing"):
            price(t, missing)
    with pytest.raises(ValueError, match="coupon axis"):
        validate_required_fixings(option, 0.5, Fixings([0, 0], [True, True]))
    assert jnp.isnan(jax.jit(price)(1.0, missing))
    assert price(1.5, missing) == 0


def test_cap_floor_parity_and_local_curve_greeks(market):
    model, curve, state = market
    schedule = Schedule([0.0, 0.5, 1.0], [0.5, 1.0, 1.5], [0.5, 1.0, 1.5], [0.5] * 3)
    cap = CapFloor(schedule, 1e6, 0.032, "cap", 1)
    floor = replace(cap, kind="floor")
    swap = InterestRateSwap(
        FixedLeg(schedule, cap.notional, cap.strike, -1),
        FloatingLeg(schedule, schedule.accrual_starts, cap.notional, 0.0, 1),
    )
    t = 0.25
    fixing = Fixings([0.041, 0, 0], [True, False, False])

    def price(option, c):
        return cap_floor_present_value(option, model, c, t, state, fixing)

    expected = swap_present_value(
        swap, t, ScenarioDiscountCurve(model, curve, t, state), fixing
    )
    np.testing.assert_allclose(
        price(cap, curve) - price(floor, curve), expected, atol=1e-9
    )
    np.testing.assert_allclose(
        jax.jit(price)(cap, curve), price(cap, curve), rtol=1e-12
    )
    bond = ZeroCouponBondOption(1.0, 2.0, 1e6, 0.95, "put", -1)

    def portfolio(quotes):
        bumped = replace(curve, quotes=quotes)
        return price(cap, bumped) + zero_coupon_bond_option_present_value(
            bond, model, bumped, t, state
        )

    bumps = jnp.eye(3) * 1e-6
    finite = [
        (portfolio(curve.quotes + b) - portfolio(curve.quotes - b)) / 2e-6
        for b in bumps
    ]
    np.testing.assert_allclose(
        jax.grad(portfolio)(curve.quotes), finite, rtol=1e-7, atol=1e-4
    )


def test_degenerate_prices_and_gradients(market):
    model, curve, state = market
    model = replace(model, sigma1=0.0, sigma2=0.0)
    scenario = ScenarioDiscountCurve(model, curve, 0.25, state)
    p, q = scenario.discount(jnp.array([1.0, 2.0]))
    bond = ZeroCouponBondOption(1.0, 2.0, 1.0, 0.92, "call", 1)
    value = zero_coupon_bond_option_present_value(bond, model, curve, 0.25, state)
    np.testing.assert_allclose(value, max(q - 0.92 * p, 0), atol=1e-15)
    schedule = Schedule([1.0], [2.0], [2.0], [1.0])
    for strike in (-1.5, -1.0, -0.01, 0.07):
        for kind, sign in (("cap", 1), ("floor", -1)):

            def price(k, kind=kind):
                option = CapFloor(schedule, 1.0, k, kind, 1)
                return cap_floor_present_value(
                    option, model, curve, 0.25, state, Fixings([0.0], [False])
                )

            value, slope = jax.value_and_grad(price)(strike)
            expected = max(sign * (p - (1 + strike) * q), 0)
            np.testing.assert_allclose(value, expected, atol=1e-15)
            np.testing.assert_allclose(
                slope, -sign * q if expected > 0 else 0, atol=1e-15
            )
