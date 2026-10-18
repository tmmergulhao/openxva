"""Contract validation and structural-curve pricing checks."""

from dataclasses import FrozenInstanceError

import jax
import jax.numpy as jnp
import pytest

from openxva.pricing.rates import (
    bond_present_value,
    coupon_summary,
    fixed_leg_present_value,
    floating_leg_present_value,
    par_swap_rate,
    swap_present_value,
    validate_required_fixings,
)
from openxva.products import (
    FixedCouponBond,
    FixedLeg,
    Fixings,
    FloatingLeg,
    InterestRateSwap,
    Schedule,
    ZeroCouponBond,
)


class FlatCurve:
    def __init__(self, rate: float | jax.Array):
        self.rate = rate

    def discount(self, maturity: jax.Array) -> jax.Array:
        return jnp.exp(-self.rate * maturity)


class StrictCurve(FlatCurve):
    def __init__(self, rate: float, time: float):
        super().__init__(rate)
        self.time = time

    def discount(self, maturity: jax.Array) -> jax.Array:
        if bool(jnp.any(maturity < self.time)):
            raise ValueError("past maturity queried")
        return super().discount(maturity)


def schedule() -> Schedule:
    return Schedule([0.0, 0.5, 1.0], [0.5, 1.0, 1.5], [0.5, 1.0, 1.5], [0.5] * 3)


def legs(rate: float = 0.03) -> tuple[FixedLeg, FloatingLeg]:
    dates = schedule()
    return (
        FixedLeg(dates, 1000.0, rate, -1),
        FloatingLeg(dates, dates.accrual_starts, 1000.0, 0.002, 1),
    )


def empty_fixings() -> Fixings:
    return Fixings(jnp.zeros(3), jnp.zeros(3, dtype=bool))


@pytest.mark.parametrize(
    "args",
    [
        ([0.0], [0.5, 1.0], [0.5], [0.5]),
        ([], [], [], []),
        ([0.5], [0.5], [0.5], [0.5]),
        ([0.0], [0.5], [0.6], [0.5]),
        ([0.0], [0.5], [0.5], [0.0]),
        ([0.0, 0.25], [0.5, 0.75], [0.5, 0.75], [0.5, 0.5]),
    ],
)
def test_rejects_invalid_schedule(args: tuple[list[float], ...]) -> None:
    with pytest.raises(ValueError):
        Schedule(*args)


def test_rejects_invalid_products_and_fixings() -> None:
    dates = schedule()
    with pytest.raises(ValueError, match="positive"):
        FixedLeg(dates, 0.0, 0.02, 1)
    with pytest.raises(ValueError, match="direction"):
        FixedLeg(dates, 100.0, 0.02, 0)
    with pytest.raises(ValueError, match="fixing times"):
        FloatingLeg(dates, [0.1, 0.5, 1.0], 100.0, 0.0, 1)
    with pytest.raises(ValueError, match="opposite"):
        InterestRateSwap(
            FixedLeg(dates, 100.0, 0.02, 1),
            FloatingLeg(dates, dates.accrual_starts, 100.0, 0.0, 1),
        )
    with pytest.raises(ValueError, match="coupon-aligned"):
        Fixings([0.01, 0.02], [True])
    with pytest.raises(ValueError, match="finite"):
        Fixings([jnp.nan], [False])
    with pytest.raises(ValueError, match="nonnegative"):
        ZeroCouponBond(100.0, -1.0)


def test_immutable_pytree_roundtrip() -> None:
    fixed, floating = legs()
    swap = InterestRateSwap(fixed, floating)
    leaves, structure = jax.tree_util.tree_flatten(swap)
    assert leaves
    assert isinstance(jax.tree_util.tree_unflatten(structure, leaves), InterestRateSwap)
    with pytest.raises(FrozenInstanceError):
        fixed.fixed_rate = 0.1


def test_fixed_leg_independent_sum_and_sign() -> None:
    fixed, _ = legs()
    curve = FlatCurve(0.02)
    expected = sum(
        -1000 * 0.03 * 0.5 * float(jnp.exp(-0.02 * t)) for t in (0.5, 1.0, 1.5)
    )
    assert fixed_leg_present_value(fixed, 0.0, curve) == pytest.approx(expected)
    receive = FixedLeg(fixed.schedule, fixed.notional, fixed.fixed_rate, 1)
    assert fixed_leg_present_value(receive, 0.0, curve) == pytest.approx(-expected)


def test_floating_telescopes_without_spread_at_initial_time() -> None:
    _, floating = legs()
    floating = FloatingLeg(floating.schedule, floating.fixing_times, 1000.0, 0.0, 1)
    curve = FlatCurve(0.02)
    expected = 1000 * (1 - float(jnp.exp(-0.02 * 1.5)))
    first_forward = float((1 / jnp.exp(-0.02 * 0.5) - 1) / 0.5)
    first_fixing = Fixings([first_forward, 0, 0], [True, False, False])
    assert floating_leg_present_value(
        floating, 0.0, curve, first_fixing
    ) == pytest.approx(expected, rel=1e-12)


def test_floating_spread_added_once() -> None:
    _, floating = legs()
    curve = FlatCurve(0.02)
    fixing = Fixings([0.04, 0, 0], [True, False, False])
    without = FloatingLeg(floating.schedule, floating.fixing_times, 1000.0, 0.0, 1)
    difference = floating_leg_present_value(
        floating, 0.25, curve, fixing
    ) - floating_leg_present_value(without, 0.25, curve, fixing)
    annuity = sum(0.5 * float(jnp.exp(-0.02 * t)) for t in (0.5, 1.0, 1.5))
    assert difference == pytest.approx(1000 * 0.002 * annuity)


def test_par_swap_zero_and_sign_reversal() -> None:
    fixed, floating = legs()
    swap = InterestRateSwap(fixed, floating)
    curve = FlatCurve(0.02)
    first_forward = float((1 / jnp.exp(-0.02 * 0.5) - 1) / 0.5)
    fixings = Fixings([first_forward, 0, 0], [True, False, False])
    rate = par_swap_rate(swap, 0.0, curve, fixings)
    par_swap = InterestRateSwap(FixedLeg(fixed.schedule, 1000.0, rate, -1), floating)
    assert swap_present_value(par_swap, 0.0, curve, fixings) == pytest.approx(
        0.0, abs=1e-12
    )
    reversed_swap = InterestRateSwap(
        FixedLeg(fixed.schedule, 1000.0, rate, 1),
        FloatingLeg(floating.schedule, floating.fixing_times, 1000.0, 0.002, -1),
    )
    assert swap_present_value(reversed_swap, 0.0, curve, fixings) == pytest.approx(
        -swap_present_value(par_swap, 0.0, curve, fixings), abs=1e-12
    )
    with pytest.raises(ValueError, match="nonzero remaining"):
        par_swap_rate(swap, 1.5, curve, empty_fixings())


def test_swap_allows_distinct_leg_schedules() -> None:
    fixed, _ = legs()
    annual = Schedule([0.0, 1.0], [1.0, 1.5], [1.0, 1.5], [1.0, 0.5])
    floating = FloatingLeg(annual, annual.accrual_starts, 1000.0, 0.0, 1)
    swap = InterestRateSwap(fixed, floating)
    fixings = Fixings([0.025, 0.0], [True, False])
    curve = FlatCurve(0.02)
    rate = par_swap_rate(swap, 0.0, curve, fixings)
    par = InterestRateSwap(FixedLeg(fixed.schedule, 1000.0, rate, -1), floating)
    assert swap_present_value(par, 0.0, curve, fixings) == pytest.approx(0.0, abs=1e-12)


def test_historical_fixing_and_event_boundaries() -> None:
    _, floating = legs()
    curve = FlatCurve(0.02)
    known = Fixings([0.04, 0.01, 0.01], [True, False, False])
    before = floating_leg_present_value(floating, 0.0, curve, known)
    alternate = Fixings([0.04, 0.8, 0.9], [True, True, True])
    assert floating_leg_present_value(floating, 0.0, curve, alternate) == pytest.approx(
        before
    )
    at_reset = floating_leg_present_value(floating, 0.0, curve, known)
    assert at_reset > floating_leg_present_value(
        floating, 0.0, curve, Fixings([0.02, 0, 0], [True, False, False])
    )
    assert floating_leg_present_value(
        floating, 0.5, curve, Fixings([0.04, 0.03, 0], [True, True, False])
    ) == pytest.approx(
        floating_leg_present_value(
            floating, 0.5, curve, Fixings([0.9, 0.03, 0], [True, True, False])
        )
    )
    with pytest.raises(ValueError, match="missing required fixing"):
        floating_leg_present_value(floating, 0.0, curve, empty_fixings())
    with pytest.raises(ValueError, match="missing required fixing"):
        floating_leg_present_value(floating, 0.5, curve, known)
    assert (
        floating_leg_present_value(
            floating, 1.5, StrictCurve(0.02, 1.5), empty_fixings()
        )
        == 0
    )
    with pytest.raises(ValueError, match="nonnegative"):
        floating_leg_present_value(floating, -0.01, curve, known)


def test_validate_fixings_before_jit_and_missing_values_are_not_silent() -> None:
    _, floating = legs()
    curve = FlatCurve(0.02)
    valid = Fixings([0.04, 0.0, 0.0], [True, False, False])
    validate_required_fixings(floating, 0.25, valid)
    kernel = jax.jit(
        lambda dates, values: floating_leg_present_value(floating, dates, curve, values)
    )
    assert jnp.isfinite(kernel(0.25, valid))
    missing = Fixings([0.0, 0.0, 0.0], [False, False, False])
    with pytest.raises(ValueError, match="missing required fixing"):
        validate_required_fixings(floating, 0.25, missing)
    assert jnp.isnan(kernel(0.25, missing))


def test_no_past_curve_queries_and_bond_boundaries() -> None:
    fixed, floating = legs()
    known = Fixings([0.03, 0.04, 0.0], [True, True, False])
    curve = StrictCurve(0.02, 0.75)
    assert jnp.isfinite(fixed_leg_present_value(fixed, 0.75, curve))
    assert jnp.isfinite(floating_leg_present_value(floating, 0.75, curve, known))
    zero = ZeroCouponBond(1000.0, 1.0)
    bond = FixedCouponBond(fixed, -1000.0)
    assert bond_present_value(zero, 0.0, FlatCurve(0.02)) == pytest.approx(
        1000 * jnp.exp(-0.02)
    )
    assert bond_present_value(zero, 1.0, StrictCurve(0.02, 1.0)) == 0
    assert bond_present_value(bond, 1.5, StrictCurve(0.02, 1.5)) == 0
    assert bond_present_value(bond, 0.75, curve) == pytest.approx(
        sum(-15 * float(jnp.exp(-0.02 * t)) for t in (1.0, 1.5))
        - 1000 * float(jnp.exp(-0.03))
    )


def test_batched_jit_vmap_and_gradients() -> None:
    fixed, floating = legs()
    curve = FlatCurve(0.02)
    rates = jnp.array([[0.03, 0, 0], [0.04, 0, 0]])
    available = jnp.array([[True, False, False], [True, False, False]])
    batched = Fixings(rates, available)
    values = floating_leg_present_value(floating, 0.25, curve, batched)
    assert values.shape == (2,)
    mapped = jax.vmap(
        lambda r, a: floating_leg_present_value(floating, 0.25, curve, Fixings(r, a))
    )(rates, available)
    assert jnp.allclose(values, mapped)
    assert jnp.allclose(
        jax.jit(floating_leg_present_value, static_argnames="discount_curve")(
            floating, 0.25, curve, batched
        ),
        values,
    )
    assert jnp.isfinite(
        jax.grad(
            lambda r: fixed_leg_present_value(
                FixedLeg(fixed.schedule, 1000.0, r, -1), 0.0, curve
            )
        )(0.03)
    )
    assert jax.grad(
        lambda r: floating_leg_present_value(
            floating,
            0.25,
            curve,
            Fixings(jnp.array([r, 0, 0]), jnp.array([True, False, False])),
        )
    )(0.03) == pytest.approx(500 * jnp.exp(-0.02 * 0.5))
    swap = InterestRateSwap(fixed, floating)
    assert jnp.allclose(
        jax.jit(swap_present_value, static_argnames="discount_curve")(
            swap, 0.25, curve, batched
        ),
        fixed_leg_present_value(fixed, 0.25, curve) + values,
    )
    bond = FixedCouponBond(fixed, 1000.0)
    assert jax.jit(bond_present_value, static_argnames="discount_curve")(
        bond, 0.25, curve
    ) == pytest.approx(bond_present_value(bond, 0.25, curve))
    assert jax.grad(lambda r: bond_present_value(bond, 0.25, FlatCurve(r)))(
        0.02
    ) == pytest.approx(
        sum(15 * t * float(jnp.exp(-0.02 * t)) for t in (0.5, 1.0, 1.5))
        - 1500 * float(jnp.exp(-0.03))
    )


def test_summaries_show_contract_and_valuation_state() -> None:
    fixed, floating = legs()
    swap = InterestRateSwap(fixed, floating)
    assert "coupon=-15" in str(fixed)
    assert "fixing=0.5" in str(floating)
    assert "InterestRateSwap" in str(swap)
    summary = coupon_summary(
        swap, 0.25, Fixings([0.04, 0, 0], [True, False, False]), FlatCurve(0.02)
    )
    assert "known fixing=0.04" in summary
    assert "projected coupon=" in summary
    assert "status=remaining" in summary
    assert "status=paid" in coupon_summary(fixed, 0.5)
    paid = coupon_summary(floating, 0.5, Fixings([0.04, 0.03, 0], [True, True, False]))
    assert "status=paid, fixing=0, known fixing=0.04, coupon=21" in paid
    selected = coupon_summary(
        floating,
        0.25,
        Fixings(
            [[0.03, 0, 0], [0.05, 0, 0]], [[True, False, False], [True, False, False]]
        ),
        scenario=1,
    )
    assert "known fixing=0.05" in selected
    swap_selected = coupon_summary(
        swap,
        0.25,
        Fixings(
            [[0.03, 0, 0], [0.05, 0, 0]], [[True, False, False], [True, False, False]]
        ),
        scenario=1,
    )
    assert "FixedLeg at t=0.25, scenario=1" in swap_selected
