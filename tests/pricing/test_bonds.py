"""Tests for deterministic bond pricing primitives."""

import jax
import jax.numpy as jnp
import pytest

from openxva.pricing import (
    fixed_coupon_bond_present_value,
    zero_coupon_bond_present_value,
)


def test_zero_coupon_bond_present_value_matches_reference_value() -> None:
    result = zero_coupon_bond_present_value(1_000.0, 0.92)

    assert result == pytest.approx(920.0, rel=1e-14, abs=1e-15)


def test_zero_coupon_bond_present_value_supports_batched_inputs() -> None:
    result = zero_coupon_bond_present_value(
        jnp.array([1_000.0, 2_000.0]), jnp.array([0.92, 0.85])
    )

    assert result.shape == (2,)
    assert jnp.allclose(result, jnp.array([920.0, 1_700.0]), rtol=1e-14, atol=1e-15)


def test_fixed_coupon_bond_present_value_matches_reference_value() -> None:
    result = fixed_coupon_bond_present_value(
        jnp.array([30.0, 30.0, 30.0]),
        1_000.0,
        jnp.array([0.97, 0.94, 0.90]),
    )

    assert result == pytest.approx(984.3, rel=1e-14, abs=1e-15)


def test_fixed_coupon_bond_with_zero_coupons_equals_terminal_redemption() -> None:
    result = fixed_coupon_bond_present_value(
        jnp.array([0.0, 0.0, 0.0]),
        1_000.0,
        jnp.array([0.97, 0.94, 0.90]),
    )

    assert result == pytest.approx(900.0, rel=1e-14, abs=1e-15)


def test_fixed_coupon_bond_supports_shared_batched_discount_factors() -> None:
    coupon_cash_flows = jnp.array([[30.0, 30.0, 30.0], [50.0, 50.0, 50.0]])
    notionals = jnp.array([1_000.0, 2_000.0])
    discount_factors = jnp.array([0.97, 0.94, 0.90])

    result = fixed_coupon_bond_present_value(
        coupon_cash_flows, notionals, discount_factors
    )

    assert result.shape == (2,)
    assert jnp.allclose(result, jnp.array([984.3, 1_940.5]), rtol=1e-14, atol=1e-15)


def test_fixed_coupon_bond_supports_instrument_specific_discount_factors() -> None:
    coupon_cash_flows = jnp.array([[30.0, 30.0, 30.0], [50.0, 50.0, 50.0]])
    notionals = jnp.array([1_000.0, 2_000.0])
    discount_factors = jnp.array([[0.97, 0.94, 0.90], [0.98, 0.95, 0.91]])

    result = fixed_coupon_bond_present_value(
        coupon_cash_flows, notionals, discount_factors
    )

    assert result.shape == (2,)
    assert jnp.allclose(result, jnp.array([984.3, 1_962.0]), rtol=1e-14, atol=1e-15)


def test_zero_coupon_bond_present_value_is_jittable() -> None:
    result = jax.jit(zero_coupon_bond_present_value)(1_000.0, 0.92)

    assert result == pytest.approx(920.0, rel=1e-14, abs=1e-15)


def test_fixed_coupon_bond_present_value_is_jittable() -> None:
    result = jax.jit(fixed_coupon_bond_present_value)(
        jnp.array([30.0, 30.0, 30.0]),
        1_000.0,
        jnp.array([0.97, 0.94, 0.90]),
    )

    assert result == pytest.approx(984.3, rel=1e-14, abs=1e-15)


def test_zero_coupon_bond_present_value_is_vectorisable() -> None:
    notionals = jnp.array([1_000.0, 2_000.0])
    discount_factors = jnp.array([0.92, 0.85])

    result = jax.vmap(zero_coupon_bond_present_value)(notionals, discount_factors)
    expected = zero_coupon_bond_present_value(notionals, discount_factors)

    assert jnp.allclose(result, expected, rtol=1e-14, atol=1e-15)


def test_fixed_coupon_bond_present_value_is_vectorisable() -> None:
    coupon_cash_flows = jnp.array([[30.0, 30.0, 30.0], [50.0, 50.0, 50.0]])
    notionals = jnp.array([1_000.0, 2_000.0])
    discount_factors = jnp.array([0.97, 0.94, 0.90])

    result = jax.vmap(fixed_coupon_bond_present_value, in_axes=(0, 0, None))(
        coupon_cash_flows, notionals, discount_factors
    )
    expected = fixed_coupon_bond_present_value(
        coupon_cash_flows, notionals, discount_factors
    )

    assert jnp.allclose(result, expected, rtol=1e-14, atol=1e-15)


def test_zero_coupon_bond_gradients_match_analytical_sensitivities() -> None:
    notional = 1_000.0
    discount_factor = 0.92

    notional_gradient = jax.grad(zero_coupon_bond_present_value, argnums=0)(
        notional, discount_factor
    )
    discount_factor_gradient = jax.grad(zero_coupon_bond_present_value, argnums=1)(
        notional, discount_factor
    )

    assert notional_gradient == pytest.approx(0.92, rel=1e-14, abs=1e-15)
    assert discount_factor_gradient == pytest.approx(1_000.0, rel=1e-14, abs=1e-15)


def test_fixed_coupon_bond_gradients_match_analytical_sensitivities() -> None:
    coupon_cash_flows = jnp.array([30.0, 30.0, 30.0])
    notional = 1_000.0
    discount_factors = jnp.array([0.97, 0.94, 0.90])

    coupon_gradient = jax.grad(fixed_coupon_bond_present_value, argnums=0)(
        coupon_cash_flows, notional, discount_factors
    )
    notional_gradient = jax.grad(fixed_coupon_bond_present_value, argnums=1)(
        coupon_cash_flows, notional, discount_factors
    )
    discount_factor_gradient = jax.grad(fixed_coupon_bond_present_value, argnums=2)(
        coupon_cash_flows, notional, discount_factors
    )

    assert jnp.allclose(coupon_gradient, discount_factors, rtol=1e-14, atol=1e-15)
    assert notional_gradient == pytest.approx(0.90, rel=1e-14, abs=1e-15)
    assert jnp.allclose(
        discount_factor_gradient,
        jnp.array([30.0, 30.0, 1_030.0]),
        rtol=1e-14,
        atol=1e-15,
    )


def test_fixed_coupon_bond_rejects_mismatched_payment_axis_lengths() -> None:
    with pytest.raises(ValueError, match="same number of payment dates"):
        fixed_coupon_bond_present_value(
            jnp.array([30.0, 30.0]),
            1_000.0,
            jnp.array([0.97, 0.94, 0.90]),
        )


def test_fixed_coupon_bond_requires_at_least_one_coupon_date() -> None:
    with pytest.raises(ValueError, match="at least one coupon date"):
        fixed_coupon_bond_present_value(
            jnp.array([]),
            1_000.0,
            jnp.array([]),
        )
