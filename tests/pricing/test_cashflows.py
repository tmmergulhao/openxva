"""Tests for deterministic cash-flow pricing primitives."""

import jax
import jax.numpy as jnp
import pytest

from openxva.pricing import present_value


def test_present_value_of_zero_cash_flows_is_zero() -> None:
    result = present_value(jnp.array([0.0, 0.0, 0.0]), jnp.array([0.99, 0.95, 0.90]))

    assert result == pytest.approx(0.0, abs=1e-15)


def test_present_value_of_a_single_cash_flow_matches_reference_value() -> None:
    result = present_value(jnp.array([125.0]), jnp.array([0.96]))

    assert result == pytest.approx(120.0, rel=1e-14, abs=1e-15)


def test_present_value_of_multiple_cash_flows_matches_reference_value() -> None:
    result = present_value(
        jnp.array([100.0, 250.0, 75.0]),
        jnp.array([0.95, 0.90, 0.80]),
    )

    assert result == pytest.approx(380.0, rel=1e-14, abs=1e-15)


def test_negative_cash_flows_reduce_present_value() -> None:
    result = present_value(
        jnp.array([100.0, -250.0, 75.0]),
        jnp.array([0.95, 0.90, 0.80]),
    )

    assert result == pytest.approx(-70.0, rel=1e-14, abs=1e-15)


def test_present_value_is_linear_in_cash_flows() -> None:
    cash_flows = jnp.array([100.0, -40.0, 60.0])
    discount_factors = jnp.array([0.99, 0.94, 0.88])
    scale = -1.5

    result = present_value(cash_flows, discount_factors)
    scaled_result = present_value(scale * cash_flows, discount_factors)

    assert result == pytest.approx(114.2, rel=1e-14, abs=1e-15)
    assert scaled_result == pytest.approx(-171.3, rel=1e-14, abs=1e-15)
    assert scaled_result == pytest.approx(scale * result, rel=1e-14, abs=1e-15)


def test_present_value_supports_batched_cash_flows_with_shared_discount_factors() -> (
    None
):
    cash_flows = jnp.array([[100.0, 200.0, -50.0], [80.0, -120.0, 40.0]])
    discount_factors = jnp.array([0.95, 0.90, 0.80])

    result = present_value(cash_flows, discount_factors)

    assert result.shape == (2,)
    assert jnp.allclose(result, jnp.array([235.0, 0.0]), rtol=1e-14, atol=1e-15)


def test_present_value_supports_batched_discount_factors() -> None:
    cash_flows = jnp.array([[100.0, 200.0, -50.0], [80.0, -120.0, 40.0]])
    discount_factors = jnp.array([[0.95, 0.90, 0.80], [0.98, 0.92, 0.85]])

    result = present_value(cash_flows, discount_factors)

    assert result.shape == (2,)
    assert jnp.allclose(result, jnp.array([235.0, 2.0]), rtol=1e-14, atol=1e-15)


def test_present_value_is_jittable() -> None:
    cash_flows = jnp.array([100.0, -50.0, 25.0])
    discount_factors = jnp.array([0.95, 0.90, 0.80])

    result = jax.jit(present_value)(cash_flows, discount_factors)

    assert result == pytest.approx(70.0, rel=1e-14, abs=1e-15)


def test_present_value_is_vectorisable() -> None:
    cash_flows = jnp.array([[100.0, 200.0, -50.0], [80.0, -120.0, 40.0]])
    discount_factors = jnp.array([0.95, 0.90, 0.80])

    result = jax.vmap(present_value, in_axes=(0, None))(cash_flows, discount_factors)
    expected = present_value(cash_flows, discount_factors)

    assert jnp.allclose(result, expected, rtol=1e-14, atol=1e-15)


def test_present_value_cash_flow_gradient_equals_discount_factors() -> None:
    cash_flows = jnp.array([100.0, -50.0, 25.0])
    discount_factors = jnp.array([0.95, 0.90, 0.80])

    gradient = jax.grad(present_value, argnums=0)(cash_flows, discount_factors)

    assert jnp.allclose(gradient, discount_factors, rtol=1e-14, atol=1e-15)


def test_present_value_discount_factor_gradient_equals_cash_flows() -> None:
    cash_flows = jnp.array([100.0, -50.0, 25.0])
    discount_factors = jnp.array([0.95, 0.90, 0.80])

    gradient = jax.grad(present_value, argnums=1)(cash_flows, discount_factors)

    assert jnp.allclose(gradient, cash_flows, rtol=1e-14, atol=1e-15)
