"""Tests for discount-curve primitives."""

import math

import jax
import jax.numpy as jnp
import pytest

from openxva.market import flat_discount_factor


def test_flat_discount_factor_matches_independent_reference_value() -> None:
    result = flat_discount_factor(0.03, 5.0)

    assert result == pytest.approx(0.8607079764250578, rel=1e-14, abs=1e-15)


def test_flat_discount_factor_supports_negative_rates() -> None:
    result = flat_discount_factor(-0.01, 2.0)

    assert result == pytest.approx(1.0202013400267558, rel=1e-14, abs=1e-15)


def test_flat_discount_factor_matches_analytical_values() -> None:
    rate = 0.03
    maturities = jnp.array([0.0, 1.0, 5.0])

    result = flat_discount_factor(rate, maturities)
    expected = jnp.exp(-rate * maturities)

    assert result.dtype == jnp.float64
    assert jnp.allclose(result, expected, rtol=1e-14, atol=1e-15)
    assert result[0] == pytest.approx(1.0, rel=1e-14, abs=1e-15)


def test_flat_discount_factor_broadcasts_rates_and_maturities() -> None:
    rates = jnp.array([[0.01], [0.03]])
    maturities = jnp.array([1.0, 2.0, 5.0])

    result = flat_discount_factor(rates, maturities)
    expected = jnp.exp(-rates * maturities)

    assert result.shape == (2, 3)
    assert jnp.allclose(result, expected, rtol=1e-14, atol=1e-15)


def test_flat_discount_factor_is_jittable() -> None:
    rate = 0.03
    maturities = jnp.array([0.0, 1.0, 5.0])
    compiled = jax.jit(flat_discount_factor)

    assert jnp.allclose(
        compiled(rate, maturities),
        flat_discount_factor(rate, maturities),
        rtol=1e-14,
        atol=1e-15,
    )


def test_flat_discount_factor_is_vectorisable() -> None:
    rates = jnp.array([0.01, 0.02, 0.03])
    maturity = 2.0

    result = jax.vmap(flat_discount_factor, in_axes=(0, None))(rates, maturity)
    expected = flat_discount_factor(rates, maturity)

    assert jnp.allclose(result, expected, rtol=1e-14, atol=1e-15)


def test_flat_discount_factor_rate_derivative() -> None:
    rate = 0.03
    maturity = 5.0

    derivative = jax.grad(flat_discount_factor, argnums=0)(rate, maturity)
    expected = -maturity * math.exp(-rate * maturity)

    assert derivative == pytest.approx(expected, rel=1e-14, abs=1e-15)


def test_flat_discount_factor_maturity_derivative() -> None:
    rate = 0.03
    maturity = 5.0

    derivative = jax.grad(flat_discount_factor, argnums=1)(rate, maturity)
    expected = -rate * math.exp(-rate * maturity)

    assert derivative == pytest.approx(expected, rel=1e-14, abs=1e-15)


def test_flat_discount_factor_satisfies_semigroup_identity() -> None:
    rate = 0.03
    first_maturity = 1.5
    second_maturity = 3.5

    combined = flat_discount_factor(rate, first_maturity + second_maturity)
    product = flat_discount_factor(rate, first_maturity) * flat_discount_factor(
        rate, second_maturity
    )

    assert combined == pytest.approx(product, rel=1e-14, abs=1e-15)


def test_flat_discount_factor_decreases_with_maturity_for_positive_rate() -> None:
    discount_factors = flat_discount_factor(0.03, jnp.array([0.0, 1.0, 5.0]))

    assert bool(jnp.all(jnp.diff(discount_factors) < 0.0))
