"""Mathematical and JAX checks for initial discount curves."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openxva.market.discount_curves import CallableCurve, DiscountCurve, PillarCurve


def test_discount_curve_protocol_is_structural() -> None:
    def use_curve(curve: DiscountCurve) -> jax.Array:
        return curve.discount(1.0)

    curves = (
        PillarCurve([1.0], [0.9]),
        CallableCurve(jnp.array(0.1), lambda rate, t: jnp.exp(-rate * t)),
    )
    for curve in curves:
        assert isinstance(curve, DiscountCurve)
        assert use_curve(curve) > 0


def test_pillar_recovery_anchor_interpolation_and_extrapolation() -> None:
    times = jnp.array([1.0, 3.0])
    quotes = jnp.array([0.95, 0.80])
    curve = PillarCurve(times, quotes)

    assert np.asarray(curve.discount(jnp.array([0.0, 1.0, 3.0]))) == pytest.approx(
        [1.0, 0.95, 0.80], rel=1e-14
    )
    assert curve.discount(0.5) == pytest.approx(math.sqrt(0.95), rel=1e-14)
    assert curve.discount(2.0) == pytest.approx(math.sqrt(0.95 * 0.80), rel=1e-14)
    assert curve.discount(5.0) == pytest.approx(0.80**2 / 0.95, rel=1e-14)
    assert curve.discount(0.5).shape == ()
    assert curve.discount(jnp.array([[0.5, 2.0]])).shape == (1, 2)


@pytest.mark.parametrize("rate", [0.03, -0.02])
@pytest.mark.parametrize("quote_type", ["discount_factor", "zero_rate"])
def test_flat_curve_reduction(rate: float, quote_type: str) -> None:
    times = jnp.array([1.0, 2.0, 4.0])
    quotes = (
        jnp.exp(-rate * times)
        if quote_type == "discount_factor"
        else jnp.full_like(times, rate)
    )
    curve = PillarCurve(times, quotes, quote_type)
    maturities = jnp.array([0.0, 0.25, 1.0, 1.7, 4.0, 8.0])

    assert np.asarray(curve.discount(maturities)) == pytest.approx(
        np.exp(-rate * np.asarray(maturities)), rel=1e-14
    )
    assert bool(jnp.all(curve.discount(maturities) > 0))
    if rate < 0:
        assert bool(jnp.all(curve.discount(maturities[1:]) > 1))


@pytest.mark.parametrize(
    ("times", "quotes", "quote_type"),
    [
        ([], [], "discount_factor"),
        ([0.0], [1.0], "discount_factor"),
        ([-1.0], [1.0], "discount_factor"),
        ([1.0, 1.0], [0.9, 0.8], "discount_factor"),
        ([2.0, 1.0], [0.9, 0.8], "discount_factor"),
        ([1.0], [0.9, 0.8], "discount_factor"),
        ([[1.0]], [[0.9]], "discount_factor"),
        ([1.0], [0.0], "discount_factor"),
        ([1.0], [-0.5], "discount_factor"),
        ([1.0], [float("nan")], "zero_rate"),
        ([float("inf")], [0.9], "discount_factor"),
        ([1.0], [0.9], "simple_rate"),
    ],
)
def test_invalid_pillar_inputs(times: list, quotes: list, quote_type: str) -> None:
    with pytest.raises(ValueError):
        PillarCurve(times, quotes, quote_type)


@pytest.mark.parametrize("maturity", [-0.1, float("nan"), float("inf")])
def test_invalid_query_maturity(maturity: float) -> None:
    with pytest.raises(ValueError):
        PillarCurve([1.0], [0.9]).discount(maturity)
    with pytest.raises(ValueError):
        CallableCurve(0.03, lambda r, t: jnp.exp(-r * t)).discount(maturity)


def test_curves_are_immutable_pytrees_and_jittable() -> None:
    curve = PillarCurve(jnp.array([1.0, 2.0]), jnp.array([0.97, 0.93]))
    with pytest.raises(dataclasses.FrozenInstanceError):
        curve.quotes = jnp.array([1.0, 1.0])
    leaves = jax.tree.leaves(curve)
    assert len(leaves) == 2
    assert np.array_equal(leaves[1], curve.quotes)
    leaves, treedef = jax.tree.flatten(curve)
    rebuilt = jax.tree.unflatten(treedef, leaves)
    assert rebuilt.discount(1.5) == pytest.approx(curve.discount(1.5))
    assert jax.jit(lambda c, t: c.discount(t))(curve, 1.5) == pytest.approx(
        curve.discount(1.5)
    )
    assert np.asarray(
        jax.vmap(lambda t: curve.discount(t))(jnp.array([0.5, 1.5]))
    ) == pytest.approx(np.asarray(curve.discount(jnp.array([0.5, 1.5]))))


@pytest.mark.parametrize("quote_type", ["discount_factor", "zero_rate"])
def test_quote_gradients_match_central_bumps(quote_type: str) -> None:
    times = jnp.array([1.0, 2.0, 4.0])
    quotes = (
        jnp.array([0.97, 0.92, 0.84])
        if quote_type == "discount_factor"
        else jnp.array([0.03, 0.04, 0.05])
    )

    def value(q: jax.Array) -> jax.Array:
        return PillarCurve(times, q, quote_type).discount(3.0)

    derivative = np.asarray(jax.jit(jax.grad(value))(quotes))
    for bump in (1e-4, 1e-5, 1e-6):
        bumps = np.eye(3) * bump
        central = np.array(
            [
                (value(quotes + delta) - value(quotes - delta)) / (2 * bump)
                for delta in bumps
            ]
        )
        assert derivative == pytest.approx(central, rel=1e-8, abs=1e-9)


def test_callable_curve_parameters_are_differentiable_pytree_leaves() -> None:
    def discount(parameters: dict[str, jax.Array], maturity: jax.Array) -> jax.Array:
        return jnp.exp(
            -(parameters["rate"] + parameters["slope"] * maturity) * maturity
        )

    curve = CallableCurve({"rate": jnp.array(0.02), "slope": jnp.array(0.01)}, discount)
    maturities = jnp.array([0.0, 1.0, 2.0])
    assert np.asarray(
        jax.jit(lambda c, t: c.discount(t))(curve, maturities)
    ) == pytest.approx(
        np.exp(-(0.02 + 0.01 * np.asarray(maturities)) * np.asarray(maturities))
    )
    assert np.asarray(jax.vmap(curve.discount)(maturities)) == pytest.approx(
        np.asarray(curve.discount(maturities))
    )
    gradients = jax.grad(lambda c: c.discount(2.0))(curve).parameters
    expected = float(curve.discount(2.0))
    assert gradients["rate"] == pytest.approx(-2 * expected)
    assert gradients["slope"] == pytest.approx(-4 * expected)
    assert len(jax.tree.leaves(curve)) == 2
    with pytest.raises(TypeError):
        CallableCurve({}, None)
