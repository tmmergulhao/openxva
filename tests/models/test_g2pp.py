"""Independent float64 validation of G2++ simulation, pricing and Greeks."""

import json
from dataclasses import FrozenInstanceError, fields, replace
from decimal import Decimal, localcontext
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openxva.models import G2ppModel
from openxva.models.g2pp import _b, _b_product_integral, _integrated_variance
from openxva.models.g2pp_pricing import g2pp_discount_factor, g2pp_short_rate
from openxva.models.g2pp_simulation import simulate
from openxva.simulation.config import SimulationConfig


class SmoothCurve(NamedTuple):
    rate: float = 0.03
    slope: float = 0.002

    def discount(self, maturity):
        t = jnp.asarray(maturity)
        return jnp.exp(-self.rate * t - self.slope * t**2 / 2)


@pytest.fixture
def model():
    return G2ppModel(0.08, 1.7, 0.025, -0.012, 0.018, 0.027, -0.65, 0.013, -0.006)


def parameters(model):
    return {field.name: float(getattr(model, field.name)) for field in fields(model)}


def decimal_b_product(a, b, horizon):
    """Independent high-precision elementary integral (no production helpers)."""
    with localcontext() as context:
        context.prec = 90
        a, b, h = (Decimal(str(float(v))) for v in (a, b, horizon))

        def integral(rate):
            return (1 - (-rate * h).exp()) / rate

        return float((h - integral(a) - integral(b) + integral(a + b)) / (a * b))


def reference_variance(model, horizon):
    p = parameters(model)
    return (
        p["sigma1"] ** 2 * decimal_b_product(p["alpha1"], p["alpha1"], horizon)
        + p["sigma2"] ** 2 * decimal_b_product(p["alpha2"], p["alpha2"], horizon)
        + 2
        * p["rho"]
        * p["sigma1"]
        * p["sigma2"]
        * decimal_b_product(p["alpha1"], p["alpha2"], horizon)
    )


def test_model_is_immutable_pytree_with_nine_floating_leaves(model):
    leaves, tree = jax.tree_util.tree_flatten(model)
    assert len(leaves) == 9
    assert all(leaf.shape == () and leaf.dtype == jnp.float64 for leaf in leaves)
    restored = jax.tree_util.tree_unflatten(tree, leaves)
    assert parameters(restored) == parameters(model)
    with pytest.raises(FrozenInstanceError):
        model.rho = 0.1
    integer_parameters = G2ppModel(1, 2, 0, 0, 0, 0, 0, 0, 0)
    assert all(
        leaf.dtype.kind == "f" for leaf in jax.tree_util.tree_leaves(integer_parameters)
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("alpha1", 0),
        ("alpha2", -1),
        ("sigma1", -0.01),
        ("sigma2", -1),
        ("rho", -1),
        ("rho", 1),
        ("theta1", float("nan")),
        ("theta2", float("inf")),
        ("g10", [0]),
        ("g20", 1j),
        ("rho", True),
    ],
)
def test_invalid_model_parameters_rejected(model, name, value):
    with pytest.raises(ValueError):
        replace(model, **{name: value})


def test_json_loaders_are_section_local_and_strict(model, tmp_path):
    path = tmp_path / "g2pp.json"
    data = {
        "model": {"type": "g2pp", **parameters(model)},
        "simulation": {"n_paths": 12, "seed": 42},
    }
    path.write_text(json.dumps(data))
    assert parameters(G2ppModel.from_json(path)) == parameters(model)
    assert SimulationConfig.from_json(path) == SimulationConfig(12, 42)
    for section, loader in (("model", G2ppModel), ("simulation", SimulationConfig)):
        for forbidden in ("curve", "product", "times", "dt", "unexpected"):
            invalid = {**data, section: {**data[section], forbidden: []}}
            path.write_text(json.dumps(invalid))
            with pytest.raises(ValueError, match="unknown"):
                loader.from_json(path)
        for name in data[section]:
            invalid = {
                **data,
                section: {k: v for k, v in data[section].items() if k != name},
            }
            path.write_text(json.dumps(invalid))
            with pytest.raises(ValueError, match="missing"):
                loader.from_json(path)
        path.write_text(json.dumps({section: data[section]}))
        loader.from_json(path)  # No dependency on the other section.
    path.write_text(json.dumps({"model": {**data["model"], "type": "other"}}))
    with pytest.raises(ValueError, match="g2pp"):
        G2ppModel.from_json(path)


@pytest.mark.parametrize("document", [[], {}, {"model": []}, {"model": None}])
def test_json_requires_section_object(tmp_path, document):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(document))
    with pytest.raises(TypeError, match="object"):
        G2ppModel.from_json(path)


@pytest.mark.parametrize(
    "count,seed",
    [(0, 1), (-1, 1), (True, 1), (1.5, 1), (1, True), (1, -1), (1, 2**32), (1, 1.5)],
)
def test_invalid_simulation_configuration(count, seed):
    with pytest.raises(ValueError):
        SimulationConfig(count, seed)


def test_simulation_shapes_initial_states_keys_jit_and_vmap(model):
    times = jnp.array([0.0, 1e-10, 0.03, 0.4, 2.7])
    key = jax.random.key(12)
    compiled = jax.jit(simulate, static_argnames="n_paths")
    result = compiled(model, times, 7, key)
    assert result.times.shape == (5,)
    assert result.factors.shape == (7, 5, 2)
    assert result.factors.dtype == jnp.float64
    np.testing.assert_array_equal(result.times, times)
    np.testing.assert_array_equal(
        result.factors[:, 0], np.tile([model.g10, model.g20], (7, 1))
    )
    np.testing.assert_array_equal(
        result.factors, compiled(model, times, 7, key).factors
    )
    np.testing.assert_allclose(
        result.factors, simulate(model, times, 7, key).factors, atol=1e-15
    )
    assert not np.array_equal(
        result.factors, compiled(model, times, 7, jax.random.key(13)).factors
    )
    batched = jax.vmap(lambda k: compiled(model, times, 7, k))(jax.random.split(key, 3))
    assert batched.factors.shape == (3, 7, 5, 2)
    only_initial = compiled(model, jnp.array([0.0]), 1, key)
    assert only_initial.factors.shape == (1, 1, 2)
    assert "scan[" in str(
        jax.make_jaxpr(lambda m, ts, k: simulate(m, ts, 7, k))(model, times, key)
    )


@pytest.mark.parametrize(
    "times,n_paths", [([], 1), ([[0.0]], 1), ([0.0], 0), ([0.0], True)]
)
def test_simulation_static_input_validation(model, times, n_paths):
    with pytest.raises(ValueError):
        simulate(model, times, n_paths, jax.random.key(1))


def test_conditional_and_unconditional_moments_on_unequal_steps(model):
    n_paths = 80_000
    times = np.array([0.0, 0.004, 0.17, 0.83, 2.9])
    states = np.asarray(
        jax.jit(simulate, static_argnames="n_paths")(
            model, times, n_paths, jax.random.key(725)
        ).factors
    )
    alpha = np.array([model.alpha1, model.alpha2])
    sigma = np.array([model.sigma1, model.sigma2])
    theta = np.array([model.theta1, model.theta2])
    initial = np.array([model.g10, model.g20])

    def covariance(dt):
        variances = sigma**2 * (-np.expm1(-2 * alpha * dt)) / (2 * alpha)
        cross = (
            float(model.rho)
            * np.prod(sigma)
            * (-np.expm1(-alpha.sum() * dt))
            / alpha.sum()
        )
        return np.array([[variances[0], cross], [cross, variances[1]]])

    def check(sample, expected_mean, expected_cov):
        # Six standard errors; covariance errors use the Gaussian Wishart law.
        count = len(sample)
        mean_se = np.sqrt(np.diag(expected_cov) / count)
        assert np.all(np.abs(sample.mean(axis=0) - expected_mean) < 6 * mean_se)
        covariance_se = np.sqrt(
            (expected_cov**2 + np.outer(np.diag(expected_cov), np.diag(expected_cov)))
            / (count - 1)
        )
        assert np.all(np.abs(np.cov(sample.T) - expected_cov) < 6 * covariance_se)

    for i, dt in enumerate(np.diff(times)):
        conditional_mean = theta + (states[:, i] - theta) * np.exp(-alpha * dt)
        innovations = states[:, i + 1] - conditional_mean
        check(innovations, np.zeros(2), covariance(dt))
        if i:
            # Check conditional moments in two subsets of the previous state.
            mask = states[:, i, 0] > np.median(states[:, i, 0])
            check(innovations[mask], np.zeros(2), covariance(dt))
            check(innovations[~mask], np.zeros(2), covariance(dt))
        unconditional_mean = theta + (initial - theta) * np.exp(-alpha * times[i + 1])
        check(states[:, i + 1], unconditional_mean, covariance(times[i + 1]))


@pytest.mark.parametrize("sigma1,sigma2", [(0, 0), (0.018, 0), (0, 0.027)])
def test_zero_volatility_and_one_factor_limits(model, sigma1, sigma2):
    model = replace(model, sigma1=sigma1, sigma2=sigma2)
    times = jnp.array([0.0, 0.2, 1.8])
    result = simulate(model, times, 16, jax.random.key(2))
    for i, sigma in enumerate((sigma1, sigma2)):
        if sigma == 0:
            alpha, theta, initial = [
                (model.alpha1, model.theta1, model.g10),
                (model.alpha2, model.theta2, model.g20),
            ][i]
            expected = theta + (initial - theta) * jnp.exp(-alpha * times)
            np.testing.assert_allclose(
                result.factors[:, :, i], jnp.broadcast_to(expected, (16, 3)), atol=1e-16
            )
    gradients = jax.grad(
        lambda m: jnp.mean(simulate(m, times, 16, jax.random.key(2)).factors)
    )(model)
    assert all(np.isfinite(leaf) for leaf in jax.tree_util.tree_leaves(gradients))


@pytest.mark.parametrize(
    "a,b,horizon",
    [
        (0.1, 0.3, 0.0),
        (0.1, 0.3, 1e-9),
        (1e-12, 3e-12, 5.0),
        (1e-12, 1.7, 3.0),
        (1e-12, 1000.0, 3.0),
        (0.1, 0.3, 5.0),
        (0.1, 0.1, 5.0),
        (0.100001, 0.100001, 5.0),
        (0.499999, 0.500001, 1.0),
        (0.500001, 2.0, 1.0),
        (2.0, 30.0, 10.0),
    ],
)
def test_integrated_variance_kernel_matches_high_precision_reference(a, b, horizon):
    value = _b_product_integral(a, b, horizon)
    expected = decimal_b_product(a, b, horizon)
    assert value == pytest.approx(expected, rel=3e-13, abs=1e-50)
    gradients = jax.grad(_b_product_integral, argnums=(0, 1, 2))(a, b, horizon)
    assert np.all(np.isfinite(gradients))


@pytest.mark.parametrize("alpha", [1e-16, 1e-12, 1e-5, 0.00050001, 0.1])
def test_ou_integral_small_parameter_gradient_against_quadrature(alpha):
    nodes, weights = np.polynomial.legendre.leggauss(48)
    # B(alpha,2) = integral_0^2 exp(-alpha*u) du.
    u = nodes + 1
    expected_value = np.exp(-alpha * u) @ weights
    expected_derivative = (-u * np.exp(-alpha * u)) @ weights
    assert _b(alpha, 2.0) == pytest.approx(expected_value, rel=1e-14)
    assert jax.grad(_b)(alpha, 2.0) == pytest.approx(expected_derivative, rel=5e-13)


def test_nearly_perfect_correlation_equal_reversions_and_tiny_steps(model):
    model = replace(model, alpha1=0.1, alpha2=0.1, rho=np.nextafter(1.0, 0.0))
    times = jnp.array([0.0, 1e-180, 1e-12, 1.0])
    result = simulate(model, times, 4, jax.random.key(8))
    assert np.all(np.isfinite(result.factors))


def test_variance_matches_independent_quadrature_and_brownian_limit(model):
    nodes, weights = np.polynomial.legendre.leggauss(96)
    horizons = np.array([0.0, 1e-6, 0.2, 1.0, 12.0, 60.0])
    u = horizons[:, None] * (nodes + 1) / 2
    b1 = -np.expm1(-float(model.alpha1) * u) / float(model.alpha1)
    b2 = -np.expm1(-float(model.alpha2) * u) / float(model.alpha2)
    reference = (
        horizons
        / 2
        * (
            (
                float(model.sigma1) ** 2 * b1**2
                + float(model.sigma2) ** 2 * b2**2
                + 2 * float(model.rho * model.sigma1 * model.sigma2) * b1 * b2
            )
            @ weights
        )
    )
    np.testing.assert_allclose(
        _integrated_variance(model, horizons), reference, rtol=2e-13, atol=1e-25
    )
    tiny = replace(model, alpha1=1e-12, alpha2=2e-12)
    coefficient = (
        tiny.sigma1**2 + tiny.sigma2**2 + 2 * tiny.rho * tiny.sigma1 * tiny.sigma2
    )
    assert _integrated_variance(tiny, 2.0) == pytest.approx(
        float(coefficient * 8 / 3), rel=1e-11
    )


@pytest.mark.parametrize("sigma1,sigma2", [(0.018, 0.027), (0.018, 0), (0, 0.027)])
def test_bond_price_against_independent_conditional_gaussian_reference(
    model, sigma1, sigma2
):
    model = replace(model, sigma1=sigma1, sigma2=sigma2)
    curve = SmoothCurve()
    t, maturities = 1.3, np.array([1.3, 1.31, 2.0, 9.0, 35.0])
    factors = np.array([0.04, -0.02])
    p = parameters(model)
    expected = []
    for maturity in maturities:
        tau = maturity - t
        mean_integral = 0.0
        unconditional_integral = 0.0
        for i in (1, 2):
            a, theta, initial = p[f"alpha{i}"], p[f"theta{i}"], p[f"g{i}0"]
            mean_integral += (
                theta * tau + (factors[i - 1] - theta) * (-np.expm1(-a * tau)) / a
            )
            unconditional_integral += (
                theta * tau
                + (initial - theta) * (np.exp(-a * t) - np.exp(-a * maturity)) / a
            )
        # Integrate the fitted shift and the conditional OU mean separately.
        shift_integral = (
            curve.rate * tau
            + curve.slope * (maturity**2 - t**2) / 2
            + (reference_variance(model, maturity) - reference_variance(model, t)) / 2
            - unconditional_integral
        )
        expected.append(
            np.exp(-shift_integral - mean_integral + reference_variance(model, tau) / 2)
        )
    actual = jax.jit(g2pp_discount_factor)(model, curve, t, maturities, factors)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-15)
    assert actual.shape == maturities.shape
    assert g2pp_discount_factor(model, curve, t, 9.0, factors).shape == ()


@pytest.mark.parametrize(
    "sigma1,sigma2", [(0.018, 0.027), (0, 0.027), (0.018, 0), (0, 0)]
)
def test_initial_curve_recovery_maturity_identity_and_deterministic_limit(
    model, sigma1, sigma2
):
    model = replace(model, sigma1=sigma1, sigma2=sigma2)
    curve = SmoothCurve(rate=-0.01)
    maturities = jnp.array([0.0, 0.001, 1.0, 10.0, 50.0])
    initial = jnp.array([model.g10, model.g20])
    np.testing.assert_allclose(
        g2pp_discount_factor(model, curve, 0.0, maturities, initial),
        curve.discount(maturities),
        rtol=1e-14,
    )
    assert g2pp_discount_factor(model, curve, 3.0, 3.0, jnp.array([0.2, -0.1])) == 1
    if sigma1 == sigma2 == 0:
        states = simulate(model, jnp.array([0.0, 3.0]), 1, jax.random.key(1)).factors
        actual = g2pp_discount_factor(model, curve, 3.0, 20.0, states[0, -1])
        assert actual == pytest.approx(
            float(curve.discount(20.0) / curve.discount(3.0)), rel=1e-14
        )


def test_explicit_time_path_and_model_batching(model):
    curve = SmoothCurve()
    times = jnp.array([0.0, 0.7, 2.0])
    factors = simulate(model, times, 4, jax.random.key(1)).factors
    price_path = jax.vmap(
        lambda t, state: g2pp_discount_factor(
            model, curve, t, jnp.array([3.0, 10.0]), state
        )
    )
    values = jax.jit(jax.vmap(price_path, in_axes=(None, 0)))(times, factors)
    assert values.shape == (4, 3, 2)
    for path in range(4):
        for date in range(3):
            np.testing.assert_allclose(
                values[path, date],
                g2pp_discount_factor(
                    model,
                    curve,
                    times[date],
                    jnp.array([3.0, 10.0]),
                    factors[path, date],
                ),
                rtol=1e-14,
            )
    models = jax.tree_util.tree_map(
        lambda a, b: jnp.stack((a, b)), model, replace(model, rho=0.2)
    )
    model_prices = jax.vmap(
        lambda m: g2pp_discount_factor(m, curve, 1.0, 10.0, factors[0, 1])
    )(models)
    assert model_prices.shape == (2,)
    with pytest.raises(ValueError, match="vmap"):
        g2pp_discount_factor(model, curve, times, 3.0, factors)


def test_factor_curve_and_all_model_greeks_against_central_bumps(model):
    curve, state = SmoothCurve(), jnp.array([0.04, -0.01])
    price = lambda m, c, g: g2pp_discount_factor(m, c, 1.2, 7.3, g)
    model_gradient, curve_gradient, state_gradient = jax.jit(
        jax.grad(price, argnums=(0, 1, 2))
    )(model, curve, state)
    bond = price(model, curve, state)
    expected_state = -bond * jnp.array(
        [
            -jnp.expm1(-model.alpha1 * 6.1) / model.alpha1,
            -jnp.expm1(-model.alpha2 * 6.1) / model.alpha2,
        ]
    )
    np.testing.assert_allclose(state_gradient, expected_state, rtol=1e-13)
    np.testing.assert_allclose(
        curve_gradient, [-6.1 * bond, -(7.3**2 - 1.2**2) / 2 * bond], rtol=1e-13
    )
    for bump in (1e-4, 1e-5, 1e-6):
        for field in fields(model):
            name, value = field.name, float(getattr(model, field.name))
            finite_difference = (
                price(replace(model, **{name: value + bump}), curve, state)
                - price(replace(model, **{name: value - bump}), curve, state)
            ) / (2 * bump)
            assert getattr(model_gradient, name) == pytest.approx(
                float(finite_difference), rel=3e-6, abs=3e-9
            )
        for index in range(2):
            up, down = list(curve), list(curve)
            up[index] += bump
            down[index] -= bump
            difference = (
                price(model, SmoothCurve(*up), state)
                - price(model, SmoothCurve(*down), state)
            ) / (2 * bump)
            assert curve_gradient[index] == pytest.approx(
                float(difference), rel=2e-6, abs=1e-9
            )
    # At inception changing model parameters must not disturb the curve fit.
    inception_gradient = jax.grad(
        lambda m: g2pp_discount_factor(m, curve, 0.0, 7.0, jnp.array([m.g10, m.g20]))
    )(model)
    np.testing.assert_allclose(
        jax.tree_util.tree_leaves(inception_gradient), 0, atol=1e-15
    )


def test_pathwise_model_greeks_use_common_random_numbers(model):
    times, key = jnp.array([0.0, 0.02, 0.7, 3.0]), jax.random.key(18)

    @jax.jit
    def objective(m):
        states = simulate(m, times, 128, key).factors[:, -1]
        return jax.vmap(lambda g: g2pp_discount_factor(m, SmoothCurve(), 3.0, 8.0, g))(
            states
        ).mean()

    gradient = jax.jit(jax.grad(objective))(model)
    for field in fields(model):
        name, value, bump = field.name, float(getattr(model, field.name)), 1e-5
        finite_difference = (
            objective(replace(model, **{name: value + bump}))
            - objective(replace(model, **{name: value - bump}))
        ) / (2 * bump)
        assert getattr(gradient, name) == pytest.approx(
            float(finite_difference), rel=1e-6, abs=1e-9
        )


def test_short_rate_is_bond_log_maturity_derivative(model):
    curve, factors, t = SmoothCurve(), jnp.array([0.06, -0.01]), 1.7
    expected = -jax.grad(
        lambda maturity: jnp.log(
            g2pp_discount_factor(model, curve, t, maturity, factors)
        )
    )(t)
    actual = jax.jit(g2pp_short_rate)(model, curve, t, factors)
    assert actual == pytest.approx(float(expected), rel=1e-13)
    assert (
        g2pp_short_rate(model, curve, 0, jnp.array([model.g10, model.g20]))
        == curve.rate
    )


def test_monte_carlo_discount_recovers_initial_curve_with_measured_grid_error(model):
    curve = SmoothCurve(rate=0.03, slope=0.0)
    n_paths = 24_000
    times = jnp.linspace(0.0, 2.0, 257)
    result = jax.jit(simulate, static_argnames="n_paths")(
        model, times, n_paths, jax.random.key(83)
    )
    path_rates = jax.vmap(lambda t, g: g2pp_short_rate(model, curve, t, g))
    rates = jax.jit(jax.vmap(path_rates, in_axes=(None, 0)))(times, result.factors)
    fine = jnp.exp(-jnp.trapezoid(rates, times, axis=1))
    coarse = jnp.exp(-jnp.trapezoid(rates[:, ::2], times[::2], axis=1))
    paired_difference = fine - coarse
    sampling_error = float(fine.std(ddof=1) / jnp.sqrt(n_paths))
    # Same paths at both resolutions: measure integration error separately
    # from sampling error, including uncertainty in the paired comparison.
    integration_error = float(
        jnp.abs(paired_difference.mean())
        + 6 * paired_difference.std(ddof=1) / jnp.sqrt(n_paths)
    )
    assert integration_error < sampling_error / 5
    assert float(fine.mean()) == pytest.approx(
        float(curve.discount(2.0)), abs=6 * sampling_error + integration_error
    )
