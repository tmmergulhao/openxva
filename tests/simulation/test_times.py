"""Host-side grid validation and its boundary with JAX simulation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openxva.models import G2ppModel
from openxva.models.g2pp_simulation import simulate, validate_simulation_times
from openxva.simulation.results import SimulationResult


@pytest.fixture
def model():
    return G2ppModel(0.1, 0.3, 0.0, 0.0, 0.01, 0.015, -0.5, 0.0, 0.0)


@pytest.mark.parametrize(
    "times,message",
    [
        (0.0, "one-dimensional"),
        ([], "nonempty"),
        ([[0.0, 1.0]], "one-dimensional"),
        ([0.0, np.nan], "finite"),
        ([np.nan, 1.0], "finite"),
        ([0.0, np.inf], "finite"),
        ([-np.inf, 0.0], "finite"),
        ([-0.1, 0.0], "non-negative"),
        ([0.0, -0.1], "non-negative"),
        ([0.1, 1.0], "start exactly at zero"),
        ([1e-15, 1.0], "start exactly at zero"),
        ([0.0, 0.0], "strictly increasing"),
        ([0.0, 0.3, 0.3], "strictly increasing"),
        ([0.0, 0.3, 0.2], "strictly increasing"),
        ([0.0, 0.3, 0.0], "strictly increasing"),
        ([0j, 1j], "real numbers"),
        ([False, True], "real numbers"),
    ],
)
def test_invalid_grids_rejected_by_validator_and_eager_simulation(
    model, times, message
):
    with pytest.raises(ValueError, match=message):
        validate_simulation_times(times)
    with pytest.raises(ValueError, match=message):
        simulate(model, times, 2, jax.random.key(1))


@pytest.mark.parametrize(
    "times",
    [
        [0.0],
        [0, 1, 2],
        np.array([0.0, 1e-180, 0.2, 1.7]),
        jnp.array([0.0, 0.3, np.nextafter(0.3, 1.0), 2.0]),
    ],
)
def test_valid_grids_preserved_without_rounding_or_inserting_dates(model, times):
    validated = validate_simulation_times(times)
    np.testing.assert_array_equal(validated, times)
    result = simulate(model, validated, 2, jax.random.key(1))
    assert isinstance(result, SimulationResult)
    np.testing.assert_array_equal(result.times, times)
    assert result.factors.shape == (2, len(times), 2)
    assert np.all(np.isfinite(result.factors))


def test_host_validated_grids_can_be_dynamic_jit_and_vmap_inputs(model):
    grids = jnp.stack(
        [
            validate_simulation_times(times)
            for times in ([0.0, 0.1, 1.0], [0.0, 0.3, 2.0])
        ]
    )
    key = jax.random.key(5)
    compiled = jax.jit(simulate, static_argnames="n_paths")
    batched = jax.vmap(lambda times: compiled(model, times, 3, key))(grids)
    assert batched.factors.shape == (2, 3, 3, 2)
    for i in range(2):
        eager = simulate(model, grids[i], 3, key)
        np.testing.assert_array_equal(batched.times[i], eager.times)
        np.testing.assert_allclose(batched.factors[i], eager.factors, atol=1e-15)
