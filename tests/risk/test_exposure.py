from dataclasses import FrozenInstanceError

import jax
import numpy as np
import pytest

from openxva.portfolio import NettingSet
from openxva.products import ZeroCouponBond
from openxva.risk import ExposureProfile


def test_membership():
    bond = ZeroCouponBond(1.0, 1.0)
    group = NettingSet((bond, bond))
    leaves, tree = jax.tree.flatten(group)
    assert tree.unflatten(leaves) == group
    with pytest.raises(FrozenInstanceError):
        group.trades = ()
    with pytest.raises(ValueError):
        NettingSet(())
    with pytest.raises(TypeError):
        NettingSet((1,))


@pytest.mark.parametrize(
    "values,ee,ene",
    [
        ([[6, -2], [-4, 8]], [3, 4], [2, 1]),
        ([[2, -3]], [2, 0], [0, 3]),
        ([[0, 0]], [0, 0], [0, 0]),
    ],
)
def test_reduction(values, ee, ene):
    profile = jax.jit(ExposureProfile.from_mtm_paths)(
        np.array([0.0, 1.0]), np.array(values)
    )
    np.testing.assert_array_equal(profile.expected_exposure, ee)
    np.testing.assert_array_equal(profile.expected_negative_exposure, ene)


@pytest.mark.parametrize(
    "times,values", [([], [[]]), ([0], np.empty((0, 1))), ([0], [1]), ([0], [[1, 2]])]
)
def test_invalid_shapes(times, values):
    with pytest.raises(ValueError):
        ExposureProfile.from_mtm_paths(times, values)
