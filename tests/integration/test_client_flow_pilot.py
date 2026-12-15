from pathlib import Path
from runpy import run_path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def pilot():
    root = Path(__file__).resolve().parents[2]
    return run_path(str(root / "examples" / "client_flow_cva.py"))


@pytest.fixture(scope="module")
def experiment(pilot):
    return pilot["experiment"]


def test_conditional_discount_factors(pilot):
    # With independent symmetric binomial shocks, E[exp(a * shock)] = cosh(a).
    # Multiplying these moments gives an independent closed-form bond price.
    dt = 0.25
    times = dt * np.arange(21)
    initial = np.exp(-0.025 * times - 0.001 * times**2)
    discounts = pilot["_tree"](initial, dt)
    bonds = pilot["_bonds"](discounts, [20])
    h = 0.01 * dt**1.5
    moments = np.cumprod(np.cosh(h * np.arange(20)))
    for start in (0, 2, 11):
        signed_moves = 2 * np.arange(start + 1) - start
        steps = 20 - start
        expected = initial[20] / initial[start] * np.exp(-signed_moves * steps * h)
        expected *= moments[steps - 1] / moments[-1]
        if start:
            expected *= moments[start - 1]
        weights = pilot["_state_prices"](start, 20, discounts)
        np.testing.assert_allclose(weights.sum(axis=1), expected, rtol=1e-12)
        np.testing.assert_allclose(bonds[start][:, 0], expected, rtol=1e-12)


def test_full_pass_through_and_fee_floor(experiment):
    rows = experiment(steps_per_year=8)
    by_inventory = {row["inventory"]: row for row in rows}
    for row in rows:
        assert row["full_shift"] == pytest.approx(0.0, abs=1e-9)

    # Declining leaves an empty book, so only accepting can create a future rebate.
    assert by_inventory[0.0]["floor_shift"] < 0.0
    # Accepting flattens the existing book, reversing the rebate comparison.
    assert by_inventory[-1.0]["floor_shift"] > 0.0


def test_no_arrival_recovers_runoff(experiment):
    rows = experiment(steps_per_year=8, arrival=0.0)
    assert any(row["runoff"] > 0.0 for row in rows)
    for row in rows:
        for field in ("gross_shift", "fee_shift", "floor_shift", "full_shift"):
            assert row[field] == pytest.approx(0.0, abs=1e-9)


def test_no_default_eliminates_all_credit_charges(experiment):
    rows = experiment(steps_per_year=8, hazard=0.0)
    for row in rows:
        for field in (
            "runoff",
            "gross_shift",
            "fee_shift",
            "floor_shift",
            "full_shift",
        ):
            assert row[field] == pytest.approx(0.0, abs=1e-9)
