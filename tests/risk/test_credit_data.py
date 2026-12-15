from dataclasses import replace
from datetime import date

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openxva.credit import CreditData, CreditTerms, build_credit_terms
from openxva.network import BilateralAgreement, Participant, Trade, TradeNetwork
from openxva.network import CreditTerms as NetworkCreditTerms
from openxva.products import ZeroCouponBond

AS_OF = date(2026, 12, 9)


def survival_data(**changes):
    inputs = {
        "as_of": AS_OF,
        "pillar_times": [1.0, 3.0, 5.0],
        "probabilities": [0.99, 0.96, 0.92],
        "recovery": 0.4,
    }
    return CreditData.from_survival_probabilities(**(inputs | changes))


def test_credit_builders_and_extrapolation():
    data = survival_data()
    terms = build_credit_terms(data)
    np.testing.assert_array_equal(data.values, [0.99, 0.96, 0.92])
    np.testing.assert_allclose(
        terms.curve.survival_probability(data.pillar_times), data.values
    )
    hazard_data = CreditData.from_hazard_rates(
        as_of=AS_OF,
        pillar_times=data.pillar_times,
        hazard_rates=terms.curve.hazard_rates,
        recovery=data.recovery,
    )
    equivalent = build_credit_terms(hazard_data)
    times = jnp.array([0.0, 0.5, 2, 4, 7])
    np.testing.assert_allclose(
        equivalent.curve.survival_probability(times),
        terms.curve.survival_probability(times),
    )
    np.testing.assert_allclose(
        terms.curve.survival_probability(2), np.sqrt(0.99 * 0.96)
    )
    np.testing.assert_allclose(terms.curve.survival_probability(7), 0.92**2 / 0.96)
    np.testing.assert_allclose(terms.curve.default_probability(1, 3), 0.03)
    np.testing.assert_allclose(terms.recovery, 0.4)
    assert NetworkCreditTerms is CreditTerms


@pytest.mark.parametrize(
    "changes",
    [
        {"as_of": "2026-12-09"},
        {"pillar_times": [], "probabilities": []},
        {"pillar_times": [0, 3, 5]},
        {"pillar_times": [1, 1, 5]},
        {"pillar_times": [1, np.inf, 5]},
        {"pillar_times": [1, 3]},
        {"probabilities": [0.99, 0.999, 0.92]},
        {"probabilities": [1.01, 0.96, 0.92]},
        {"probabilities": [0.99, 0.96, 0]},
        {"probabilities": [0.99, np.nan, 0.92]},
        {"probabilities": [0.99, 0.96, 0.92j]},
        {"recovery": -0.01},
        {"recovery": 1.01},
        {"recovery": np.nan},
        {"recovery": [0.4]},
    ],
)
def test_credit_data_rejects_invalid_survival_inputs(changes):
    with pytest.raises(ValueError):
        survival_data(**changes)


@pytest.mark.parametrize("hazards", [[-0.1], [np.inf], [np.nan], [[0.01]]])
def test_credit_data_rejects_invalid_hazards(hazards):
    with pytest.raises(ValueError):
        CreditData.from_hazard_rates(
            as_of=AS_OF, pillar_times=[1], hazard_rates=hazards, recovery=0.4
        )


def test_credit_metadata_and_boundary_inputs():
    with pytest.raises(ValueError):
        replace(survival_data(), input_type="spreads")
    with pytest.raises(TypeError):
        build_credit_terms(None)
    for recovery in (0, 1):
        data = survival_data(probabilities=[1, 1, 1], recovery=recovery)
        terms = build_credit_terms(data)
        np.testing.assert_array_equal(terms.curve.hazard_rates, 0)
        np.testing.assert_allclose(terms.recovery, recovery)


def test_credit_data_jax_build_and_derivatives():
    data = survival_data()
    built = jax.jit(build_credit_terms)(data)
    np.testing.assert_allclose(
        built.curve.survival_probability(2), np.sqrt(0.99 * 0.96)
    )

    def loss(inputs):
        terms = build_credit_terms(inputs)
        return (1 - terms.recovery) * terms.curve.default_probability(0, 5)

    gradient = jax.jit(jax.grad(loss))(data)
    np.testing.assert_allclose(gradient.values, [0, 0, -0.6], atol=1e-14)
    np.testing.assert_allclose(gradient.recovery, -(1 - 0.92))
    assert gradient.as_of == AS_OF and gradient.input_type == data.input_type

    def from_quotes(quotes):
        return loss(survival_data(probabilities=quotes))

    for i in range(3):
        bump = jnp.eye(3)[i] * 1e-6
        fd = (from_quotes(data.values + bump) - from_quotes(data.values - bump)) / 2e-6
        np.testing.assert_allclose(gradient.values[i], fd, atol=1e-10)
    np.testing.assert_allclose(jax.grad(from_quotes)(data.values), gradient.values)
    # CreditTerms itself also remains usable as a differentiated PyTree.
    term_gradient = jax.grad(
        lambda t: (1 - t.recovery) * t.curve.default_probability(0, 5)
    )(built)
    np.testing.assert_allclose(term_gradient.recovery, -0.08)


def test_participant_credit_identity_and_booking_compatibility():
    dealer = Participant("A", "Dealer A", "dealer")
    credited = replace(dealer, credit=survival_data())
    issuer = Participant("U", "Utility", "corporate")
    assert credited == dealer and hash(credited) == hash(dealer)
    assert dealer.credit is None
    assert len({dealer, credited}) == 1
    master = BilateralAgreement("A-U", dealer, issuer)
    trade = (
        Trade("note", ZeroCouponBond(100, 1)).between(credited, issuer).under(master)
    )
    network = TradeNetwork("USD", (credited, issuer), (master,), (trade,))
    assert network.participants[0].credit is credited.credit
    with pytest.raises(ValueError):
        TradeNetwork("USD", (dealer, credited), (), ())
    with pytest.raises(TypeError):
        replace(dealer, credit=build_credit_terms(credited.credit))
