from dataclasses import replace

import jax
import numpy as np
import pytest

from openxva.credit import Counterparty, PiecewiseFlatHazardCurve
from openxva.cva import unilateral_cva
from openxva.market import PillarCurve
from openxva.models import G2ppModel, simulate
from openxva.network import (
    BilateralAgreement,
    CreditTerms,
    Participant,
    RiskKey,
    Trade,
    TradeNetwork,
    network_risk,
    trade_mtm_paths,
)
from openxva.portfolio import NettingSet
from openxva.products import (
    FixedCouponBond,
    FixedLeg,
    FloatingLeg,
    InterestRateSwap,
    Schedule,
    ZeroCouponBond,
)
from openxva.simulation import build_simulation_grid

a = Participant("a", "Corporate A", "corporate")
b = Participant("b", "Dealer B", "dealer")
c = Participant("c", "Dealer C", "dealer")
ab = BilateralAgreement("ab", a, b)
bond = Trade("one", ZeroCouponBond(100, 1))
model = G2ppModel(0.1, 0.3, 0, 0, 0.01, 0.008, -0.3, 0, 0)
curve = PillarCurve([1], [0.03], "zero_rate")
key = jax.random.key(8)
args = {"n_paths": 8, "key": key, "max_simulation_step": 0.25}
terms = CreditTerms(PiecewiseFlatHazardCurve([1], [0.03]), 0.4)


def network(*trades, agreements=(ab,)):
    return TradeNetwork("USD", (a, b, c), agreements, trades)


def price(book, credit=None):
    return network_risk(
        book,
        model,
        curve,
        [0, 0.5, 1],
        integration_dates=[0, 0.5, 1],
        credit=credit,
        **args,
    )


def swap():
    schedule = Schedule([0, 0.5], [0.5, 1], [0.5, 1], [0.5, 0.5])
    return InterestRateSwap(
        FixedLeg(schedule, 100, 0.04, -1), FloatingLeg(schedule, [0, 0.5], 100, 0, 1)
    )


def test_booking_identity_and_registry():
    standalone = network(bond)
    booked = bond.between(a, b).under(BilateralAgreement("ba", b, a))
    assert (
        booked.id == bond.id and booked.product is bond.product and bond.parties is None
    )
    with pytest.raises(ValueError):
        standalone.with_trade(booked)
    updated = standalone.with_trade(bond.between(a, b).under(ab))
    assert len(updated.trades) == 1 and updated.trades[0].agreement == ab
    for invalid in (
        lambda: bond.between(a, a),
        lambda: bond.under(ab),
        lambda: bond.between(a, c).under(ab),
        lambda: booked.between(b, a),
        lambda: booked.under(ab),
        lambda: network(bond, bond),
        lambda: network(bond.between(a, replace(b, name="conflict"))),
        lambda: TradeNetwork("USD", (a,), (ab,), ()),
    ):
        with pytest.raises(ValueError):
            invalid()
    assert not price(standalone).rows


@pytest.mark.parametrize(
    "product", [swap(), bond.product, FixedCouponBond(swap().fixed_leg, -100)]
)
def test_endpoints_share_clean_value(product):
    trade = Trade("t", product)
    booked = trade.between(b, a).under(ab)
    grid = build_simulation_grid([0, 0.25, 1], [[0, 0.5]])
    paths = simulate(model, grid.times, 4, key)

    def mtm(t, viewer=None):
        return trade_mtm_paths(t, model, curve, paths, grid, viewer=viewer)

    np.testing.assert_array_equal(mtm(trade), mtm(booked, b))
    np.testing.assert_array_equal(mtm(booked, a), -mtm(booked, b))
    with pytest.raises(ValueError):
        mtm(trade, b)
    with pytest.raises(ValueError):
        mtm(booked, c)
    with pytest.raises(TypeError):
        mtm(Trade("future", object()))


def test_swaps_net_only_under_one_agreement():
    s = swap()
    first = Trade("first", s).between(a, b)
    second = Trade("second", s).between(b, a)
    separate = price(network(first, second))
    assert any(np.any(row.expected_exposure > 0) for row in separate.rows.values())
    other = BilateralAgreement("ab2", a, b)
    split = price(network(first.under(ab), second.under(other), agreements=(ab, other)))
    assert len(split.rows) == 4
    for row in split.rows.values():
        assert row.cva_contributions is None
        assert row.expected_exposure[-1] == 0
    netted = price(network(first.under(ab), second.under(ab)))
    for row in netted.rows.values():
        np.testing.assert_array_equal(row.expected_exposure, 0)
    reversed_swap = InterestRateSwap(
        replace(s.fixed_leg, direction=1), replace(s.floating_leg, direction=-1)
    )
    reversed_risk = price(network(Trade("first", reversed_swap).between(b, a)))
    for side, row in reversed_risk.rows.items():
        np.testing.assert_allclose(
            row.expected_exposure, separate.rows[side].expected_exposure
        )
    hedge = price(network(first, Trade("hedge", s).between(c, a)))
    assert len(hedge.rows) == 4
    assert (
        sum(
            float(r.expected_exposure.sum())
            for k, r in hedge.rows.items()
            if k.viewer == a.id
        )
        > 0
    )


def test_credit_attribution_and_existing_cva():
    book = network(bond.between(a, b))
    result = price(book, {b.id: terms})
    holder = result.rows[RiskKey("trade", "one", "a", "b")]
    issuer = result.rows[RiskKey("trade", "one", "b", "a")]
    assert issuer.cva_contributions is None
    np.testing.assert_array_equal(issuer.expected_exposure, 0)
    p = Counterparty(b.id, terms.curve, terms.recovery, (NettingSet((bond.product,)),))
    old = unilateral_cva([p], model, curve, [0, 0.5, 1], **args)
    np.testing.assert_allclose(
        holder.cva_contributions, old.contributions[b.id][0], rtol=1e-13
    )
    assert holder.expected_exposure[-1] == 0
    swapped = price(book, {a.id: terms, b.id: replace(terms, recovery=1)})
    for row in swapped.rows.values():
        np.testing.assert_array_equal(row.cva_contributions, 0)


def test_participant_xva_respects_closeouts_and_missing_credit():
    # A holds two bonds and issues one, all in separate closeouts.
    first = bond.between(a, b)
    second = Trade("two", bond.product).between(a, c)
    liability = Trade("three", bond.product).between(b, a)
    book = network(first, second, liability)
    full = price(book, {a.id: terms, b.id: terms, c.id: terms})
    xa, xb, xc = (full.participant_xva(p) for p in book.participants)
    single = full.rows[RiskKey("trade", first.id, a.id, b.id)].cva_contributions.sum()
    assert single > 0
    np.testing.assert_allclose(
        [xa.cva, xa.dva, xa.adjustment], [2 * single, single, -single]
    )
    np.testing.assert_allclose(
        xa.adjustment + xb.adjustment + xc.adjustment, 0, atol=1e-12
    )
    partial = price(book, {a.id: terms, b.id: terms}).participant_xva(a)
    assert partial.cva is None and partial.adjustment is None
    np.testing.assert_allclose(partial.dva, single)
    isolated = price(network(first)).participant_xva(c)
    np.testing.assert_array_equal([isolated.cva, isolated.dva, isolated.adjustment], 0)


def test_cleared_swap_margin_and_funding():
    from openxva.network import ClearedAgreement

    ccp = Participant("ccp", "Clearing house", "ccp")
    agreement = ClearedAgreement("rates", b, ccp)
    trade = Trade("swap", swap()).between(b, ccp).under(agreement)
    book = TradeNetwork("USD", (b, ccp), (agreement,), (trade,))

    def run(book, spread):
        return network_risk(
            book,
            model,
            curve,
            [0, 0.5, 1],
            integration_dates=[0, 1],
            funding_spreads={b.id: spread},
            **args,
        )

    risk = run(book, 0.015)
    margin = risk.cleared_margin["rates"]
    assert margin.im_posted[0] > 0
    assert margin.vm_posted[0] > 0 and margin.vm_received[0] == 0
    assert margin.im_posted[-1] == margin.vm_posted[-1] == margin.vm_received[-1] == 0
    xva = risk.participant_xva(b)
    assert xva.cva == xva.dva == risk.participant_xva(ccp).mva == 0
    assert xva.mva == margin.mva_contributions.sum() > 0
    assert xva.adjustment == -xva.mva
    assert run(book, 0).participant_xva(b).mva == 0
    hedge = Trade("hedge", swap()).between(ccp, b).under(agreement)
    offset = run(book.with_trade(hedge), 0.015).cleared_margin["rates"]
    np.testing.assert_allclose(offset.im_posted, 0, atol=1e-12)
    np.testing.assert_array_equal(offset.vm_posted + offset.vm_received, 0)


def test_closeout_includes_payment_and_discounting():
    import jax.numpy as jnp

    from openxva.network.margin import _initial_margin

    values = jnp.array([[100.0, 0.0], [100.0, 0.0], [100.0, 0.0]])
    discounts = jnp.broadcast_to(jnp.array([1.0, 0.95]), values.shape)
    payments = jnp.array([[0.0, 90.0], [0.0, 100.0], [0.0, 110.0]])
    # Losses are 14.5, 5, -4.5 after the last payment. Linear 75% VaR is 9.75.
    np.testing.assert_allclose(
        _initial_margin(values, discounts, payments * discounts, [0], [1], 0.75), [9.75]
    )


def test_constant_im_funding_cost():
    import jax.numpy as jnp

    from openxva.network.margin import _funding_costs

    costs = _funding_costs(
        jnp.array([100.0, 100.0]),
        jnp.array([[1.0, 0.9], [1.0, 0.8]]),
        jnp.array([0.0, 0.25, 1.0]),
        0.02,
    )
    np.testing.assert_allclose(costs, [0.5, 1.275])


def test_conditional_quantile_and_pathwise_funding():
    import jax.numpy as jnp

    from openxva.network.margin import _funding_costs, _loss_quantile

    losses = jnp.array([[0.0, 2.0, 4.0], [0.0, 10.0, 20.0]])
    im = jax.vmap(lambda inner: _loss_quantile(inner, 0.75))(losses)
    np.testing.assert_allclose(im, [3, 15])
    assert _loss_quantile(losses.ravel(), 0.75) == 8.5
    np.testing.assert_allclose(
        _funding_costs(
            im[:, None], jnp.array([[0.9], [0.7]]), jnp.array([0.0, 1.0]), 0.01
        ),
        [0.066],
    )


def test_conditional_swap_reuses_fixed_coupon_through_payment():
    from openxva.models import g2pp_discount_factor
    from openxva.network import ClearedAgreement

    ccp = Participant("ccp", "CCP", "ccp")
    agreement = ClearedAgreement("rates", b, ccp)
    schedule = Schedule([0.25], [0.5], [0.5], [0.25])
    product = InterestRateSwap(
        FixedLeg(schedule, 100, 0.15, 1), FloatingLeg(schedule, [0.25], 100, 0, -1)
    )

    def run(product, hedge=False):
        trade = Trade("long", product).between(b, ccp).under(agreement)
        trades = (trade,)
        if hedge:
            trades += (Trade("short", product).between(ccp, b).under(agreement),)
        return network_risk(
            TradeNetwork("USD", (b, ccp), (agreement,), trades),
            model,
            curve,
            [0.48, 0.5],
            integration_dates=[0, 0.25, 0.5],
            funding_spreads={b.id: 0.0},
            n_paths=1,
            key=key,
            max_simulation_step=1,
            im_method="conditional",
            n_inner_paths=128,
        ).cleared_margin["rates"]

    # Reconstruct the actual outer reset using the same public event grid.
    h = agreement.margin_policy.margin_period
    starts = np.array([0.125, 0.375, 0.48, 0.5])
    times = np.unique(np.r_[0, 0.25, 0.5, starts, np.minimum(starts + h, 0.5)])
    outer = simulate(model, times, 1, key)
    state = outer.factors[0, np.searchsorted(times, 0.25)]
    coupon = 100 * (
        0.15 * 0.25 - (1 / g2pp_discount_factor(model, curve, 0.25, 0.5, state) - 1)
    )
    actual = run(product)
    # The final known coupon behaves exactly like a bond of that face amount.
    # A bond lacks the .25 reset but integration_dates preserves the same grid.
    bond = run(ZeroCouponBond(coupon, 0.5))
    np.testing.assert_allclose(actual.im_posted, bond.im_posted, atol=1e-12)
    assert actual.im_posted[0] > 0 and actual.im_posted[-1] == 0
    np.testing.assert_array_equal(actual.mva_contributions, 0)
    np.testing.assert_allclose(run(product, hedge=True).im_posted, 0, atol=1e-12)


def test_conditional_bond_im_against_lognormal_quantile():
    from statistics import NormalDist

    from openxva.models import g2pp_discount_factor, g2pp_path_discounts
    from openxva.network import ClearedAgreement
    from openxva.simulation import SimulationResult

    ccp = Participant("ccp", "CCP", "ccp")
    agreement = ClearedAgreement("bond", b, ccp)
    trade = Trade("bond", ZeroCouponBond(100, 1)).between(b, ccp).under(agreement)
    book = TradeNetwork("USD", (b, ccp), (agreement,), (trade,))
    one_factor = replace(model, sigma2=0.0)
    kwargs = {"integration_dates": [0, 1], "key": key, "max_simulation_step": 1.0}

    def run(method, n_paths, inner=None):
        return network_risk(
            book,
            one_factor,
            curve,
            [0, 0.5, 1],
            im_method=method,
            funding_spreads={b.id: 0.015},
            n_paths=n_paths,
            n_inner_paths=inner,
            **kwargs,
        ).cleared_margin["bond"]

    conditional = run("conditional", 1, 16384)
    h = agreement.margin_policy.margin_period
    times = np.array([0, h, 0.5, 0.5 + h, 1])
    outer = simulate(one_factor, times, 1, key)
    midpoint_discount = g2pp_path_discounts(one_factor, curve, outer)[0, 2]
    np.testing.assert_allclose(
        conditional.mva_contributions,
        [0.015 * midpoint_discount * conditional.im_posted[1]],
    )
    np.testing.assert_array_equal(conditional.vm_received, run("pooled", 1).vm_received)
    alpha = float(one_factor.alpha1)
    sd = float(one_factor.sigma1) * np.sqrt(-np.expm1(-2 * alpha * h) / (2 * alpha))
    expected = []
    for i in [0, 2]:
        t = times[i]
        state = outer.factors[0, i]
        mean_end = state * np.exp(-alpha * h)
        # Log discounted terminal price is affine in the Gaussian endpoint.
        # Evaluate its median on the mean continuation and its 1% quantile
        # using the bond loading plus the trapezoidal short-rate loading.
        factors = outer.factors[:, : i + 2].at[0, -1].set(mean_end)
        discounts = g2pp_path_discounts(
            one_factor, curve, SimulationResult(outer.times[: i + 2], factors)
        )
        median = (
            discounts[0, -1]
            / discounts[0, -2]
            * g2pp_discount_factor(one_factor, curve, t + h, 1.0, mean_end)
        )
        loading = -np.expm1(-alpha * (1 - t - h)) / alpha + h / 2
        low = median * np.exp(-NormalDist().inv_cdf(0.99) * sd * loading)
        expected.append(
            100 * (g2pp_discount_factor(one_factor, curve, t, 1.0, state) - low)
        )
    # At 16384 samples, a Gaussian 99% quantile has about 1.3% relative SE.
    np.testing.assert_allclose(conditional.im_posted[:2], expected, rtol=0.055)
    np.testing.assert_allclose(
        run("pooled", 16384).im_posted[0], expected[0], rtol=0.055
    )
    np.testing.assert_array_equal(
        run("conditional", 1, 16384).im_posted, conditional.im_posted
    )
    for method, inner in [("invalid", None), ("conditional", None), ("conditional", 0)]:
        with pytest.raises(ValueError):
            run(method, 1, inner)
