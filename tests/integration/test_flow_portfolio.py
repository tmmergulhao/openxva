"""Economic identities for the conditional client-flow and fee-policy experiment."""

from functools import partial
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def portfolio_module():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
        from examples import client_flow_portfolio

        yield client_flow_portfolio


@pytest.fixture(scope="module")
def books(portfolio_module):
    return portfolio_module.value_books(steps_per_year=8)


def test_flow_control_matches_unconditional_order_mix(books, portfolio_module):
    conditional = portfolio_module.order_probabilities(books, flow="responsive")
    matched = portfolio_module.order_probabilities(books, flow="matched")
    assert np.all(conditional >= 0)
    np.testing.assert_allclose(conditional.sum(axis=1), 1)
    assert np.ptp(conditional, axis=0).max() > 0.01
    unconditional = books.node_prob @ conditional
    np.testing.assert_allclose(matched, np.broadcast_to(unconditional, matched.shape))


def test_loss_and_fee_accounting(books, portfolio_module):
    # Reconstruct the uncharged cost of each signed deal with scalar cash amounts.
    # Each cap uses the prospective deal's size, tenor and prevailing annuity.
    state_order_prob = portfolio_module.order_probabilities(books, flow="responsive")
    b = list(books.book_names).index("mixed")
    rebate, cap_bp = 0.4, 0.75
    residual_pv = 0.0
    for node, node_pv in enumerate(books.state_pv):
        for order, prob in enumerate(state_order_prob[node]):
            residuals = []
            for accept in (0, 1):
                loss = (
                    books.post_cva[node, b, accept, order]
                    - books.post_cva[node, b, accept, 0]
                )
                if loss < 0:
                    fee = rebate * loss
                else:
                    fee = min(loss, cap_bp * books.order_pv01[node, order])
                residuals.append(loss - fee)
            residual_pv += node_pv * prob * (residuals[1] - residuals[0])
    report = portfolio_module.quote(
        books, inventory="mixed", flow="responsive", rebate=rebate, cap_bp=cap_bp
    )
    assert report["shift"] == pytest.approx(
        residual_pv / books.candidate_pv01, abs=1e-10
    )
    assert report["shift"] == pytest.approx(
        report["gross_shift"] - report["fee_shift"], abs=1e-10
    )
    assert report["charge"] == pytest.approx(
        report["runoff"] + report["shift"], abs=1e-10
    )


def test_fee_and_arrival_limits(books, portfolio_module):
    for inventory in books.book_names:
        report = partial(portfolio_module.quote, books, inventory=inventory)

        full = report(rebate=1)
        assert full["shift"] == pytest.approx(0, abs=1e-10)
        no_charge = report(rebate=0, cap_bp=0)
        assert no_charge["shift"] == pytest.approx(no_charge["gross_shift"], abs=1e-10)
        partially_rebated = report(rebate=0.4)
        assert partially_rebated["shift"] == pytest.approx(
            0.6 * report(rebate=0)["shift"], abs=1e-10
        )
        no_flow = report(flow="none")
        assert no_flow["gross_shift"] == pytest.approx(0, abs=1e-10)
        assert no_flow["shift"] == pytest.approx(0, abs=1e-10)


def test_competing_quotes(books, portfolio_module):
    from examples.client_flow_competition import competitive_quote

    # With complete recovery the dealer retains only its margin on each fill.
    for margin in (0.0, 0.4):
        signed = competitive_quote(books, rebate=1, margin_bp=margin)
        assert signed["residual_credit_shift"] == pytest.approx(0, abs=1e-10)
        assert signed["shift"] == pytest.approx(-signed["margin_shift"], abs=1e-10)
        if margin == 0:
            assert signed["shift"] == pytest.approx(0, abs=1e-10)

    # A price-insensitive RFQ venue thins both portfolios' event distributions
    # by the same factor. Any common commercial margin then cancels.
    rate = 0.55
    fixed = competitive_quote(books, width_bp=None, win_at_reference=rate)
    base = portfolio_module.quote(books)
    assert fixed["win_accept"] == pytest.approx(fixed["win_decline"], abs=1e-10)
    assert fixed["margin_shift"] == pytest.approx(0, abs=1e-10)
    assert fixed["shift"] == pytest.approx(rate * base["shift"], abs=1e-10)


def test_rfq_date_leaves_runoff_invariant(books, portfolio_module):
    # Splitting the same no-new-business cash flows at two possible RFQ dates
    # must give the same PV despite different survival and state-price weights.
    later = portfolio_module.value_books(steps_per_year=8, execution_years=1.0)
    for name in books.book_names:
        early_runoff = portfolio_module.quote(books, inventory=name, flow="none")[
            "runoff"
        ]
        late_runoff = portfolio_module.quote(later, inventory=name, flow="none")[
            "runoff"
        ]
        assert early_runoff == pytest.approx(late_runoff, abs=1e-10)


@pytest.fixture(scope="module")
def repeat_books(books, portfolio_module):
    later = portfolio_module.value_books(steps_per_year=8, execution_years=1)
    after_unwind = portfolio_module.value_books(
        steps_per_year=8, execution_years=1, prior_unwind=True
    )
    return books, later, after_unwind


def test_repeat_book_propagation(repeat_books):
    six, twelve, after_unwind = repeat_books
    np.testing.assert_allclose(
        twelve.bridge_pv.sum(axis=0), twelve.state_pv, atol=1e-13
    )
    assert np.all(twelve.bridge_pv >= 0)
    # Force the booked unwind on every surviving six-month path. Pricing this
    # exact same scenario from six or twelve months must give the same loss.
    j = next(i for i, order in enumerate(six.orders) if order.kind == "unwind")
    early_loss = six.pre_cva + np.einsum(
        "n,nba->ba", six.state_pv, six.post_cva[..., j]
    )
    later_loss = after_unwind.pre_cva + np.einsum(
        "n,nba->ba", after_unwind.state_pv, after_unwind.post_cva[..., 0]
    )
    np.testing.assert_allclose(early_loss, later_loss, atol=1e-13)


def test_repeated_opportunity_limits(repeat_books):
    from examples.client_flow_competition import competitive_quote, repeat_quote

    six, twelve, after_unwind = repeat_books
    recur = partial(repeat_quote, six, twelve, after_unwind)
    once = competitive_quote(twelve, cap_bp=0.75)
    disabled = recur(unwind_request=0, cap_bp=0.75)
    for field in ("runoff", "loss_shift", "credit_fee_shift", "margin_shift", "shift"):
        assert disabled[field] == pytest.approx(once[field], abs=1e-10)

    # If the dealer passes through all credit costs and earns no margin, every
    # execution covers its expected loss, regardless of intervening inventory.
    signed = recur(rebate=1, margin_bp=0)
    assert signed["shift"] == pytest.approx(0, abs=1e-10)

    # With all later orders disabled the only event left is the possible early
    # unwind. Use its signed credit cost for each book to check the whole ledger.
    rate, request = 0.55, 0.3
    first_only = recur(
        flow="none",
        unwind_request=request,
        rebate=0,
        cap_bp=0,
        margin_bp=0,
        width_bp=None,
        win_at_reference=rate,
    )
    j = next(i for i, order in enumerate(six.orders) if order.kind == "unwind")
    mixed = six.book_names.index("mixed")
    cost = six.post_cva[:, mixed, :, j] - six.post_cva[:, mixed, :, 0]
    expected = (
        request * rate * (six.state_pv @ (cost[:, 1] - cost[:, 0])) / six.candidate_pv01
    )
    assert abs(expected) > 1e-6
    assert first_only["shift"] == pytest.approx(expected, abs=1e-10)


def test_rate_independent_first_fill_mixes_successor_books(repeat_books):
    from examples.client_flow_competition import competitive_quote, repeat_quote

    _six, twelve, after_unwind = repeat_books
    filled = next(order for order in twelve.orders if order.kind == "unwind")
    smaller = next(order for order in after_unwind.orders if order.kind == "unwind")
    assert smaller.signed_notional == pytest.approx(0.5 * filled.signed_notional)
    # At constant fill odds the same fraction of paths in both books gets the
    # first unwind. A simple mixture independently checks the two-stage ledger.
    request, win = 0.3, 0.55
    policy = {"rebate": 0.5, "cap_bp": 0.75, "width_bp": None, "win_at_reference": win}
    first = repeat_quote(*repeat_books, unwind_request=request, flow="none", **policy)
    actual = repeat_quote(*repeat_books, unwind_request=request, **policy)
    baseline = competitive_quote(twelve, **policy)
    unwound = competitive_quote(after_unwind, **policy)
    fraction = request * win
    expected = (
        first["shift"]
        + (1 - fraction) * baseline["shift"]
        + fraction * unwound["shift"]
    )
    assert actual["shift"] == pytest.approx(expected, abs=1e-10)
