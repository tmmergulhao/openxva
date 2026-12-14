"""Conditional CVA for stylised client RFQs, with cash fees on execution.

Amounts are fractions of the $100m candidate notional. The dealer pays fixed
on positive notionals. Clean swaps have semiannual resets/payments on aligned
dates and a single projection/discount curve. All positions face the same
uncollateralised client. Default is independent of rates with 40% recovery.
"""

from dataclasses import dataclass
from itertools import product
from math import comb, isfinite

import numpy as np

from openxva.credit import PiecewiseFlatHazardCurve
from openxva.market import PillarCurve

if __package__:
    from .client_flow_cva import _bonds, _state_prices, _tree
else:  # Direct script execution from examples/.
    from client_flow_cva import _bonds, _state_prices, _tree


@dataclass(frozen=True)
class Swap:
    maturity: float  # years from today
    signed_notional: float
    coupon: float


# Residual maturities as of today, just after a common reset.
UNWIND_TARGET = Swap(4, -0.80, 0.031)
MIXED = (Swap(2.5, +0.70, 0.036), UNWIND_TARGET, Swap(7, +0.40, 0.0245))
BOOKS = {
    "mixed": MIXED,
    "payer": (*MIXED, Swap(6, +0.80, 0.035)),
    "receiver": (*MIXED, Swap(6, -0.80, 0.028)),
}


@dataclass(frozen=True)
class Order:
    kind: str
    tenor_years: float  # remaining at execution
    signed_notional: float  # dealer pay-fixed positive, including unwind offset
    label: str


@dataclass(frozen=True)
class ConditionalBooks:
    book_names: tuple[str, ...]
    orders: tuple[Order, ...]
    pre_cva: np.ndarray  # (book, accept), time-zero cash
    post_cva: (
        np.ndarray
    )  # (node, book, accept, order), cash at RFQ conditional on survival
    state_pv: np.ndarray  # discounted survival state prices at RFQ
    node_prob: np.ndarray  # risk-neutral state probabilities at RFQ
    par_move_bp: np.ndarray  # spot 5y par minus initial forward-start 5y par
    order_pv01: np.ndarray  # (node, order), one bp on the remaining order
    candidate_pv01: float
    survival: float
    bridge_pv: np.ndarray | None = (
        None  # joint six-/12-month states, PV on survival to year one
    )


def _swap_value(swap, period, float_legs, annuity_legs):
    col = max(round(2 * swap.maturity) - period, 0)
    return swap.signed_notional * (
        float_legs[..., col] - swap.coupon * annuity_legs[..., col]
    )


def _orders(execution_years, prior_unwind, full_termination):
    new = tuple(
        Order("new", tenor, sign * size, f"{tenor}y {side} ${size * 100:g}m")
        for tenor, (side, sign), size in product(
            (2, 5), (("pay", 1), ("receive", -1)), (0.25, 0.75)
        )
    )
    if full_termination and prior_unwind:
        return (Order("none", 0.0, 0.0, "no RFQ"), *new)
    fraction = 1.0 if full_termination else (0.25 if prior_unwind else 0.5)
    unwind = Order(
        "unwind",
        UNWIND_TARGET.maturity - execution_years,
        -fraction * UNWIND_TARGET.signed_notional,
        "terminate 4y receiver" if full_termination else "half-unwind 4y receiver",
    )
    return (Order("none", 0.0, 0.0, "no RFQ"), *new, unwind)


def value_books(
    steps_per_year: int = 16,
    hazard: float = 0.02,
    execution_years: float = 0.5,
    prior_unwind: bool = False,
    full_termination: bool = False,
) -> ConditionalBooks:
    """Integrate each book conditional on one RFQ date, either six or 12 months.

    The RFQ coincides with a coupon reset. This makes the execution node a
    sufficient market state for the remaining book. In between coupon dates,
    preserve the last reset node for the first unpaid floating coupon.
    prior_unwind assumes a clean cash-settled half-unwind on survival at six
    months. It affects exposure only after that date. Its execution fee is
    accounted for by the caller. Full termination removes the entire target and precludes a second termination.
    """
    if type(steps_per_year) is not int or steps_per_year <= 0 or steps_per_year % 4:
        raise ValueError("steps_per_year must be a positive multiple of four")
    if execution_years not in (0.5, 1.0):
        raise ValueError("execution_years must be 0.5 or 1")
    if prior_unwind and execution_years != 1.0:
        raise ValueError("prior_unwind requires a one-year RFQ date")
    if not isfinite(hazard) or hazard < 0:
        raise ValueError("hazard must be nonnegative and finite")
    dt = 1 / steps_per_year
    half_year = steps_per_year // 2
    execution = int(execution_years * steps_per_year)
    end = 7 * steps_per_year
    payments = np.arange(half_year, end + 1, half_year)
    times = np.arange(end + 1) * dt
    curve = PillarCurve([0.5, 2, 5, 7], [0.027, 0.029, 0.0315, 0.0325], "zero_rate")
    initial = np.asarray(curve.discount(times), dtype=float)
    discounts = _tree(initial, dt)
    bonds = _bonds(discounts, payments)
    orders = _orders(execution_years, prior_unwind, full_termination)
    first = execution // half_year
    candidate_annuity = 0.5 * initial[payments[:10]].sum()
    candidate_coupon = (1 - initial[5 * steps_per_year]) / candidate_annuity
    candidate = Swap(5, 1.0, candidate_coupon)

    # For the unwind, the two sides exchange clean MtM immediately. The remaining
    # book loses half the original coupons. A new order instead fixes at spot par.
    order_coupons = np.zeros((execution + 1, len(orders)))
    order_pv01 = np.zeros_like(order_coupons)
    maturities = [execution_years + order.tenor_years for order in orders]
    for j, order in enumerate(orders[1:], 1):
        stop = round(2 * maturities[j])
        annuity = 0.5 * bonds[execution][:, first:stop].sum(axis=1)
        order_pv01[:, j] = abs(order.signed_notional) * annuity * 1e-4
        if order.kind == "unwind":
            order_coupons[:, j] = UNWIND_TARGET.coupon
        else:
            order_coupons[:, j] = (1 - bonds[execution][:, stop - 1]) / annuity
    tenor_index = next(j for j, order in enumerate(orders) if order.tenor_years == 5)
    forward_tenor_payments = payments[first : first + 10]
    forward_par = (initial[execution] - initial[forward_tenor_payments[-1]]) / (
        0.5 * initial[forward_tenor_payments].sum()
    )
    par_move_bp = (order_coupons[:, tenor_index] - forward_par) * 1e4

    credit = PiecewiseFlatHazardCurve([7.0], [hazard])
    survival = float(credit.survival_probability(execution_years))
    starts = np.arange(0, end, 2)
    since_origin = (starts - np.where(starts >= execution, execution, 0)) * dt
    loss_mass = 0.6 * np.asarray(
        credit.default_probability(since_origin, since_origin + 2 * dt)
    )
    pre = np.zeros((len(BOOKS), 2))
    post = np.zeros((execution + 1, len(BOOKS), 2, len(orders)))
    notionals = np.array([order.signed_notional for order in orders])
    for period, payment in enumerate(payments):
        reset = payment - half_year
        before_rfq = reset < execution
        to_reset = _state_prices(0 if before_rfq else execution, reset, discounts)
        for t in range(reset + 1, payment, 2):
            descendants = np.arange(reset + 1)[:, None] + np.arange(t - reset + 1)
            remaining = bonds[t][:, period:]
            annuities = 0.5 * np.cumsum(remaining, axis=1)
            first_float = remaining[:, 0][descendants] / bonds[reset][:, period, None]

            # One pair of legs per distinct maturity, per reset/valuation node.
            # Maturity index zero allows matured trades to contribute exactly zero.
            annuity_legs = np.concatenate(
                (np.zeros((*descendants.shape, 1)), annuities[descendants]), axis=-1
            )
            float_legs = np.concatenate(
                (
                    np.zeros((*descendants.shape, 1)),
                    first_float[..., None] - remaining[descendants],
                ),
                axis=-1,
            )

            legs = period, float_legs, annuity_legs
            existing = np.stack(
                [sum(_swap_value(s, *legs) for s in book) for book in BOOKS.values()]
            )
            if prior_unwind and reset >= half_year:
                existing -= (1.0 if full_termination else 0.5) * _swap_value(
                    UNWIND_TARGET, *legs
                )
            base = np.stack(
                [existing, existing + _swap_value(candidate, *legs)], axis=1
            )
            from_reset = _state_prices(reset, t, discounts)
            order_cols = np.maximum(
                np.rint(2 * np.array(maturities)).astype(int) - period, 0
            )
            for k, reset_prices in enumerate(to_reset):
                sl = slice(k, k + len(reset_prices))
                weights = reset_prices[:, None] * from_reset[sl] * loss_mass[t // 2]
                if before_rfq:
                    pre += np.einsum("ij,baij->ba", weights, np.maximum(base, 0))
                    continue
                order_value = notionals * (
                    float_legs[sl][..., order_cols]
                    - order_coupons[k] * annuity_legs[sl][..., order_cols]
                )
                exposure = np.maximum(base[:, :, sl, :, None] + order_value, 0)
                post[k] += np.einsum("ij,baijo->bao", weights, exposure)
    node_prob = np.array(
        [comb(execution, k) / 2**execution for k in range(execution + 1)]
    )
    bridge_pv = None
    if execution_years == 1:
        six_month_prices = _state_prices(0, half_year, discounts)[0]
        conditional_prices = _state_prices(half_year, execution, discounts)
        bridge_pv = np.zeros((half_year + 1, execution + 1))
        for i, row in enumerate(conditional_prices):
            bridge_pv[i, i : i + len(row)] = survival * six_month_prices[i] * row
    return ConditionalBooks(
        tuple(BOOKS),
        orders,
        pre,
        post,
        survival * _state_prices(0, execution, discounts)[0],
        node_prob,
        par_move_bp,
        order_pv01,
        candidate_annuity * 1e-4,
        survival,
        bridge_pv,
    )


def order_probabilities(
    values: ConditionalBooks, flow: str = "responsive"
) -> np.ndarray:
    """Synthetic RFQ law conditional on survival, prior to wins/losses.

    The six- and 12-month scenarios each have one opportunity. The probabilities
    below apply at that opportunity; they are not annual arrival intensities.
    """
    move = values.par_move_bp
    request = 0.45 + 0.30 * np.tanh(abs(move) / 90)
    # Dealer is more likely to receive fixed when rates have risen.
    receive = 0.6 + 0.25 * np.tanh(move / 75)
    probs = np.zeros((len(move), len(values.orders)))
    probs[:, 0] = 1 - request
    for j, order in enumerate(values.orders[1:], 1):
        if order.kind == "unwind":
            probs[:, j] = request * 0.20
        else:
            size = 0.65 if abs(order.signed_notional) == 0.25 else 0.35
            tenor = 0.60 if order.tenor_years == 2 else 0.40
            direction = receive if order.signed_notional < 0 else 1 - receive
            probs[:, j] = request * 0.80 * size * tenor * direction
    probs[:, 0] = 1 - probs[:, 1:].sum(axis=1)
    if flow == "matched":
        return np.broadcast_to(values.node_prob @ probs, probs.shape).copy()
    if flow == "none":
        probs.fill(0)
        probs[:, 0] = 1
    elif flow != "responsive":
        raise ValueError("flow must be responsive, matched or none")
    return probs


def credit_fees(
    cost: np.ndarray, order_pv01: np.ndarray, rebate: float, cap_bp: float | None
) -> np.ndarray:
    """Cash fee, with a fraction of credit savings rebated and optional positive cap."""
    if not 0 <= rebate <= 1:
        raise ValueError("rebate must lie in [0, 1]")
    if cap_bp is not None and (not isfinite(cap_bp) or cap_bp < 0):
        raise ValueError("cap_bp must be nonnegative and finite")
    positive = np.maximum(cost, 0)
    if cap_bp is not None:
        positive = np.minimum(positive, cap_bp * order_pv01)
    return positive + rebate * np.minimum(cost, 0)


def quote(
    values: ConditionalBooks,
    inventory: str = "mixed",
    flow: str = "responsive",
    rebate: float = 0.5,
    cap_bp: float | None = None,
) -> dict[str, float]:
    """Expected-cost benchmark with all requested orders filled at their fee."""
    b = values.book_names.index(inventory)
    probs = order_probabilities(values, flow)
    post = values.post_cva[:, b]
    fee = credit_fees(post - post[..., :1], values.order_pv01[:, None], rebate, cap_bp)
    losses = post[:, 1] - post[:, 0]
    runoff = (
        values.pre_cva[b, 1] - values.pre_cva[b, 0] + values.state_pv @ losses[:, 0]
    )
    gross = values.state_pv @ ((probs * (losses - losses[:, :1])).sum(axis=1))
    revenue = values.state_pv @ ((probs * (fee[:, 1] - fee[:, 0])).sum(axis=1))
    amounts = {
        "runoff": runoff,
        "gross_shift": gross,
        "fee_shift": revenue,
        "shift": gross - revenue,
        "charge": runoff + gross - revenue,
    }
    return {key: float(value / values.candidate_pv01) for key, value in amounts.items()}
