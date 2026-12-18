"""Synthetic USD swap inventory for the flow-aware MVA experiment."""

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from openxva.market import PillarCurve
from openxva.models import G2ppModel
from openxva.network import (
    CCPMarginPolicy,
    ClearedAgreement,
    Participant,
    Trade,
    TradeNetwork,
    network_risk,
)
from openxva.pricing import swap_present_value
from openxva.products import FixedLeg, Fixings, FloatingLeg, InterestRateSwap, Schedule

PILLARS = (0.5, 1, 2, 3, 5, 7, 10)
ZERO_RATES = (0.037, 0.0355, 0.034, 0.0335, 0.034, 0.035, 0.036)
FUNDING_SPREAD = 0.015

# Effective year, final payment year, signed USD millions, annual coupon in bp.
# Positive size means the clearing member receives fixed.
INVENTORY = (
    (0, 1, 80, 375),
    (0, 1, -55, 410),
    (0, 1, -30, 333),
    (0, 2, 65, 395),
    (0, 2, 25, 327),
    (0, 2, -70, 374),
    (0.5, 2, -25, 352),
    (0, 3, 55, 305),
    (0, 3, -40, 321),
    (0, 3, -35, 379),
    (1, 3, 30, 354),
    (0.5, 3, 20, 362),
    (0, 5, 50, 385),
    (0, 5, -65, 418),
    (0, 5, 35, 318),
    (0, 5, -25, 293),
    (1, 5, -30, 342),
    (2, 5, 25, 360),
    (0, 7, -45, 365),
    (0, 7, 30, 426),
    (0, 7, 35, 301),
    (0.5, 7, -25, 359),
    (2, 7, 15, 381),
    (0, 10, 25, 408),
    (0, 10, -30, 310),
    (0, 10, 20, 373),
    (0, 10, -15, 325),
    (1, 10, 30, 389),
    (1, 10, -25, 355),
    (2, 10, -10, 375),
)


def build_portfolio() -> TradeNetwork:
    """Book the member side of 30 novated swaps in one USD house account."""
    member = Participant("desk", "USD rates desk", "dealer")
    ccp = Participant("ccp", "Synthetic clearing house", "ccp")
    account = ClearedAgreement("USD-house", member, ccp, CCPMarginPolicy())
    trades = []
    for index, (start, end, size, coupon_bp) in enumerate(INVENTORY, 1):
        payments = np.arange(start + 0.5, end + 0.5, 0.5)
        schedule = Schedule(
            payments - 0.5, payments, payments, np.full_like(payments, 0.5)
        )
        notional = abs(size) * 1e6
        swap = InterestRateSwap(
            FixedLeg(schedule, notional, coupon_bp * 1e-4, 1),
            FloatingLeg(schedule, schedule.accrual_starts, notional, 0.0, -1),
        )
        parties = (member, ccp) if size > 0 else (ccp, member)
        trades.append(Trade(f"IRS-{index:02}", swap).between(*parties).under(account))
    return TradeNetwork("USD", (member, ccp), (account,), tuple(trades))


def rates_model() -> G2ppModel:
    """Use the synthetic G2++ dynamics of the cleared portfolio example."""
    return G2ppModel(0.1, 0.3, 0, 0, 0.01, 0.008, -0.3, 0, 0)


def opening_risk(book: TradeNetwork) -> tuple[jax.Array, jax.Array]:
    """Return signed trade PVs and trade-by-zero-pillar deltas in USD/bp."""
    member = book.agreements[0].member
    base = PillarCurve(PILLARS, ZERO_RATES, "zero_rate")
    # Today's first reset is already known. A pillar shock cannot change it.
    reset = (1 / base.discount(0.5) - 1) / 0.5
    fixings = []
    for trade in book.trades:
        known = trade.product.floating_leg.fixing_times == 0
        fixings.append(Fixings(jnp.where(known, reset, 0.0), known))

    def values(rates: jax.Array) -> jax.Array:
        curve = PillarCurve(PILLARS, rates, "zero_rate")
        return jnp.stack(
            [
                trade.sign(member)
                * swap_present_value(trade.product, 0.0, curve, history)
                for trade, history in zip(book.trades, fixings, strict=True)
            ]
        )

    return values(base.quotes), jax.jacfwd(values)(base.quotes) * 1e-4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--margin", choices=("pooled", "conditional"))
    parser.add_argument("--outer", type=int, default=512)
    parser.add_argument("--inner", type=int, default=512)
    parser.add_argument("--seed", type=int, default=8)
    args = parser.parse_args()
    book = build_portfolio()
    account = book.agreements[0]
    pv, delta = opening_risk(book)
    parallel = delta.sum(axis=1)
    gross = jnp.abs(parallel).sum()
    ratio = abs(parallel.sum()) / gross
    notional = sum(float(t.product.fixed_leg.notional) for t in book.trades)
    print(f"{account.id} | {len(book.trades)} swaps | USD {notional:,.0f} gross")
    print(f"Clean PV USD {pv.sum():,.2f}")
    print(
        f"Parallel +1 bp | net {parallel.sum():+,.2f} | gross {gross:,.2f} | {ratio:.3%}"
    )
    print("Zero pillar (years)    Signed USD/bp")
    for tenor, amount in zip(PILLARS, delta.sum(axis=0), strict=True):
        print(f"{tenor:>19g}    {amount:>+13,.2f}")
    if not ratio < 0.01:
        raise ValueError("Opening net parallel sensitivity must be under 1% of gross")
    if args.margin is None:
        return

    dates = np.arange(0.0, 10.5, 0.5)
    risk = network_risk(
        book,
        rates_model(),
        PillarCurve(PILLARS, ZERO_RATES, "zero_rate"),
        dates,
        integration_dates=dates,
        funding_spreads={account.member.id: FUNDING_SPREAD},
        im_method=args.margin,
        n_inner_paths=args.inner if args.margin == "conditional" else None,
        n_paths=args.outer,
        key=jax.random.key(args.seed),
        max_simulation_step=1 / 12,
    )
    margin = risk.cleared_margin[account.id]
    print(f"Runoff | {args.margin} | {account.margin_policy}")
    for year, im in zip(dates, margin.im_posted, strict=True):
        print(f"Year {year:4.1f} | mean IM USD {im:,.2f}")
    print(f"Member MVA cost USD {risk.participant_xva(account.member).mva:,.2f}")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main()
