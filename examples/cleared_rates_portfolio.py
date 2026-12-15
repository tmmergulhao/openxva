"""Compare pooled and conditional IM on a synthetic 30-trade USD clearing account.

Run with: JAX_ENABLE_X64=1 uv run python examples/cleared_rates_portfolio.py
Trade sizes are signed USD millions from the member's perspective. A positive
swap size receives fixed. Schedules use annual year fractions.
"""

import argparse

import jax
import numpy as np

from openxva.market import PillarCurve
from openxva.models import G2ppModel
from openxva.network import (
    ClearedAgreement,
    Participant,
    Trade,
    TradeNetwork,
    network_risk,
)
from openxva.products import (
    FixedCouponBond,
    FixedLeg,
    FloatingLeg,
    InterestRateSwap,
    Schedule,
    ZeroCouponBond,
)


def annual_schedule(start: int, maturity: int) -> Schedule:
    ends = np.arange(start + 1, maturity + 1, dtype=float)
    return Schedule(ends - 1, ends, ends, np.ones_like(ends))


def build_portfolio() -> TradeNetwork:
    member = Participant("dealer", "USD dealer", "dealer")
    ccp = Participant("ccp", "USD clearing house", "ccp")
    account = ClearedAgreement("USD-rates", member, ccp)
    trades = []

    def book(label, product, size):
        endpoints = (member, ccp) if size > 0 else (ccp, member)
        trades.append(Trade(label, product).between(*endpoints).under(account))

    # Maturity in years, signed face in USD millions.
    zeros = [
        (1, 8),
        (1, -5),
        (2, 12),
        (2, -7),
        (3, 6),
        (3, -11),
        (4, 14),
        (4, -8),
        (5, 9),
        (5, -4),
        (6, 7),
        (6, -10),
        (7, 13),
        (7, -6),
        (8, -12),
        (8, 5),
        (10, 15),
        (10, -7),
    ]
    for i, (maturity, size) in enumerate(zeros, 1):
        book(f"zero-{i:02}", ZeroCouponBond(abs(size) * 1e6, maturity), size)

    # Maturity, signed face, annual coupon.
    bonds = [
        (2, 6, 0.025),
        (2, -4, 0.045),
        (3, 8, 0.035),
        (3, -6, 0.02),
        (4, -9, 0.05),
        (4, 5, 0.03),
        (5, 7, 0.0425),
        (5, -3, 0.0275),
    ]
    for i, (maturity, size, coupon) in enumerate(bonds, 1):
        face = abs(size) * 1e6
        leg = FixedLeg(annual_schedule(0, maturity), face, coupon, 1)
        book(f"coupon-{i:02}", FixedCouponBond(leg, face), size)

    # Effective year, maturity, signed notional, annual fixed rate.
    swaps = [
        (0, 2, 20, 0.0325),
        (0, 3, -15, 0.04),
        (1, 3, 12, 0.035),
        (2, 5, -18, 0.0375),
    ]
    for i, (start, maturity, size, rate) in enumerate(swaps, 1):
        schedule = annual_schedule(start, maturity)
        notional = abs(size) * 1e6
        fixed = FixedLeg(schedule, notional, rate, 1)
        floating = FloatingLeg(schedule, schedule.accrual_starts, notional, 0.0, -1)
        book(f"swap-{i:02}", InterestRateSwap(fixed, floating), size)
    return TradeNetwork("USD", (member, ccp), (account,), tuple(trades))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer", type=int, default=512)
    parser.add_argument("--inner", type=int, default=512)
    parser.add_argument("--seed", type=int, default=8)
    args = parser.parse_args()
    book = build_portfolio()
    member = book.participants[0]
    model = G2ppModel(0.1, 0.3, 0, 0, 0.01, 0.008, -0.3, 0, 0)
    curve = PillarCurve([1, 3, 5, 10], [0.03, 0.032, 0.034, 0.036], "zero_rate")
    dates = [0.0, 1.0, 3.0, 5.0, 7.0, 10.0]
    inputs = {
        "integration_dates": np.arange(11.0),
        "key": jax.random.key(args.seed),
        "n_paths": args.outer,
        "max_simulation_step": 1 / 12,
        "funding_spreads": {member.id: 0.015},
    }
    results = []
    for method in ("pooled", "conditional"):
        risk = network_risk(
            book,
            model,
            curve,
            dates,
            im_method=method,
            n_inner_paths=args.inner if method == "conditional" else None,
            **inputs,
        )
        results.append(
            (
                np.asarray(risk.cleared_margin["USD-rates"].im_posted),
                float(risk.participant_xva(member).mva),
            )
        )
    print("Year     Pooled IM (USD)    Conditional IM (USD)")
    for year, pooled, conditional in zip(
        dates, results[0][0], results[1][0], strict=True
    ):
        print(f"{year:4.0f} {pooled:18,.0f} {conditional:23,.0f}")
    print(f"MVA  {results[0][1]:18,.0f} {results[1][1]:23,.0f}")


if __name__ == "__main__":
    main()
