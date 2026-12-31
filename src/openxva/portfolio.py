"""Single-currency netting agreements for rates trades."""

from dataclasses import dataclass

import jax

from openxva.products import (
    CapFloor,
    FixedCouponBond,
    InterestRateSwap,
    ZeroCouponBond,
    ZeroCouponBondOption,
)

RatesTrade = (
    InterestRateSwap
    | ZeroCouponBond
    | FixedCouponBond
    | CapFloor
    | ZeroCouponBondOption
)


def _fixing_times(trade: RatesTrade) -> jax.Array | None:
    """One fixing-index mapping per resetting trade, in portfolio order."""
    if isinstance(trade, InterestRateSwap):
        return trade.floating_leg.fixing_times
    if isinstance(trade, CapFloor):
        return trade.fixing_times
    return None


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class NettingSet:
    """Trades whose signed values offset on each shared scenario path."""

    trades: tuple[RatesTrade, ...]

    def __post_init__(self) -> None:
        trades = tuple(self.trades)
        if not trades:
            raise ValueError("a netting set requires at least one trade")
        if not all(isinstance(trade, RatesTrade) for trade in trades):
            raise TypeError("unsupported trade in netting set")
        object.__setattr__(self, "trades", trades)
