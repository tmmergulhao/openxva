"""Single-currency netting agreements for rates trades."""

from dataclasses import dataclass

import jax

from openxva.products import FixedCouponBond, InterestRateSwap, ZeroCouponBond

RatesTrade = InterestRateSwap | ZeroCouponBond | FixedCouponBond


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
