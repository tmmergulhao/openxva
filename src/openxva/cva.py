"""Midpoint quadrature for unilateral uncollateralized CVA under independent default."""

from collections.abc import Iterable, Sequence
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from openxva.credit import Counterparty, CreditCurve
from openxva.market import DiscountCurve
from openxva.models import G2ppModel, g2pp_path_discounts, simulate
from openxva.portfolio import RatesTrade, _fixing_times
from openxva.products import (
    CapFloor,
    InterestRateSwap,
    ZeroCouponBond,
    ZeroCouponBondOption,
)
from openxva.risk import netting_set_mtm_paths
from openxva.simulation import build_simulation_grid


class CvaResult(NamedTuple):
    """Shared interval boundaries and USD (or input currency) losses by identifier.

    Each contribution matrix has one row per legal set in input order and one
    column per default interval. Totals are positive valuation adjustments.
    """

    interval_times: Array
    contributions: dict[str, Array]

    @property
    def totals(self) -> dict[str, Array]:
        return {key: values.sum() for key, values in self.contributions.items()}


def _event_schedule(
    trades: Iterable[RatesTrade],
    curves: Iterable[CreditCurve],
    integration_dates: ArrayLike,
    max_simulation_step: float,
) -> tuple[np.ndarray, list]:
    dates = np.asarray(integration_dates)
    if (
        dates.ndim != 1
        or not dates.size
        or dates[0] != 0
        or not np.isfinite(dates).all()
        or (np.diff(dates) <= 0).any()
    ):
        raise ValueError("integration dates must increase strictly from zero")
    if not np.isfinite(max_simulation_step) or max_simulation_step <= 0:
        raise ValueError("max_simulation_step must be finite and positive")

    events = {0.0}
    resets = []
    for trade in trades:
        if isinstance(trade, ZeroCouponBond):
            events.add(float(trade.maturity))
        elif isinstance(trade, ZeroCouponBondOption):
            events.add(float(trade.expiry))
        elif isinstance(trade, CapFloor):
            events.update(trade.schedule.payment_times.tolist())
        else:
            events.update(trade.fixed_leg.schedule.payment_times.tolist())
            if isinstance(trade, InterestRateSwap):
                events.update(trade.floating_leg.schedule.payment_times.tolist())
        if (times := _fixing_times(trade)) is not None:
            resets.append(times)
            events.update(times.tolist())
    horizon = max(events)
    events.update(t for t in dates if t <= horizon)
    for curve in curves:
        events.update(
            float(t) for t in getattr(curve, "pillar_times", ()) if t <= horizon
        )
    return np.array(sorted(events)), resets


def _discounted_positive_mean(net: Array, discounts: Array) -> Array:
    return (discounts * jnp.maximum(net, 0.0)).mean(axis=0)


def unilateral_cva(
    counterparties: Sequence[Counterparty],
    model: G2ppModel,
    initial_curve: DiscountCurve,
    integration_dates: ArrayLike,
    *,
    n_paths: int,
    key: Array,
    max_simulation_step: float,
) -> CvaResult:
    """Simulate shared domestic risk-neutral factors and discount each set pathwise.

    Dates in years refine the default quadrature. Product events and available
    credit pillars are included through final maturity. For a custom curve,
    include any discontinuities of its hazard in integration_dates. The
    maximum factor step controls money-market discount integration.
    """
    parties = tuple(counterparties)
    if not parties or len({p.identifier for p in parties}) != len(parties):
        raise ValueError("supply counterparties with distinct identifiers")
    groups = [group for party in parties for group in party.netting_sets]
    edges, resets = _event_schedule(
        (t for group in groups for t in group.trades),
        (p.credit_curve for p in parties),
        integration_dates,
        max_simulation_step,
    )
    horizon = edges[-1]
    if horizon == 0:
        return CvaResult(
            jnp.asarray(edges),
            {p.identifier: jnp.zeros((len(p.netting_sets), 0)) for p in parties},
        )

    mids = edges[:-1] + np.diff(edges) / 2
    fine = np.linspace(0.0, horizon, int(np.ceil(horizon / max_simulation_step)) + 1)
    grid = build_simulation_grid(mids, resets, extra_times=np.union1d(fine, edges))
    paths = simulate(model, grid.times, n_paths, key)
    discounts = g2pp_path_discounts(model, initial_curve, paths)[
        :, grid.valuation_indices
    ]
    edges = jnp.asarray(edges)
    contributions = {}
    offset = 0
    for party in parties:
        weights = (1 - party.recovery_rate) * party.credit_curve.default_probability(
            edges[:-1], edges[1:]
        )
        rows = []
        for group in party.netting_sets:
            end = offset + sum(_fixing_times(t) is not None for t in group.trades)
            local_grid = grid._replace(fixing_indices=grid.fixing_indices[offset:end])
            net = netting_set_mtm_paths(group, model, initial_curve, paths, local_grid)
            offset = end
            rows.append(weights * _discounted_positive_mean(net, discounts))
        contributions[party.identifier] = jnp.stack(rows)
    return CvaResult(edges, contributions)
