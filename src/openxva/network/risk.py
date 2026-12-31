"""Directional exposure and unilateral CVA from a shared simulation."""

from collections.abc import Mapping
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from openxva.credit import CreditTerms
from openxva.cva import _discounted_positive_mean, _event_schedule
from openxva.market import DiscountCurve
from openxva.models import G2ppModel, g2pp_path_discounts, simulate
from openxva.network.bookings import ClearedAgreement, Participant, Trade, TradeNetwork
from openxva.network.margin import (
    ClearedMargin,
    _conditional_margin,
    _funding_costs,
    _initial_margin,
    _payments,
)
from openxva.pricing import bond_mtm_paths, swap_mtm_paths
from openxva.products import FixedCouponBond, InterestRateSwap, ZeroCouponBond
from openxva.simulation import SimulationGrid, SimulationResult, build_simulation_grid


def trade_mtm_paths(
    trade: Trade,
    model: G2ppModel,
    initial_curve: DiscountCurve,
    paths: SimulationResult,
    grid: SimulationGrid,
    *,
    viewer: Participant | None = None,
    fixing_indices: ArrayLike | None = None,
) -> Array:
    """Return path by date clean MtM, optionally from either endpoint."""
    sign = trade.sign(viewer)
    product = trade.product
    if isinstance(product, InterestRateSwap):
        if fixing_indices is None:
            if len(grid.fixing_indices) != 1:
                raise ValueError("select the swap's fixing_indices on a portfolio grid")
            fixing_indices = grid.fixing_indices[0]
        values = swap_mtm_paths(
            product, model, initial_curve, paths, grid, fixing_indices
        )
    elif isinstance(product, (FixedCouponBond, ZeroCouponBond)):
        values = bond_mtm_paths(product, model, initial_curve, paths, grid)
    else:
        raise TypeError(f"unsupported product: {type(product).__name__}")
    return sign * values


class RiskKey(NamedTuple):
    scope: Literal["agreement", "trade"]
    id: str
    viewer: str
    counterparty: str


class DirectionalRisk(NamedTuple):
    expected_exposure: Array
    cva_contributions: Array | None  # Missing credit terms for key.counterparty.


class ParticipantXVA(NamedTuple):
    """Time-zero charges and benefits in the network currency."""

    cva: Array | None
    dva: Array | None
    mva: Array | None = 0.0

    @property
    def adjustment(self) -> Array | None:
        """Signed adjustment to clean value under the two unilateral calculations."""
        if self.cva is None or self.dva is None or self.mva is None:
            return None
        return self.dva - self.cva - self.mva


class NetworkRisk(NamedTuple):
    observation_dates: Array
    interval_times: Array
    rows: dict[RiskKey, DirectionalRisk]

    cleared_margin: dict[str, ClearedMargin]

    def participant_xva(self, participant: Participant) -> ParticipantXVA:
        """Sum over this ID's legal sets. An ID with no bookings has zero XVA.

        A missing curve makes the affected total unavailable. Under common market
        and credit assumptions, own-default benefit equals the other side's CVA.
        """
        cva = dva = jnp.zeros((), dtype=self.interval_times.dtype)
        for side, row in self.rows.items():
            losses = row.cva_contributions
            if side.viewer == participant.id:
                cva = None if cva is None or losses is None else cva + losses.sum()
            elif side.counterparty == participant.id:
                dva = None if dva is None or losses is None else dva + losses.sum()
        mva = jnp.zeros((), dtype=self.interval_times.dtype)
        for margin in self.cleared_margin.values():
            if margin.member == participant.id:
                if margin.mva_contributions is None:
                    mva = None
                    break
                mva += margin.mva_contributions.sum()
        return ParticipantXVA(cva, dva, mva)


def network_risk(
    network: TradeNetwork,
    model: G2ppModel,
    initial_curve: DiscountCurve,
    observation_dates: ArrayLike,
    *,
    integration_dates: ArrayLike,
    credit: Mapping[str, CreditTerms] | None = None,
    funding_spreads: Mapping[str, float] | None = None,
    im_method: Literal["pooled", "conditional"] = "pooled",
    n_inner_paths: int | None = None,
    n_paths: int,
    key: Array,
    max_simulation_step: float,
) -> NetworkRisk:
    """Price bilateral bookings once; EE is undiscounted, CVA is at time zero.

    Observation and integration dates are in years. Include custom hazard
    discontinuities in integration_dates. Standalone trades have no credit edge.
    Conditional IM uses n_inner_paths continuations per outer margin state.
    Pooled IM takes a single loss quantile across outer scenarios at each date.
    """
    if im_method not in ("pooled", "conditional"):
        raise ValueError("im_method must be pooled or conditional")
    if im_method == "conditional" and (
        type(n_inner_paths) is not int or n_inner_paths < 1
    ):
        raise ValueError("conditional IM requires a positive integer n_inner_paths")
    observations = np.asarray(observation_dates)
    if (
        observations.ndim != 1
        or not observations.size
        or observations[0] < 0
        or not np.isfinite(observations).all()
        or (np.diff(observations) <= 0).any()
    ):
        raise ValueError("observation dates must increase strictly and be nonnegative")
    credit = {} if credit is None else credit
    if set(credit) - {p.id for p in network.participants}:
        raise ValueError("credit terms reference an unregistered participant")
    booked = [t for t in network.trades if t.parties is not None]
    supported = (InterestRateSwap, FixedCouponBond, ZeroCouponBond)
    if any(not isinstance(t.product, supported) for t in booked):
        raise TypeError("unsupported product in bilateral bookings")
    endpoints = {p.id for t in booked for p in t.parties}
    edges, resets = _event_schedule(
        (t.product for t in booked),
        (credit[p].curve for p in endpoints if p in credit),
        integration_dates,
        max_simulation_step,
    )
    clearing = {
        t.agreement.id: t.agreement
        for t in booked
        if isinstance(t.agreement, ClearedAgreement)
    }
    spreads = {} if funding_spreads is None else funding_spreads
    if set(spreads) - {p.id for p in network.participants} or any(
        not np.isfinite(s) or s < 0 for s in spreads.values()
    ):
        raise ValueError(
            "expected nonnegative finite spreads for registered participants"
        )
    if not booked:
        return NetworkRisk(jnp.asarray(observations), jnp.asarray(edges), {}, {})
    mids = edges[:-1] + np.diff(edges) / 2
    valuations = np.union1d(observations, mids)
    starts = valuations
    ends = {
        id_: np.maximum(
            starts, np.minimum(starts + a.margin_policy.margin_period, edges[-1])
        )
        for id_, a in clearing.items()
    }
    if clearing:
        valuations = np.unique(np.concatenate([starts, edges, *ends.values()]))
    horizon = max(edges[-1], observations[-1])
    fine = np.linspace(0, horizon, int(np.ceil(horizon / max_simulation_step)) + 1)
    grid = build_simulation_grid(
        valuations, resets, extra_times=np.union1d(fine, edges)
    )
    paths = simulate(model, grid.times, n_paths, key)
    obs_idx = np.searchsorted(valuations, observations)
    mid_idx = np.searchsorted(valuations, mids)
    discounts = g2pp_path_discounts(model, initial_curve, paths)[
        :, grid.valuation_indices
    ]
    cleared_trades = {}
    settlements = {}
    net = {}
    fixings = iter(grid.fixing_indices)
    for trade in booked:
        a, b = trade.parties
        if trade.agreement is None:
            group = RiskKey("trade", trade.id, a.id, b.id)
        else:
            a, b = trade.agreement.party_a, trade.agreement.party_b
            group = RiskKey("agreement", trade.agreement.id, a.id, b.id)
        indices = next(fixings) if isinstance(trade.product, InterestRateSwap) else None
        if isinstance(trade.agreement, ClearedAgreement):
            cleared_trades.setdefault(group, []).append((trade, indices))
        if isinstance(trade.agreement, ClearedAgreement) and im_method == "pooled":
            pv = settlements.get(group, jnp.zeros_like(discounts))
            for dates, amounts in _payments(
                trade.product, model, initial_curve, paths, grid, indices
            ):
                idx = np.searchsorted(valuations, dates)
                pv = pv.at[:, idx].add(trade.sign(a) * amounts * discounts[:, idx])
            settlements[group] = pv
        values = trade_mtm_paths(
            trade,
            model,
            initial_curve,
            paths,
            grid,
            viewer=a,
            fixing_indices=indices,
        )
        net[group] = net.get(group, 0) + values
    margins = {}
    rows = {}
    edges = jnp.asarray(edges)
    for group, values in net.items():
        opposite = RiskKey(group.scope, group.id, group.counterparty, group.viewer)
        if group in cleared_trades:
            agreement = clearing[group.id]
            start_idx = np.searchsorted(valuations, starts)
            end_idx = np.searchsorted(valuations, ends[group.id])
            confidence = agreement.margin_policy.confidence
            if im_method == "conditional":
                event_indices = np.asarray(grid.valuation_indices)
                im = _conditional_margin(
                    cleared_trades[group],
                    agreement.member,
                    model,
                    initial_curve,
                    paths,
                    event_indices[start_idx],
                    event_indices[end_idx],
                    values[:, start_idx],
                    dict(zip(valuations, event_indices, strict=True)),
                    confidence,
                    n_inner_paths,
                    jax.random.fold_in(key, 1),
                )
            else:
                im = _initial_margin(
                    values,
                    discounts,
                    jnp.cumsum(settlements[group], axis=1),
                    start_idx,
                    end_idx,
                    confidence,
                )[None, :]
            vm = values[:, obs_idx]
            spread = spreads.get(group.viewer)
            costs = (
                None
                if spread is None
                else _funding_costs(
                    im[:, np.searchsorted(starts, mids)],
                    discounts[:, mid_idx],
                    edges,
                    spread,
                )
            )
            margins[group.id] = ClearedMargin(
                group.viewer,
                jnp.maximum(-vm, 0).mean(axis=0),
                jnp.maximum(vm, 0).mean(axis=0),
                im[:, np.searchsorted(starts, observations)].mean(axis=0),
                costs,
            )
            for side in (group, opposite):
                rows[side] = DirectionalRisk(
                    jnp.zeros_like(vm[0]), jnp.zeros_like(edges[:-1])
                )
            continue
        for side, signed in ((group, values), (opposite, -values)):
            ee = jnp.maximum(signed[:, obs_idx], 0).mean(axis=0)
            terms = credit.get(side.counterparty)
            losses = None
            if terms is not None:
                pd = terms.curve.default_probability(edges[:-1], edges[1:])
                losses = (
                    (1 - terms.recovery)
                    * pd
                    * _discounted_positive_mean(
                        signed[:, mid_idx], discounts[:, mid_idx]
                    )
                )
            rows[side] = DirectionalRisk(ee, losses)
    return NetworkRisk(jnp.asarray(observations), edges, rows, margins)
