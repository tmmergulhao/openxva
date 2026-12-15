"""Cash-settled VM and timewise simulation VaR on a clearing account."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from openxva.models.g2pp_pricing import _path_discounts
from openxva.models.g2pp_simulation import _simulate
from openxva.pricing.scenarios import bond_mtm_paths, simulated_fixings, swap_mtm_paths
from openxva.products import FixedCouponBond, InterestRateSwap, ZeroCouponBond
from openxva.simulation import SimulationGrid, SimulationResult


class ClearedMargin(NamedTuple):
    member: str
    vm_posted: Array
    vm_received: Array
    im_posted: Array
    mva_contributions: Array | None


def _payments(product, model, curve, paths, grid, fixings):
    """Yield signed contractual amounts and their settlement dates."""
    if isinstance(product, ZeroCouponBond):
        yield np.atleast_1d(product.maturity), jnp.atleast_1d(product.notional)
        return
    leg = product.fixed_leg
    amounts = (
        leg.direction * leg.notional * leg.fixed_rate * leg.schedule.accrual_fractions
    )
    if isinstance(product, FixedCouponBond):
        amounts = amounts.at[-1].add(product.redemption)
    yield np.asarray(leg.schedule.payment_times), amounts
    if isinstance(product, InterestRateSwap):
        leg = product.floating_leg
        rates = simulated_fixings(model, curve, leg, paths, grid, fixings).rates
        yield (
            np.asarray(leg.schedule.payment_times),
            (
                leg.direction
                * leg.notional
                * (rates + leg.spread)
                * leg.schedule.accrual_fractions
            ),
        )


def _initial_margin(values, discounts, cumulative_pv, start, end, confidence):
    # Express end MtM and intervening settlements in start-date currency.
    future = discounts[:, end] * values[:, end] + (
        cumulative_pv[:, end] - cumulative_pv[:, start]
    )
    losses = values[:, start] - future / discounts[:, start]
    return _loss_quantile(losses, confidence)


def _loss_quantile(losses, confidence):
    return jnp.maximum(0, jnp.quantile(losses, confidence, axis=0))


def _funding_costs(im, discounts, edges, spread):
    """Time-zero funding charge per interval on midpoint posted IM."""
    return spread * jnp.diff(edges) * (discounts * im).mean(axis=0)


def _conditional_margin(
    trades,
    member,
    model,
    curve,
    paths,
    start_indices,
    end_indices,
    start_values,
    valuation_events,
    confidence,
    n_inner_paths,
    key,
):
    """Return one conditional loss quantile per outer path and margin date."""

    def margin_for_state(
        history, start_value, inner_key, times, start, window, events, fixing_maps
    ):
        branch = _simulate(model, window, n_inner_paths, inner_key, history[start])
        discounts = _path_discounts(model, curve, branch)
        end = start + window.size - 1
        # Reuse the scenario pricers with the outer fixing history up to start.
        # Only reset states through end and the terminal MtM are read.
        branch_indices = jnp.clip(events - start, 0, window.size - 1)
        factors = jnp.where(
            (events < start)[None, :, None],
            history[events],
            branch.factors[:, branch_indices],
        )
        scenarios = SimulationResult(times[events], factors)
        grid = SimulationGrid(
            scenarios.times, jnp.array([events.size - 1]), fixing_maps
        )
        future = jnp.zeros(n_inner_paths, dtype=history.dtype)
        fixings = iter(fixing_maps)
        for trade, _ in trades:
            product = trade.product
            indices = None
            if isinstance(product, InterestRateSwap):
                indices = next(fixings)
                mtm = swap_mtm_paths(product, model, curve, scenarios, grid, indices)
            else:
                mtm = bond_mtm_paths(product, model, curve, scenarios, grid)
            pv = discounts[:, -1] * mtm[:, 0]
            for dates, amounts in _payments(
                product, model, curve, scenarios, grid, indices
            ):
                # Map contractual dates to the canonical simulation events.
                payment = jnp.asarray([valuation_events[t] for t in dates])
                offset = jnp.clip(payment - start, 0, window.size - 1)
                settled = (start < payment) & (payment <= end)
                pv += jnp.sum(
                    jnp.where(settled, amounts * discounts[:, offset], 0), axis=1
                )
            future += trade.sign(member) * pv
        return _loss_quantile(start_value - future, confidence)

    batched = jax.jit(
        jax.vmap(margin_for_state, in_axes=(0, 0, 0, None, None, None, None, None))
    )
    n_outer = paths.factors.shape[0]
    resets = [np.asarray(indices) for _, indices in trades if indices is not None]
    profiles = []
    for date, (start, end) in enumerate(zip(start_indices, end_indices, strict=True)):
        if start == end:
            profiles.append(jnp.zeros(n_outer, dtype=paths.factors.dtype))
            continue
        events = np.unique(
            np.concatenate(([end], *[r[(r >= 0) & (r <= end)] for r in resets]))
        )
        fixing_maps = tuple(
            np.where((r >= 0) & (r <= end), np.searchsorted(events, r), -1)
            for r in resets
        )
        count = 1 if start == 0 else n_outer
        keys = jax.random.split(jax.random.fold_in(key, int(start)), count)
        window = paths.times[start : end + 1]
        # Bound the number of simultaneous continuations and retain only VaR.
        batch_size = max(1, 8192 // n_inner_paths)
        batches = []
        for first in range(0, count, batch_size):
            batch = slice(first, min(first + batch_size, count))
            batches.append(
                batched(
                    paths.factors[batch],
                    start_values[batch, date],
                    keys[batch],
                    paths.times,
                    int(start),
                    window,
                    events,
                    fixing_maps,
                )
            )
        profiles.append(jnp.broadcast_to(jnp.concatenate(batches), (n_outer,)))
    return jnp.stack(profiles, axis=1)
