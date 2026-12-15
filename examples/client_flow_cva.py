"""One future swap and the credit component of today's break-even quote.

Run: JAX_ENABLE_X64=1 uv run python examples/client_flow_cva.py --steps 24
Amounts are per unit notional, reported as upfront PV / clean swap PV01 in bp.
The future order is exogenous and fees settle in cash at execution, on survival.
Only the later fee is floored. All swaps share one unsecured netting agreement.
The tree fits a flat 3% curve. Default is independent with 40% recovery.
Each pair of tree steps is a default interval valued at its midpoint.
"""

import argparse

import numpy as np

from openxva.credit import PiecewiseFlatHazardCurve
from openxva.market import PillarCurve


def _state_prices(start, stop, discounts):
    """Discounted probabilities from each start node to its reachable descendants."""
    weights = np.ones((start + 1, 1))
    origins = np.arange(start + 1)[:, None]
    for t in range(start, stop):
        nodes = origins + np.arange(t - start + 1)
        branch = 0.5 * discounts[t][nodes] * weights
        weights = np.pad(branch, ((0, 0), (0, 1))) + np.pad(branch, ((0, 0), (1, 0)))
    return weights


def _tree(curve_discounts, dt):
    """Equal-probability Ho-Lee lattice with 1% annual absolute rate volatility."""
    prices = np.ones(1)
    discounts = []
    for t, target in enumerate(curve_discounts[1:]):
        rates = (2 * np.arange(t + 1) - t) * 0.01 * np.sqrt(dt)
        discount = np.exp(-rates * dt)
        discount *= target / (prices @ discount)
        discounts.append(discount)
        branch = 0.5 * prices * discount
        prices = np.pad(branch, (1, 0)) + np.pad(branch, (0, 1))
    return discounts


def _bonds(discounts, payments):
    """At every date/node, price unit bonds for each outstanding coupon date."""
    bonds = [np.full((t + 1, len(payments)), np.nan) for t in range(len(discounts) + 1)]
    for col, maturity in enumerate(payments):
        price = np.ones(maturity + 1)
        bonds[maturity][:, col] = price
        for t in reversed(range(maturity)):
            price = discounts[t] * (price[:-1] + price[1:]) / 2
            bonds[t][:, col] = price
    return bonds


def experiment(
    steps_per_year: int = 24,
    hazard: float = 0.02,
    arrival: float = 0.6,
    opposite: float = 0.75,
    existing_coupon_shift: float = 0.0,
) -> list[dict[str, float]]:
    """Compare conditional fee rules. Coupon shift is a decimal annual rate.

    'opposite' is the probability of a receive-fixed order given a return.
    'fee_shift' is the accept-minus-decline PV of future zero-floored fees.
    'gross_shift' is the change in marginal loss relative to runoff. 'full_shift'
    and 'floor_shift' also deduct the respective change in fee revenue.
    """
    if steps_per_year <= 0 or steps_per_year % 4:
        raise ValueError("steps_per_year must be a positive multiple of four")
    if not (0 <= arrival <= 1 and 0 <= opposite <= 1):
        raise ValueError("flow probabilities must lie in [0, 1]")
    dt = 1 / steps_per_year
    end = 5 * steps_per_year
    execution = steps_per_year // 2  # semiannual coupon/reset date
    payments = np.arange(execution, end + 1, execution)
    times = np.arange(end + 1) * dt
    curve = PillarCurve([1.0, 5.0], [0.03, 0.03], "zero_rate")
    initial = np.asarray(curve.discount(times), dtype=float)
    discounts = _tree(initial, dt)
    bonds = _bonds(discounts, payments)
    annuity = 0.5 * initial[payments].sum()
    initial_coupon = (1 - initial[-1]) / annuity
    outstanding = bonds[execution][:, 1:]
    future_coupon = (1 - outstanding[:, -1]) / (0.5 * outstanding.sum(axis=1))

    credit = PiecewiseFlatHazardCurve([5.0], [hazard])
    survival = float(credit.survival_probability(0.5))
    # Flat intensity is memoryless. Use conditional default masses from execution
    # onwards so the later dealer quotes conditional on the client being alive.
    starts = np.arange(0, end, 2)
    elapsed = (starts - np.where(starts >= execution, execution, 0)) * dt
    loss_mass = 0.6 * np.asarray(credit.default_probability(elapsed, elapsed + 2 * dt))
    inventory = np.arange(-2, 2.25, 0.25)
    # Axes: inventory, accept (0/1), future order (none/pay/receive).
    pre = np.zeros((len(inventory), 2))
    post = np.zeros((execution + 1, len(inventory), 2, 3))
    for period, payment in enumerate(payments):
        reset = payment - execution
        origin = execution if reset >= execution else 0
        to_reset = _state_prices(origin, reset, discounts)
        for t in range(reset + 1, payment, 2):
            # Joint state prices retain the last reset node for the unpaid fixing.
            descendants = np.arange(reset + 1)[:, None] + np.arange(t - reset + 1)
            remaining = bonds[t][:, period:]
            fixed_annuity = (0.5 * remaining.sum(axis=1))[descendants]
            # Locked first floating coupon plus the telescoping later forwards.
            float_pv = (
                remaining[:, 0][descendants] / bonds[reset][:, period, None]
                - remaining[:, -1][descendants]
            )
            candidate = float_pv - initial_coupon * fixed_annuity
            existing = candidate - existing_coupon_shift * fixed_annuity
            from_reset = _state_prices(reset, t, discounts)
            for k, reset_prices in enumerate(to_reset):
                # k is the node where the new coupon and conditional fee are set.
                sl = slice(k, k + len(reset_prices))
                weights = reset_prices[:, None] * from_reset[sl]
                loss_weights = weights * loss_mass[t // 2]
                book = inventory[:, None, None] * existing[sl]
                for accept in (0, 1):
                    base = book + accept * candidate[sl]
                    if reset < execution:
                        pre[:, accept] += (loss_weights * np.maximum(base, 0)).sum(
                            axis=(1, 2)
                        )
                        continue
                    future = float_pv[sl] - future_coupon[k] * fixed_annuity[sl]
                    for j, direction in enumerate((0, 1, -1)):
                        exposure = np.maximum(base + direction * future, 0)
                        post[k, :, accept, j] += (loss_weights * exposure).sum(
                            axis=(1, 2)
                        )

    # post is in execution-date cash conditional on survival. Discount both losses
    # and fees back with the same survival-weighted state prices.
    state_pv = survival * _state_prices(0, execution, discounts)[0]
    order_prob = np.array([1 - arrival, arrival * (1 - opposite), arrival * opposite])
    marginal_losses = post[:, :, 1, :] - post[:, :, 0, :]
    runoff = pre[:, 1] - pre[:, 0] + state_pv @ marginal_losses[:, :, 0]
    flow_cost = pre[:, 1] - pre[:, 0] + state_pv @ (marginal_losses @ order_prob)
    signed_fees = post - post[..., :1]
    floored_fees = np.maximum(signed_fees, 0)
    signed_revenue = state_pv @ (
        (signed_fees[:, :, 1] - signed_fees[:, :, 0]) @ order_prob
    )
    floor_revenue = state_pv @ (
        (floored_fees[:, :, 1] - floored_fees[:, :, 0]) @ order_prob
    )
    results = {
        "runoff": runoff,
        "gross_shift": flow_cost - runoff,
        "fee_shift": floor_revenue,
        "full_shift": flow_cost - signed_revenue - runoff,
        "floor_shift": flow_cost - floor_revenue - runoff,
    }
    return [
        {
            "inventory": float(b),
            **{
                name: float(values[i] / (annuity * 1e-4))
                for name, values in results.items()
            },
        }
        for i, b in enumerate(inventory)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=24, help="rate steps per year")
    parser.add_argument("--arrival", type=float, default=0.6)
    parser.add_argument("--opposite", type=float, default=0.75)
    parser.add_argument("--hazard", type=float, default=0.02)
    parser.add_argument("--existing-coupon-shift-bp", type=float, default=0.0)
    args = parser.parse_args()
    rows = experiment(
        args.steps,
        args.hazard,
        args.arrival,
        args.opposite,
        args.existing_coupon_shift_bp * 1e-4,
    )
    print("Inventory in units of today's payer. All other columns in swap-rate bp.")
    print("inventory   runoff   gross shift   fee shift   full shift   floor shift")
    for row in rows:
        print(
            "{inventory:9.2f} {runoff:8.3f} {gross_shift:13.3f} {fee_shift:11.3f} "
            "{full_shift:12.3f} {floor_shift:13.3f}".format(**row)
        )


if __name__ == "__main__":
    import jax

    jax.config.update("jax_enable_x64", True)
    main()
