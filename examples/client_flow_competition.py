"""Quote today's swap given competition for subsequent client orders.

Run from the repository root with JAX_ENABLE_X64=1 uv run python
examples/client_flow_competition.py --steps 24. Quote differences are upfront
cash PV divided by the clean PV01 of today's proposed swap. Positive is a cost
to the dealer. Future fees are cash transfers on execution.
"""

import argparse

import numpy as np

if __package__:
    from .client_flow_portfolio import (
        ConditionalBooks,
        credit_fees,
        order_probabilities,
        value_books,
    )
else:
    from client_flow_portfolio import (
        ConditionalBooks,
        credit_fees,
        order_probabilities,
        value_books,
    )


def _deal_terms(
    values: ConditionalBooks,
    inventory: str = "mixed",
    rebate: float = 0.5,
    cap_bp: float | None = None,
    width_bp: float | None = 1.0,
    margin_bp: float = 0.4,
    reference_credit_bp: float = 0.5,
    win_at_reference: float = 0.55,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return runoff bp, state/decision/order win odds (as probabilities) and cash economics.

    A rival new-swap quote includes the same ordinary margin. On an unwind,
    the client chooses whether to accept the existing dealer's terms or keep
    the swap. The benchmark is then a client reservation charge. width_bp is
    the bp increase that lowers new-trade log-odds by one. Unwinds have twice
    that width and earn half the ordinary net execution margin. These are
    scenario inputs. None gives constant fill odds for every request.
    """
    if width_bp is not None and not (np.isfinite(width_bp) and width_bp > 0):
        raise ValueError("width_bp must be positive and finite")
    if (
        not 0 < win_at_reference < 1
        or not np.isfinite([margin_bp, reference_credit_bp]).all()
    ):
        raise ValueError("invalid fill probability or fee parameters")

    book = values.book_names.index(inventory)
    post = values.post_cva[:, book]
    base = post[:, :, 0]
    state = values.state_pv
    runoff = (
        np.diff(values.pre_cva[book]).item() + state @ (base[:, 1] - base[:, 0])
    ) / values.candidate_pv01
    # Drop the no-RFQ event. All other events, including unwind, have a PV01.
    cost = post[:, :, 1:] - base[:, :, None]
    pv01 = values.order_pv01[:, None, 1:]
    fee = credit_fees(cost, pv01, rebate, cap_bp)
    unwind = np.array([order.kind == "unwind" for order in values.orders[1:]])
    win = np.full_like(cost, win_at_reference)
    if width_bp is not None:
        reference_log_odds = np.log(win_at_reference / (1 - win_at_reference))
        width = width_bp * np.where(unwind, 2.0, 1.0)
        log_odds = reference_log_odds - (fee / pv01 - reference_credit_bp) / width
        win = np.exp(-np.logaddexp(0.0, -log_odds))
    ordinary_margin = margin_bp * np.where(unwind, 0.5, 1.0) * pv01
    cash = np.stack((cost, fee, np.broadcast_to(ordinary_margin, cost.shape)), axis=-1)
    return float(runoff), win, cash


def competitive_quote(
    values: ConditionalBooks,
    inventory: str = "mixed",
    flow: str = "responsive",
    **policy: float | None,
) -> dict[str, float]:
    """Compare taking or declining today's swap including price-dependent fills."""
    runoff, win, cash = _deal_terms(values, inventory, **policy)
    requests = order_probabilities(values, flow)[:, 1:]
    fills = requests[:, None, :] * win
    future = (fills[..., None] * cash).sum(axis=2)
    losses, fees, margin = (
        values.state_pv @ (future[:, 1] - future[:, 0]) / values.candidate_pv01
    )
    shift = losses - fees - margin
    # Raw counts per original client, including survival to the RFQ date.
    counts = values.survival * (values.node_prob @ fills.sum(axis=-1))
    rfqs = float(values.survival * (values.node_prob @ requests.sum(axis=-1)))
    return {
        "runoff": float(runoff),
        "loss_shift": losses,
        "credit_fee_shift": fees,
        "margin_shift": margin,
        "residual_credit_shift": losses - fees,
        "shift": shift,
        "charge": float(runoff + shift),
        "rfqs": rfqs,
        "fills_decline": float(counts[0]),
        "fills_accept": float(counts[1]),
        "win_decline": float(counts[0] / rfqs) if rfqs else 0.0,
        "win_accept": float(counts[1] / rfqs) if rfqs else 0.0,
    }


def timing_mixture(
    windows: list[tuple[float, ConditionalBooks]], **policy
) -> dict[str, float]:
    """Before observing rates the eligible RFQ date is drawn once for the client."""
    weights = np.asarray([w for w, _ in windows])
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("timing weights must be nonnegative and sum to one")
    rows = [competitive_quote(v, **policy) for _, v in windows]
    result = {key: float(weights @ [row[key] for row in rows]) for key in rows[0]}
    for decision in ("decline", "accept"):
        result[f"win_{decision}"] = (
            result[f"fills_{decision}"] / result["rfqs"] if result["rfqs"] else 0.0
        )
    return result


def repeat_quote(
    six: ConditionalBooks,
    twelve: ConditionalBooks,
    after_unwind: ConditionalBooks,
    inventory: str = "mixed",
    unwind_request: float = 0.30,
    flow: str = "responsive",
    **policy: float | None,
) -> dict[str, float]:
    """Negotiate a six-month partial unwind, then quote on the resulting book.

    Each future quote uses the desk's runoff-based fee policy at execution.
    At one year, a second unwind would remove half of the then remaining leg.
    All requests and acceptances use only information available at their dates.
    """
    if not 0 <= unwind_request <= 1:
        raise ValueError("unwind_request must lie in [0, 1]")
    joint = twelve.bridge_pv
    if joint is None or joint.shape != (len(six.state_pv), len(twelve.state_pv)):
        raise ValueError("expected matching six-month and one-year state grids")
    runoff, win, cash = _deal_terms(six, inventory, **policy)
    unwind_index = next(
        i for i, order in enumerate(six.orders[1:]) if order.kind == "unwind"
    )
    first_fill = unwind_request * win[:, :, unwind_index]
    first_cash = first_fill[..., None] * cash[:, :, unwind_index]
    first_pv = np.einsum("i,iam->am", six.state_pv, first_cash)

    def second_cash(values: ConditionalBooks) -> np.ndarray:
        _, win, cash = _deal_terms(values, inventory, **policy)
        requests = order_probabilities(values, flow)[:, None, 1:]
        return ((requests * win)[..., None] * cash).sum(axis=2)

    unchanged = second_cash(twelve)
    reduced = second_cash(after_unwind)
    # The chance of carrying a reduced book varies with the six-month rate
    # and today's accept/decline decision. Keep that dependence through year one.
    second_pv = np.einsum("j,jam->am", twelve.state_pv, unchanged)
    second_pv += np.einsum("ij,ia,jam->am", joint, first_fill, reduced - unchanged)
    first_delta = (first_pv[1] - first_pv[0]) / six.candidate_pv01
    second_delta = (second_pv[1] - second_pv[0]) / six.candidate_pv01
    losses, fees, margin = first_delta + second_delta
    shift = losses - fees - margin
    signs = np.array([1, -1, -1])
    return {
        "runoff": runoff,
        "loss_shift": losses,
        "credit_fee_shift": fees,
        "margin_shift": margin,
        "residual_credit_shift": losses - fees,
        "shift": shift,
        "charge": runoff + shift,
        "first_shift": float(first_delta @ signs),
        "second_shift": float(second_delta @ signs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps", type=int, default=16, help="tree steps per year (multiple of four)"
    )
    parser.add_argument(
        "--hazard", type=float, default=0.02, help="annual default intensity"
    )
    args = parser.parse_args()
    windows = [
        (
            p,
            value_books(
                steps_per_year=args.steps, execution_years=t, hazard=args.hazard
            ),
        )
        for p, t in [(0.6, 0.5), (0.4, 1.0)]
    ]
    policies = {
        "signed": {"rebate": 1.0},
        "half rebate": {"rebate": 0.5},
        "half + cap": {"rebate": 0.5, "cap_bp": 1.0},
        "no rebate + cap": {"rebate": 0, "cap_bp": 1.0},
        "fixed fills": {"rebate": 0.5, "cap_bp": 1.0, "width_bp": None},
        "matched RFQs": {"rebate": 0.5, "cap_bp": 1.0, "flow": "matched"},
    }
    print("One RFQ window per client: 60% at six months, 40% at one year.")
    print("Changes in swap-rate bp, fill percentages conditional on a request.")
    print(
        "book       policy             runoff    loss    credit fees    margin    net shift    quote    win decline/accept"
    )
    for book in windows[0][1].book_names:
        for label, policy in policies.items():
            r = timing_mixture(windows, inventory=book, **policy)
            print(
                f"{book:10} {label:16} {r['runoff']:8.3f} {r['loss_shift']:8.3f}"
                f" {r['credit_fee_shift']:12.3f} {r['margin_shift']:9.3f}"
                f" {r['shift']:11.3f} {r['charge']:8.3f} {r['win_decline']:9.1%}/{r['win_accept']:.1%}"
            )

    six, twelve = (v for _, v in windows)
    reduced = value_books(args.steps, args.hazard, 1.0, prior_unwind=True)
    print(
        "\nRepeat opportunity: 30% chance to request a half-unwind at six months; regular RFQ menu at year one."
    )
    print("book          runoff    first shift   second shift   total shift    quote")
    for book in six.book_names:
        r = repeat_quote(six, twelve, reduced, inventory=book, rebate=0.5, cap_bp=1.0)
        print(
            f"{book:10} {r['runoff']:9.3f} {r['first_shift']:14.3f} {r['second_shift']:14.3f}"
            f" {r['shift']:13.3f} {r['charge']:8.3f}"
        )


if __name__ == "__main__":
    import jax

    jax.config.update("jax_enable_x64", True)
    main()
