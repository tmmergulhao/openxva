"""Price a hypothetical USD 80m receiver using aggregate public termination rates.

Two age-specific completed-event probabilities are applied directly in both
worlds, independent of the rate state, conditional on counterparty survival.
Events are approximated at the end of each 182-day window. All other future
orders use the existing year-one RFQ menu and price-dependent win probabilities.
A termination precludes a new trade at the same decision date. The position and
market/flow assumptions are stylised; cohort counts come from public DTCC data.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import jax
import numpy as np

if __package__:
    from .client_flow_competition import _deal_terms
    from .client_flow_portfolio import BOOKS, order_probabilities, value_books
    from .full_termination_cohorts import OUTPUT
else:
    from client_flow_competition import _deal_terms
    from client_flow_portfolio import BOOKS, order_probabilities, value_books
    from full_termination_cohorts import OUTPUT


def price(
    trees: tuple, probabilities: tuple[float, float], book: str, **policy
) -> tuple[float, float]:
    """Return quote shift vs runoff, and the part attributable to allowing terminations (bp)."""
    p, q = probabilities
    if not (0 <= p <= 1 and 0 <= q <= 1):
        raise ValueError("probabilities must lie in [0,1]")
    early, live, closed = trees

    def cash(values):
        _, win, amounts = _deal_terms(values, book, **policy)
        residual = amounts @ np.array([1.0, -1.0, -1.0])
        marginal = residual[:, 1] - residual[:, 0]
        new = np.array([o.kind == "new" for o in values.orders[1:]])
        probs = order_probabilities(values)[:, 1:][:, new]
        earned = win * residual
        new_cost = np.sum(probs * (earned[:, 1, new] - earned[:, 0, new]), axis=1)
        termination = marginal[:, ~new].sum(axis=1)
        return values.state_pv @ termination, values.state_pv @ new_cost

    early_term, _ = cash(early)
    late_term, late_new = cash(live)
    _, new_after_close = cash(closed)
    total = (
        p * early_term
        + (1 - p) * (q * late_term + (1 - q) * late_new)
        + p * new_after_close
    )
    return total / early.candidate_pv01, (total - late_new) / early.candidate_pv01


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=24)
    args = parser.parse_args()
    counts = defaultdict(lambda: np.zeros((2, 2), dtype=int))
    with OUTPUT.open() as f:
        for r in csv.DictReader(f):
            for cohort in (r["cohort"], "pooled"):
                counts[(cohort, r["product"], r["subset"])][
                    int(r["age_start_days"]) // 182
                ] += [int(r["full_terminations"]), int(r["at_risk"])]
    output = []
    for hazard in (0.01, 0.02, 0.04):
        trees = tuple(
            value_books(
                args.steps, hazard, date, prior_unwind=prior, full_termination=True
            )
            for date, prior in ((0.5, False), (1.0, False), (1.0, True))
        )
        for key, nums in counts.items():
            probabilities = nums[:, 0] / nums[:, 1]
            for book in BOOKS:
                for name, policy in [
                    ("base", {"rebate": 0.5, "cap_bp": 1.0}),
                    ("stress", {"rebate": 0.0, "cap_bp": 0.5, "width_bp": 0.5}),
                    ("signed", {"rebate": 1.0, "margin_bp": 0.0}),
                ]:
                    total, attributed = price(trees, probabilities, book, **policy)
                    output.append(
                        {
                            "cohort": key[0],
                            "product": key[1],
                            "subset": key[2],
                            "hazard": hazard,
                            "book": book,
                            "policy": name,
                            "first_rate": probabilities[0],
                            "second_rate": probabilities[1],
                            "total_shift_bp": total,
                            "termination_shift_bp": attributed,
                        }
                    )
    dest = Path(OUTPUT).with_name("full-termination-pricing.csv")
    with dest.open("w") as f:
        w = csv.DictWriter(f, fieldnames=output[0])
        w.writeheader()
        w.writerows(output)
    print(dest)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main()
