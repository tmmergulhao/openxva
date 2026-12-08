"""Two independent counterparties priced in USD. Run with JAX_ENABLE_X64=1."""

import jax
import jax.numpy as jnp

from openxva.credit import Counterparty, PiecewiseFlatHazardCurve
from openxva.cva import unilateral_cva
from openxva.market import PillarCurve
from openxva.models import G2ppModel
from openxva.portfolio import NettingSet
from openxva.products import ZeroCouponBond


def main() -> None:
    curve = PillarCurve([1.0, 3.0], [0.025, 0.03], "zero_rate")
    model = G2ppModel(0.1, 0.3, 0.0, 0.0, 0.01, 0.015, -0.5, 0.0, 0.0)
    short = NettingSet((ZeroCouponBond(100.0, 1.0),))
    long = NettingSet((ZeroCouponBond(100.0, 3.0),))
    counterparties = (
        Counterparty(
            "A", PiecewiseFlatHazardCurve([1.0, 3.0], [0.01, 0.02]), 0.4, (short, long)
        ),
        Counterparty(
            "B",
            PiecewiseFlatHazardCurve.from_survival_probabilities(
                [1.0, 3.0], [0.97, 0.90]
            ),
            0.3,
            (long,),
        ),
    )
    result = unilateral_cva(
        counterparties,
        model,
        curve,
        jnp.arange(13) / 4,
        n_paths=512,
        key=jax.random.key(17),
        max_simulation_step=1 / 24,
    )
    for name, matrix in result.contributions.items():
        by_set = matrix.sum(axis=1)
        print(f"{name}: CVA USD {result.totals[name]:.4f}, by set {by_set}")


if __name__ == "__main__":
    main()
