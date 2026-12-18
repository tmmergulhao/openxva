"""Fixed-grid CVA and pooled VaR MVA with reverse-mode sensitivities.

Run from the repository root with .venv/bin/python examples/aad_cva_mva.py.
Two distinct accounts each hold a USD 1m one-year receivable.
"""

from dataclasses import replace
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from openxva.credit import CreditTerms, PiecewiseFlatHazardCurve
from openxva.market import PillarCurve
from openxva.models import (
    G2ppModel,
    g2pp_discount_factor,
    g2pp_path_discounts,
    simulate,
)
from openxva.products import ZeroCouponBond
from openxva.simulation import SimulationGrid

jax.config.update("jax_enable_x64", True)

# Prepare concrete event dates once, outside JIT and AD.
edges = np.linspace(0.0, 1.0, 5)
mid = (edges[:-1] + edges[1:]) / 2
end = mid + 10 / 252
times = np.unique(np.r_[np.linspace(0.0, 1.0, 25), mid, end])
grid = SimulationGrid(jnp.array(times), jnp.arange(len(times)), ())
start_index = np.searchsorted(times, mid)
end_index = np.searchsorted(times, end)
key = jax.random.key(17)
curve = PillarCurve([0.5, 1.0], [0.03, 0.032], "zero_rate")
model = G2ppModel(0.1, 0.3, 0.0, 0.0, 0.01, 0.008, -0.3, 0.0, 0.0)
credit = CreditTerms(PiecewiseFlatHazardCurve([1.0], [0.02]), 0.4)
bond = ZeroCouponBond(1_000_000.0, 1.0)


def charges(curve, model, credit, notional, funding):
    """Return [CVA, MVA] in USD on shared risk-neutral paths."""
    paths = simulate(model, grid.times, 2048, key)

    def path_values(factors):
        prices = jax.vmap(
            lambda t, state: g2pp_discount_factor(model, curve, t, bond.maturity, state)
        )(grid.times, factors)
        return jnp.where(grid.times < bond.maturity, notional * prices, 0.0)

    values = jax.vmap(path_values)(paths.factors)
    discounts = g2pp_path_discounts(model, curve, paths)
    discounted_ee = (discounts[:, start_index] * values[:, start_index]).mean(0)
    pd = credit.curve.default_probability(edges[:-1], edges[1:])
    cva = ((1 - credit.recovery) * pd * discounted_ee).sum()
    # Every margin window ends before maturity, so no payment occurs within it.
    future = discounts[:, end_index] * values[:, end_index]
    loss = values[:, start_index] - future / discounts[:, start_index]
    im = jnp.maximum(0, jnp.quantile(loss, 0.99, axis=0))
    mva = funding * jnp.sum(jnp.diff(edges) * discounts[:, start_index].mean(0) * im)
    return jnp.stack((cva, mva))


def total(curve, model, credit, notional, funding):
    amounts = charges(curve, model, credit, notional, funding)
    return amounts.sum(), amounts


if __name__ == "__main__":
    inputs = (curve, model, credit, bond.notional, 0.015)
    # Curves, model and credit return gradient trees. Product notional is scalar.
    aad = jax.jit(jax.value_and_grad(total, argnums=(0, 1, 2, 3, 4), has_aux=True))
    result = aad(*inputs)
    jax.block_until_ready(result)  # Compile and warm up before timing.
    start = perf_counter()
    for _ in range(10):
        result = aad(*inputs)
        jax.block_until_ready(result)
    (value, amounts), (dc, dm, dh, db, df) = result
    print("CVA, MVA USD", np.asarray(amounts))
    print("Total USD", float(value))
    print("Total USD per +1bp zero pillar", np.asarray(dc.quotes) * 1e-4)
    print("Total USD per +1bp sigma1", float(dm.sigma1) * 1e-4)
    print("Total USD per +1bp hazard", np.asarray(dh.curve.hazard_rates) * 1e-4)
    print("Total USD per unit notional", float(db))
    print("Total USD per +1bp funding", float(df) * 1e-4)
    print("Warm value and gradient ms", (perf_counter() - start) * 100)
    # Separate CVA and MVA rows, in the same order as charges().
    jacobian = jax.jit(jax.jacrev(charges, argnums=0))(*inputs)
    print("CVA/MVA by zero pillar, USD/bp", np.asarray(jacobian.quotes) * 1e-4)
    # Central differences reuse the same key and paths.
    price = jax.jit(lambda c: total(c, *inputs[1:])[0])
    for i in range(2):
        bump = jnp.zeros(2).at[i].set(1e-6)
        fd = (
            price(replace(curve, quotes=curve.quotes + bump))
            - price(replace(curve, quotes=curve.quotes - bump))
        ) / 2e-6
        np.testing.assert_allclose(fd, dc.quotes[i], rtol=1e-4, atol=0.01)
    np.testing.assert_allclose(db, value / bond.notional, rtol=1e-9)
    np.testing.assert_allclose(df, amounts[1] / inputs[-1], rtol=1e-9)
    for position, field, expected in [
        (1, "sigma1", dm.sigma1),
        (2, "recovery", dh.recovery),
    ]:
        shifted = []
        for sign in (-1, 1):
            arguments = list(inputs)
            original = getattr(arguments[position], field)
            arguments[position] = replace(
                arguments[position], **{field: original + sign * 1e-8}
            )
            shifted.append(total(*arguments)[0])
        np.testing.assert_allclose(
            (shifted[1] - shifted[0]) / 2e-8, expected, rtol=1e-4
        )
    print("Finite differences and scaling checks passed.")
