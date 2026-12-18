# Markets and scenarios

A run needs an initial discount curve, a model and a grid of event times. You can reuse the same simulated factors across trades. Keep the time origin and currency consistent across every input.

## Initial curve

[`PillarCurve`](api.md#pillarcurve) converts market inputs into discount factors. Use the strings below exactly.

| Field | Representation | Interpretation |
| --- | --- | --- |
| `pillar_times` | Vector of length `K > 0` | Finite, positive, strictly increasing years |
| `quotes` | Vector of length `K` | Finite quotes aligned with the pillars |
| `quote_type` | `"discount_factor"` by default | Each quote must be positive |
| `quote_type` | `"zero_rate"` | Continuously compounded decimal zero rates, which may be negative |

The curve anchors the time-zero discount factor at one, interpolates its logarithm linearly and extends the last log slope beyond the final pillar. `CallableCurve(parameters, discount_fn)` lets you supply a function of parameters and maturity instead.

With JAX, the choice of quote determines the derivative. The following example differentiates a USD 100 repayment with respect to a **decimal zero rate**. The result for a one-basis-point increase is a first-order approximation to the change in value.

```python
import jax
import jax.numpy as jnp
from openxva.market import PillarCurve

jax.config.update("jax_enable_x64", True)


def price(quotes):
    curve = PillarCurve([1.0], quotes, "zero_rate")
    return 100.0 * curve.discount(1.0)


change = jax.grad(price)(jnp.array([0.03]))[0] * 1e-4
print(f"{change:.6f} USD")  # -0.009704 USD
```

A swap quote would require a mapping from the quoted instrument to the curve. This calculation differentiates the supplied pillar directly.

## Simulation grids

`build_simulation_grid` merges zero, requested valuation dates, relevant fixing times and optional extra times. Provide increasing nonnegative valuation dates and one fixing vector per swap in portfolio order. Input times within the default tolerance of `1e-12` years can share a grid index.

| `SimulationGrid` field | Shape | Meaning |
| --- | --- | --- |
| `times` | `(G,)` | Ordered simulation times, starting at zero |
| `valuation_indices` | `(V,)` | Positions of the requested dates in `times` |
| `fixing_indices` | Tuple of vectors | One index per coupon in each supplied fixing vector |

A fixing beyond the valuation horizon gets `-1`. Mask the sentinel before indexing. In Python, indexing directly with `-1` would select the last simulated state.

## From factors to values

`simulate(model, grid.times, n_paths, key)` uses exact Gaussian transitions for the two G2++ factors. The [settings file](configuration.md) supplies model parameters and the seed used to create `jax.random.key`.

| Array | Shape | Meaning |
| --- | --- | --- |
| `SimulationResult.times` | `(G,)` | Grid years |
| `SimulationResult.factors` | `(P, G, 2)` | Two factor levels at each grid time on each of `P` paths |
| `g2pp_path_discounts(...)` | `(P, G)` | Money-market discount factors from time zero |
| `swap_mtm_paths(...)`, `bond_mtm_paths(...)` | `(P, V)` | Clean values after events on each requested date |

`ScenarioDiscountCurve` binds a single pair of factors to a scalar valuation time and the initial curve. Pass an absolute maturity at or after that time to `discount`. Path discounting integrates the deterministic shift exactly and the centred factors by the trapezoidal rule. Refine the grid to check discounting accuracy.

[Read the G2++ derivation](https://github.com/tmmergulhao/openxva/blob/main/docs/g2pp.md)
