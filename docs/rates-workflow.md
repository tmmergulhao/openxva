# Integrated rates workflow

The first vertical slice connects market curves, interest-rate products and the
G2++ model without making products depend on a particular stochastic model.

## Flow

1. Construct a `PillarCurve` or `CallableCurve` directly in Python.
2. Construct product schedules, legs, bonds and swaps.
3. Load `G2ppModel` and `SimulationConfig` from JSON. Curve pillars and product
   dates intentionally remain outside that file.
4. Call `build_simulation_grid` with valuation dates and each floating leg's
   fixing dates. Optional extra dates can provide a smoother exposure path.
5. Call `simulate` with the grid, path count and an explicit JAX key.
6. Use `simulated_fixings`, `swap_mtm_paths` or `bond_mtm_paths` to obtain
   coupon-aligned reset rates and arrays shaped `(n_paths, n_valuation_times)`.

`SimulationGrid.fixing_indices` has one coupon-aligned array per product. An
index of `-1` denotes a reset after the final requested valuation time, which
is not simulated. Payment dates and curve pillars are not inserted merely
because they exist. Times within the explicit grid tolerance are treated as
the same event and map to one canonical time.

## Scenario curves and rates

`ScenarioDiscountCurve(model, initial_curve, t, factors)` binds one simulated
state and implements the same `discount(T)` interface as an initial curve. It
can price cash flows at maturities beyond the simulation horizon.

At reset time $S_i$, the simulated simple fixing for an accrual ending at
$E_i$ is

$$
L_i(S_i) = \frac{P(S_i,S_i) / P(S_i,E_i) - 1}{\delta_i}.
$$

The extracted fixing array keeps the complete coupon axis. Product pricing uses
a stored fixing only when its reset is at or before the valuation time; later
simulated values therefore do not leak backwards.

## Differentiation

All numerical adapters remain JAX PyTrees. Ordinary `jax.grad` and
`jax.jacrev` therefore provide state-factor, G2++ parameter and initial-curve
quote sensitivities. Whole-path sensitivities should recreate the simulation
inside the differentiated function and reuse the same random key for common
random numbers. Schedule dates, grid indices and path counts are static inputs,
not differentiation targets.

See `output/jupyter-notebook/tutorials/01-g2pp-rates-workflow.ipynb` for the complete
JSON-driven example.

## Uncollateralized exposure

Group trades in the same currency by netting agreement. For example, given an
existing payer swap and a receiver swap, value both on the same G2++ paths:

```python
from openxva.portfolio import NettingSet
from openxva.risk import ExposureProfile

group = NettingSet((payer_swap, receiver_swap))
profile = ExposureProfile.simulate(
    group, model, initial_curve, valuation_times, n_paths=1024, key=key
)
```

If the swaps have identical terms and opposite directions, their values cancel
on each path. Their net exposure is then zero even on dates when one swap has
positive standalone exposure. Calculate each agreement separately.

For net value $V_i(t)$ on path $i$, the two reported profiles are
$$
EE(t)=N^{-1}\sum_i\max(V_i(t),0),\qquad
ENE(t)=N^{-1}\sum_i\max(-V_i(t),0).
$$
Both are undiscounted currency amounts after events at each date. Simulation
uses equally weighted risk-neutral paths. For existing signed net values of
shape (paths, dates), use
`ExposureProfile.from_mtm_paths(valuation_times, net_mtm)`; its statistics
inherit the measure of the input paths.

For a profile starting at zero, `profile.running_epe()` returns the time
average through each horizon, using the actual interval widths and linear
interpolation of EE. Its first entry is the initial EE. For $T>0$,

$$
\mathrm{EPE}(T)=\frac{1}{T}\int_0^T \mathrm{EE}(t)\,dt.
$$

The [exposure notebook](../output/jupyter-notebook/netting-set-exposure.ipynb)
shows the first-year and lifetime averages. For default-weighted discounted
losses see [counterparty credit and CVA](credit-and-cva.md).
