# Interest-rate framework: shared interface specification

Status: approved implementation contract for the v0.2.0 milestone.
This document specifies planned API; implementation issues may refine names only
through an explicit integration decision recorded in this document.
Existing public numerical functions remain supported.

## Scope and conventions

- Python 3.12, pure JAX numerical functions, immutable PyTree-compatible data.
- Year-fraction times, decimal rates, one currency, one discount/forward curve.
- Standard floating coupons fixed in advance: fixing equals accrual start;
  payment equals accrual end. Keep these fields separate but reject unsupported
  lagged conventions initially. Fixed/floating legs may have different schedules.
- Positive notionals; direction is +1 for receive and -1 for pay.
- Valuation is after events at time $t$: payments at or before $t$ are excluded,
  and fixings at or before $t$ are known. Values include remaining full coupons;
  no accrued-interest subtraction. A standard IRS has no principal exchange.
- Host-side constructors/loaders validate values. Traced numerical functions
  avoid data-dependent Python validation and preserve differentiation.
- Array parameters are dynamic PyTree leaves; function identities and quote
  conventions are static metadata. Do not change global JAX precision on import.

## 1. Initial curves (agent A)

The structural interface is `DiscountCurve.discount(maturity) -> Array`,
returning $P(0,T)$ with the same shape as the maturity input for one curve.
The protocol imposes no base-class inheritance. Batch curves using `jax.vmap`.

Planned public constructors:

```python
PillarCurve(pillar_times, quotes, quote_type="discount_factor")
CallableCurve(parameters, discount_fn)
```

- `pillar_times` and `quotes` are matching one-dimensional arrays. Preserve
  original quotes as differentiable leaves, not only derived discount factors.
- Support `quote_type="discount_factor"` and `"zero_rate"`; zero rates use
  continuous compounding. Quote type is static. Pillar times stay fixed in
  quote-sensitivity tests.
- Recommended input rule: at least one strictly positive market maturity;
  internally add the fixed anchor $P(0,0)=1$. Reject a supplied zero-time quote
  initially, avoiding a redundant or ambiguous sensitivity at zero.
- Interpolate linearly in log discount factors, including the initial anchor.
  Extend the final segment's slope beyond the last pillar (flat forward).
- Positive discount factors are required; discount factors above one are valid.
  Negative query maturities are outside the domain.
- `discount_fn(parameters, maturity)` returns discount factors. Parameters stay
  explicit and differentiable. Users construct either curve directly in Python;
  JSON does not contain curve data or executable callables.

## 2. Products and pricing (agent B)

Planned immutable fields:

```python
Schedule(accrual_starts, accrual_ends, payment_times, accrual_fractions)
FixedLeg(schedule, notional, fixed_rate, direction)
FloatingLeg(schedule, fixing_times, notional, spread, direction)
Fixings(rates, available)
InterestRateSwap(fixed_leg, floating_leg)
ZeroCouponBond(notional, maturity)
FixedCouponBond(fixed_leg, redemption)
```

Schedules have matching one-dimensional coupon arrays. Scalar notionals, rates,
and spreads suffice initially. Bond redemption is a signed currency amount at
the final payment date. No general product hierarchy is required.

Planned pricing signatures:

```python
fixed_leg_present_value(leg, valuation_time, discount_curve)
floating_leg_present_value(leg, valuation_time, discount_curve, fixings)
swap_present_value(swap, valuation_time, discount_curve, fixings)
par_swap_rate(swap, valuation_time, discount_curve, fixings)
bond_present_value(bond, valuation_time, discount_curve)
```

Here `discount_curve.discount(T)` is bound to the valuation time and returns
$P(t,T)$. At time zero the initial curve can be used directly. Pricers depend
only on this structural interface, never on a G2++ implementation.

`Fixings.rates` and `Fixings.available` use the coupon axis as their final axis.
A single scenario has shape `(n_coupons,)`; simulated scenarios have shape
`(n_paths, n_coupons)`. Under the initial no-lag convention, at most one known
fixing is both unpaid and relevant at any valuation time. The full aligned array
is retained so one simulated fixing set can value the complete MtM path without
changing shapes or passing a coupon index at each date.

Rates exclude spread. The host-side adapter verifies that all required known
fixings for unpaid coupons are available. Unavailable entries contain finite
placeholders, not NaNs. Although full-path simulation produces future fixing
values, the pricer selects stored rates only when their fixing time is at or
before the valuation time; future values must never leak into an earlier value.
Otherwise it computes the simple forward from the discount-factor ratio and
the supplied accrual fraction. Spread is then added once.

Avoid evaluating discount factors at past maturities in inactive branches:
mask query times to safe values before evaluation, then mask settled payments.
Multiplying invalid values by zero is not sufficient for correct gradients.
Par-rate calculation requires a nonzero remaining fixed-leg annuity.

One product, time and scenario produce a scalar PV. Use `vmap` to batch scenario
states and fixings. Preserve existing array-based cash-flow and bond primitives.

`__str__` displays contract terms, all essential dates, accrual fractions and
fixed coupon amounts. A separate `coupon_summary(product, valuation_time,
fixings)` reports fixing/paid/remaining status and known floating amounts for
one selected scenario. It must label projections as projections, not payments.
Formatting and summaries are outside JIT and are not numerical dependencies.

## 3. G2++ and simulation (agent C)

```python
G2ppModel(alpha1, alpha2, theta1, theta2, sigma1, sigma2, rho, g10, g20)
G2ppModel.from_json(path)
SimulationConfig.from_json(path)
simulate(model, times, n_paths, key) -> SimulationResult
g2pp_discount_factor(model, initial_curve, t, maturity, factors) -> Array
```

Use the supplied two correlated OU factors with constant means, initial states,
and the implicitly fitted deterministic shift, under the risk-neutral measure.
The model stores parameters, not paths or mutable random-number state.
Preserve the parameter names of the supplied reference implementation.

- Positive mean reversions, nonnegative volatilities, and $-1<\rho<1$ initially.
- Exact joint Gaussian transitions use each interval's actual duration.
  The correlation of finite-step innovations is not generally $\rho$ when
  mean reversions differ. Check the joint covariance analytically.
- `SimulationConfig` contains `n_paths` and a seed for orchestration. The
  product-dependent time grid is constructed later. Orchestration converts the
  seed to an explicit JAX key; the numerical simulator receives that key and
  does not create or retain hidden random-generator state.
- `SimulationResult.times`: `(n_times,)`; `factors`: `(n_paths, n_times, 2)`.
  Include deterministic initial factors at time zero. Use `lax.scan` over time.
- The basic bond-price kernel takes scalar `t`, factors `(2,)`, and scalar or
  array maturities, returning the maturity shape. Batch explicitly with `vmap`.
- Price at any maturity at or after `t`, including beyond the simulation horizon.
  Fit the shift through the supplied initial curve; curve changes must flow
  through that fit. Do not store a detached or stale calibrated shift.
- The supplied quadrature is a reference implementation, not a requirement.
  Use stable analytical integrated-factor variance where practical; validate
  it independently, including small horizons and small mean reversions.

Minimal JSON schema (illustrative values, not a calibration):

```json
{
  "model": {
    "type": "g2pp",
    "alpha1": 0.1, "alpha2": 0.3,
    "theta1": 0.0, "theta2": 0.0,
    "sigma1": 0.01, "sigma2": 0.015,
    "rho": -0.5, "g10": 0.0, "g20": 0.0
  },
  "simulation": {
    "n_paths": 10000,
    "seed": 42
  }
}
```

Each loader validates its own section and rejects unknown keys there. All model
parameters above are required. No calendar, product, time-grid or curve schema
is needed now. JSON loading is outside JIT; users can replace parameters with
JAX arrays.

## 4. Integration (integration lead)

Planned orchestration interfaces:

```python
build_simulation_grid(
    valuation_times,
    fixing_times_by_product,
    extra_times=None,
) -> SimulationGrid
ScenarioDiscountCurve(model, initial_curve, valuation_time, factors)
```

The grid helper takes the sorted union of zero, requested valuation times,
every product's required fixing dates through the final requested time, and
optional extra dates. Payment and pillar dates are not added merely because
they exist. A regular plotting or integration grid is optional extra input.

`SimulationGrid` contains the union as `times`, integer `valuation_indices`,
and integer fixing indices for each product. For example, the integration layer
uses `result.factors[:, grid.valuation_indices, :]` for MtM states and the
corresponding per-product indices for fixing states. The simulation grid is at
least as long as the valuation-time array, and may be equal when all required
fixing dates and zero are already present.

Grid construction is host-side and occurs after all portfolio schedules exist.
Establish one canonical date-to-index mapping, with explicit floating-point
tolerance; never silently round a required date to a different time. The final
union is passed separately to simulation, rather than stored in JSON config.

`ScenarioDiscountCurve.discount(T)` delegates to the G2++ kernel at the supplied
time and factors. It is an immutable PyTree adapter, not a simulation engine.
Historical fixings are supplied separately; simulated fixings are calculated
at their reset states. Preserve their gradient connection for pathwise Greeks.

Return MtM as an ordinary array `(n_paths, n_valuation_times)`. Return Greeks
using normal JAX gradients/Jacobians; no special risk result class is needed.
Current-state Greeks hold previous fixings fixed; whole-path sensitivities may
differentiate through reset states. Reuse random keys for parameter/curve bumps.
Dates, schedule topology and number of paths are not differentiation targets.

## Validation and completion

- All existing tests continue passing. New kernels support `jit`, `vmap`, and
  relevant gradients. Numerical validation uses float64.
- Curves recover pillars/flat curves and have correct interpolation and
  extrapolation; quote sensitivities match central bumps over a range of sizes.
- Pricing checks include independent bond/fixed-leg references, par swap zero
  PV, floating-leg identities within their assumptions, historical fixings,
  same-day resets/payments, maturity and pay/receive sign reversal.
- G2++ checks theoretical conditional and unconditional means, variances and
  cross-covariance on unequal steps with statistically justified tolerances.
  Bond checks include independent analytical references, initial-curve recovery,
  unit discount at maturity and deterministic limits.
- A supplementary Monte Carlo bond test uses a smooth flat initial curve and a
  sufficiently fine regular grid. Reconstruct the short rate from the centred
  factors and deterministic shift, approximate its path integral with the
  trapezoidal rule, and compare the mean path discount factor with $P(0,T)$.
  Set tolerance from both sampling uncertainty and measured integration error;
  retain the independent closed-form tests for diagnostic precision.
- Integration covers initial pricing, MtM before/after resets and payments,
  final zero value, factor Greeks, pillar Greeks and model-parameter Greeks.
- Run pytest, Ruff lint and formatting checks. The notebook follows this
  implementation milestone; no calibration, calendars, multi-curve, or XVA yet.
