# Interest-rate products and valuation

`Schedule` stores separate accrual starts, accrual ends, payment times and
accrual fractions. All event times are year fractions. In this initial scope,
fixing time equals accrual start and payment time equals accrual end. Coupon
intervals are ordered and do not overlap. There are no calendars, lags,
day-count engines or accrued-interest subtraction.

Contracts are immutable JAX PyTrees. Notionals are positive; direction is
`+1` for receive and `-1` for pay. Fixed coupons are
$d N K\alpha_i$. Floating coupons are $d N(L_i+s)\alpha_i$.
`FixedCouponBond.redemption` is a signed amount at its final payment time.
An `InterestRateSwap` exchanges only coupons and requires opposite leg
directions.

The curve supplied to a pricer is bound to valuation time $t$ and implements
`discount(maturity)` returning $P(t,T)`. A floating coupon whose fixing is
after $t$ uses the simple forward

$$
F_i(t)=\frac{P(t,S_i)/P(t,E_i)-1}{\alpha_i}.
$$

For a fixing at or before $t$, the coupon uses the supplied known fixing.
`Fixings` arrays have a final coupon axis: `(n_coupons,)` for one scenario,
or `(n_paths, n_coupons)` for multiple scenarios. Unavailable entries must
contain finite placeholders. A normal host-side call raises when an unpaid,
already-reset coupon lacks a fixing. Before JIT, call
`validate_required_fixings(leg, valuation_time, fixings)` with concrete inputs.
Traced dates cannot trigger Python errors; if this validation is skipped, a
missing required fixing produces a NaN valuation rather than using its
placeholder. Stored future fixings are ignored. Spread is added once.

Valuation takes place after all events at $t$: payments at or before $t$ are
excluded, and fixings at or before $t$ are known. Remaining coupons retain
their full amount. Valuation times must be nonnegative. For example:

```python
from openxva.products import Schedule, FixedLeg, FloatingLeg, Fixings, InterestRateSwap
from openxva.pricing.rates import swap_present_value, validate_required_fixings

schedule = Schedule([0.0, 0.5], [0.5, 1.0], [0.5, 1.0], [0.5, 0.5])
fixed = FixedLeg(schedule, 1_000.0, 0.03, -1)
floating = FloatingLeg(schedule, schedule.accrual_starts, 1_000.0, 0.0, 1)
swap = InterestRateSwap(fixed, floating)
fixings = Fixings([0.025, 0.0], [True, False])
validate_required_fixings(floating, 0.25, fixings)
value = swap_present_value(swap, 0.25, curve, fixings)
```

`curve` in the example is any object with `discount(maturity)` returning
discount factors from `0.25`. `coupon_summary` renders one scenario's event
status, known coupon amounts and, when given a curve, future projected amounts.
It is a reporting helper outside JIT. The original array-based cash-flow and
bond-pricing functions remain available in `openxva.pricing`.
