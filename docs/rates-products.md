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

## European bond options, caps and floors

The option pricers take the initial curve, the G2++ model and the two factors
at valuation time. Values exclude premiums. Use positive notional and
`direction=1` for long or `direction=-1` for short.

For a unit zero-coupon bond maturing at $M$, a call with expiry $E<M$ and
positive price strike $H$ pays $[P(E,M)-H]^+$ at $E$. A put pays
$[H-P(E,M)]^+$. Both cash settle at expiry. For $t<E$, the forward price
is $F=P(t,M)/P(t,E)$. Under the $E$-forward measure, the log bond price is
Gaussian with variance $s^2=b^\top C b$, where

$$
b_i=\frac{1-e^{-a_i(M-E)}}{a_i},\qquad
C_{ij}=\rho_{ij}\sigma_i\sigma_j
\frac{1-e^{-(a_i+a_j)(E-t)}}{a_i+a_j}.
$$

Here $\rho_{ii}=1$ and $\rho_{12}=\rho_{21}=\rho$. With
$d_\pm=\log(F/H)/s\pm s/2$, the long unit call and put values are

$$
C_t=P(t,E)[F\Phi(d_+)-H\Phi(d_-)],\qquad
U_t=P(t,E)[H\Phi(-d_-)-F\Phi(-d_+)].
$$

At zero variance, discount the intrinsic value of the forward.

For one cap or floor coupon, let $S,T,\delta$ denote reset, payment and accrual
fraction. The simple fixing is $L=(1/P(S,T)-1)/\delta$. A long caplet pays
$N\delta[L-K]^+$ at $T$ and a long floorlet pays $N\delta[K-L]^+$. Discount
these known amounts back to $S$ and set $c=1+\delta K$ to obtain

$$
V_{\rm caplet}(S)=N[1-cP(S,T)]^+,\qquad
V_{\rm floorlet}(S)=N[cP(S,T)-1]^+.
$$

For $c>0$ the pre-reset prices are therefore $Nc$ times the put and call
with $E=S$, $M=T$ and $H=1/c$, respectively. For $c\le0$, the caplet is
worth $N[P(t,S)-cP(t,T)]$ before fixing and the floorlet is worthless.
From reset through the instant before payment, discount the observed coupon.
At payment the coupon leaves the exposure profile. Sum over all coupons.

### One caplet and its equivalent bond put

```python
import jax.numpy as jnp
from openxva.market import PillarCurve
from openxva.models import G2ppModel
from openxva.pricing import (
    cap_floor_present_value,
    zero_coupon_bond_option_present_value,
)
from openxva.products import CapFloor, Fixings, Schedule, ZeroCouponBondOption

model = G2ppModel(0.1, 0.3, 0, 0, 0.01, 0.008, -0.3, 0, 0)
initial = PillarCurve([1.0, 1.5], [0.03, 0.03], "zero_rate")
state = jnp.array([model.g10, model.g20])
period = Schedule([1.0], [1.5], [1.5], [0.5])
cap = CapFloor(period, 1_000_000.0, 0.03, "cap", 1)
c = 1 + 0.5 * cap.strike
put = ZeroCouponBondOption(1.0, 1.5, cap.notional * c, 1 / c, "put", 1)
unknown = Fixings([0.0], [False])
cap_pv = cap_floor_present_value(cap, model, initial, 0.0, state, unknown)
put_pv = zero_coupon_bond_option_present_value(put, model, initial, 0.0, state)
```

For local sensitivities keep observed fixings fixed. For exposure simulation,
`cap_floor_mtm_paths` extracts each path's resets and
`zero_coupon_bond_option_mtm_paths` marks the bond option through expiry.
Both return arrays with shape `(n_paths, n_valuation_times)`. Supply one
fixing-index vector per swap, cap or floor in netting-set order. The portfolio
APIs `ExposureProfile.simulate` and `unilateral_cva` build these mappings.
