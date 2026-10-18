# OpenXVA Mathematical Conventions

## Time

Initial models use year fractions.

Calendar dates, business-day conventions and day-count
conventions will be introduced later.

## Interest Rates

Rates are represented as decimal values.

For example, 3% is represented as 0.03.

The initial discount curve uses continuous compounding:
$$
P(0,T) = \exp(-rT).
$$
## Valuation

Positive present values represent assets or receivables
from the perspective of the portfolio holder.

Negative present values represent liabilities.

## Probability Measures

Pricing calculations use the risk-neutral measure Q
unless explicitly stated otherwise.

Real-world risk and systemic stress calculations may
use the physical measure P.

The measure must be documented for each stochastic model.

## Numerical Precision

64-bit floating-point arithmetic is preferred for
numerical validation.

OpenXVA does not configure JAX precision when imported. Users who require
64-bit arithmetic should configure JAX themselves, for example by setting
`JAX_ENABLE_X64=1` before starting Python.

## Discount Curve Inputs

Discount-curve maturities are finite, non-negative year fractions. Initial
curves return $P(0,T)$; a scenario curve bound to time $t$ returns $P(t,T)$.
Host-side curve constructors validate concrete inputs, while transformed
numerical kernels require callers to respect the documented domain.

For rates products, valuation occurs after events at $t$: payments at or before
$t$ are excluded, and fixings at or before $t$ are known. Values include full
remaining coupons without subtracting accrued interest.

## Deterministic Cash-Flow Valuation

Deterministic cash-flow present value at valuation time $t$ is calculated as

$$
PV(t) = \sum_i CF_i P(t, T_i).
$$

Cash flows are currency amounts and use the valuation sign convention above.
Discount factors are dimensionless supplied values of $P(t, T_i)$. The final
array axis represents corresponding cash flows and discount factors; all
preceding axes are generic batch dimensions and use JAX broadcasting rules.

## Deterministic Bond Valuation

Zero-coupon bonds are valued as

$$
V_{\mathrm{ZCB}}(t) = N P(t, T).
$$

Fixed-coupon bonds are valued as

$$
V_{\mathrm{bond}}(t) = \sum_{i=1}^{n} C_i P(t, T_i) + N P(t, T_n).
$$

Coupon inputs are currency amounts, not coupon rates, and the notional is
repaid at the final coupon date. The final array axis represents payment dates
and must have the same length for coupon amounts and discount factors; leading
batch dimensions follow JAX broadcasting rules. Bond pricing primitives take
supplied discount factors and therefore do not infer or constrain the
valuation time. Current curve primitives supply $P(0, T)$ factors, while
future models may supply $P(t, T)$ directly.

## Future Conventions

Collateral sign conventions, cash-flow schedules,
FX quotation conventions, netting and closeout rules
will be defined when those features are implemented.
