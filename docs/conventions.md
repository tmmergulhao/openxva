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

Discount-curve maturities are finite, non-negative year fractions. The
low-level numerical functions do not validate these inputs; validation will be
introduced at higher-level interfaces when they are added.

## Deterministic Cash-Flow Valuation

Deterministic cash-flow present value is calculated as

$$
PV = \sum_i CF_i P(0, T_i).
$$

Cash flows are currency amounts and use the valuation sign convention above.
Discount factors are dimensionless supplied values of $P(0, T_i)$. The final
array axis represents corresponding cash flows and discount factors; all
preceding axes are generic batch dimensions and use JAX broadcasting rules.

## Future Conventions

Collateral sign conventions, cash-flow schedules,
FX quotation conventions, netting and closeout rules
will be defined when those features are implemented.
