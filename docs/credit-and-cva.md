# Counterparty credit and unilateral CVA

The [two-counterparty example](../examples/unilateral_cva.py) prices USD bonds
with the same G2++ market paths and different default curves and recoveries.
Run it from the repository root with
`JAX_ENABLE_X64=1 uv run python examples/unilateral_cva.py`.

`PiecewiseFlatHazardCurve` accepts positive year-fraction pillars and annual
risk-neutral hazard rates. Each rate applies through its pillar, and the last
rate continues beyond the final pillar. Alternatively supply survival
probabilities with `from_survival_probabilities`. For integrated hazard
$H(t)$, survival is $S(t)=\exp[-H(t)]$ and the unconditional probability of
default over $(a,b]$ is $S(a)-S(b)$. A custom `CreditCurve` implements
`survival_probability` and `default_probability`. Include its hazard breakpoints
in the integration dates if it does not expose `pillar_times`.

Each counterparty specifies its credit curve, constant recovery fraction $R$
and legal netting sets. For set $s$, $V_s(t)$ is the signed total of its trades
in a single currency. Under independent default and uncollateralized risk-free
closeout, the interval contribution at midpoint $m=(a+b)/2$ is approximated by

$$
(1-R)[S(a)-S(b)]\,\frac{1}{N}\sum_{i=1}^N D_i(0,m)\max(V_{s,i}(m),0).
$$

The money-market discount $D_i$ and exposure use the same risk-neutral path.
G2++ integrates the curve shift analytically and the centered factors by the
trapezoidal rule. Use smaller `max_simulation_step` values to check the path
discount approximation and finer `integration_dates` to check midpoint
quadrature. The grid also splits at resets, payments, maturities and supplied
credit pillars. Host-side scheduling requires concrete dates.

`CvaResult.contributions[id]` has axes (netting set, default interval).
Summing its entries gives `totals[id]`, the positive time-zero cost. Subtract
this amount from clean value to obtain the unilateral credit-adjusted value.

## Credit spread quote sensitivities

The [CVA notebook](../output/jupyter-notebook/cva-rates-sensitivities.ipynb)
reports the change in netted CVA in USD per basis point of each maturity
spread, holding recovery and the other quotes fixed. It approximates each
annual spread $s_i$ as loss given default times the average hazard through
$T_i$. With $T_0=0$, $s_0=0$ and $R<1$, the implied interval hazard is

$$
\lambda_i = \frac{s_i T_i - s_{i-1} T_{i-1}}{(1-R)(T_i-T_{i-1})}.
$$

The products $s_i T_i$ must be nondecreasing for nonnegative hazards. At 40%
recovery, spreads of 90 bp at one year and 120 bp at two years imply annual
hazards of 1.5% and 2.5%. Raising only the one-year spread increases the first
hazard and reduces the second, since the two-year survival probability stays
fixed. JAX differentiates through both changes. For the notebook portfolio
the resulting one- and two-year sensitivities are +0.4622 and +1.6933 USD/bp.
The separate recovery sensitivity holds the hazards fixed. Market par CDS
spread sensitivities would require calibration to the premium and protection legs.

## Coupon payments and default loss

Consider two trades with one dealer, zero discounting, known remaining cash
flows, no collateral and 40% recovery. Amounts are USD from the bank's perspective.

| Payment date | Trade A | Trade B | Combined |
| --- | ---: | ---: | ---: |
| Year 1 | +40 | −20 | +20 |
| Year 2 | +60 | −30 | +30 |

![Positive exposure and loss if the dealer defaults before and after each coupon payment](../output/netting-credit-example.png)

If the dealer defaults at year 1.5, the first coupons have settled. With
separate agreements the bank loses 60% of its 60 USD claim and still pays
its 30 USD liability in full. With one netting agreement the claim is 30 USD,
giving a loss of 18 USD. The lower panel shows the protection payment needed
at each hypothetical default time. On survival, both trades settle at year two
and exposure falls to zero.

Moving one percentage point of unconditional default probability from after
maturity into year two increases CVA by 0.36 USD under separate agreements
and 0.18 USD with netting. Translating a spread move into such probability
changes requires the credit curve described above.
