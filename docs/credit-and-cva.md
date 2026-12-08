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
