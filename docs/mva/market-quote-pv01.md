# Future market-quote PV01 for SIMM

Deferred research milestone. The current MVA engine funds pooled or conditional VaR-based IM on a cleared account. This proposal concerns sensitivity-based IM for a bilateral derivatives netting set.

At future date $t$ on one outer path, keep contractual history and observed fixings fixed. Let $z$ be independent curve coordinates, $Q(z)$ the vector of market par quotes implied by the curve, and $V(z)$ the remaining portfolio value in USD. Quote tenors are measured from $t$. G2++ generates the base market state. Independent pillar shocks require an explicit instrument set, interpolation rule and curve-building convention.

For a square, locally invertible quote map, define $J_{ij}=\partial Q_i/\partial z_j$. With column gradients, solve once at that state for all quote sensitivities:

$$
J^\top g=\nabla_z V, \qquad \mathrm{PV01}_i \approx 10^{-4}g_i.
$$

Quotes are decimal annual rates. PV01 is signed USD for a one-basis-point increase. Recompute the derivatives as the state and surviving cash flows change.

1. Start with one USD curve and one swap today. Specify quote instruments, tenors and coupon conventions. Verify that the calibrated curve reprices each instrument.
2. Validate the transpose solve against independent quote bumps and curve rebuilds. Use the same curve builder on both sides. Check convergence as the bump shrinks and report conditioning of the Jacobian.
3. Repeat at future states, including a swap after a fixing. Compare the complete signed vector and preserve the fixing during differentiation.
4. Treat SIMM aggregation as a separate milestone. Specify eligible bilateral trades, product class, risk-factor mapping and methodology version. Aggregate within each state before discounting and averaging its funding cost.

[Illustration of a zero-rate bump and a par-quote bump](../../output/future-curve-quote-bumps.png)
