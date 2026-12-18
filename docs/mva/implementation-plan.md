# Implementation plan: bilateral USD rates MVA

[Method and references](README.md) · [Numerical prototype](../../output/jupyter-notebook/tutorials/08-simm-style-mva.ipynb) · [Quote Jacobian note](../../future_ideas/future-market-quote-pv01.md)

**First deliverable:** for one bilateral agreement containing vanilla USD fixed–floating swaps, report the dealer’s posted IM profile, funding cost and cost of adding a trade. Start with one curve, synthetic parameters, immediate cash transfers, no reuse and no default stopping. All names below are proposed. No SIMM API exists yet.

## Calculation contract

| Stage | Required inputs | Auditable outputs |
|---|---|---|
| Portfolio | As-of date, dealer, agreement, eligibility, signed trades, schedules, calendars, fixings, reporting currency and allocated thresholds by direction | Included trade IDs, excluded IDs with reasons, live cash flows, applicable terms |
| Market | Initial curve, quote instruments and tenor conventions, interpolation, G2++ parameters, event grid, integration edges, random key and path count | State, discounts, quote repricing residuals and conditioning diagnostics |
| Sensitivities | Remaining portfolio, independent curve coordinates, ordered factor keys (product class, risk class, currency, curve, remaining tenor) | Signed USD/bp per factor; optional trade breakdown; reconciliation to net sensitivities |
| Margin | Dated and versioned weights in bp, concentration threshold and units, correlations, mapping version, posting terms | Net and weighted sensitivities, concentration, model IM, required posted and received balances in USD |
| Funding | Posted cash, path discounts, annual net spread, interval year fractions | Expected IM by date, discounted funding contributions by interval, total and paired incremental MVA, sampling error and run metadata |

For one agreement, use axes `[path, date, factor]` for risk and `[path, date]` for balances. Distinguish reporting dates from funding midpoints. Keep audit arrays optional; stream path batches for larger books. Reject shape mismatches and missing market data instead of broadcasting across unrelated factors.

## Work packages and acceptance criteria

### 1. Establish a quote-risk benchmark today

- Implement a pure `quote_pv01` function beside the [market code](../../src/openxva/market/). Begin with the annual 1Y/2Y instruments in lesson 08. Specify compounding, payment dates and quote units before expanding the ladder. Use `jax.grad` for PV and `jax.jacfwd` for the quote map; solve the transposed system in float64.
- **Accept when:** calibration reprices both quotes within $10^{-12}$ in decimal units. Compare each signed sensitivity with an independent central quote bump and full rebuild at 0.5, 0.1 and 0.01 bp. Require absolute error below $10^{-6}$ USD/bp at 0.01 bp for the USD 1m fixture. Report conditioning; reject duplicate, singular or unsupported grids. Do not generalise fixture tolerances to all portfolios.

### 2. Turn a risk ladder into a requirement

- Add a standalone `rates_delta_margin` kernel with a validated, immutable parameter record. Align factors by key. Validate finite positive thresholds and weights, symmetric positive semidefinite correlation with unit diagonal, effective dates and units. Do not bundle official parameter tables.
- **Accept when:** one factor gives absolute weighted risk; opposite identical swaps cancel within a set; separated sets do not offset. Reproduce the USD 91.65 example in the guide before rounding. Check permutation invariance and both sides of the concentration boundary. Flag nondifferentiable points at zero risk and thresholds; use one-sided bumps there.

### 3. Revalue at future states

- Reuse the grid and fixing logic in [network risk](../../src/openxva/network/risk.py). Include resets, payments, reporting dates, funding midpoints and contractual discontinuities. Construct a local curve from scenario discounts, roll quote maturities from that state, and reprice outstanding cash flows. Freeze observed coupons during local differentiation. Recompute the Jacobian at each state.
- **Accept when:** at time zero recover step 1. Compare against independent recalibration immediately before and after a reset and payment. A known coupon retains discount risk but loses projection risk. After final settlement all sensitivities and IM vanish. Compare batched JAX results with a scalar loop over selected paths.

### 4. Apply bilateral terms and fund posted IM

- Introduce opt-in terms keyed by [bilateral agreement](../../src/openxva/network/bookings.py) and posting party. Keep cleared `im_method` choices separate. Reject nonzero transfer frictions until balance history is implemented. Preserve existing CVA semantics; report funding separately without claiming collateral-adjusted CVA.
- Share the midpoint arithmetic in [margin.py](../../src/openxva/network/margin.py) where conventions match. Compute the pathwise cost before averaging; retain path totals for standard errors. Report the cost as positive for a positive spread and deduct it once from value.
- **Accept when:** zero spread or a nonbinding posting obligation gives zero cost; constant IM reproduces USD 7,500 in the guide. Verify paired discounting against a two-state hand calculation. Run existing network regressions with the feature disabled and check a mixed cleared/bilateral book for double counting.

### 5. Measure incremental cost and introduce client flow

- First pair the original and augmented run-off portfolios on the same random draws. Report the mean and standard error of pathwise differences, then refine dates, path counts and seeds. Give grid bias separately from sampling error.
- Next introduce one possible future order with a documented probability law. On acceptance, update the book before the next margin call. On rejection, keep the old book. Recompute the **whole** legal set. Use the [CVA experiments](../../examples/client_flow_competition.py) as decision examples; their fee revenue is not IM. State how real-world flow assumptions enter pricing scenarios.
- **Accept when:** zero arrival recovers run-off, certain deterministic execution matches explicit rebooking, and an offset can reduce cost. Compare with an enumerated two-branch benchmark before adding competition, repeated orders or terminations.

## Release boundary

Ship a reproducible research notebook, synthetic fixture, input manifest, interval reconciliation and convergence report. Keep the label **SIMM-style rates delta**. Before any stronger claim, resolve rights, pin authorised inputs and reconcile factor by factor with an independent permitted implementation. Full multi-curve and multi-currency risk, options, collateral settlement history and venue replicas require separate validation. For CCP work, start with dated external IM balances and the same funding calculation; validate a venue model separately.
