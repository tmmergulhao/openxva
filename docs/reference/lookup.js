const sections = [
  [
    "aad.html#fast-aad-for-cva-and-mva",
    "Fast AAD for CVA and MVA",
    "Fast AAD for CVA and MVA",
    "A desk hedges 40 bilateral USD swaps with 40 cleared swaps. How much credit and margin cost remains when the market values offset? Compute both charges, differentiate their sum with adjoint algorithmic differentiation (AAD), then split the sensitivities by charge. Download notebook (.ipynb) Jump to results PyTree catalogue"
  ],
  [
    "aad.html#set-up-the-two-accounts",
    "Fast AAD for CVA and MVA",
    "Set up the two accounts",
    "The desk has one uncollateralised bilateral netting set and a separate cleared account with full variation margin. Each hedge reverses the corresponding client swap on identical terms. The signed values cancel across the desk, but the contracts sit under different agreements. The desk bears counterparty credit risk on the client book and funds initial margin on the cleared book. Use Python 3.12 with OpenXVA installed. The portfolio, credit terms and funding spread are synthetic. All times are year fractions. A single USD curve drives discounting and floating-rate projections. In [1] from dataclasses import replace from time import perf_counter import jax import jax.numpy as jnp import numpy as np from openxva.credit import CreditTerms, PiecewiseFlatHazardCurve from openxva.market import PillarCurve from openxva.models import ( G2ppModel, g2pp_discount_factor, g2pp_path_discounts, simulate, ) jax.config.update(\"jax_enable_x64\", True) Each row below contains four spot-starting swaps at one maturity. Positive sizes receive fixed and negative sizes pay fixed. Sizes are USD millions and fixed coupons are annual rates in basis points. Both legs pay semiannually. The four swaps in each row have USD 400 million gross notional. The final row leaves a net receiver position out to year 30. We can aggregate the cash flows before simulation. For each payment, sum the signed fixed coupons and the signed notionals still outstanding. Dividing by the gross notional of one account gives weights we can reuse when differentiating with respect to book size. In [2] tenors = np.array([1, 2, 3, 5, 7, 10, 12, 15, 20, 30]) sizes = ( np.array( [ [110, -90, 80, -120], [125, -85, 110, -80], [100, -120, 75, -105], [150, -65, 100, -85], [85, -95, 90, -130], [145, -75, 120, -60], [110, -95, 80, -115], [130, -90, 110, -70], [120, -70, 110, -100], [165, -55, 105, -75], ] ) * 1e6 ) coupons = ( np.array( [ [365, 392, 380, 349], [360, 352, 340, 361], [344, 310, 354, 368], [346, 365, 351, 327], [360, 357, 378, 351], [368, 360, 350, 359], [359, 371, 370, 352], [376, 362, 351, 382], [381, 388, 375, 341], [357, 365, 372, 374], ] ) * 1e-4 ) gross = float(np.abs(sizes).sum()) edges = np.arange(0.0, tenors[-1] + 0.5, 0.5) resets, payments = edges[:-1], edges[1:] active = payments[:, None] <= tenors fixed_weights = jnp.asarray(0.5 * (active @ (sizes * coupons).sum(axis=1)) / gross) float_weights = jnp.asarray((active @ sizes.sum(axis=1)) / gross) print(f\"{sizes.size} client swaps and {sizes.size} cleared hedges\") print(f\"Gross per account: USD {gross:,.0f}\") Output 40 client swaps and 40 cleared hedges Gross per account: USD 4,000,000,000"
  ],
  [
    "aad.html#price-credit-and-margin",
    "Fast AAD for CVA and MVA",
    "Price credit and margin",
    "Simulate 4,096 G2++ paths with exact Gaussian factor transitions. The grid includes monthly integration points, every reset and each margin window. Path discounts integrate the stochastic short-rate component with the trapezoidal rule. Each semiannual interval uses midpoint exposure and a 10-business-day margin window. All windows end before the next payment. For each observation the next floating coupon has already reset. Keep today\u2019s fixing constant across curve bumps and simulate later resets on each path. Subsequent floating coupons use forward rates. A projected floating payment discounted to the observation date is the difference of the start and end discount factors times its signed notional. For a future coupon the discount factor at its start is the previous payment\u2019s discount factor. The first entry of the rolled array is always masked by the known fixing or by payment. In [3] curve = PillarCurve( [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0], [ 0.037, 0.0355, 0.034, 0.0335, 0.034, 0.035, 0.036, 0.0365, 0.037, 0.0375, 0.037, 0.0365, ], \"zero_rate\", ) credit = CreditTerms( PiecewiseFlatHazardCurve( [1.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0], [0.008, 0.010, 0.012, 0.014, 0.016, 0.018, 0.019, 0.020], ), 0.4, ) model = G2ppModel(0.1, 0.3, 0.0, 0.0, 0.01, 0.008, -0.3, 0.0, 0.0) inputs = (curve, model, credit, gross, 0.015) key = jax.random.key(17) mid = (resets + payments) / 2 end = mid + 10 / 252 assert np.all(end < payments) times = np.unique(np.r_[np.arange(30 * 12 + 1) / 12, resets, mid, end]) reset_index, start_index, end_index = np.searchsorted(times, [resets, mid, end]) times = jnp.asarray(times) first_coupon = 1 / curve.discount(0.5) - 1 n_paths = 4096 def book_value(curve, model, notional, t, state, fixed_coupon): # All swaps share the same semiannual schedule until their respective maturities. discounts = g2pp_discount_factor(model, curve, t, jnp.maximum(payments, t), state) future = jnp.roll(discounts, 1) - discounts floating_pv = jnp.where(resets > t, future, fixed_coupon * discounts) coupons = fixed_weights * discounts - float_weights * floating_pv return notional * jnp.sum(jnp.where(payments > t, coupons, 0.0)) def account_values(curve, model, notional, factors): def reset_coupon(t, state): return 1 / g2pp_discount_factor(model, curve, t, t + 0.5, state) - 1 fixed = jax.vmap(reset_coupon)(resets, factors[reset_index]) fixed = fixed.at[0].set(first_coupon) price = jax.vmap(book_value, in_axes=(None, None, None, 0, 0, 0)) start_values = price(curve, model, notional, mid, factors[start_index], fixed) end_values = price(curve, model, notional, end, factors[end_index], fixed) return start_values, end_values Net the bilateral book before taking its positive part. CVA assumes default independent of rates, 40% recovery and no collateral. For the cleared book, reverse the client values and take the positive part of the pooled 99th percentile of discounted losses at each date. Fund this initial margin at 150 bp per year. The calculation uses a fixed portfolio and a midpoint approximation to both integrals. In [4] def charges(curve, model, credit, notional, funding): paths = simulate(model, times, n_paths, key) price_paths = jax.vmap(account_values, in_axes=(None, None, None, 0)) client, client_end = price_paths(curve, model, notional, paths.factors) discounts = g2pp_path_discounts(model, curve, paths) d0, d1 = discounts[:, start_index], discounts[:, end_index] discounted_ee = (d0 * jnp.maximum(client, 0.0)).mean(axis=0) pd = credit.curve.default_probability(resets, payments) cva = (1 - credit.recovery) * jnp.sum(pd * discounted_ee) hedge, hedge_end = -client, -client_end loss = hedge - (d1 / d0) * hedge_end im = jnp.maximum(0.0, jnp.quantile(loss, 0.99, axis=0)) mva = funding * jnp.sum(jnp.diff(edges) * d0.mean(axis=0) * im) return jnp.stack((cva, mva))"
  ],
  [
    "aad.html#compute-the-charges-and-gradient",
    "Fast AAD for CVA and MVA",
    "Compute the charges and gradient",
    "Return a scalar total for reverse mode and keep both components with has_aux=True . One call to the compiled function gives the charges and all five input gradients. The first call includes compilation. In [5] def total(curve, model, credit, notional, funding): amounts = charges(curve, model, credit, notional, funding) return amounts.sum(), amounts aad = jax.jit(jax.value_and_grad(total, argnums=(0, 1, 2, 3, 4), has_aux=True)) result = jax.block_until_ready(aad(*inputs)) (value, amounts), (dc, dm, dh, db, df) = result print(f\"Bilateral CVA {amounts[0]:>12,.2f} USD\") print(f\"Cleared MVA {amounts[1]:>12,.2f} USD\") print(f\"Total cost {value:>12,.2f} USD\") Output Bilateral CVA 1,435,941.60 USD Cleared MVA 1,761,301.89 USD Total cost 3,197,243.49 USD"
  ],
  [
    "aad.html#read-the-sensitivities",
    "Fast AAD for CVA and MVA",
    "Read the sensitivities",
    "For each zero rate and hazard rate, multiply the derivative by 0.0001 to estimate the USD change for a one-basis-point increase. The credit rows follow successive intervals. For example, the second hazard applies from year one to year three. Beyond the final date the last hazard extends flat. Keep all pillar dates fixed. A parallel shift adds one basis point to every quote of the same kind. Other moves apply individually. Recovery increases by one percentage point, correlation by 0.01, and mean reversion speeds by 0.01 per year. Increasing gross notional by USD 1 million per account scales every position proportionally. In [6] bp = 1e-4 def sensitivity_rows(d_curve, d_model, d_credit, d_notional, d_funding): # The last axis indexes market quotes, even with a leading charge axis. rates = d_curve.quotes * bp hazards = d_credit.curve.hazard_rates * bp rows = [(\"curve.parallel\", \"1 bp\", rates.sum(axis=-1))] for i, t in enumerate(curve.pillar_times): rows.append((f\"curve.quotes[{i}]\", \"1 bp\", rates[..., i])) rows.append((\"credit.parallel\", \"1 bp\", hazards.sum(axis=-1))) for i, t in enumerate(credit.curve.pillar_times): rows.append((f\"credit.curve.hazard_rates[{i}]\", \"1 bp\", hazards[..., i])) return rows + [ (\"credit.recovery\", \"1 pp\", d_credit.recovery * 0.01), (\"model.sigma1\", \"1 bp\", d_model.sigma1 * bp), (\"model.sigma2\", \"1 bp\", d_model.sigma2 * bp), (\"model.rho\", \"0.01\", d_model.rho * 0.01), (\"model.alpha1\", \"0.01/yr\", d_model.alpha1 * 0.01), (\"model.alpha2\", \"0.01/yr\", d_model.alpha2 * 0.01), (\"model.theta1\", \"1 bp\", d_model.theta1 * bp), (\"model.theta2\", \"1 bp\", d_model.theta2 * bp), (\"model.g10\", \"1 bp\", d_model.g10 * bp), (\"model.g20\", \"1 bp\", d_model.g20 * bp), (\"notional\", \"$1m each\", d_notional * 1e6), (\"funding\", \"1 bp\", d_funding * bp), ] gradients = (dc, dm, dh, db, df) rows = sensitivity_rows(*gradients) print(\"Zero-rate maturities (years)\", curve.pillar_times) print(\"Hazard interval ends (years)\", credit.curve.pillar_times) print(f\"{'Input':<30} {'Increase':>9} {'Total USD':>14}\") for field, move, change in rows: print(f\"{field:<30} {move:>9} {float(change):+z14,.2f}\") Output Zero-rate maturities (years) [ 0.5 1. 2. 3. 5. 7. 10. 12. 15. 20. 25. 30. ] Hazard interval ends (years) [ 1. 3. 5. 7. 10. 15. 20. 30.] Input Increase Total USD curve.parallel 1 bp -24,770.81 curve.quotes[0] 1 bp +59.53 curve.quotes[1] 1 bp +103.05 curve.quotes[2] 1 bp +122.20 curve.quotes[3] 1 bp +598.83 curve.quotes[4] 1 bp +174.95 curve.quotes[5] 1 bp +2,028.44 curve.quotes[6] 1 bp -1,894.98 curve.quotes[7] 1 bp +1,961.92 curve.quotes[8] 1 bp -2,983.55 curve.quotes[9] 1 bp -4,267.96 curve.quotes[10] 1 bp +15.04 curve.quotes[11] 1 bp -20,688.27 credit.parallel 1 bp +8,068.17 credit.curve.hazard_rates[0] 1 bp +346.64 credit.curve.hazard_rates[1] 1 bp +1,126.41 credit.curve.hazard_rates[2] 1 bp +1,108.72 credit.curve.hazard_rates[3] 1 bp +990.30 credit.curve.hazard_rates[4] 1 bp +1,281.10 credit.curve.hazard_rates[5] 1 bp +1,508.41 credit.curve.hazard_rates[6] 1 bp +932.44 credit.curve.hazard_rates[7] 1 bp +774.14 credit.recovery 1 pp -23,932.36 model.sigma1 1 bp +32,647.92 model.sigma2 1 bp +1,424.62 model.rho 0.01 +11,932.26 model.alpha1 0.01/yr -203,912.98 model.alpha2 0.01/yr -2,714.11 model.theta1 1 bp +0.00 model.theta2 1 bp +0.00 model.g10 1 bp +0.00 model.g20 1 bp +0.00 notional $1m each +799.31 funding 1 bp +11,742.01"
  ],
  [
    "aad.html#separate-cva-from-mva",
    "Fast AAD for CVA and MVA",
    "Separate CVA from MVA",
    "The first call differentiates the sum. To see each charge separately, apply jax.jacrev to the two outputs of charges . Each gradient leaf gains a leading axis of length two, with CVA first and MVA second. Check that summing over this axis recovers the original gradient before scaling or rounding any numbers. In [7] by_charge = jax.jit(jax.jacrev(charges, argnums=(0, 1, 2, 3, 4)))(*inputs) assert jax.tree.structure(by_charge) == jax.tree.structure(gradients) for pair, combined in zip( jax.tree.leaves(by_charge), jax.tree.leaves(gradients), strict=True ): np.testing.assert_allclose(pair.sum(axis=0), combined, rtol=1e-9, atol=1e-5) print( f\"{'Input':<30} {'Increase':>9} {'CVA USD':>14} {'MVA USD':>14} {'Total USD':>14}\" ) for (field, move, pair), (_, _, combined) in zip( sensitivity_rows(*by_charge), rows, strict=True ): print( f\"{field:<30} {move:>9} {float(pair[0]):+z14,.2f}\" f\" {float(pair[1]):+z14,.2f} {float(combined):+z14,.2f}\" ) Output Input Increase CVA USD MVA USD Total USD curve.parallel 1 bp -20,943.39 -3,827.41 -24,770.81 curve.quotes[0] 1 bp +59.18 +0.35 +59.53 curve.quotes[1] 1 bp +102.50 +0.55 +103.05 curve.quotes[2] 1 bp +123.17 -0.98 +122.20 curve.quotes[3] 1 bp +594.25 +4.58 +598.83 curve.quotes[4] 1 bp +210.12 -35.18 +174.95 curve.quotes[5] 1 bp +2,011.16 +17.28 +2,028.44 curve.quotes[6] 1 bp -1,624.33 -270.65 -1,894.98 curve.quotes[7] 1 bp +1,969.73 -7.81 +1,961.92 curve.quotes[8] 1 bp -2,509.87 -473.68 -2,983.55 curve.quotes[9] 1 bp -3,619.64 -648.31 -4,267.96 curve.quotes[10] 1 bp +269.02 -253.99 +15.04 curve.quotes[11] 1 bp -18,528.70 -2,159.57 -20,688.27 credit.parallel 1 bp +8,068.17 +0.00 +8,068.17 credit.curve.hazard_rates[0] 1 bp +346.64 +0.00 +346.64 credit.curve.hazard_rates[1] 1 bp +1,126.41 +0.00 +1,126.41 credit.curve.hazard_rates[2] 1 bp +1,108.72 +0.00 +1,108.72 credit.curve.hazard_rates[3] 1 bp +990.30 +0.00 +990.30 credit.curve.hazard_rates[4] 1 bp +1,281.10 +0.00 +1,281.10 credit.curve.hazard_rates[5] 1 bp +1,508.41 +0.00 +1,508.41 credit.curve.hazard_rates[6] 1 bp +932.44 +0.00 +932.44 credit.curve.hazard_rates[7] 1 bp +774.14 +0.00 +774.14 credit.recovery 1 pp -23,932.36 +0.00 -23,932.36 model.sigma1 1 bp +15,254.63 +17,393.29 +32,647.92 model.sigma2 1 bp +85.80 +1,338.82 +1,424.62 model.rho 0.01 +4,292.44 +7,639.82 +11,932.26 model.alpha1 0.01/yr -116,347.98 -87,565.00 -203,912.98 model.alpha2 0.01/yr +403.66 -3,117.77 -2,714.11 model.theta1 1 bp +0.00 +0.00 +0.00 model.theta2 1 bp +0.00 +0.00 +0.00 model.g10 1 bp +0.00 +0.00 +0.00 model.g20 1 bp +0.00 +0.00 +0.00 notional $1m each +358.99 +440.33 +799.31 funding 1 bp +0.00 +11,742.01 +11,742.01 Hazard and recovery affect only CVA. The funding spread affects only MVA. The two accounts share the same model and rates curve. G2++ centres its factors to fit the curve, cancelling shifts in their initial levels and long-run means. The table rounds each value to cents independently."
  ],
  [
    "aad.html#check-by-repricing",
    "Fast AAD for CVA and MVA",
    "Check by repricing",
    "Use the same random key for both sides of each central difference. Bump the entire zero curve and the entire hazard curve separately. Check the proportionality of the charges to book size, the linear funding charge and the effect of recovery. In [8] def parallel_cost(rate_shift, hazard_shift): rates = replace(curve, quotes=curve.quotes + rate_shift) hazards = replace( credit.curve, hazard_rates=credit.curve.hazard_rates + hazard_shift ) return total(rates, model, replace(credit, curve=hazards), gross, inputs[-1])[0] price = jax.jit(parallel_cost) h = 1e-8 print(\"USD/bp AAD Repricing\") for label, derivative, dr, dhazard in [ (\"Rates\", dc.quotes.sum(), h, 0.0), (\"Hazards\", dh.curve.hazard_rates.sum(), 0.0, h), ]: fd = (price(dr, dhazard) - price(-dr, -dhazard)) / (2 * h) print(f\"{label:8} {derivative * bp:13.4f} {fd * bp:13.4f}\") np.testing.assert_allclose(fd * bp, derivative * bp, rtol=1e-5, atol=0.01) np.testing.assert_allclose(db, value / gross, rtol=1e-9) np.testing.assert_allclose(df, amounts[1] / inputs[-1], rtol=1e-9) np.testing.assert_allclose(dh.recovery, -amounts[0] / (1 - credit.recovery), rtol=1e-9) print(\"Notional, funding and recovery checks passed.\") Output USD/bp AAD Repricing Rates -24770.8062 -24770.8062 Hazards 8068.1718 8068.1718 Notional, funding and recovery checks passed. Try a volatility bump. Will two bump sizes give the same answer? Compare the local AAD result with a central difference at each scale. Change only the first factor volatility. In [9] def shifted_cost(shift): shifted = replace(model, sigma1=model.sigma1 + shift) return total(curve, shifted, *inputs[2:])[0] print(f\"AAD {dm.sigma1 * bp:.6f} USD/bp\") for h in (1e-6, 1e-8): fd = (shifted_cost(h) - shifted_cost(-h)) / (2 * h) print(f\"Reprice at {h:.0e} {fd * bp:.6f} USD/bp\") np.testing.assert_allclose(fd, dm.sigma1, rtol=1e-4) Output AAD 32647.916078 USD/bp Reprice at 1e-06 32646.777645 USD/bp Reprice at 1e-08 32647.916083 USD/bp The smaller bump tracks AAD on these paths. A larger move can change which paths determine the empirical quantile. This checks a local derivative of one simulation. Repeat with other seeds and path counts before drawing conclusions about the stability of the MVA sensitivity."
  ],
  [
    "aad.html#time-a-warm-run",
    "Fast AAD for CVA and MVA",
    "Time a warm run",
    "Reuse the compiled function with unchanged input shapes and types. Wait for JAX to finish each call. This measures the combined value and gradient on one device, excluding compilation and the separate Jacobian. Your timing will vary. In [10] repeats = 3 start = perf_counter() for _ in range(repeats): jax.block_until_ready(aad(*inputs)) elapsed = perf_counter() - start print(f\"Warm value and gradient {1000 * elapsed / repeats:.2f} ms/call\") print(f\"{repeats} calls on {jax.default_backend().upper()}\") Output Warm value and gradient 821.01 ms/call 3 calls on CPU To differentiate another input, expose its floating-point leaves to a numerical function and select the argument with argnums . Keep booking logic, grid construction and NumPy validation outside the compiled function. Registration alone does not make dates, masks or the entire network_risk workflow differentiable. See the PyTree catalogue for registered inputs and the JAX guide to automatic differentiation for more on reverse mode."
  ],
  [
    "api.html#python-api",
    "Python API",
    "Python API",
    "Look up a record to see its declared fields in order, or a function to check its arguments and return type. Each module heading gives the import path. Source links open the definition on GitHub. The index reads the package declarations at build time. It omits private helpers and JAX tree plumbing. RatesTrade is the union of InterestRateSwap , ZeroCouponBond and FixedCouponBond . CreditTerms is also available from openxva.network ."
  ],
  [
    "api.html#openxvacredit",
    "Python API",
    "openxva.credit",
    ""
  ],
  [
    "api.html#build_credit_terms",
    "Python API",
    "build_credit_terms",
    "Source build_credit_terms(data: CreditData) -> CreditTerms"
  ],
  [
    "api.html#counterparty",
    "Python API",
    "Counterparty",
    "Source identifier: str = field(metadata={'static': True}) credit_curve: CreditCurve recovery_rate: ArrayLike netting_sets: tuple[NettingSet, ...]"
  ],
  [
    "api.html#creditcurve",
    "Python API",
    "CreditCurve",
    "Source survival_probability(self, time: ArrayLike) -> Array default_probability(self, start: ArrayLike, end: ArrayLike) -> Array"
  ],
  [
    "api.html#creditdata",
    "Python API",
    "CreditData",
    "Source as_of: date pillar_times: ArrayLike values: ArrayLike input_type: Literal['hazard_rates', 'survival_probabilities'] recovery: ArrayLike from_hazard_rates(cls, *, as_of: date, pillar_times: ArrayLike, hazard_rates: ArrayLike, recovery: ArrayLike) -> Self from_survival_probabilities(cls, *, as_of: date, pillar_times: ArrayLike, probabilities: ArrayLike, recovery: ArrayLike) -> Self"
  ],
  [
    "api.html#creditterms",
    "Python API",
    "CreditTerms",
    "Source curve: CreditCurve recovery: ArrayLike"
  ],
  [
    "api.html#piecewiseflathazardcurve",
    "Python API",
    "PiecewiseFlatHazardCurve",
    "Source pillar_times: ArrayLike hazard_rates: ArrayLike from_survival_probabilities(cls, pillar_times: ArrayLike, probabilities: ArrayLike) -> Self survival_probability(self, time: ArrayLike) -> Array default_probability(self, start: ArrayLike, end: ArrayLike) -> Array"
  ],
  [
    "api.html#openxvacva",
    "Python API",
    "openxva.cva",
    ""
  ],
  [
    "api.html#cvaresult",
    "Python API",
    "CvaResult",
    "Source interval_times: Array contributions: dict[str, Array] totals: dict[str, Array] # property"
  ],
  [
    "api.html#unilateral_cva",
    "Python API",
    "unilateral_cva",
    "Source unilateral_cva(counterparties: Sequence[Counterparty], model: G2ppModel, initial_curve: DiscountCurve, integration_dates: ArrayLike, *, n_paths: int, key: Array, max_simulation_step: float) -> CvaResult"
  ],
  [
    "api.html#openxvamarket",
    "Python API",
    "openxva.market",
    ""
  ],
  [
    "api.html#callablecurve",
    "Python API",
    "CallableCurve",
    "Source parameters: Any discount_fn: Callable[[Any, ArrayLike], ArrayLike] discount(self, maturity: ArrayLike) -> Array"
  ],
  [
    "api.html#discountcurve",
    "Python API",
    "DiscountCurve",
    "Source discount(self, maturity: ArrayLike) -> Array"
  ],
  [
    "api.html#flat_discount_factor",
    "Python API",
    "flat_discount_factor",
    "Source flat_discount_factor(rate: ArrayLike, maturity: ArrayLike) -> Array"
  ],
  [
    "api.html#pillarcurve",
    "Python API",
    "PillarCurve",
    "Source pillar_times: Array quotes: Array quote_type: str = 'discount_factor' discount(self, maturity: ArrayLike) -> Array"
  ],
  [
    "api.html#scenariodiscountcurve",
    "Python API",
    "ScenarioDiscountCurve",
    "Source model: G2ppModel initial_curve: Any valuation_time: ArrayLike factors: ArrayLike discount(self, maturity: ArrayLike) -> Array"
  ],
  [
    "api.html#openxvamodels",
    "Python API",
    "openxva.models",
    ""
  ],
  [
    "api.html#g2pp_discount_factor",
    "Python API",
    "g2pp_discount_factor",
    "Source g2pp_discount_factor(model: G2ppModel, initial_curve: DiscountCurve, valuation_time: ArrayLike, maturity: ArrayLike, factors: ArrayLike) -> Array"
  ],
  [
    "api.html#g2pp_path_discounts",
    "Python API",
    "g2pp_path_discounts",
    "Source g2pp_path_discounts(model: G2ppModel, initial_curve: DiscountCurve, paths: SimulationResult) -> Array"
  ],
  [
    "api.html#g2pp_short_rate",
    "Python API",
    "g2pp_short_rate",
    "Source g2pp_short_rate(model: G2ppModel, initial_curve: DiscountCurve, valuation_time: ArrayLike, factors: ArrayLike) -> Array"
  ],
  [
    "api.html#g2ppmodel",
    "Python API",
    "G2ppModel",
    "Source alpha1: ArrayLike alpha2: ArrayLike theta1: ArrayLike theta2: ArrayLike sigma1: ArrayLike sigma2: ArrayLike rho: ArrayLike g10: ArrayLike g20: ArrayLike from_json(cls, path: str | PathLike[str]) -> 'G2ppModel'"
  ],
  [
    "api.html#simulate",
    "Python API",
    "simulate",
    "Source simulate(model: G2ppModel, times: ArrayLike, n_paths: int, key: Array) -> SimulationResult"
  ],
  [
    "api.html#validate_simulation_times",
    "Python API",
    "validate_simulation_times",
    "Source validate_simulation_times(times: ArrayLike) -> Array"
  ],
  [
    "api.html#openxvanetwork",
    "Python API",
    "openxva.network",
    ""
  ],
  [
    "api.html#bilateralagreement",
    "Python API",
    "BilateralAgreement",
    "Source id: str party_a: Participant party_b: Participant"
  ],
  [
    "api.html#ccpmarginpolicy",
    "Python API",
    "CCPMarginPolicy",
    "Source confidence: float = 0.99 margin_period: float = 10 / 252"
  ],
  [
    "api.html#clearedagreement",
    "Python API",
    "ClearedAgreement",
    "Source id: str member: Participant ccp: Participant margin_policy: CCPMarginPolicy = CCPMarginPolicy() party_a: Participant # property party_b: Participant # property"
  ],
  [
    "api.html#clearedmargin",
    "Python API",
    "ClearedMargin",
    "Source member: str vm_posted: Array vm_received: Array im_posted: Array mva_contributions: Array | None"
  ],
  [
    "api.html#directionalrisk",
    "Python API",
    "DirectionalRisk",
    "Source expected_exposure: Array cva_contributions: Array | None"
  ],
  [
    "api.html#network_risk",
    "Python API",
    "network_risk",
    "Source network_risk(network: TradeNetwork, model: G2ppModel, initial_curve: DiscountCurve, observation_dates: ArrayLike, *, integration_dates: ArrayLike, credit: Mapping[str, CreditTerms] | None=None, funding_spreads: Mapping[str, float] | None=None, im_method: Literal['pooled', 'conditional']='pooled', n_inner_paths: int | None=None, n_paths: int, key: Array, max_simulation_step: float) -> NetworkRisk"
  ],
  [
    "api.html#networkrisk",
    "Python API",
    "NetworkRisk",
    "Source observation_dates: Array interval_times: Array rows: dict[RiskKey, DirectionalRisk] cleared_margin: dict[str, ClearedMargin] participant_xva(self, participant: Participant) -> ParticipantXVA"
  ],
  [
    "api.html#participant",
    "Python API",
    "Participant",
    "Source id: str name: str role: Literal['dealer', 'corporate', 'ccp'] credit: CreditData | None = field(default=None, compare=False, hash=False)"
  ],
  [
    "api.html#participantxva",
    "Python API",
    "ParticipantXVA",
    "Source cva: Array | None dva: Array | None mva: Array | None = 0.0 adjustment: Array | None # property"
  ],
  [
    "api.html#riskkey",
    "Python API",
    "RiskKey",
    "Source scope: Literal['agreement', 'trade'] id: str viewer: str counterparty: str"
  ],
  [
    "api.html#trade",
    "Python API",
    "Trade",
    "Source id: str product: ProductT parties: tuple[Participant, Participant] | None = None agreement: BilateralAgreement | ClearedAgreement | None = None between(self, first: Participant, second: Participant) -> Self under(self, agreement: BilateralAgreement | ClearedAgreement) -> Self sign(self, viewer: Participant | None=None) -> int"
  ],
  [
    "api.html#trade_mtm_paths",
    "Python API",
    "trade_mtm_paths",
    "Source trade_mtm_paths(trade: Trade, model: G2ppModel, initial_curve: DiscountCurve, paths: SimulationResult, grid: SimulationGrid, *, viewer: Participant | None=None, fixing_indices: ArrayLike | None=None) -> Array"
  ],
  [
    "api.html#tradenetwork",
    "Python API",
    "TradeNetwork",
    "Source currency: str participants: tuple[Participant, ...] agreements: tuple[BilateralAgreement | ClearedAgreement, ...] trades: tuple[Trade, ...] with_trade(self, trade: Trade) -> Self"
  ],
  [
    "api.html#openxvaportfolio",
    "Python API",
    "openxva.portfolio",
    ""
  ],
  [
    "api.html#nettingset",
    "Python API",
    "NettingSet",
    "Source trades: tuple[RatesTrade, ...]"
  ],
  [
    "api.html#openxvapricing",
    "Python API",
    "openxva.pricing",
    ""
  ],
  [
    "api.html#bond_mtm_paths",
    "Python API",
    "bond_mtm_paths",
    "Source bond_mtm_paths(bond: ZeroCouponBond | FixedCouponBond, model: G2ppModel, initial_curve: DiscountCurve, result: SimulationResult, grid: SimulationGrid) -> Array"
  ],
  [
    "api.html#bond_present_value",
    "Python API",
    "bond_present_value",
    "Source bond_present_value(bond: ZeroCouponBond | FixedCouponBond, valuation_time: ArrayLike, discount_curve: DiscountCurve) -> Array"
  ],
  [
    "api.html#coupon_summary",
    "Python API",
    "coupon_summary",
    "Source coupon_summary(product: FixedLeg | FloatingLeg | InterestRateSwap, valuation_time: float, fixings: Fixings | None=None, discount_curve: DiscountCurve | None=None, *, scenario: int=0) -> str"
  ],
  [
    "api.html#fixed_coupon_bond_present_value",
    "Python API",
    "fixed_coupon_bond_present_value",
    "Source fixed_coupon_bond_present_value(coupon_cash_flows: ArrayLike, notional: ArrayLike, discount_factors: ArrayLike) -> Array"
  ],
  [
    "api.html#fixed_leg_present_value",
    "Python API",
    "fixed_leg_present_value",
    "Source fixed_leg_present_value(leg: FixedLeg, valuation_time: ArrayLike, discount_curve: DiscountCurve) -> Array"
  ],
  [
    "api.html#floating_leg_present_value",
    "Python API",
    "floating_leg_present_value",
    "Source floating_leg_present_value(leg: FloatingLeg, valuation_time: ArrayLike, discount_curve: DiscountCurve, fixings: Fixings) -> Array"
  ],
  [
    "api.html#par_swap_rate",
    "Python API",
    "par_swap_rate",
    "Source par_swap_rate(swap: InterestRateSwap, valuation_time: ArrayLike, discount_curve: DiscountCurve, fixings: Fixings) -> Array"
  ],
  [
    "api.html#present_value",
    "Python API",
    "present_value",
    "Source present_value(cash_flows: ArrayLike, discount_factors: ArrayLike) -> Array"
  ],
  [
    "api.html#simulated_fixings",
    "Python API",
    "simulated_fixings",
    "Source simulated_fixings(model: G2ppModel, initial_curve: DiscountCurve, floating_leg: FloatingLeg, result: SimulationResult, grid: SimulationGrid, fixing_indices: ArrayLike) -> Fixings"
  ],
  [
    "api.html#swap_mtm_paths",
    "Python API",
    "swap_mtm_paths",
    "Source swap_mtm_paths(swap: InterestRateSwap, model: G2ppModel, initial_curve: DiscountCurve, result: SimulationResult, grid: SimulationGrid, fixing_indices: ArrayLike) -> Array"
  ],
  [
    "api.html#swap_present_value",
    "Python API",
    "swap_present_value",
    "Source swap_present_value(swap: InterestRateSwap, valuation_time: ArrayLike, discount_curve: DiscountCurve, fixings: Fixings) -> Array"
  ],
  [
    "api.html#validate_required_fixings",
    "Python API",
    "validate_required_fixings",
    "Source validate_required_fixings(leg: FloatingLeg, valuation_time: ArrayLike, fixings: Fixings) -> None"
  ],
  [
    "api.html#zero_coupon_bond_present_value",
    "Python API",
    "zero_coupon_bond_present_value",
    "Source zero_coupon_bond_present_value(notional: ArrayLike, discount_factor: ArrayLike) -> Array"
  ],
  [
    "api.html#openxvaproducts",
    "Python API",
    "openxva.products",
    ""
  ],
  [
    "api.html#fixedcouponbond",
    "Python API",
    "FixedCouponBond",
    "Source fixed_leg: FixedLeg redemption: Array"
  ],
  [
    "api.html#fixedleg",
    "Python API",
    "FixedLeg",
    "Source schedule: Schedule notional: Array fixed_rate: Array direction: Array"
  ],
  [
    "api.html#fixings",
    "Python API",
    "Fixings",
    "Source rates: Array available: Array"
  ],
  [
    "api.html#floatingleg",
    "Python API",
    "FloatingLeg",
    "Source schedule: Schedule fixing_times: Array notional: Array spread: Array direction: Array"
  ],
  [
    "api.html#interestrateswap",
    "Python API",
    "InterestRateSwap",
    "Source fixed_leg: FixedLeg floating_leg: FloatingLeg"
  ],
  [
    "api.html#schedule",
    "Python API",
    "Schedule",
    "Source accrual_starts: Array accrual_ends: Array payment_times: Array accrual_fractions: Array"
  ],
  [
    "api.html#zerocouponbond",
    "Python API",
    "ZeroCouponBond",
    "Source notional: Array maturity: Array"
  ],
  [
    "api.html#openxvarisk",
    "Python API",
    "openxva.risk",
    ""
  ],
  [
    "api.html#exposureprofile",
    "Python API",
    "ExposureProfile",
    "Source valuation_times: Array expected_exposure: Array expected_negative_exposure: Array running_epe(self) -> Array from_mtm_paths(cls, valuation_times: ArrayLike, net_mtm: ArrayLike) -> Self simulate(cls, netting_set: NettingSet, model: G2ppModel, initial_curve: DiscountCurve, valuation_times: ArrayLike, *, n_paths: int, key: Array) -> Self"
  ],
  [
    "api.html#netting_set_mtm_paths",
    "Python API",
    "netting_set_mtm_paths",
    "Source netting_set_mtm_paths(netting_set: NettingSet, model: G2ppModel, initial_curve: DiscountCurve, paths: SimulationResult, grid: SimulationGrid) -> Array"
  ],
  [
    "api.html#openxvasimulation",
    "Python API",
    "openxva.simulation",
    ""
  ],
  [
    "api.html#build_simulation_grid",
    "Python API",
    "build_simulation_grid",
    "Source build_simulation_grid(valuation_times: ArrayLike, fixing_times_by_product: Iterable[ArrayLike], extra_times: ArrayLike | None=None, *, tolerance: float=1e-12) -> SimulationGrid"
  ],
  [
    "api.html#simulationconfig",
    "Python API",
    "SimulationConfig",
    "Source n_paths: int seed: int from_json(cls, path: str | PathLike[str]) -> 'SimulationConfig'"
  ],
  [
    "api.html#simulationgrid",
    "Python API",
    "SimulationGrid",
    "Source times: Array valuation_indices: Array fixing_indices: tuple[Array, ...]"
  ],
  [
    "api.html#simulationresult",
    "Python API",
    "SimulationResult",
    "Source times: Array factors: Array"
  ],
  [
    "bookings.html#trades-and-agreements",
    "Trades and agreements",
    "Trades and agreements",
    "Two opposite trades can have zero combined market value and still expose both parties to default. Their agreement determines whether the engine can offset them before measuring exposure."
  ],
  [
    "bookings.html#network-records",
    "Trades and agreements",
    "Network records",
    "A TradeNetwork is a single-currency snapshot. Each of its three collections uses a separate ID namespace. IDs and the currency label must be nonblank strings. Collection Record How it relates to the book participants Participant(id, name, role, credit) A party with role dealer , corporate or ccp and optional dated credit inputs agreements BilateralAgreement An ID and two distinct registered participants, party_a and party_b agreements ClearedAgreement An ID, a non-CCP member , a ccp and a margin_policy trades Trade A unique trade ID, a product, an optional pair of parties and an optional agreement An agreement can cover many trades. A trade can belong to at most one agreement. Register its parties and agreement in the network. Calling new_book = book.with_trade(trade) returns a new snapshot. A repeated trade ID replaces the existing booking. The original book stays unchanged."
  ],
  [
    "bookings.html#what-can-net",
    "Trades and agreements",
    "What can net",
    "Booking Sign and grouping Trade(id, product) Standalone inventory, excluded from network risk trade.between(a, b) Party a holds the product and b holds its opposite. The trade is its own group. booked.under(agreement) The two parties must match the agreement in either order. Values net by agreement ID. Suppose the bank has a receivable of USD 120 and a liability of USD 100 on one path. Under a single bilateral agreement the positive part is USD 20. Under two separate agreements it is USD 120 on the first and zero on the second. Use the directional keys to keep these groups separate."
  ],
  [
    "bookings.html#credit-inputs",
    "Trades and agreements",
    "Credit inputs",
    "Participant.credit optionally stores a CreditData snapshot. Loading a snapshot does not automatically apply it to a calculation. Build a CreditTerms object for each participant whose default you want to model and pass the mapping to network_risk under credit . Field Meaning as_of Python datetime.date giving the time origin. The caller aligns it with the market data. pillar_times Positive increasing vector of year fractions from that date input_type and values hazard_rates for nonnegative annual intensities or survival_probabilities for nonincreasing probabilities in (0, 1]. One value per pillar. recovery Constant recovery fraction between 0 and 1 inclusive build_credit_terms(data) converts the inputs into a piecewise-flat hazard curve and a recovery. The final hazard extends beyond the last pillar. The mapping key is the participant ID . For cleared trades, the funding spread uses the member\u2019s participant ID, while margin outputs use the agreement ID."
  ],
  [
    "bookings.html#a-portfolio-without-a-network",
    "Trades and agreements",
    "A portfolio without a network",
    "For a one-sided exposure calculation, construct a NettingSet from a nonempty tuple of swaps or bonds directly. Group one or more sets into a Counterparty with a distinct identifier , credit_curve and recovery_rate . Unilateral CVA keeps these sets separate. Inspect the booking rules \u00b7 Run the bilateral network notebook"
  ],
  [
    "configuration.html#json-configuration",
    "JSON configuration",
    "JSON configuration",
    "examples/g2pp_parameters.json contains two independent objects. Load one or both from the same UTF-8 file. { \"model\": { \"type\": \"g2pp\", \"alpha1\": 0.1, \"alpha2\": 0.3, \"theta1\": 0.0, \"theta2\": 0.0, \"sigma1\": 0.01, \"sigma2\": 0.015, \"rho\": -0.5, \"g10\": 0.0, \"g20\": 0.0 }, \"simulation\": { \"n_paths\": 256, \"seed\": 42 } }"
  ],
  [
    "configuration.html#model-parameters",
    "JSON configuration",
    "Model parameters",
    "G2ppModel.from_json(path) reads model . Each numbered pair describes the first and second Gaussian factors. All nine numbers must be finite real scalars. Key Type and units Rule type String Exactly \"g2pp\" alpha1 , alpha2 Number per year Strictly positive mean reversion speeds theta1 , theta2 Decimal rates Long-run factor levels sigma1 , sigma2 Decimal rates per square root of a year Nonnegative absolute volatilities rho Unitless number Correlation strictly between \u22121 and 1 g10 , g20 Decimal rates Initial factor levels at time zero"
  ],
  [
    "configuration.html#simulation-settings",
    "JSON configuration",
    "Simulation settings",
    "SimulationConfig.from_json(path) reads simulation . It returns settings. The caller creates a random key and supplies the times to simulate. Key Type Rule n_paths Integer Positive number of simulated paths seed Integer From 0 through 4,294,967,295 inclusive"
  ],
  [
    "configuration.html#validation",
    "JSON configuration",
    "Validation",
    "Each loader checks only its own object. Within that object every key is required and extra keys raise ValueError . A missing section or a section that is not a JSON object raises TypeError . Other top-level sections are ignored. Store the curve, dates, trades and credit assumptions separately if you need to replay a calculation. See the worked example and the section reader ."
  ],
  [
    "datasets.html#termination-datasets",
    "Termination datasets",
    "Termination datasets",
    "Of 721 fixed-floating swaps in the March 2025 sample, 23 terminated early in the first 182 days. How does that observation affect a quote? Two CSV files trace the calculation from reported events to a modelled credit valuation adjustment (CVA)."
  ],
  [
    "datasets.html#full-termination-cohortscsv",
    "Termination datasets",
    "full-termination-cohorts.csv",
    "The cohort file contains 32 rows. Each combination of cohort , product , age_start_days and subset identifies one row. Field Type Meaning cohort Text Trade event month ( YYYY-MM ), March, May, July or September 2025. product Text OIS or Fixed-floating , both in USD. age_start_days Integer First day of the age band, 0 or 182. Trade date is day 0. subset Text all eligible trades or uncorrected , which excludes linked corrections. at_risk Integer Trades open at the start of the band, including those exiting during it. full_terminations Integer Trades whose first TERM falls in the band with event type ETRM . other_exits Integer Trades whose first TERM falls in the band with another event type. The extractor reads public DTCC CFTC rates archives. It selects uncleared NEWT/TRAD records with 1,095\u20131,828 days to expiry and links lifecycle messages by original dissemination identifier. It excludes trades with an EROR or REVI message on days 0\u2013363. The two subsets overlap. Adding them would double-count trades."
  ],
  [
    "datasets.html#full-termination-pricingcsv",
    "Termination datasets",
    "full-termination-pricing.csv",
    "The pricing file contains 540 scenarios. The first six fields form the unique key. Field Type Meaning cohort Text Origin month or pooled across the four months. product Text Source cohort product. subset Text Source cohort correction filter. hazard Decimal Annual default intensity, 0.01, 0.02 or 0.04. book Text Starting portfolio, mixed , payer or receiver . policy Text Quote assumptions, base , stress or signed . first_rate Decimal Fraction of open trades terminating early on days 0\u2013181. second_rate Decimal Corresponding fraction on days 182\u2013363, conditional on remaining open. total_shift_bp Decimal Modelled quote change from runoff, in basis points. termination_shift_bp Decimal Additional change from allowing terminations alongside new orders, in basis points. The pricing example turns the two age rows into two rate columns. For pooled , it sums counts before dividing within each band. It assumes events occur at 0.5 and 1 year, independently of rates and conditional on counterparty survival. The aggregate frequencies cannot identify a particular client\u2019s behaviour."
  ],
  [
    "datasets.html#check-the-rates-offline",
    "Termination datasets",
    "Check the rates offline",
    "Run this from the repository root. In the March cohort, 23 full terminations and seven other exits left 691 trades at risk on day 182. The two rates are 23/721 and 11/691. import csv from pathlib import Path def march_rows(name): path = Path(\"output\") / f\"full-termination-{name}.csv\" with path.open(newline=\"\", encoding=\"utf-8\") as stream: return [ row for row in csv.DictReader(stream) if row[\"cohort\"] == \"2025-03\" and row[\"product\"] == \"Fixed-floating\" and row[\"subset\"] == \"all\" ] rates = { int(row[\"age_start_days\"]): int(row[\"full_terminations\"]) / int(row[\"at_risk\"]) for row in march_rows(\"cohorts\") } scenarios = march_rows(\"pricing\") assert len(scenarios) == 27 for row in scenarios: assert float(row[\"first_rate\"]) == rates[0] assert float(row[\"second_rate\"]) == rates[182] print(f\"{rates[0]:.2%}, {rates[182]:.2%}\") # 3.19%, 1.59%"
  ],
  [
    "datasets.html#refresh-the-files",
    "Termination datasets",
    "Refresh the files",
    "Both commands overwrite tracked files. The first downloads daily archives from 1 March 2025 through 7 October 2026 and replaces the cohorts. To reprice the saved cohorts offline, run only the second command in the installed project environment. python examples/full_termination_cohorts.py python examples/price_full_terminations.py --steps 24"
  ],
  [
    "index.html#openxva-data-guide",
    "Overview",
    "OpenXVA data guide",
    "Follow a trade from its first cash flow to a counterparty exposure or a margin funding cost. Use this guide to find a field, check its units and see how OpenXVA groups results."
  ],
  [
    "index.html#from-inputs-to-risk",
    "Overview",
    "From inputs to risk",
    "Market inputs Curve and G2++ Trade network Trades and agreements network_risk Shared paths Directional risk Exposure and CVA Cleared margin VM, IM and MVA The Python library holds trades and results in memory. It has no database connection or persistent trade store. You construct the book, supply the market inputs and decide which outputs to save. Start with one bond and two counterparties . Read the value from each side and see why the two risk rows differ even though they share the same price paths."
  ],
  [
    "index.html#find-the-right-record",
    "Overview",
    "Find the right record",
    "I want to\u2026 Start here Load model parameters and reproduce a run JSON settings and simulation grids Check a coupon, fixing or payment sign Products and cash flows Decide which trades offset Trades and agreements Reconcile exposure, CVA or margin balances Risk and margin outputs Look up a field type or a function signature Python API"
  ],
  [
    "index.html#saved-data",
    "Overview",
    "Saved data",
    "The termination datasets pair public swap event counts with modelled quote shifts. They belong to a separate credit pricing example. The core engine never loads them automatically. The flow MVA study uses synthetic future orders and compares the cost of funding a cleared account with and without a new trade. The repository includes the path ledger and a grid of 60 example quotes."
  ],
  [
    "index.html#working-conventions",
    "Overview",
    "Working conventions",
    "Times are year fractions from valuation unless a file specifies calendar days. Enter rates as decimals. A rate of 0.0325 means 3.25%, and one basis point is 0.0001 . Each network uses one currency and one initial discount curve."
  ],
  [
    "markets.html#markets-and-scenarios",
    "Markets and scenarios",
    "Markets and scenarios",
    "A run needs an initial discount curve, a model and a grid of event times. You can reuse the same simulated factors across trades. Keep the time origin and currency consistent across every input."
  ],
  [
    "markets.html#initial-curve",
    "Markets and scenarios",
    "Initial curve",
    "PillarCurve converts market inputs into discount factors. Use the strings below exactly. Field Representation Interpretation pillar_times Vector of length K > 0 Finite, positive, strictly increasing years quotes Vector of length K Finite quotes aligned with the pillars quote_type \"discount_factor\" by default Each quote must be positive quote_type \"zero_rate\" Continuously compounded decimal zero rates, which may be negative The curve anchors the time-zero discount factor at one, interpolates its logarithm linearly and extends the last log slope beyond the final pillar. CallableCurve(parameters, discount_fn) lets you supply a function of parameters and maturity instead. With JAX, the choice of quote determines the derivative. The following example differentiates a USD 100 repayment with respect to a decimal zero rate . The result for a one-basis-point increase is a first-order approximation to the change in value. import jax import jax.numpy as jnp from openxva.market import PillarCurve jax.config.update(\"jax_enable_x64\", True) def price(quotes): curve = PillarCurve([1.0], quotes, \"zero_rate\") return 100.0 * curve.discount(1.0) change = jax.grad(price)(jnp.array([0.03]))[0] * 1e-4 print(f\"{change:.6f} USD\") # -0.009704 USD A swap quote would require a mapping from the quoted instrument to the curve. This calculation differentiates the supplied pillar directly."
  ],
  [
    "markets.html#simulation-grids",
    "Markets and scenarios",
    "Simulation grids",
    "build_simulation_grid merges zero, requested valuation dates, relevant fixing times and optional extra times. Provide increasing nonnegative valuation dates and one fixing vector per swap in portfolio order. Input times within the default tolerance of 1e-12 years can share a grid index. SimulationGrid field Shape Meaning times (G,) Ordered simulation times, starting at zero valuation_indices (V,) Positions of the requested dates in times fixing_indices Tuple of vectors One index per coupon in each supplied fixing vector A fixing beyond the valuation horizon gets -1 . Mask the sentinel before indexing. In Python, indexing directly with -1 would select the last simulated state."
  ],
  [
    "markets.html#from-factors-to-values",
    "Markets and scenarios",
    "From factors to values",
    "simulate(model, grid.times, n_paths, key) uses exact Gaussian transitions for the two G2++ factors. The settings file supplies model parameters and the seed used to create jax.random.key . Array Shape Meaning SimulationResult.times (G,) Grid years SimulationResult.factors (P, G, 2) Two factor levels at each grid time on each of P paths g2pp_path_discounts(...) (P, G) Money-market discount factors from time zero swap_mtm_paths(...) , bond_mtm_paths(...) (P, V) Clean values after events on each requested date ScenarioDiscountCurve binds a single pair of factors to a scalar valuation time and the initial curve. Pass an absolute maturity at or after that time to discount . Path discounting integrates the deterministic shift exactly and the centred factors by the trapezoidal rule. Refine the grid to check discounting accuracy. Read the G2++ derivation"
  ],
  [
    "products.html#products-and-cash-flows",
    "Products and cash flows",
    "Products and cash flows",
    "Start with contractual cash flows from the holder\u2019s perspective. Enter a positive notional and use the leg direction to receive ( +1 ) or pay ( -1 ). The trade booking determines which party holds that position."
  ],
  [
    "products.html#coupon-schedules",
    "Products and cash flows",
    "Coupon schedules",
    "A Schedule stores four finite vectors with the same nonzero length. Entry i in each vector refers to the same coupon. Times run from the valuation origin in years. Field Example Constraint accrual_starts [0.0, 0.5] Nonnegative, ordered periods without overlap accrual_ends [0.5, 1.0] Each end follows its start payment_times [0.5, 1.0] Equal to the accrual ends accrual_fractions [0.5, 0.5] Positive coupon weights supplied by the caller"
  ],
  [
    "products.html#swaps",
    "Products and cash flows",
    "Swaps",
    "FixedLeg takes a schedule, notional, decimal fixed_rate and direction. A USD 1 million receiver at 3% earns USD 15,000 on a half-year coupon. FloatingLeg adds a decimal spread to a simple rate. Its fixing_times must equal the accrual starts. from openxva.products import FixedLeg, FloatingLeg, InterestRateSwap, Schedule schedule = Schedule([0.0, 0.5], [0.5, 1.0], [0.5, 1.0], [0.5, 0.5]) fixed = FixedLeg(schedule, 1_000_000.0, 0.03, 1) floating = FloatingLeg(schedule, schedule.accrual_starts, 1_000_000.0, 0.0, -1) swap = InterestRateSwap(fixed, floating) The legs must have opposite directions. The swap exchanges coupons only. The rates pricers exclude payments at or before the valuation time."
  ],
  [
    "products.html#fixings",
    "Products and cash flows",
    "Fixings",
    "Fixings.rates stores finite simple rates excluding the spread. Fixings.available is a Boolean array of the same shape. Both arrays use either (coupons,) or (paths, coupons) . Use a finite placeholder with False for an unknown rate. A coupon needs a known fixing when its reset is at or before valuation and its payment is still due. In the swap above, at time zero the first fixing is required and the second is projected. At time 0.5 the first coupon has settled and the second fixing is required. Call validate_required_fixings on concrete inputs before using a JIT-compiled pricer."
  ],
  [
    "products.html#bonds",
    "Products and cash flows",
    "Bonds",
    "Product Cash flows ZeroCouponBond Positive notional paid once at nonnegative maturity FixedCouponBond fixed_leg coupons plus the supplied scalar redemption on the final date The fixed leg\u2019s sign applies to coupons. The pricer adds the redemption as entered. For the opposite side of the whole bond, reverse the parties on the trade."
  ],
  [
    "products.html#valuation-arrays",
    "Products and cash flows",
    "Valuation arrays",
    "present_value multiplies signed cash amounts by their corresponding discount factors and sums over the final axis. Keep payment dates on that axis and paths or other batch dimensions ahead of it. The caller aligns dates. See the product declarations \u00b7 Inspect a swap in the pricing tutorial"
  ],
  [
    "pytrees.html#jax-pytree-catalogue",
    "JAX PyTree catalogue",
    "JAX PyTree catalogue",
    "JAX traverses these containers to find numerical leaves. Registration makes the container usable by JAX transformations. The pricing function and the selected floating-point inputs determine which derivatives can be computed."
  ],
  [
    "pytrees.html#which-pytree-should-i-differentiate",
    "JAX PyTree catalogue",
    "Which PyTree should I differentiate?",
    "Start with a scalar price or charge. Choose the input that represents the move you want to measure and keep other inputs fixed. Sensitivity Input PyTree Read from its gradient Zero rate or discount factor by pillar PillarCurve quotes in the curve's quote convention Parametric curve risk CallableCurve parameters in the same nested structure Annual hazard by interval PiecewiseFlatHazardCurve hazard_rates Joint hazard and recovery risk CreditTerms with a piecewise flat curve curve.hazard_rates and recovery Credit inputs before curve construction CreditData values in hazard or survival units, and recovery Model parameter risk G2ppModel For example, sigma1 , sigma2 and rho Local state risk at a fixed valuation time ScenarioDiscountCurve factors for the two G2++ factors For a scalar function of a zero-rate curve and credit terms, request both gradients in one call. value, (dr, dc) = jax.value_and_grad(pv, argnums=(0, 1))(rates, credit) zero_rate_pv01 = 1e-4 * dr.quotes hazard_pv01 = 1e-4 * dc.curve.hazard_rates Each entry estimates the signed change in currency for a one-basis-point increase in one decimal rate. For sensitivity to quoted swaps or CDS spreads, include the curve calibration in the derivative. For a coupon or notional, pass just that field to a wrapper and keep the rest of the trade fixed. Download the rates and credit Greeks notebook (.ipynb) CVA and MVA tutorial"
  ],
  [
    "pytrees.html#explicit-registrations",
    "JAX PyTree catalogue",
    "Explicit registrations",
    "This list is generated from every Python class declaration under src/openxva . Each link opens its source definition. Class Module Registration PiecewiseFlatHazardCurve openxva.credit Custom flattening CreditTerms openxva.credit Custom flattening CreditData openxva.credit Custom flattening Counterparty openxva.credit Dataclass PillarCurve openxva.market.discount_curves Custom flattening CallableCurve openxva.market.discount_curves Custom flattening ScenarioDiscountCurve openxva.market.scenario_curves Custom flattening G2ppModel openxva.models.g2pp Custom flattening NettingSet openxva.portfolio Dataclass Schedule openxva.products.rates Dataclass FixedLeg openxva.products.rates Dataclass FloatingLeg openxva.products.rates Dataclass Fixings openxva.products.rates Dataclass InterestRateSwap openxva.products.rates Dataclass ZeroCouponBond openxva.products.rates Dataclass FixedCouponBond openxva.products.rates Dataclass"
  ],
  [
    "pytrees.html#leaves-and-metadata",
    "JAX PyTree catalogue",
    "Leaves and metadata",
    "Container Dynamic leaves Static metadata PillarCurve Pillar times, quotes Quote type CallableCurve Parameter tree Discount function G2ppModel All nine parameters None ScenarioDiscountCurve Model, initial curve, valuation time, factors None Product dataclasses All declared fields, recursively None NettingSet Products in its trade tuple None PiecewiseFlatHazardCurve Pillar times, hazard rates None CreditTerms Curve, recovery None CreditData Pillar times, values, recovery As-of date, input type Counterparty Credit curve, recovery, netting sets Identifier Schedules, directions, Boolean fixing masks and integer indices can be dynamic leaves without being useful differentiation targets. Keep event dates and masks fixed when computing financial Greeks. Derivative trees preserve the input structure but their numbers need not satisfy the original financial constraints. Custom unflattening in the curve, model and credit classes accommodates that. Some registered product dataclasses validate reconstructed gradient fields and can reject them. Select individual floating-point product fields through a wrapper when this occurs."
  ],
  [
    "pytrees.html#namedtuple-containers",
    "JAX PyTree catalogue",
    "NamedTuple containers",
    "JAX recognises these automatically. Their strings, optional values and indices still require care when selecting inputs for transformations. Class Module Registration CvaResult openxva.cva NamedTuple ClearedMargin openxva.network.margin NamedTuple RiskKey openxva.network.risk NamedTuple DirectionalRisk openxva.network.risk NamedTuple ParticipantXVA openxva.network.risk NamedTuple NetworkRisk openxva.network.risk NamedTuple ExposureProfile openxva.risk NamedTuple SimulationGrid openxva.simulation.grids NamedTuple SimulationResult openxva.simulation.results NamedTuple Participant , Trade , TradeNetwork , BilateralAgreement , ClearedAgreement , CCPMarginPolicy and SimulationConfig are ordinary dataclasses without PyTree registration. Keep booking and validation outside the compiled numerical kernel."
  ],
  [
    "pytrees.html#select-what-to-differentiate",
    "JAX PyTree catalogue",
    "Select what to differentiate",
    "Use jax.value_and_grad for one scalar objective and jax.jacrev for separate output sensitivities. A custom curve function must itself use JAX-compatible operations. Registration alone does not make arbitrary Python code differentiable. Run the CVA and MVA tutorial ."
  ],
  [
    "research.html#flow-mva-exports",
    "Flow MVA exports",
    "Flow MVA exports",
    "The experimental flow study asks how future hedges change the cost of funding initial margin on a new swap. It compares a 30-swap USD book running off to maturity with the same book receiving future trades in one clearing account. Open the executed study or inspect the path ledger and quote grid on GitHub. Both datasets are synthetic. The core cleared margin calculation runs independently of these files."
  ],
  [
    "research.html#path_pnlcsv",
    "Flow MVA exports",
    "path_pnl.csv",
    "One row represents one market and order path. The integer pair (seed, path) identifies it. For a USD 25 million five-year swap, the study reuses the same scenario across six portfolios. Each cost is a discounted USD amount. Field Portfolio or interpretation fills Count of executed future orders, from zero to four A Opening book running off B_flow Opening book with future hedges C_rec , C_pay Runoff book plus the proposed receiver or payer D_rec , D_pay Flow book plus the corresponding proposed swap rec_pnl_runoff , rec_pnl_flow Receiver funding P&L for each fee rule, USD pay_pnl_runoff , pay_pnl_flow Payer funding P&L for each fee rule, USD For a receiver, compare C_rec \u2212 A with D_rec \u2212 B_flow . The latter is the incremental cost on a path with future hedges. Each fee rule charges the mean of its corresponding cost on seeds 8 and 19. The P&L fields are blank on those training paths. On seed 41, each P&L equals the frozen fee less the same realised incremental flow cost. This retrospective split compares funding charges under one simulated order law. It excludes trading revenue and execution effects outside the study."
  ],
  [
    "research.html#trade_surfacecsv",
    "Flow MVA exports",
    "trade_surface.csv",
    "Each row summarises one quote. The key combines fixed_side ( Receive or Pay ), tenor_years and positive notional_usd . The study crosses two directions, six maturities and five notionals to obtain 60 rows. Field or prefix Meaning par_decimal Fixed coupon as a decimal rate usd_per_coupon_bp Dollar value of a one-basis-point coupon change, in magnitude runoff Mean incremental cost without future flow correction Mean paired difference, flow cost less runoff cost flow_aware Runoff charge plus the signed correction correction_low95 , correction_high95 Approximate 95% interval for the mean correction using 1.96 standard errors gaussian_correction , gaussian_error Analytical approximation and its difference from the simulated mean correction share_cost_increases Fraction of paths on which the incremental cost rises by more than USD 0.01 The seven cost and interval prefixes have both _usd and _bp columns. Divide the dollar value by usd_per_coupon_bp to convert to coupon basis points, allowing for rounding. The interval measures Monte Carlo uncertainty in the mean. Individual path outcomes can lie well outside it."
  ],
  [
    "results.html#risk-and-margin-outputs",
    "Risk and margin outputs",
    "Risk and margin outputs",
    "Why can a cleared swap show zero expected exposure and still cost money to fund? OpenXVA assumes that variation margin covers the current mark-to-market. The clearing member still posts initial margin against possible losses during closeout. To reconcile the two figures, look up the same agreement in both NetworkRisk.rows and NetworkRisk.cleared_margin ."
  ],
  [
    "results.html#dates-and-units",
    "Risk and margin outputs",
    "Dates and units",
    "network_risk returns amounts in the network currency. Times are year fractions from valuation. Use the returned arrays to label each series. Field Length What it indexes observation_dates O The requested dates for exposure and margin balances interval_times I + 1 The boundaries of I intervals for default losses and funding costs Contribution i covers the interval between boundaries i and i + 1 . The engine combines integration dates starting at zero with payments, resets and available credit pillars through final maturity. A coupon date can therefore split one requested interval into two."
  ],
  [
    "results.html#exposure-profiles",
    "Risk and margin outputs",
    "Exposure profiles",
    "For a single netting set, ExposureProfile.from_mtm_paths takes an array of signed values with paths in rows and valuation dates in columns. At each date, expected_exposure averages the positive part. expected_negative_exposure averages the magnitude of the negative part. Both series are nonnegative and undiscounted. With strictly increasing dates starting at zero, running_epe() returns the time average of linearly interpolated expected exposure up to each date. Its opening value equals the opening exposure."
  ],
  [
    "results.html#directional-risk",
    "Risk and margin outputs",
    "Directional risk",
    "Each agreement with trades produces two rows, one per direction. For example, RiskKey(\"agreement\", \"A1\", \"bank\", \"client\") measures the bank's exposure to the client. Swap the final two IDs for the client's view. Each trade with two parties and no agreement has its own pair of rows under scope \"trade\" and its trade ID. Standalone inventory has no row. DirectionalRisk field Shape Interpretation expected_exposure (O,) Mean positive part of the viewer's net value, undiscounted cva_contributions (I,) or None Time-zero expected credit losses by interval For bilateral positions, the engine nets signed values within each group on each path before taking the positive part. It discounts midpoint exposure path by path, averages it and multiplies by the interval default probability and 1 - recovery . Missing counterparty terms in the credit mapping leave CVA unavailable. Cleared rows contain explicit zeros for both fields under the full variation margin assumption."
  ],
  [
    "results.html#cleared-margin",
    "Risk and margin outputs",
    "Cleared margin",
    "Look up cleared_margin[agreement.id] for the clearing member's balances. The member field holds the ID of the participant whose funding spread applies. Let V be the net value to that member on a path. ClearedMargin field Shape Interpretation vm_posted (O,) Variation margin posted, mean(max(-V, 0)) vm_received (O,) Variation margin received, mean(max(V, 0)) im_posted (O,) Mean initial margin posted mva_contributions (I,) or None Time-zero cost of funding posted initial margin The margin prototype takes a loss quantile over the margin period, includes intervening settlements and floors the result at zero. The default policy uses 99% confidence and 10 / 252 years. Pooled estimation takes one quantile across outer paths per date. Conditional estimation uses n_inner_paths continuations from each outer state. Both estimates use simulated value at risk (VaR). This workflow does not implement ISDA SIMM or reproduce a specific clearing house\u2019s rules. For each interval, the funding charge is spread \u00d7 interval length \u00d7 mean(discount factor \u00d7 posted IM) at the midpoint. Supply the annual decimal spread in funding_spreads[member.id] . Omitting it leaves MVA unavailable."
  ],
  [
    "results.html#participant-totals",
    "Risk and margin outputs",
    "Participant totals",
    "result.participant_xva(participant) sums the viewer's CVA, the opposite side's CVA as own-default benefit (DVA), and the member's funding costs (MVA). The signed adjustment to clean value is dva - cva - mva . A missing contribution makes its total and the adjustment None . A participant with no bookings has zero totals."
  ],
  [
    "results.html#unilateral-cva",
    "Risk and margin outputs",
    "Unilateral CVA",
    "The separate unilateral_cva calculation returns a CvaResult . Its contributions[counterparty.identifier] matrix has one row per legal netting set in input order and one column per interval. totals[counterparty.identifier] sums both axes into a time-zero charge."
  ],
  [
    "walkthrough.html#your-first-risk-calculation",
    "Your first risk calculation",
    "Your first risk calculation",
    "A bank will receive USD 100 from a client in one year. Trace that payment into the bank\u2019s exposure, then look at the same trade from the client\u2019s side."
  ],
  [
    "walkthrough.html#prepare-the-environment",
    "Your first risk calculation",
    "Prepare the environment",
    "From an OpenXVA checkout , use Python 3.12 and uv. Run the Python blocks in order in the same session from the repository root. uv sync --locked --inexact uv run --no-sync python"
  ],
  [
    "walkthrough.html#load-the-market",
    "Your first risk calculation",
    "Load the market",
    "The JSON file supplies 256 paths and a seed. Supply the curve separately. A single 3% continuously compounded zero rate gives a one-year discount factor of approximately 0.970446. import jax from openxva.credit import CreditTerms, PiecewiseFlatHazardCurve from openxva.market import PillarCurve from openxva.models import G2ppModel from openxva.network import ( BilateralAgreement, Participant, RiskKey, Trade, TradeNetwork, network_risk, ) from openxva.products import ZeroCouponBond from openxva.simulation import SimulationConfig jax.config.update(\"jax_enable_x64\", True) path = \"examples/g2pp_parameters.json\" model = G2ppModel.from_json(path) config = SimulationConfig.from_json(path) curve = PillarCurve([1.0], [0.03], \"zero_rate\")"
  ],
  [
    "walkthrough.html#book-the-payment",
    "Your first risk calculation",
    "Book the payment",
    "The first party in between receives the product cash flows. The agreement ID will also identify the netting group in the results. bank = Participant(\"bank\", \"Bank\", \"dealer\") client = Participant(\"client\", \"Client\", \"corporate\") agreement = BilateralAgreement(\"A1\", bank, client) payment = Trade(\"T1\", ZeroCouponBond(100.0, 1.0)) trade = payment.between(bank, client).under(agreement) book = TradeNetwork(\"USD\", (bank, client), (agreement,), (trade,))"
  ],
  [
    "walkthrough.html#read-both-directions",
    "Your first risk calculation",
    "Read both directions",
    "Use a flat 2% annual default intensity and 40% recovery for the client. We omit the bank\u2019s credit terms so we can see how the engine handles missing data. terms = CreditTerms(PiecewiseFlatHazardCurve([1.0], [0.02]), 0.4) risk = network_risk( book, model, curve, observation_dates=[0.0, 0.5, 1.0], integration_dates=[0.0, 0.5, 1.0], credit={client.id: terms}, key=jax.random.key(config.seed), n_paths=config.n_paths, max_simulation_step=1 / 12, ) asset = risk.rows[RiskKey(\"agreement\", \"A1\", \"bank\", \"client\")] liability = risk.rows[RiskKey(\"agreement\", \"A1\", \"client\", \"bank\")] print(f\"Opening EE {asset.expected_exposure[0]:.4f} USD\") print(f\"Maturity EE {asset.expected_exposure[-1]:.4f} USD\") print(f\"Bank CVA {asset.cva_contributions.sum():.4f} USD\") print(\"Client CVA \", liability.cva_contributions) Opening EE 97.0446 USD Maturity EE 0.0000 USD Bank CVA 1.1530 USD Client CVA None The opening expected exposure (EE) is the discounted USD 100 payment. At maturity the payment has settled. The bank\u2019s credit valuation adjustment (CVA) sums two discounted loss contributions. Its exact Monte Carlo estimate can vary slightly across platforms. The client owes the payment, so its positive exposure is zero throughout. Its CVA field is still None because the bank\u2019s credit curve is missing. Read the output conventions before replacing missing entries with zeros."
  ]
];
