# How does future dealer flow change the MVA of a swap booked today?

Implement and run OpenXVA's first flow-aware MVA experiment in the research folder. Use the synthetic cleared USD swap book in [cleared_book.py](cleared_book.py). I want a reproducible numerical answer with uncertainty estimates and a notebook in which I can audit a single path. Read the existing pricing, clearing and margin code first and explain the implementation plan before editing.

## Measure two effects

Let $B$ be the opening book and $x$ a new USD 25m, five-year receive-fixed swap struck at today's par rate. Use the book's semiannual conventions. Let $C(B,F)$ be the time-zero cost of funding the desk's posted IM, with future dealer flow $F$. Write $0$ for contractual runoff. Simulate four portfolios on matched paths.

| | Runoff | Future flow |
|---|---|---|
| Decline today's swap | $C(B,0)$ | $C(B,F)$ |
| Accept today's swap | $C(B+x,0)$ | $C(B+x,F)$ |

Report how flow changes total desk MVA, $C(B,F)-C(B,0)$. My primary question is how much it changes the **incremental charge for today's swap**.

$$
\Delta_{\mathrm{quote}} =
[C(B+x,F)-C(B,F)]-[C(B+x,0)-C(B,0)].
$$

Calculate the four-way difference on each path before estimating its mean and standard error. Report signed USD and equivalent fixed-coupon bp using the candidate's positive fixed-leg annuity times notional times $10^{-4}$. A negative difference means future flow lowers the candidate's incremental funding cost. Test both signs of the candidate. Let the data determine the sign of the effect.

## Specify the future business

- Treat the 30 opening swaps as the desk's existing cleared inventory. Check the trade count, account, gross notional, net and gross parallel PV01 and residual pillar risk. Preserve the contractual coupons and observed resets.
- At 6, 12, 18 and 24 months allow one executed dealer order with probability 60% per date, independently across dates and independently of market moves in the base case. This gives 2.4 expected orders per path. Start with six months alone for a pilot.
- Conditional on execution, draw one source dealer using the table below. Draw the USD notional from 10m, 25m and 50m with probabilities 50%, 35% and 15%. Draw the remaining tenor from 2Y, 5Y and 7Y with probabilities 35%, 45% and 20%. Use the same size and tenor laws for all dealers. These are synthetic scenario assumptions.

| Source | Share of fills | Probability the desk receives fixed on the incoming trade |
|---|---:|---:|
| Dealer A | 40% | 70% |
| Dealer B | 40% | 30% |
| Dealer C | 20% | 50% |

The unconditional direction is balanced, but individual paths can accumulate risk. Draw one flow history per outer path and reuse it in both accept and decline cases. Use explicit, separate JAX keys for rates, continuations and dealer events.

## Book and margin the hedges

1. Model the incoming trade as external to the house account. On execution, book one equal-notional, opposite-direction swap with matching dates into the desk's existing USD-house account. For example, a receive-fixed order from A produces a pay-fixed CCP hedge. Keep source and order IDs in an event log. Only the cleared hedge enters this funding calculation. The scope is the desk's CCP funding cost.
2. On each decision date settle due payments, observe resets and execute at the prevailing scenario par rate. Fix the new coupon for the trade's lifetime. Check near-zero inception PV. A future order first affects IM at execution. A forward-starting swap booked today would already contribute risk today.
3. Use the existing G2++ parameters, zero curve, 150 bp annual net funding spread and conditional 99% loss quantile over 10/252 years. At each margin date freeze current inventory over the closeout window, inherit known fixings and include settlements. Sum signed trade losses within the account **before** taking the quantile.
4. Share one event grid and identical outer and inner shocks across all four books. Include all possible resets, payments, decision dates, funding midpoints and margin-period endpoints. Project through year ten. Use the same path's discount factor and posted IM at each funding midpoint. Sum discounted costs over time before averaging paths.
5. Reuse the library's pricing and margin calculations. Inspect how the public network result averages paths. Retain the pathwise contributions required for paired inference. Keep the existing static-book API usable and reconcile the no-flow branch to it on the same grid. For speed, reuse common trade losses across the four books.

## Checks and output

- Zero execution probability must reproduce runoff. One certain, prescribed fill must match explicit rebooking from the execution date. Verify that the two flow cases match their respective runoff cases before the first fill.
- Check a deliberately offsetting hedge and a reinforcing one. Relabelling a dealer while preserving the trade terms must leave CCP margin unchanged. Check that a missed order leaves no booking and that IM runs off to zero.
- Start with a small run for accounting. Increase inner paths separately from outer paths, repeat seeds and refine the funding grid. Report paths, effective upper-tail counts, runtime, paired 95% intervals and changes under refinement. A confidence interval across outer paths alone misses inner quantile bias.
- Deliver the runnable script, a short worked notebook, the four MVA levels, both incremental charges and their difference. Plot mean posted IM through time for the four books. Trace one path from incoming order to hedge, account loss, margin and discounted funding. Give exact reproduction commands and explain whether the estimated quote change is distinguishable from numerical noise.
- Keep this first study focused on the existing cleared VaR model. Treat the flow law as a pricing scenario assumption and disclose how the result depends on it. Keep the work local.
