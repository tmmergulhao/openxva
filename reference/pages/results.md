# Risk and margin outputs

Why can a cleared swap show zero expected exposure and still cost money to fund?
OpenXVA assumes that variation margin covers the current mark-to-market. The
clearing member still posts initial margin against possible losses during closeout.
To reconcile the two figures, look up the same agreement in both `NetworkRisk.rows`
and `NetworkRisk.cleared_margin`.

## Dates and units

[`network_risk`](https://github.com/tmmergulhao/openxva/blob/main/src/openxva/network/risk.py)
returns amounts in the network currency. Times are year fractions from valuation.
Use the returned arrays to label each series.

| Field | Length | What it indexes |
| --- | --- | --- |
| `observation_dates` | `O` | The requested dates for exposure and margin balances |
| `interval_times` | `I + 1` | The boundaries of `I` intervals for default losses and funding costs |

Contribution `i` covers the interval between boundaries `i` and `i + 1`.
The engine combines integration dates starting at zero with payments, resets
and available credit pillars through final maturity. A coupon date can therefore
split one requested interval into two.

## Exposure profiles

For a single netting set, `ExposureProfile.from_mtm_paths` takes an array of
signed values with paths in rows and valuation dates in columns. At each date,
`expected_exposure` averages the positive part. `expected_negative_exposure`
averages the magnitude of the negative part. Both series are nonnegative and
undiscounted. With strictly increasing dates starting at zero, `running_epe()`
returns the time average of linearly interpolated expected exposure up to each
date. Its opening value equals the opening exposure.

## Directional risk

Each [agreement with trades](bookings.md) produces two rows, one per
direction. For example, `RiskKey("agreement", "A1", "bank", "client")` measures
the bank's exposure to the client. Swap the final two IDs for the client's view.
Each trade with two parties and no agreement has its own pair of rows under
scope `"trade"` and its trade ID.
Standalone inventory has no row.

| `DirectionalRisk` field | Shape | Interpretation |
| --- | --- | --- |
| `expected_exposure` | `(O,)` | Mean positive part of the viewer's net value, undiscounted |
| `cva_contributions` | `(I,)` or `None` | Time-zero expected credit losses by interval |

For bilateral positions, the engine nets signed values within each group on
each path before taking the positive part. It discounts midpoint exposure
path by path, averages it and multiplies by the interval default probability
and `1 - recovery`. Missing counterparty terms in the `credit` mapping leave
CVA unavailable. Cleared rows contain explicit zeros for both fields under
the full variation margin assumption.

## Cleared margin

Look up `cleared_margin[agreement.id]` for the clearing member's balances.
The `member` field holds the ID of the participant whose funding spread applies.
Let `V` be the net value to that member on a path.

| `ClearedMargin` field | Shape | Interpretation |
| --- | --- | --- |
| `vm_posted` | `(O,)` | Variation margin posted, `mean(max(-V, 0))` |
| `vm_received` | `(O,)` | Variation margin received, `mean(max(V, 0))` |
| `im_posted` | `(O,)` | Mean initial margin posted |
| `mva_contributions` | `(I,)` or `None` | Time-zero cost of funding posted initial margin |

The [margin prototype](https://github.com/tmmergulhao/openxva/blob/main/src/openxva/network/margin.py)
takes a loss quantile over the margin period, includes intervening settlements
and floors the result at zero. The default policy uses 99% confidence and
`10 / 252` years. Pooled estimation takes one quantile across outer paths per
date. Conditional estimation uses `n_inner_paths` continuations from each
outer state. Both estimates use simulated value at risk (VaR). This workflow
does not implement ISDA SIMM or reproduce a specific clearing house’s rules.

For each interval, the funding charge is
`spread × interval length × mean(discount factor × posted IM)` at the midpoint.
Supply the annual decimal spread in `funding_spreads[member.id]`. Omitting it
leaves MVA unavailable.

## Participant totals

`result.participant_xva(participant)` sums the viewer's CVA, the opposite
side's CVA as own-default benefit (DVA), and the member's funding costs (MVA).
The signed adjustment to clean value is `dva - cva - mva`. A missing
contribution makes its total and the adjustment `None`. A participant with
no bookings has zero totals.

## Unilateral CVA

The separate [`unilateral_cva` calculation](https://github.com/tmmergulhao/openxva/blob/main/src/openxva/cva.py)
returns a `CvaResult`. Its `contributions[counterparty.identifier]` matrix has
one row per legal netting set in input order and one column per interval.
`totals[counterparty.identifier]` sums both axes into a time-zero charge.
