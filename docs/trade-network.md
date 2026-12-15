# Standalone trades and bilateral networks

A `Trade` holds a booking ID and a product. Its product defines all cash flows,
including swap leg directions. Calling `between(first, second)` returns a new
booking with the same ID and product. The first party holds the product as
written and the second holds its opposite. For an issuer exposure on a
conventional bond, supply the holder first and the issuer second.

```python
from openxva.network import BilateralAgreement, Participant, Trade, TradeNetwork
from openxva.products import ZeroCouponBond

holder = Participant("A", "Dealer A", "dealer")
issuer = Participant("X", "Corporate X", "corporate")
trade = Trade("bond-1", ZeroCouponBond(100, 1))
agreement = BilateralAgreement("A-X", holder, issuer)
inventory = TradeNetwork("USD", (holder, issuer), (agreement,), (trade,))
booked = inventory.with_trade(trade.between(holder, issuer).under(agreement))
```

The original inventory still holds the standalone bond. A network snapshot
can include isolated participants, standalone trades, and several agreements
between the same pair. Use consistent currency units for every product.
The currency label names those units. Products carry no FX conversion.
The wrapper accepts new product types. Path pricing currently supports
interest rate swaps, zero coupon bonds and fixed coupon bonds.

## Pricing and closeout

`trade_mtm_paths` prices a single trade on an existing simulation grid. The
default view gives its product value, including for standalone trades. A
bilateral trade also accepts either endpoint as `viewer`. On a grid with
several swaps, pass the fixing indices for the swap being valued.

`network_risk` takes the snapshot, model, initial curve, observation dates,
CVA integration dates, path count, JAX key and maximum simulation step.
Supply credit terms by participant ID. One simulation covers the entire
booked network. For trades sharing an agreement the engine aligns all values
to one endpoint before summing on each path. Each bilateral booking without
an agreement forms its own closeout set. Standalone trades remain in the
inventory and have no counterparty exposure.

For each direction the result indexes rows by `RiskKey(scope, id, viewer,
counterparty)`. The scope is either `trade` or `agreement`. Each row contains
undiscounted EE on the observation dates and time-zero unilateral CVA
contributions on successive intervals of `interval_times`. Sum interval
contributions to get CVA, then sum across legal sets to get the viewer's
risk against a participant. The two directions can have different CVAs.
If credit terms for the counterparty are missing, its row still contains
EE and `cva_contributions` is `None`.

The engine assumes independent default, constant recovery and uncollateralized
closeout. Dates are year fractions and observations at coupon dates are after
settlement. Integration follows the [CVA conventions](credit-and-cva.md).
When comparing books, align event grids as well as random keys to obtain
identical simulated factors.

## Interactive example

Open the [bilateral trade network notebook](../output/jupyter-notebook/bilateral-trade-network.ipynb)
for a graph of three dealers and three corporate treasuries trading nine swaps
and one utility note. Select a participant to see its credit adjustments and
choose a peer to inspect their trades and expected exposure. A smaller matched
swap example follows the network case. From the repository root,
launch Jupyter with the optional notebook dependencies:

```sh
uv run --with jupyterlab --with ipywidgets jupyter lab
```

Run the cells with the OpenXVA environment. The static inventory, risk table
and figure can also be read in the saved notebook. The controls query cached
risk results, so switching participant, relationship, metric or exposure date
does not draw new paths.

## Participant XVA

After pricing, call `risk.participant_xva(participant)` for any dealer or
corporate in the book. The returned `cva` is a positive loss charge summed
across that viewer’s legal sets. Its `dva` is a positive own-default benefit
equal to the sum of peers’ unilateral CVA against the viewer. The signed
`adjustment` to clean value is $\mathrm{DVA}-\mathrm{CVA}$. Each component
uses the same default-independent market simulation. This two-unilateral
approximation omits first-to-default effects. Missing credit terms propagate
to the affected total and adjustment. An isolated participant has zero totals.

Use one JAX key per network run. Sharing paths preserves contractual offsets
and the dependence between exposures. Independent whole-network replications
measure sampling variability. The notebook’s six-institution case reconciles
each participant’s charge and benefit to a viewer-by-defaulter matrix.

## Cleared swaps and member funding

Book each side of a cleared swap against the CCP. For a swap originally
between members A and B, book the product between A and the CCP, then
between the CCP and B under B's own agreement. Remove the original bilateral
booking from the active snapshot to avoid counting the swap twice.

```python
from openxva.network import (
    CCPMarginPolicy,
    ClearedAgreement,
    Participant,
    Trade,
    TradeNetwork,
    network_risk,
)

ccp = Participant("ccp", "Clearing House", "ccp")
policy = CCPMarginPolicy(confidence=0.99, margin_period=10 / 252)
account_a = ClearedAgreement("A-rates", member=a, ccp=ccp, margin_policy=policy)
account_b = ClearedAgreement("B-rates", member=b, ccp=ccp, margin_policy=policy)
book = TradeNetwork(
    "USD",
    (a, b, ccp),
    (account_a, account_b),
    (
        Trade("swap-A", swap).between(a, ccp).under(account_a),
        Trade("swap-B", swap).between(ccp, b).under(account_b),
    ),
)
risk = network_risk(
    book,
    model,
    curve,
    observation_dates,
    integration_dates=integration_dates,
    key=key,
    n_paths=10000,
    max_simulation_step=1 / 52,
    funding_spreads={a.id: 0.015, b.id: 0.01},
)
margin = risk.cleared_margin["A-rates"]
bank_mva = risk.participant_xva(a).mva
```

Use the actual participant IDs as funding spread keys. VM fully collateralizes
each agreement at valuation. The reported posted and received VM profiles are
expected outstanding balances by date in network currency. Cleared exposure,
CVA and DVA are zero under the assumption of immediate VM and no CCP default.

With the default `im_method="pooled"`, IM at each date is the nonnegative, linearly interpolated empirical VaR of
member losses across shared G2++ paths over the policy's margin period in years.
The loss is today's net agreement MtM less the pathwise discounted end MtM and
contractual payments over the period. This gives one IM requirement per date.
It is a research approximation to future margin under simulated rate moves.

With `im_method="conditional"`, inner G2++ paths start from each outer state
at the margin date. Already observed resets are held fixed. Resets and
settlements inside the margin window follow the inner branch. The loss
quantile is taken separately for each outer state. In this mode
`im_posted` reports the outer mean of these conditional requirements.
Both methods use risk-neutral rate moves and the same margin policy.

```python
inputs = dict(
    integration_dates=integration_dates,
    key=key,
    n_paths=256,
    max_simulation_step=1 / 52,
    funding_spreads={a.id: 0.015},
)
pooled = network_risk(book, model, curve, observation_dates, **inputs)
conditional = network_risk(
    book,
    model,
    curve,
    observation_dates,
    **inputs,
    im_method="conditional",
    n_inner_paths=2048,
)
```

Reusing the outer key and grid pairs the market scenarios. At 99% confidence,
2,048 continuations give about 20 draws in the upper tail per state. Check
sensitivity to inner path count and seed when estimating small differences.

For midpoint $t_i$, interval width $\Delta t_i$, annual net funding spread $s$,
outer money-market discount $D_i$ and posted requirement $I_i$, the funding
contribution is $s\,\Delta t_i\,\mathbb{E}[D_i I_i]$. In pooled mode $I_i$ is
one number per agreement and date. In conditional mode each outer discount
is paired with its own requirement.
A missing member spread leaves MVA unavailable. The CCP incurs no member funding
charge. The participant adjustment is $\mathrm{DVA}-\mathrm{CVA}-\mathrm{MVA}$.
