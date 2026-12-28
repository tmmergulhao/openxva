# OpenXVA data guide

Follow a trade from its first cash flow to a counterparty exposure or a margin funding cost. Use this guide to find a field, check its units and see how OpenXVA groups results.

## From inputs to risk

<figure class="pipeline" aria-label="Market scenarios and booked trades feed network_risk. It returns directional credit risk and member margin balances.">
  <div>
    <a href="https://tmmergulhao.github.io/openxva/reference/markets.html"><strong>Market inputs</strong><span>Curve and G2++</span></a>
    <a href="https://tmmergulhao.github.io/openxva/reference/bookings.html"><strong>Trade network</strong><span>Trades and agreements</span></a>
  </div>
  <svg viewBox="0 0 48 160" preserveAspectRatio="none" aria-hidden="true"><path d="M0 35 H10 Q23 35 23 48 V67 Q23 80 36 80 H48 M0 125 H10 Q23 125 23 112 V93 Q23 80 36 80"/><circle cx="23" cy="80" r="4"/></svg>
  <a class="engine" href="https://tmmergulhao.github.io/openxva/reference/walkthrough.html"><strong>network_risk</strong><span>Shared paths</span></a>
  <svg viewBox="0 0 48 160" preserveAspectRatio="none" aria-hidden="true"><path d="M0 80 H12 Q25 80 25 67 V48 Q25 35 38 35 H48 M12 80 Q25 80 25 93 V112 Q25 125 38 125 H48"/><circle cx="25" cy="80" r="4"/></svg>
  <div>
    <a href="https://tmmergulhao.github.io/openxva/reference/results.html#directional-risk"><strong>Directional risk</strong><span>Exposure and CVA</span></a>
    <a href="https://tmmergulhao.github.io/openxva/reference/results.html#cleared-margin"><strong>Cleared margin</strong><span>VM, IM and MVA</span></a>
  </div>
</figure>

The Python library holds trades and results in memory. It has no database connection or persistent trade store. You construct the book, supply the market inputs and decide which outputs to save.

Start with [one bond and two counterparties](walkthrough.md). Read the value from each side and see why the two risk rows differ even though they share the same price paths.

## Find the right record

| I want to… | Start here |
| --- | --- |
| Load model parameters and reproduce a run | [JSON settings](configuration.md) and [simulation grids](markets.md#simulation-grids) |
| Check a coupon, fixing or payment sign | [Products and cash flows](products.md) |
| Decide which trades offset | [Trades and agreements](bookings.md) |
| Reconcile exposure, CVA or margin balances | [Risk and margin outputs](results.md) |
| Look up a field type or a function signature | [Python API](api.md) |

## Saved data

The [termination datasets](datasets.md) pair public swap event counts with modelled quote shifts. They belong to a separate credit pricing example. The core engine never loads them automatically.

The [flow MVA study](research.md) uses synthetic future orders and compares the cost of funding a cleared account with and without a new trade. The repository includes the path ledger and a grid of 60 example quotes.

## Working conventions

Times are year fractions from valuation unless a file specifies calendar days. Enter rates as decimals. A rate of `0.0325` means 3.25%, and one basis point is `0.0001`. Each network uses one currency and one initial discount curve.
