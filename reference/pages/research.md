# Flow MVA exports

The experimental flow study asks how future hedges change the cost of funding initial margin on a new swap. It compares a 30-swap USD book running off to maturity with the same book receiving future trades in one clearing account.

Open the [executed study](https://github.com/tmmergulhao/openxva/blob/main/research/flow_mva.ipynb) or inspect the [path ledger](https://github.com/tmmergulhao/openxva/blob/main/research/path_pnl.csv) and [quote grid](https://github.com/tmmergulhao/openxva/blob/main/research/trade_surface.csv) on GitHub. Both datasets are synthetic. The core [cleared margin calculation](results.md#cleared-margin) runs independently of these files.

## path_pnl.csv

One row represents one market and order path. The integer pair `(seed, path)` identifies it. For a USD 25 million five-year swap, the study reuses the same scenario across six portfolios. Each cost is a discounted USD amount.

| Field | Portfolio or interpretation |
| --- | --- |
| `fills` | Count of executed future orders, from zero to four |
| `A` | Opening book running off |
| `B_flow` | Opening book with future hedges |
| `C_rec`, `C_pay` | Runoff book plus the proposed receiver or payer |
| `D_rec`, `D_pay` | Flow book plus the corresponding proposed swap |
| `rec_pnl_runoff`, `rec_pnl_flow` | Receiver funding P&L for each fee rule, USD |
| `pay_pnl_runoff`, `pay_pnl_flow` | Payer funding P&L for each fee rule, USD |

For a receiver, compare `C_rec − A` with `D_rec − B_flow`. The latter is the incremental cost on a path with future hedges. Each fee rule charges the mean of its corresponding cost on seeds 8 and 19. The P&L fields are blank on those training paths. On seed 41, each P&L equals the frozen fee less the **same** realised incremental flow cost.

This retrospective split compares funding charges under one simulated order law. It excludes trading revenue and execution effects outside the study.

## trade_surface.csv

Each row summarises one quote. The key combines `fixed_side` (`Receive` or `Pay`), `tenor_years` and positive `notional_usd`. The study crosses two directions, six maturities and five notionals to obtain 60 rows.

| Field or prefix | Meaning |
| --- | --- |
| `par_decimal` | Fixed coupon as a decimal rate |
| `usd_per_coupon_bp` | Dollar value of a one-basis-point coupon change, in magnitude |
| `runoff` | Mean incremental cost without future flow |
| `correction` | Mean paired difference, flow cost less runoff cost |
| `flow_aware` | Runoff charge plus the signed correction |
| `correction_low95`, `correction_high95` | Approximate 95% interval for the mean correction using 1.96 standard errors |
| `gaussian_correction`, `gaussian_error` | Analytical approximation and its difference from the simulated mean correction |
| `share_cost_increases` | Fraction of paths on which the incremental cost rises by more than USD 0.01 |

The seven cost and interval prefixes have both `_usd` and `_bp` columns. Divide the dollar value by `usd_per_coupon_bp` to convert to coupon basis points, allowing for rounding. The interval measures Monte Carlo uncertainty in the mean. Individual path outcomes can lie well outside it.
