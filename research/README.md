# Flow-aware MVA on a cleared rates book

Read the [mathematical derivation](flow_mva_theory.md) for conditional VaR, projected trade deltas, arrival feedback and Gaussian limits.

Open the [executed study](flow_mva.ipynb) for the equations, simulation code, paired estimates, plots and a single-path audit. The notebook compares contractual runoff with four opportunities to hedge future dealer business in the same CCP account.

The base scenario raises the desk funding bill by about USD 15,203 while reducing the incremental cost of the five-year receiver by about USD 5,980. These results depend on the synthetic flow law. Section 6 varies the fill rate and directional mix.

To rerun the notebook from the repository root in a fresh kernel, use

```sh
uv run --with nbclient --with nbformat --with ipykernel python research/run_flow_mva.py
```

The final trade-by-trade reference can take several minutes to compile. The launcher replaces the saved output only after all cells complete.

How much should a desk charge to fund a new swap's margin if it expects to hedge other dealer trades in the same account? The [experiment prompt](flow_aware_mva_prompt.md) specifies the study. The [opening book](cleared_book.py) provides a runnable starting portfolio and a contractual runoff benchmark.

## Reproduce the opening book

From the repository root with Python 3.12 and uv installed, run

```sh
uv sync --locked --inexact
uv run --no-sync python research/cleared_book.py
```

The script enables JAX float64. Calling `build_portfolio()` returns a `TradeNetwork` with one desk, one synthetic CCP and one cleared USD house account. Each row of `INVENTORY` gives the effective year, maturity year, signed USD millions and fixed coupon in bp. Positive size receives fixed. Swaps pay semiannually and floating coupons reset at the start of each accrual period. The study uses a single curve and year fractions.

| Opening measure | Value |
|---|---:|
| Pay fixed / receive fixed | 15 / 15 |
| Gross notional | USD 1.065bn |
| Final maturities | 1–10 years |
| Clean PV to the desk | USD 2,096,772 |
| Signed parallel sensitivity | −692 USD/bp |
| Sum of absolute trade parallel sensitivities | 371,210 USD/bp |
| Absolute net / gross | 0.187% |

The neutrality target is less than 1% of gross parallel sensitivity at inception. The script differentiates trade PVs with respect to continuously compounded zero rates, holding today's first floating resets fixed. It sums each trade's pillar derivatives for a parallel move. The 2Y and 3Y pillars still carry approximately +6,536 and −8,346 USD/bp. A change in slope or a maturing hedge can therefore move the book materially.

## Run the existing margin model

For a first look at runoff with one pooled loss quantile per date, run

```sh
uv run --no-sync python research/cleared_book.py --margin pooled --outer 1024 --seed 8
```

With these settings, the opening IM was USD 22,081 and the largest reported IM was USD 103,395 at 18 months. It fell to zero at year ten. The lifetime funding cost was USD 4,113. These are single-seed runoff checkpoints. The rise in margin illustrates how quickly a book that starts close to parallel neutral can lose its offsets.

The flow study uses conditional IM. For a more expensive nested run on the opening book, run

```sh
uv run --no-sync python research/cleared_book.py --margin conditional --outer 512 --inner 512 --seed 8
```

Both modes use the [cleared margin calculation](../src/openxva/network/margin.py), a 99% loss quantile over 10/252 years, a 150 bp annual funding spread and semiannual funding intervals. The G2++ simulation has a maximum step of one month and includes contractual events. At 512 inner draws only about five observations lie in the upper 1% tail. Use these settings to explore the calculation and refine them before interpreting differences.

The inventory, rates, model parameters and order probabilities are synthetic. The study tracks the CCP side of future hedges. Each source dealer remains visible in the order history and all executed hedges net in the same house account.
