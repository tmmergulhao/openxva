# OpenXVA

OpenXVA is an open-source quantitative finance research library built with
Python 3.12 and JAX.

The current single-currency rates workflow provides:

- Differentiable discount curves, bonds, fixed and floating legs, and swaps.
- Exact G2++ factor simulation, scenario valuation and pathwise sensitivities.
- Immutable netting sets, expected exposure (EE), expected negative exposure
  (ENE), and running time-averaged expected positive exposure (EPE).
- Counterparties with hazard or survival curves and recovery assumptions.
- Uncollateralized unilateral CVA with shared market paths and pathwise
  discounting, with contributions by counterparty, netting set and interval.
- JAX automatic differentiation of exposure and CVA with respect to curve
  quotes, model parameters, credit inputs and supported contract amounts.

CVA currently assumes independent counterparty default and constant recovery.
Money-market discount integration and default quadrature require grid
convergence checks. See the [pricing conventions](docs/credit-and-cva.md).

## Getting started

Install the locked development environment with `uv sync --locked`. Enable
64-bit precision for numerical work with `JAX_ENABLE_X64=1`; importing OpenXVA
does not change JAX configuration.

Explore the executed notebooks:

- [G2++ rates workflow](output/jupyter-notebook/g2pp-rates-workflow.ipynb)
- [Netted exposure, EPE and sensitivities](output/jupyter-notebook/netting-set-exposure.ipynb)
- [Unilateral CVA, rates risk and credit spread sensitivities using AAD](output/jupyter-notebook/cva-rates-sensitivities.ipynb)

The [worked netting example](docs/credit-and-cva.md#coupon-payments-and-default-loss)
shows how coupon payments and closeout affect the loss on default.

Run the [two-counterparty CVA example](examples/unilateral_cva.py) with
`JAX_ENABLE_X64=1 uv run python examples/unilateral_cva.py`.

## Development

Run `uv run pytest`, `uv run ruff check .` and
`uv run ruff format --check .`. The suite covers analytical values,
simulation moments, netting, exposure statistics, CVA benchmarks and
sensitivities.

See the [architecture](docs/architecture.md), [rates workflow](docs/rates-workflow.md)
and [financial conventions](docs/conventions.md) for assumptions and interfaces.
