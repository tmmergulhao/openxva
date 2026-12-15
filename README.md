# OpenXVA

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![JAX](https://img.shields.io/badge/Numerics-JAX-0A7EA4)](https://docs.jax.dev/)
[![Work in progress](https://img.shields.io/badge/status-work--in--progress-C58A24)](#project-status)

OpenXVA is a Python and JAX research library for interest-rate pricing,
simulated portfolio exposure and counterparty XVA. JAX provides batched
scenario calculations and automatic differentiation of supported pricing and
risk inputs.

## Project status

OpenXVA is a work in progress. The next research step is to include a
flow-informed MVA calculation.

## What is implemented

- **Rates pricing:** discount curves, bonds, fixed and floating legs, and
  interest-rate swaps.
- **Simulation and sensitivities:** exact Gaussian G2++ factor transitions,
  scenario valuation, and JAX derivatives for supported curve, model, credit
  and contract inputs. Path discounting uses grid-based numerical integration.
- **Portfolio and credit risk:** legal netting, EE, ENE, running EPE, and
  unilateral CVA under independent default and constant recovery. Network
  results provide directional CVA and DVA attribution.
- **Trade networks and clearing:** bilateral and cleared bookings, with VM,
  pooled or conditional IM, and a funding-MVA estimate for cleared accounts.

The cleared-margin MVA workflow is a research prototype: IM is estimated from
simulated rate paths and MVA uses a midpoint funding-cost calculation. It does
not yet incorporate expected future client flows. Client-flow and swap
termination scripts are exploratory examples with stylised assumptions, not
calibrated production models.

```mermaid
flowchart LR
  A[G2++ scenarios and initial curve] --> B[Pathwise trade values]
  B --> C[Netted values by agreement]
  C --> D[Bilateral exposure<br/>EE · ENE · running EPE]
  C --> E[Discounted positive exposure]
  E --> F[Unilateral CVA]
  K[Default probabilities and recovery] --> F
  C --> G[Cleared margin-period losses]
  S[Contractual settlements] --> G
  G --> H[Posted initial margin]
  H --> I[Funding MVA<br/>research prototype]
```

## Install

Use Python 3.12 or newer. From a source checkout, install the locked
development environment with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked
```

Set `JAX_ENABLE_X64=1` for numerical work. OpenXVA leaves JAX configuration
to the caller.

## Quick example

Differentiate the present value of a one-year, zero-coupon cash flow with
respect to its continuously compounded zero rate:

```python
import jax
import jax.numpy as jnp

from openxva.market import PillarCurve


def bond_value(zero_rate):
    curve = PillarCurve([1.0], jnp.array([zero_rate]), "zero_rate")
    return 100.0 * curve.discount(1.0)


value = bond_value(0.03)
rate_sensitivity = jax.grad(bond_value)(0.03)
print(f"PV: {value:.4f}; dPV/dr: {rate_sensitivity:.4f}")
```

This prints `PV: 97.0446; dPV/dr: -97.0446`. A one-basis-point increase
in the rate therefore lowers the PV by approximately 0.0097.

Run the larger [unilateral CVA example](examples/unilateral_cva.py) with
`JAX_ENABLE_X64=1 uv run python examples/unilateral_cva.py`.

## Tutorials and guides

Start with the workflow notebooks:

1. [Trades and pricing](output/jupyter-notebook/tutorials/01-trades-and-pricing.ipynb)
   builds products and values their cash flows on simulated rate paths.
2. [Portfolio exposure](output/jupyter-notebook/tutorials/02-portfolio-exposure.ipynb)
   develops legal netting, EE, ENE and running EPE.
3. [Credit and CVA](output/jupyter-notebook/tutorials/03-credit-and-cva.ipynb)
   adds credit inputs, CVA attribution and sensitivities.

For focused study, see the [G2++ rates workflow](output/jupyter-notebook/g2pp-rates-workflow.ipynb),
[bilateral trade network](output/jupyter-notebook/bilateral-trade-network.ipynb),
and [cleared margin/MVA research prototype](output/jupyter-notebook/tutorials/04-ccp-margin-and-mva.ipynb).
The [exposure sensitivity](output/jupyter-notebook/netting-set-exposure.ipynb)
and [CVA sensitivity](output/jupyter-notebook/cva-rates-sensitivities.ipynb)
notebooks explore JAX differentiation in more detail. Short API lessons are in
the [object tutorials](output/jupyter-notebook/object-tutorials/).

Guides: [architecture](docs/architecture.md), [rates workflow](docs/rates-workflow.md),
[credit and CVA](docs/credit-and-cva.md), [trade network and margin conventions](docs/trade-network.md),
and [financial conventions](docs/conventions.md).

## Scope and assumptions

The integrated rates workflow is single-currency and single-curve. CVA uses
independent counterparty default, constant recovery and midpoint default
quadrature; grid convergence matters. Cleared MVA results depend on the
simulation grid, path count and margin assumptions. See the
[CVA conventions](docs/credit-and-cva.md) and
[trade-network guide](docs/trade-network.md) before interpreting results.
