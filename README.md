<h1 align="center"><img src="docs/assets/openxva.svg" alt="OpenXVA" width="530"></h1>

<p align="center">
  <a href="https://tmmergulhao.github.io/openxva/">Homepage</a> ·
  <a href="https://tmmergulhao.github.io/openxva/reference/">Data guide and API</a> ·
  <a href="#install">Install</a> ·
  <a href="#quick-example">Quick example</a> ·
  <a href="#tutorials-and-guides">Tutorials and guides</a> ·
  <a href="#scope-and-assumptions">Scope and assumptions</a>
</p>

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![JAX](https://img.shields.io/badge/Numerics-JAX-0A7EA4)](https://docs.jax.dev/)
[![Work in progress](https://img.shields.io/badge/status-work--in--progress-C58A24)](#project-status)

**OpenXVA is a Python and JAX library for quantitative finance practitioners
researching valuation adjustments (XVA).** Use it to test research ideas and
generate realistic synthetic data for rates, exposure and margin studies.

How much exposure remains when two swaps offset each other? In the
[trade network notebook](output/jupyter-notebook/bilateral-trade-network.ipynb),
keep the trades, counterparties and simulated rates fixed. Compare the
exposure when the swaps sit under separate agreements with the exposure
when both can net under one agreement.

## Project status

- **Available now.** Price rates products, simulate exposure and estimate
  unilateral CVA. The cleared-margin prototype estimates the cost of funding
  initial margin on an existing portfolio.
- **Research examples.** The [flow MVA study](research/README.md) measures
  how future hedges change the incremental cost of a swap in a synthetic
  cleared account. The [client-flow examples](examples/client_flow_portfolio.py)
  explore CVA. Both use scenario assumptions outside the core pricing API.
- **Planned.** Import your own portfolios, Credit Support Annex (CSA) terms
  and franchise data such as client activity and trading patterns.
  Today you build the portfolio and agreements in Python.

## What is implemented

- **Rates pricing:** discount curves, bonds, fixed and floating legs,
  interest-rate swaps, caps, floors and European options on zero-coupon bonds.
- **Simulation and sensitivities:** exact Gaussian G2++ factor transitions,
  scenario valuation, and JAX derivatives for supported curve, model, credit
  and contract inputs. Path discounting uses grid-based numerical integration.
- **Portfolio and credit risk:** legal netting, EE, ENE, running EPE, and
  unilateral CVA under independent default and constant recovery. Network
  results provide directional CVA and DVA attribution.
- **Trade networks and clearing:** bilateral and cleared bookings, with VM,
  pooled or conditional IM, and a funding-MVA estimate for cleared accounts.

The cleared-margin MVA workflow is a research prototype: IM is estimated from
simulated rate paths and MVA uses a midpoint funding-cost calculation. The
client-flow and swap termination examples use stylised assumptions.
The realism of synthetic data depends on the market inputs, model parameters and portfolio you choose.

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

Install Git, [Python 3.12+](https://www.python.org/downloads/) and
[uv](https://docs.astral.sh/uv/getting-started/installation/). From a macOS
or Linux terminal, clone the repository and run the two-counterparty example.

```sh
git clone https://github.com/tmmergulhao/openxva.git
cd openxva
uv sync --locked --inexact
JAX_ENABLE_X64=1 uv run python examples/unilateral_cva.py
```

With the supplied seed, expect CVA of approximately USD 3.2590 for A and
USD 6.4029 for B. OpenXVA leaves 64-bit precision to the caller. On Windows
PowerShell, set `$env:JAX_ENABLE_X64 = "1"` before running
`uv run python examples/unilateral_cva.py`.

To run the notebooks locally, launch JupyterLab with the widgets used by
the bilateral trade network. From the repository root, run the following command.

```sh
uv run --with jupyterlab --with ipywidgets jupyter lab
```

Use the Python 3 kernel from this session. Start with [01 · G2++ rates workflow](output/jupyter-notebook/tutorials/01-g2pp-rates-workflow.ipynb), then open [02 · Trades and pricing](output/jupyter-notebook/tutorials/02-trades-and-pricing.ipynb).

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

See the [unilateral CVA example](examples/unilateral_cva.py) for the full calculation used in the installation check.

## Tutorials and guides

Start with the [notebook guide](output/jupyter-notebook/tutorials/README.md) for run instructions and checkpoints. The core workflow is:

1. [G2++ rates workflow](output/jupyter-notebook/tutorials/01-g2pp-rates-workflow.ipynb)
   follows a floating coupon from reset to payment and computes its curve sensitivities.
2. [Trades and pricing](output/jupyter-notebook/tutorials/02-trades-and-pricing.ipynb)
   builds products and values their cash flows on simulated rate paths.
3. [Portfolio exposure](output/jupyter-notebook/tutorials/03-portfolio-exposure.ipynb)
   develops legal netting, EE, ENE and running EPE.
4. [Credit and CVA](output/jupyter-notebook/tutorials/04-credit-and-cva.ipynb)
   adds credit inputs, CVA attribution and sensitivities.
5. [Clearing and MVA](output/jupyter-notebook/tutorials/05-ccp-margin-and-mva.ipynb)
   moves a bilateral swap into clearing and reconciles its funding charge.
6. [Conditional margin](output/jupyter-notebook/tutorials/06-conditional-margin.ipynb)
   compares pooled and nested loss quantiles and checks pathwise funding.

The research notebooks explore [client orders](output/jupyter-notebook/tutorials/07-client-flow.ipynb)
and [full terminations](output/jupyter-notebook/tutorials/08-termination-cohorts.ipynb) for CVA.
A [SIMM-style worked example](output/jupyter-notebook/tutorials/09-simm-style-mva.ipynb)
illustrates the [proposed bilateral MVA model](docs/mva/README.md) using synthetic inputs.

For automatic differentiation, start with [rates and credit Greeks](output/jupyter-notebook/pytree-greeks.ipynb)
and check five derivatives by hand. Then [differentiate CVA and MVA](output/jupyter-notebook/aad-cva-mva.ipynb)
for two swap portfolios and compare the results with repricing.

For focused study, see the [bilateral trade network](output/jupyter-notebook/bilateral-trade-network.ipynb).
The [exposure sensitivity](output/jupyter-notebook/netting-set-exposure.ipynb)
and [CVA sensitivity](output/jupyter-notebook/cva-rates-sensitivities.ipynb)
notebooks explore JAX differentiation in more detail. Short API lessons are in
the [object tutorials](output/jupyter-notebook/object-tutorials/).

Guides: [architecture](docs/architecture.md), [rates workflow](docs/rates-workflow.md),
[credit and CVA](docs/credit-and-cva.md), [trade network and margin conventions](docs/trade-network.md),
[financial conventions](docs/conventions.md), [validation checks](docs/validation.md)
and [building the documentation](reference/README.md).

## Scope and assumptions

The integrated rates workflow is single-currency and single-curve. CVA uses
independent counterparty default, constant recovery and midpoint default
quadrature; grid convergence matters. Cleared MVA results depend on the
simulation grid, path count and margin assumptions. See the
[CVA conventions](docs/credit-and-cva.md) and
[trade-network guide](docs/trade-network.md) before interpreting results.
