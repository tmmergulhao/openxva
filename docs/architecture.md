# OpenXVA Architecture

## Objective

OpenXVA is designed as a modular framework for
derivatives pricing and XVA research.

## Main Components

The library separates market data, contracts and numerical calculations.

- Market: market data, curves and market states.
- Models: deterministic and stochastic financial models.
- Products: financial instruments and cash flows.
- Pricing: valuation methods and algorithms.
- Portfolio: collections of financial instruments.
- Risk: exposure and XVA calculations.
- Network: dealers, CCPs and financial connections.

The market, models, products, pricing and simulation components support a
single-curve rates workflow. Portfolio and risk components simulate exposure
for netting sets, and credit and CVA modules price
[independent counterparty default](credit-and-cva.md) using shared market
paths. The network component supports bilateral and cleared bookings, with a
research implementation of cleared VM, IM and funding MVA. The standalone
[flow MVA study](../research/README.md) extends that calculation with synthetic orders.
General CSA terms remain a research proposal.

## Design Principles

Financial products should be independent of the numerical
algorithms used to value them whenever practical.

Models should expose reusable mathematical functionality.

Portfolio-level calculations should reuse individual product
valuation methods.

JAX should be the primary numerical backend.

## Rates workflow

The integrated dependency direction is:

`products -> pricing <- market <- models`, with `simulation` supplying time
grids and factor paths. Product definitions do not import stochastic models.
