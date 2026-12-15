# OpenXVA Architecture

## Objective

OpenXVA is designed as a modular framework for
derivatives pricing and XVA research.

## Main Components

The planned components are:

- Market: market data, curves and market states.
- Models: deterministic and stochastic financial models.
- Products: financial instruments and cash flows.
- Pricing: valuation methods and algorithms.
- Portfolio: collections of financial instruments.
- Risk: exposure and XVA calculations.
- Collateral: CSA, margin and netting agreements.
- Network: dealers, CCPs and financial connections.

The market, models, products, pricing and simulation components support a
single-curve rates workflow. Portfolio and risk components simulate exposure
for netting sets, and credit and CVA modules price
[independent counterparty default](credit-and-cva.md) using shared market
paths. The network component supports bilateral and cleared bookings, with a
research implementation of cleared VM, IM and funding MVA. Broader collateral
agreement terms and flow-informed MVA remain future research.

## Design Principles

Financial products should be independent of the numerical
algorithms used to value them whenever practical.

Models should expose reusable mathematical functionality.

Portfolio-level calculations should reuse individual product
valuation methods.

JAX should be the primary numerical backend.

## Current Scope

Initial development focuses on:

1. Discount curves.
2. Deterministic cash-flow pricing.
3. Interest-rate swaps.
4. Stochastic interest-rate models.
5. Portfolio exposure simulation.

Additional components will be introduced incrementally.

The integrated dependency direction is:

`products -> pricing <- market <- models`, with `simulation` supplying time
grids and factor paths. Product definitions do not import stochastic models.
