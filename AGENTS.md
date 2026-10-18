# OpenXVA — Development Instructions

## Project

OpenXVA is an open-source quantitative finance research
library written in Python and JAX.

Our goal is to provide an extensible framework for:

- Derivatives pricing
- Stochastic financial models
- Portfolio construction and valuation
- Counterparty credit risk and XVA
- Collateral and margin modelling
- Financial networks and systemic risk

The project should support researchers who want to
implement and test new models and algorithms.

## Development Philosophy

1. Prioritise mathematical correctness and numerical accuracy.
2. Build incrementally, starting with simple validated models.
3. Prefer modular and composable designs.
4. Separate financial products, models and numerical methods.
5. Avoid unnecessary complexity and premature abstractions.
6. Keep the code readable and well documented.

## Technical Standards

- Use Python 3.12 and JAX.
- Prefer jax.numpy for numerical calculations.
- Use 64-bit floating-point precision for numerical validation.
- Use explicit JAX random keys for reproducible simulations.
- Prefer pure functions for numerical calculations.
- Add type hints to public functions.
- Use pytest for testing.
- Use Ruff for formatting and linting.

## Mathematical Validation

All financial models and numerical algorithms should have
tests against analytical results whenever possible.

For stochastic algorithms:
- Validate theoretical moments and distributions.
- Document discretisation schemes.
- Check convergence and numerical stability.
- Use statistically justified tolerances.

Document financial conventions, units and assumptions. When writing any equations in the .md files, use the $.$ for inline and $$.$$ for main equations.

## Working with Codex

For substantial changes:

1. Inspect the relevant code.
2. Propose an implementation plan before coding.
3. Explain important architectural decisions.
4. Implement the smallest useful change.
5. Add tests.
6. Run the relevant checks.
7. Summarise changes and limitations.

Do not introduce unrelated features.

Do not commit, push, merge or publish without approval.

## Documentation

Keep documentation concise and mathematically precise.

Explain important formulas, assumptions and numerical methods.

Prefer small examples demonstrating how a feature works.

## Security and Intellectual Property

Never commit credentials or secrets.

Do not introduce proprietary employer code, data,
models or confidential information.