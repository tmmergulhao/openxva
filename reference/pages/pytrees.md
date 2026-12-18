# JAX PyTree catalogue

JAX traverses these containers to find numerical leaves. Registration makes the
container usable by JAX transformations. The pricing function and the selected
floating-point inputs determine which derivatives can be computed.

## Explicit registrations

This list is generated from every Python class declaration under
`src/openxva`. Each link opens its source definition.

| Class | Module | Registration |
| --- | --- | --- |
<!-- registrations -->

## Leaves and metadata

| Container | Dynamic leaves | Static metadata |
| --- | --- | --- |
| `PillarCurve` | Pillar times, quotes | Quote type |
| `CallableCurve` | Parameter tree | Discount function |
| `G2ppModel` | All nine parameters | None |
| `ScenarioDiscountCurve` | Model, initial curve, valuation time, factors | None |
| Product dataclasses | All declared fields, recursively | None |
| `NettingSet` | Products in its trade tuple | None |
| `PiecewiseFlatHazardCurve` | Pillar times, hazard rates | None |
| `CreditTerms` | Curve, recovery | None |
| `CreditData` | Pillar times, values, recovery | As-of date, input type |
| `Counterparty` | Credit curve, recovery, netting sets | Identifier |

Schedules, directions, Boolean fixing masks and integer indices can be dynamic
leaves without being useful differentiation targets. Keep event dates and masks
fixed when computing financial Greeks. Derivative trees preserve the input
structure but their numbers need not satisfy the original financial constraints.
Custom unflattening in the curve, model and credit classes accommodates that.
Some registered product dataclasses validate reconstructed gradient fields and
can reject them. Select individual floating-point product fields through a
wrapper when this occurs.

## NamedTuple containers

JAX recognises these automatically. Their strings, optional values and indices
still require care when selecting inputs for transformations.

| Class | Module | Registration |
| --- | --- | --- |
<!-- namedtuples -->

`Participant`, `Trade`, `TradeNetwork`, `BilateralAgreement`,
`ClearedAgreement`, `CCPMarginPolicy` and `SimulationConfig` are ordinary
dataclasses without PyTree registration. Keep booking and validation outside the
compiled numerical kernel.

## Select what to differentiate

Use `jax.value_and_grad` for one scalar objective and `jax.jacrev` for
separate output sensitivities. A custom curve function must itself use
JAX-compatible operations. Registration alone does not make arbitrary Python
code differentiable.

[Run the CVA and MVA tutorial](aad.md).
