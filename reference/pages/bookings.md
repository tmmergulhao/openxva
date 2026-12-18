# Trades and agreements

Two opposite trades can have zero combined market value and still expose both parties to default. Their agreement determines whether the engine can offset them before measuring exposure.

## Network records

A `TradeNetwork` is a single-currency snapshot. Each of its three collections uses a separate ID namespace. IDs and the currency label must be nonblank strings.

| Collection | Record | How it relates to the book |
| --- | --- | --- |
| `participants` | `Participant(id, name, role, credit)` | A party with role `dealer`, `corporate` or `ccp` and optional dated credit inputs |
| `agreements` | `BilateralAgreement` | An ID and two distinct registered participants, `party_a` and `party_b` |
| `agreements` | `ClearedAgreement` | An ID, a non-CCP `member`, a `ccp` and a `margin_policy` |
| `trades` | `Trade` | A unique trade ID, a product, an optional pair of parties and an optional agreement |

An agreement can cover many trades. A trade can belong to at most one agreement. Register its parties and agreement in the network. Calling `new_book = book.with_trade(trade)` returns a new snapshot. A repeated trade ID replaces the existing booking. The original book stays unchanged.

## What can net

| Booking | Sign and grouping |
| --- | --- |
| `Trade(id, product)` | Standalone inventory, excluded from network risk |
| `trade.between(a, b)` | Party `a` holds the product and `b` holds its opposite. The trade is its own group. |
| `booked.under(agreement)` | The two parties must match the agreement in either order. Values net by agreement ID. |

Suppose the bank has a receivable of USD 120 and a liability of USD 100 on one path. Under a single bilateral agreement the positive part is USD 20. Under two separate agreements it is USD 120 on the first and zero on the second. Use the [directional keys](results.md#directional-risk) to keep these groups separate.

## Credit inputs

`Participant.credit` optionally stores a `CreditData` snapshot. Loading a snapshot does not automatically apply it to a calculation. Build a `CreditTerms` object for each participant whose default you want to model and pass the mapping to `network_risk` under `credit`.

| Field | Meaning |
| --- | --- |
| `as_of` | Python `datetime.date` giving the time origin. The caller aligns it with the market data. |
| `pillar_times` | Positive increasing vector of year fractions from that date |
| `input_type` and `values` | `hazard_rates` for nonnegative annual intensities or `survival_probabilities` for nonincreasing probabilities in (0, 1]. One value per pillar. |
| `recovery` | Constant recovery fraction between 0 and 1 inclusive |

`build_credit_terms(data)` converts the inputs into a piecewise-flat hazard curve and a recovery. The final hazard extends beyond the last pillar. The mapping key is the **participant ID**. For cleared trades, the funding spread uses the member’s participant ID, while [margin outputs](results.md#cleared-margin) use the agreement ID.

## A portfolio without a network

For a one-sided exposure calculation, construct a `NettingSet` from a nonempty tuple of swaps or bonds directly. Group one or more sets into a `Counterparty` with a distinct `identifier`, `credit_curve` and `recovery_rate`. [Unilateral CVA](results.md#unilateral-cva) keeps these sets separate.

[Inspect the booking rules](https://github.com/tmmergulhao/openxva/blob/main/src/openxva/network/bookings.py) · [Run the bilateral network notebook](https://github.com/tmmergulhao/openxva/blob/main/output/jupyter-notebook/bilateral-trade-network.ipynb)
