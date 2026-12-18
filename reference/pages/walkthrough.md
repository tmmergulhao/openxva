# Your first risk calculation

A bank will receive USD 100 from a client in one year. Trace that payment into the bank’s exposure, then look at the same trade from the client’s side.

## Prepare the environment

From an [OpenXVA checkout](https://github.com/tmmergulhao/openxva), use Python 3.12 and uv. Run the Python blocks in order in the same session from the repository root.

```sh
uv sync --locked --inexact
uv run --no-sync python
```

## Load the market

The [JSON file](configuration.md) supplies 256 paths and a seed. Supply the curve separately. A single 3% continuously compounded zero rate gives a one-year discount factor of approximately 0.970446.

```python
import jax
from openxva.credit import CreditTerms, PiecewiseFlatHazardCurve
from openxva.market import PillarCurve
from openxva.models import G2ppModel
from openxva.network import (
    BilateralAgreement,
    Participant,
    RiskKey,
    Trade,
    TradeNetwork,
    network_risk,
)
from openxva.products import ZeroCouponBond
from openxva.simulation import SimulationConfig

jax.config.update("jax_enable_x64", True)
path = "examples/g2pp_parameters.json"
model = G2ppModel.from_json(path)
config = SimulationConfig.from_json(path)
curve = PillarCurve([1.0], [0.03], "zero_rate")
```

## Book the payment

The first party in `between` receives the product cash flows. The agreement ID will also identify the netting group in the results.

```python
bank = Participant("bank", "Bank", "dealer")
client = Participant("client", "Client", "corporate")
agreement = BilateralAgreement("A1", bank, client)
payment = Trade("T1", ZeroCouponBond(100.0, 1.0))
trade = payment.between(bank, client).under(agreement)
book = TradeNetwork("USD", (bank, client), (agreement,), (trade,))
```

## Read both directions

Use a flat 2% annual default intensity and 40% recovery for the client. We omit the bank’s credit terms so we can see how the engine handles missing data.

```python
terms = CreditTerms(PiecewiseFlatHazardCurve([1.0], [0.02]), 0.4)
risk = network_risk(
    book,
    model,
    curve,
    observation_dates=[0.0, 0.5, 1.0],
    integration_dates=[0.0, 0.5, 1.0],
    credit={client.id: terms},
    key=jax.random.key(config.seed),
    n_paths=config.n_paths,
    max_simulation_step=1 / 12,
)
asset = risk.rows[RiskKey("agreement", "A1", "bank", "client")]
liability = risk.rows[RiskKey("agreement", "A1", "client", "bank")]
print(f"Opening EE   {asset.expected_exposure[0]:.4f} USD")
print(f"Maturity EE  {asset.expected_exposure[-1]:.4f} USD")
print(f"Bank CVA     {asset.cva_contributions.sum():.4f} USD")
print("Client CVA  ", liability.cva_contributions)
```

```text
Opening EE   97.0446 USD
Maturity EE  0.0000 USD
Bank CVA     1.1530 USD
Client CVA   None
```

The opening expected exposure (EE) is the discounted USD 100 payment. At maturity the payment has settled. The bank’s credit valuation adjustment (CVA) sums two discounted loss contributions. Its exact Monte Carlo estimate can vary slightly across platforms.

The client owes the payment, so its positive exposure is zero throughout. Its CVA field is still `None` because the bank’s credit curve is missing. [Read the output conventions](results.md#directional-risk) before replacing missing entries with zeros.
