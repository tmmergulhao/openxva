# JSON configuration

[examples/g2pp_parameters.json](https://github.com/tmmergulhao/openxva/blob/main/examples/g2pp_parameters.json) contains two independent objects. Load one or both from the same UTF-8 file.

```json
<!-- settings -->
```

## Model parameters

`G2ppModel.from_json(path)` reads `model`. Each numbered pair describes the first and second Gaussian factors. All nine numbers must be finite real scalars.

| Key | Type and units | Rule |
| --- | --- | --- |
| `type` | String | Exactly `"g2pp"` |
| `alpha1`, `alpha2` | Number per year | Strictly positive mean reversion speeds |
| `theta1`, `theta2` | Decimal rates | Long-run factor levels |
| `sigma1`, `sigma2` | Decimal rates per square root of a year | Nonnegative absolute volatilities |
| `rho` | Unitless number | Correlation strictly between −1 and 1 |
| `g10`, `g20` | Decimal rates | Initial factor levels at time zero |

## Simulation settings

`SimulationConfig.from_json(path)` reads `simulation`. It returns settings. The caller creates a random key and supplies the times to simulate.

| Key | Type | Rule |
| --- | --- | --- |
| `n_paths` | Integer | Positive number of simulated paths |
| `seed` | Integer | From 0 through 4,294,967,295 inclusive |

## Validation

Each loader checks only its own object. Within that object **every key is required** and extra keys raise `ValueError`. A missing section or a section that is not a JSON object raises `TypeError`. Other top-level sections are ignored. Store the curve, dates, trades and credit assumptions separately if you need to replay a calculation.

See the [worked example](walkthrough.md#load-the-market) and the [section reader](https://github.com/tmmergulhao/openxva/blob/main/src/openxva/_json.py).
