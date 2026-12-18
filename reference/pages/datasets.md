# Termination datasets

Of 721 fixed-floating swaps in the March 2025 sample, 23 terminated early in the first 182 days. How does that observation affect a quote? Two CSV files trace the calculation from reported events to a modelled credit valuation adjustment (CVA).

## full-termination-cohorts.csv

The [cohort file](https://github.com/tmmergulhao/openxva/blob/main/output/full-termination-cohorts.csv) contains 32 rows. Each combination of `cohort`, `product`, `age_start_days` and `subset` identifies one row.

| Field | Type | Meaning |
| --- | --- | --- |
| `cohort` | Text | Trade event month (`YYYY-MM`), March, May, July or September 2025. |
| `product` | Text | `OIS` or `Fixed-floating`, both in USD. |
| `age_start_days` | Integer | First day of the age band, 0 or 182. Trade date is day 0. |
| `subset` | Text | `all` eligible trades or `uncorrected`, which excludes linked corrections. |
| `at_risk` | Integer | Trades open at the start of the band, including those exiting during it. |
| `full_terminations` | Integer | Trades whose first `TERM` falls in the band with event type `ETRM`. |
| `other_exits` | Integer | Trades whose first `TERM` falls in the band with another event type. |

The [extractor](https://github.com/tmmergulhao/openxva/blob/main/examples/full_termination_cohorts.py) reads public DTCC CFTC rates archives. It selects uncleared `NEWT/TRAD` records with 1,095–1,828 days to expiry and links lifecycle messages by original dissemination identifier. It excludes trades with an `EROR` or `REVI` message on days 0–363. The two subsets overlap. Adding them would double-count trades.

## full-termination-pricing.csv

The [pricing file](https://github.com/tmmergulhao/openxva/blob/main/output/full-termination-pricing.csv) contains 540 scenarios. The first six fields form the unique key.

| Field | Type | Meaning |
| --- | --- | --- |
| `cohort` | Text | Origin month or `pooled` across the four months. |
| `product` | Text | Source cohort product. |
| `subset` | Text | Source cohort correction filter. |
| `hazard` | Decimal | Annual default intensity, 0.01, 0.02 or 0.04. |
| `book` | Text | Starting portfolio, `mixed`, `payer` or `receiver`. |
| `policy` | Text | Quote assumptions, `base`, `stress` or `signed`. |
| `first_rate` | Decimal | Fraction of open trades terminating early on days 0–181. |
| `second_rate` | Decimal | Corresponding fraction on days 182–363, conditional on remaining open. |
| `total_shift_bp` | Decimal | Modelled quote change from runoff, in basis points. |
| `termination_shift_bp` | Decimal | Additional change from allowing terminations alongside new orders, in basis points. |

The [pricing example](https://github.com/tmmergulhao/openxva/blob/main/examples/price_full_terminations.py) turns the two age rows into two rate columns. For `pooled`, it sums counts before dividing within each band. It assumes events occur at 0.5 and 1 year, independently of rates and conditional on counterparty survival. The aggregate frequencies cannot identify a particular client’s behaviour.

## Check the rates offline

Run this from the repository root. In the March cohort, 23 full terminations and seven other exits left 691 trades at risk on day 182. The two rates are 23/721 and 11/691.

```python
import csv
from pathlib import Path


def march_rows(name):
    path = Path("output") / f"full-termination-{name}.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        return [
            row
            for row in csv.DictReader(stream)
            if row["cohort"] == "2025-03"
            and row["product"] == "Fixed-floating"
            and row["subset"] == "all"
        ]


rates = {
    int(row["age_start_days"]): int(row["full_terminations"]) / int(row["at_risk"])
    for row in march_rows("cohorts")
}
scenarios = march_rows("pricing")
assert len(scenarios) == 27
for row in scenarios:
    assert float(row["first_rate"]) == rates[0]
    assert float(row["second_rate"]) == rates[182]
print(f"{rates[0]:.2%}, {rates[182]:.2%}")  # 3.19%, 1.59%
```

## Refresh the files

**Both commands overwrite tracked files.** The first downloads daily archives from 1 March 2025 through 7 October 2026 and replaces the cohorts. To reprice the saved cohorts offline, run only the second command in the installed project environment.

```sh
python examples/full_termination_cohorts.py
python examples/price_full_terminations.py --steps 24
```
