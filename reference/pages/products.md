# Products and cash flows

Start with contractual cash flows from the holder’s perspective. Enter a positive notional and use the leg direction to receive (`+1`) or pay (`-1`). The [trade booking](bookings.md) determines which party holds that position.

## Coupon schedules

A `Schedule` stores four finite vectors with the same nonzero length. Entry `i` in each vector refers to the same coupon. Times run from the valuation origin in years.

| Field | Example | Constraint |
| --- | --- | --- |
| `accrual_starts` | `[0.0, 0.5]` | Nonnegative, ordered periods without overlap |
| `accrual_ends` | `[0.5, 1.0]` | Each end follows its start |
| `payment_times` | `[0.5, 1.0]` | Equal to the accrual ends |
| `accrual_fractions` | `[0.5, 0.5]` | Positive coupon weights supplied by the caller |

## Swaps

`FixedLeg` takes a schedule, notional, decimal `fixed_rate` and direction. A USD 1 million receiver at 3% earns USD 15,000 on a half-year coupon. `FloatingLeg` adds a decimal `spread` to a simple rate. Its `fixing_times` must equal the accrual starts.

```python
from openxva.products import FixedLeg, FloatingLeg, InterestRateSwap, Schedule

schedule = Schedule([0.0, 0.5], [0.5, 1.0], [0.5, 1.0], [0.5, 0.5])
fixed = FixedLeg(schedule, 1_000_000.0, 0.03, 1)
floating = FloatingLeg(schedule, schedule.accrual_starts, 1_000_000.0, 0.0, -1)
swap = InterestRateSwap(fixed, floating)
```

The legs must have opposite directions. The swap exchanges coupons only. The [rates pricers](https://github.com/tmmergulhao/openxva/blob/main/src/openxva/pricing/rates.py) exclude payments at or before the valuation time.

## Fixings

`Fixings.rates` stores finite simple rates **excluding** the spread. `Fixings.available` is a Boolean array of the same shape. Both arrays use either `(coupons,)` or `(paths, coupons)`. Use a finite placeholder with `False` for an unknown rate.

A coupon needs a known fixing when its reset is at or before valuation and its payment is still due. In the swap above, at time zero the first fixing is required and the second is projected. At time 0.5 the first coupon has settled and the second fixing is required. Call `validate_required_fixings` on concrete inputs before using a JIT-compiled pricer.

## Bonds

| Product | Cash flows |
| --- | --- |
| `ZeroCouponBond` | Positive `notional` paid once at nonnegative `maturity` |
| `FixedCouponBond` | `fixed_leg` coupons plus the supplied scalar `redemption` on the final date |

The fixed leg’s sign applies to coupons. The pricer adds the redemption as entered. For the opposite side of the whole bond, reverse the parties on the trade.

## Valuation arrays

`present_value` multiplies signed cash amounts by their corresponding discount factors and sums over the final axis. Keep payment dates on that axis and paths or other batch dimensions ahead of it. The caller aligns dates.

[See the product declarations](api.md#openxvaproducts) · [Inspect a swap in the pricing tutorial](https://github.com/tmmergulhao/openxva/blob/main/output/jupyter-notebook/tutorials/01-trades-and-pricing.ipynb)
