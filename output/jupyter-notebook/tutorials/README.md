# OpenXVA tutorials

Run each notebook from a fresh kernel, top to bottom. From the repository root:

```sh
uv sync --locked --inexact
JAX_ENABLE_X64=1 uv run --with jupyterlab --with ipywidgets jupyter lab
```

Open `output/jupyter-notebook/tutorials` and select the project environment. If you already know pricing and CVA, start at **04 → 05 → 08** for margin. Use **06 → 07** to audit the separate client-flow research. Record the input, predicted sign or value, observed result and any unexplained difference at each checkpoint.

| Lesson | Question to answer before moving on |
|---|---|
| [01 · Trades and pricing](01-trades-and-pricing.ipynb) | After a reset, which part of the next coupon can still change value? |
| [02 · Portfolio exposure](02-portfolio-exposure.ipynb) | Why do we net signed values before taking positive exposure? |
| [03 · Credit and CVA](03-credit-and-cva.ipynb) | Can you reconstruct one default interval and identify its credit input? |
| [04 · CCP margin and MVA](04-ccp-margin-and-mva.ipynb) | Which bookings replace the bilateral trade and who pays for IM? |
| [05 · Conditional margin](05-conditional-margin.ipynb) | Why do averaging and taking a quantile give different answers when reversed? |
| [06 · Client flow](06-client-flow.ipynb) | How do future fees and the chance of winning an order affect today's CVA quote? |
| [07 · Termination cohorts](07-termination-cohorts.ipynb) | Which trades enter the second denominator? What is assumed when pricing exits? |
| [08 · SIMM-style MVA](08-simm-style-mva.ipynb) | Can a hedge reduce the cost of funding margin? Verify the market-quote PV01 first. |

Lessons 01–05 use library functionality. Lessons 06–07 run repository research scripts offline. Lesson 08 is a standalone numerical experiment for the [proposed bilateral model](../../../docs/mva/README.md). It uses invented parameters and future risk scenarios.

## Look closer

- **Models and automatic differentiation:** [G2++ rates and fixings](../g2pp-rates-workflow.ipynb), [netted exposure](../netting-set-exposure.ipynb), [CVA curve bumps](../cva-rates-sensitivities.ipynb).
- **Greeks:** [rates and credit PyTrees](../pytree-greeks.ipynb), [portfolio CVA and MVA](../aad-cva-mva.ipynb).
- **Network:** [matched swaps and directional XVA](../bilateral-trade-network.ipynb). Move the hedge between agreements while keeping the market paths fixed.
- **Object reference:** [start with NettingSet](../object-tutorials/01-netting-set.ipynb) for the reading order of the 16 short API lessons.
- **Independent checks:** the [validation guide](../../../docs/validation.md) links to analytical tests and the longer 30-trade benchmark.
