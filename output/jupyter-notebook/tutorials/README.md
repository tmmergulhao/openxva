# OpenXVA tutorials

Run each notebook from a fresh kernel, top to bottom. From the repository root:

```sh
uv sync --locked --inexact
JAX_ENABLE_X64=1 uv run --with jupyterlab --with ipywidgets jupyter lab
```

Open `output/jupyter-notebook/tutorials` and select the project environment. If you already know pricing and CVA, start at **05 → 06 → 09** for margin. Use **07 → 08** to audit the separate client-flow research. Record the input, predicted sign or value, observed result and any unexplained difference at each checkpoint.

| Lesson | Question to answer before moving on |
|---|---|
| [01 · G2++ rates workflow](01-g2pp-rates-workflow.ipynb) | How do simulated rates determine a floating coupon and its curve sensitivities? |
| [02 · Trades and pricing](02-trades-and-pricing.ipynb) | After a reset, which part of the next coupon can still change value? |
| [03 · Portfolio exposure](03-portfolio-exposure.ipynb) | Why do we net signed values before taking positive exposure? |
| [04 · Credit and CVA](04-credit-and-cva.ipynb) | Can you reconstruct one default interval and identify its credit input? |
| [05 · CCP margin and MVA](05-ccp-margin-and-mva.ipynb) | Which bookings replace the bilateral trade and who pays for IM? |
| [06 · Conditional margin](06-conditional-margin.ipynb) | Why do averaging and taking a quantile give different answers when reversed? |
| [07 · Client flow](07-client-flow.ipynb) | How do future fees and the chance of winning an order affect today's CVA quote? |
| [08 · Termination cohorts](08-termination-cohorts.ipynb) | Which trades enter the second denominator? What is assumed when pricing exits? |
| [09 · SIMM-style MVA](09-simm-style-mva.ipynb) | Can a hedge reduce the cost of funding margin? Verify the market-quote PV01 first. |

Lessons 01–06 use library functionality. Lessons 07–08 run repository research scripts offline. Lesson 09 is a standalone numerical experiment for the [proposed bilateral model](../../../docs/mva/README.md). It uses invented parameters and future risk scenarios.

## Look closer

- **Models and automatic differentiation:** [netted exposure](../netting-set-exposure.ipynb), [CVA curve bumps](../cva-rates-sensitivities.ipynb).
- **Greeks:** [rates and credit PyTrees](../pytree-greeks.ipynb), [portfolio CVA and MVA](../aad-cva-mva.ipynb).
- **Network:** [matched swaps and directional XVA](../bilateral-trade-network.ipynb). Move the hedge between agreements while keeping the market paths fixed.
- **Object reference:** [start with NettingSet](../object-tutorials/01-netting-set.ipynb) for the reading order of the 16 short API lessons.
- **Independent checks:** the [validation guide](../../../docs/validation.md) links to analytical tests and the longer 30-trade benchmark.
