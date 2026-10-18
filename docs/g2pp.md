# G2++ simulation and bond pricing

`openxva.models.G2ppModel` is an immutable PyTree containing nine floating JAX
leaves. Construction validates finite real scalars, positive mean reversions,
nonnegative volatilities and $-1<\rho<1$. Construct models on the host;
differentiate functions of the model directly with `jax.grad`. PyTree
reconstruction preserves tracers without repeating host validation. The model
stores neither a curve nor simulation state. Importing OpenXVA does not change
JAX precision; set `JAX_ENABLE_X64=1` for numerical validation.

## Configuration and usage

The standard-library JSON loaders read their own sections independently, reject
missing or unknown keys there, and require `model.type` to equal `"g2pp"`.
Configuration contains model parameters, a positive integer path count and an
integer seed in $[0,2^{32})$. Keep curves, products and time grids external.

```json
{
  "model": {
    "type": "g2pp",
    "alpha1": 0.1, "alpha2": 0.3,
    "theta1": 0.02, "theta2": -0.01,
    "sigma1": 0.01, "sigma2": 0.015,
    "rho": -0.5, "g10": 0.01, "g20": 0.0
  },
  "simulation": {"n_paths": 10000, "seed": 42}
}
```

```python
from typing import NamedTuple

import jax
import jax.numpy as jnp

from openxva.models import G2ppModel
from openxva.models.g2pp_pricing import g2pp_discount_factor
from openxva.models.g2pp_simulation import simulate, validate_simulation_times
from openxva.simulation.config import SimulationConfig


class FlatCurve(NamedTuple):
    rate: float

    def discount(self, maturity):
        return jnp.exp(-self.rate * jnp.asarray(maturity))


model = G2ppModel.from_json("config.json")
config = SimulationConfig.from_json("config.json")
curve = FlatCurve(0.03)  # Structural interface; no base class is required.
times = validate_simulation_times([0.0, 0.1, 0.4, 1.0])
run = jax.jit(simulate, static_argnames="n_paths")
result = run(model, times, config.n_paths, jax.random.key(config.seed))
# result.times: (4,); result.factors: (10000, 4, 2).
# Payment maturities may extend beyond the simulation horizon.
prices = jax.vmap(lambda state: g2pp_discount_factor(model, curve, 1.0, 5.0, state))(
    result.factors[:, -1, :]
)
```

`simulate` validates concrete grids on the host: one-dimensional, nonempty,
finite, nonnegative, starting exactly at zero, and strictly increasing. A grid
containing only zero is allowed. It never sorts, rounds or inserts dates.
For transformed calls with traced grids, call `validate_simulation_times` on the
host first, as in the example; the numerical kernel remains pure JAX.
`n_paths` must be static under JIT. Simulation uses the explicit key and `lax.scan` over actual intervals,
with all paths vectorized. Reusing the key and grid provides common random
numbers for parameter bumps. Path count and grid topology are not sensitivity
targets.

Package modules are `simulation/config.py` for `SimulationConfig` and
`simulation/results.py` for the immutable `SimulationResult` PyTree. The
`simulation/` initializer is minimal, leaving grid construction and global
exports to the integration lead. G2++ kernels live in `models/g2pp_simulation.py`
and `models/g2pp_pricing.py`; pricing uses a local structural curve Protocol.

## Exact factor transitions

Under the risk-neutral measure, using years and decimal rates,

$$
dg_i(t)=\alpha_i(\theta_i-g_i(t))\,dt+\sigma_i\,dW_i(t),
\qquad d\langle W_1,W_2\rangle_t=\rho\,dt.
$$

Define $B(a,h)=(1-e^{-ah})/a$, evaluated with `expm1` and a short Taylor
expansion for $|ah|\leq10^{-3}$ to protect small-argument derivatives as well
as values. For an interval $h$,

$$
g_i(t+h)=\theta_i+(g_i(t)-\theta_i)e^{-\alpha_i h}+\varepsilon_i,
$$

$$
\operatorname{Var}(\varepsilon_i)=\sigma_i^2 B(2\alpha_i,h),\qquad
\operatorname{Cov}(\varepsilon_1,\varepsilon_2)
=\rho\sigma_1\sigma_2 B(\alpha_1+\alpha_2,h).
$$

The standardized innovation correlation is
$\rho B(\alpha_1+\alpha_2,h)/\sqrt{B(2\alpha_1,h)B(2\alpha_2,h)}$,
which generally differs from $\rho$. Correlating standardized normals before
applying volatilities also supports one or both volatilities being zero.

## Implicit curve fit

Write $m_i(t)=\theta_i+(g_{i0}-\theta_i)e^{-\alpha_i t}$ and
$x_i(t)=g_i(t)-m_i(t)$. Define the integrated centred-factor variance

$$
V(h)=\sigma_1^2 J(\alpha_1,\alpha_1,h)
+\sigma_2^2 J(\alpha_2,\alpha_2,h)
+2\rho\sigma_1\sigma_2 J(\alpha_1,\alpha_2,h),
$$

$$
J(a,b,h)=\int_0^h B(a,u)B(b,u)\,du
=\frac{h-B(a,h)-B(b,h)+B(a+b,h)}{ab}.
$$

The elementary expression loses precision for small dimensionless arguments.
The implementation uses it when both $ah$ and $bh$ exceed $0.5$. Otherwise,
with $x=\min(a,b)h$ and $y=\max(a,b)h$, it expands the smaller argument:

$$
\frac{J(a,b,h)}{h^3}
=\sum_{n=0}^{\infty}\frac{(-x)^n}{(n+1)!}
\frac{1/(n+2)-M_{n+1}(y)}{y},\qquad
M_k(y)=\int_0^1 u^k e^{-yu}\,du
=\frac{\gamma(k+1,y)}{y^{k+1}}.
$$

Exponential moments use JAX's regularized incomplete gamma function. When
both arguments are small, the double series avoids further cancellation:

$$
\frac{J(a,b,h)}{h^3}
=\sum_{n,m\geq0}
\frac{(-x)^n(-y)^m}{(n+1)!(m+1)!(n+m+3)}.
$$

Each small-argument expansion retains degrees zero through fifteen. At the
$0.5$ cutoff, the omitted single-series terms are below $5\times10^{-20}$.
These are analytical series, not time quadrature. Safe inactive branch inputs
preserve finite gradients at zero horizon. Tests compare against independent
90-digit arithmetic and Gauss–Legendre integration, including very unequal and
small mean reversions.

For $0\leq t\leq T$, the bond price is

$$
P(t,T)=\frac{P(0,T)}{P(0,t)}
\exp\left(\frac{V(T-t)-V(T)+V(t)}{2}
-\sum_{i=1}^2 B(\alpha_i,T-t)x_i(t)\right).
$$

The kernel accepts scalar $t$, factors of shape `(2,)`, and scalar or array
maturities. It returns the maturity shape; batch states and valuation times
explicitly with `vmap`. Callers supply valid times and a positive normalized
initial curve with $P(0,0)=1$. Only `discount(maturity)` is required; the curve
need not be a PyTree when closed over, but differentiating its parameters or
passing it as a JIT argument requires an appropriate PyTree representation.
No fitted shift is stored or detached, so model, current-factor and curve
sensitivities remain connected.

## Short-rate reconstruction and validation

For a smooth initial curve, the pure `g2pp_short_rate` helper reconstructs

$$
r(t)=x_1(t)+x_2(t)+f(0,t)+\frac{V'(t)}{2},\qquad
f(0,t)=-\frac{d}{dt}\log P(0,t),
$$

$$
V'(t)=\sigma_1^2 B(\alpha_1,t)^2+\sigma_2^2 B(\alpha_2,t)^2
+2\rho\sigma_1\sigma_2 B(\alpha_1,t)B(\alpha_2,t).
$$

Equivalently the shift added to the raw factors is
$f(0,t)+V'(t)/2-m_1(t)-m_2(t)$. The helper differentiates the curve's log
discount using JAX and therefore requires a time-differentiable curve at the
query. It follows the same scalar-state and explicit batching convention.

Tests cover conditional and unconditional Gaussian moments on unequal steps,
initial-curve recovery, unit prices at maturity, deterministic and one-factor
limits, independent conditional-Gaussian bond prices, JIT, batching and model,
curve and factor Greeks. A supplementary flat-curve Monte Carlo test integrates
short rates with the trapezoidal rule. It compares paired fine/coarse grids to
measure integration error and combines that bound with six sampling standard
errors when checking the initial discount factor.
