# Initial discount curves

`PillarCurve` and `CallableCurve` are available from
`openxva.market.discount_curves`. Both expose `discount(maturity)`, returning
$P(0,T)$ for non-negative year-fraction maturities. A scalar maturity produces
a scalar result; an array preserves its shape. Construct curves in Python.
`DiscountCurve` is the public structural Protocol for this method; a compatible
curve needs no inheritance.

```python
import jax.numpy as jnp
from openxva.market.discount_curves import CallableCurve, PillarCurve

pillars = PillarCurve(
    pillar_times=jnp.array([1.0, 2.0, 5.0]),
    quotes=jnp.array([0.97, 0.93, 0.82]),
)
discounts = pillars.discount(jnp.array([0.0, 1.5, 6.0]))

flat = CallableCurve(
    parameters={"rate": jnp.array(0.03)},
    discount_fn=lambda parameters, maturity: jnp.exp(-parameters["rate"] * maturity),
)
```

Pillar times must be finite, strictly positive, and increasing. At least one
pillar is required. The internal anchor is $P(0,0)=1$; do not supply a zero-time
quote. `quote_type="discount_factor"` requires finite positive quotes, including
values above one when rates are negative. `quote_type="zero_rate"` accepts finite
decimal continuously compounded rates and converts each quote at time $T_i$ by
$$
P(0,T_i)=\exp(-r_i T_i).
$$

Between adjacent times $T_i$ and $T_{i+1}$, including the anchor, the curve
interpolates linearly in log discount factors:
$$
\log P(0,T)=\log P(0,T_i)
+\frac{T-T_i}{T_{i+1}-T_i}
\bigl(\log P(0,T_{i+1})-\log P(0,T_i)\bigr).
$$
Beyond the last pillar, this formula extends the final segment's slope. This
is flat-forward extrapolation. With one market pillar, the anchor and that
pillar define the final segment.

Both curves are immutable JAX PyTrees. Pillar times and original quotes are
array leaves; `quote_type` is static metadata. Callable parameters form an
arbitrary parameter PyTree; the function identity is static metadata. This
keeps parameter and quote sensitivities available to `jax.grad` and supports
`jax.jit` and `jax.vmap`. Host-side constructors validate market inputs.
Traced evaluation does not perform value-dependent Python validation, so
callers must keep maturities in the documented domain inside compiled code.
The supplied callable is responsible for returning positive discount factors
with the same shape as its maturity argument.
