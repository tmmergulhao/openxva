"""Immutable risk-neutral G2++ parameters and analytical OU quantities."""

import math
from dataclasses import dataclass, fields
from os import PathLike

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import gammainc, gammaln
from jax.typing import ArrayLike

from openxva._json import read_section, require_keys


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class G2ppModel:
    """Two correlated OU factors: ``dg_i = alpha_i(theta_i-g_i)dt + sigma_i dW_i``.

    Times are years and factor levels are decimal rates. Construction validates
    finite real scalars on the host. All nine parameters become floating JAX
    leaves; PyTree transformations bypass construction validation. No curve,
    fitted shift, random state, or simulated paths are retained.
    """

    alpha1: ArrayLike
    alpha2: ArrayLike
    theta1: ArrayLike
    theta2: ArrayLike
    sigma1: ArrayLike
    sigma2: ArrayLike
    rho: ArrayLike
    g10: ArrayLike
    g20: ArrayLike

    def __post_init__(self) -> None:
        for field in fields(self):
            value = jnp.asarray(getattr(self, field.name))
            if (
                value.ndim != 0
                or value.dtype.kind not in "fiu"
                or not bool(jnp.isfinite(value))
            ):
                raise ValueError(f"{field.name} must be a finite real scalar")
            object.__setattr__(
                self, field.name, value.astype(jnp.result_type(value, 1.0))
            )
        if self.alpha1 <= 0 or self.alpha2 <= 0:
            raise ValueError("alpha1 and alpha2 must be positive")
        if self.sigma1 < 0 or self.sigma2 < 0:
            raise ValueError("sigma1 and sigma2 must be nonnegative")
        if not -1 < self.rho < 1:
            raise ValueError("rho must satisfy -1 < rho < 1")

    @classmethod
    def from_json(cls, path: str | PathLike[str]) -> "G2ppModel":
        """Load exactly the model section; require ``type: g2pp`` and all fields."""
        section = read_section(path, "model")
        require_keys(section, {field.name for field in fields(cls)} | {"type"}, "model")
        if section["type"] != "g2pp":
            raise ValueError("model.type must be 'g2pp'")
        return cls(**{name: value for name, value in section.items() if name != "type"})

    def tree_flatten(self) -> tuple[tuple[Array, ...], None]:
        return tuple(getattr(self, field.name) for field in fields(self)), None

    @classmethod
    def tree_unflatten(
        cls, auxiliary: None, children: tuple[Array, ...]
    ) -> "G2ppModel":
        # JAX also reconstructs trees of tracers, tangents and axis placeholders.
        model = object.__new__(cls)
        for field, value in zip(fields(cls), children, strict=True):
            object.__setattr__(model, field.name, value)
        return model


def _b(alpha: ArrayLike, horizon: ArrayLike) -> Array:
    """Integral of exp(-alpha*u), with stable small-argument values and Greeks."""
    z = alpha * horizon
    small = jnp.abs(z) <= 1e-3
    # expm1 protects values; the series also avoids cancellation in dB/dalpha.
    sz = jnp.where(small, z, 0.0)
    series = 1 + sz * (
        -1 / 2
        + sz * (1 / 6 + sz * (-1 / 24 + sz * (1 / 120 + sz * (-1 / 720 + sz / 5040))))
    )
    safe_z = jnp.where(small, 1.0, z)
    return horizon * jnp.where(small, series, -jnp.expm1(-safe_z) / safe_z)


def _factor_mean(model: G2ppModel, time: ArrayLike) -> Array:
    alpha = jnp.stack((model.alpha1, model.alpha2))
    theta = jnp.stack((model.theta1, model.theta2))
    initial = jnp.stack((model.g10, model.g20))
    # This form recovers initial exactly at zero and is stable for small times.
    return initial + (theta - initial) * (-jnp.expm1(-alpha * time))


def _b_product_integral(a: ArrayLike, b: ArrayLike, horizon: ArrayLike) -> Array:
    """Analytical integral of B(a,u) B(b,u) from zero to horizon.

    The elementary formula cancels at small a*h or b*h. There we expand the
    smaller argument through degree 15, integrating each term analytically.
    If both arguments are small, use the double Taylor series. Otherwise the
    exponential moments are evaluated with the regularized incomplete gamma.
    At the 0.5 cutoff the omitted B-series terms are below 5e-20. Safe inactive
    arguments keep both values and reverse-mode derivatives finite at h=0.
    """
    h = jnp.asarray(horizon)
    x, y = jnp.minimum(a, b) * h, jnp.maximum(a, b) * h
    small = x <= 0.5
    both_small = y <= 0.5
    # Dimensionless elementary integral, only used away from cancellation.
    dx, dy = jnp.where(small, 1.0, x), jnp.where(small, 1.0, y)
    direct = (1 - _b(dx, 1.0) - _b(dy, 1.0) + _b(dx + dy, 1.0)) / (dx * dy)

    n = jnp.arange(16, dtype=h.dtype if h.dtype.kind == "f" else float)
    sx, sy = jnp.where(small, x, 0.0), jnp.where(both_small, y, 0.0)
    # Static integer powers give well-defined derivatives at zero, including
    # the constant term (a floating exponent would differentiate as 0 * 0^-1).
    cx = jnp.stack([(-sx) ** i / math.factorial(i + 1) for i in range(16)], axis=-1)
    cy = jnp.stack([(-sy) ** i / math.factorial(i + 1) for i in range(16)], axis=-1)
    series = jnp.sum(
        cx[..., :, None] * cy[..., None, :] / (n[:, None] + n[None, :] + 3),
        axis=(-2, -1),
    )

    my = jnp.where(small & ~both_small, y, 1.0)[..., None]
    order = n + 2
    moments = jnp.exp(gammaln(order) - order * jnp.log(my)) * gammainc(order, my)
    mixed = jnp.sum(cx * (1 / order - moments) / my, axis=-1)
    return h**3 * jnp.where(small, jnp.where(both_small, series, mixed), direct)


def _integrated_variance(model: G2ppModel, horizon: ArrayLike) -> Array:
    """Variance of the integral of the centred factor sum over a horizon."""
    return (
        model.sigma1**2 * _b_product_integral(model.alpha1, model.alpha1, horizon)
        + model.sigma2**2 * _b_product_integral(model.alpha2, model.alpha2, horizon)
        + 2
        * model.rho
        * model.sigma1
        * model.sigma2
        * _b_product_integral(model.alpha1, model.alpha2, horizon)
    )
