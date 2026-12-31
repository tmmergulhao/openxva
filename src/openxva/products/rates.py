"""Year-fraction interest-rate products; dates and amounts are JAX leaves."""

from dataclasses import dataclass, field
from typing import Literal

import jax.numpy as jnp
from jax import Array, core, tree_util
from jax.typing import ArrayLike


def _host_value(value: Array) -> Array | None:
    """Return concrete values for constructor validation, if available."""
    return None if isinstance(value, core.Tracer) else value


def _array(value: ArrayLike, name: str, ndim: int) -> Array:
    result = jnp.asarray(value)
    if result.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimension(s)")
    concrete = _host_value(result)
    if concrete is not None and not bool(jnp.all(jnp.isfinite(concrete))):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(value: ArrayLike, name: str) -> Array:
    result = _array(value, name, 0)
    concrete = _host_value(result)
    if concrete is not None and concrete <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _direction(value: ArrayLike) -> Array:
    result = _array(value, "direction", 0)
    concrete = _host_value(result)
    if concrete is not None and concrete not in (-1, 1):
        raise ValueError("direction must be +1 (receive) or -1 (pay)")
    return result


def _rows(schedule: "Schedule") -> str:
    return "\n".join(
        f"  {i}: start={float(s):g}, end={float(e):g}, "
        f"pay={float(p):g}, fraction={float(a):g}"
        for i, (s, e, p, a) in enumerate(
            zip(
                schedule.accrual_starts,
                schedule.accrual_ends,
                schedule.payment_times,
                schedule.accrual_fractions,
                strict=True,
            )
        )
    )


@tree_util.register_dataclass
@dataclass(frozen=True)
class Schedule:
    """Nonempty, ordered coupons using year-fraction event times."""

    accrual_starts: Array
    accrual_ends: Array
    payment_times: Array
    accrual_fractions: Array

    def __post_init__(self) -> None:
        for name in (
            "accrual_starts",
            "accrual_ends",
            "payment_times",
            "accrual_fractions",
        ):
            object.__setattr__(self, name, _array(getattr(self, name), name, 1))
        n = len(self.accrual_starts)
        if n == 0 or any(
            len(getattr(self, name)) != n
            for name in ("accrual_ends", "payment_times", "accrual_fractions")
        ):
            raise ValueError(
                "schedule coupon arrays must have matching nonzero lengths"
            )
        values = [
            _host_value(getattr(self, name))
            for name in (
                "accrual_starts",
                "accrual_ends",
                "payment_times",
                "accrual_fractions",
            )
        ]
        if all(value is not None for value in values):
            starts, ends, payments, fractions = values
            if bool(
                jnp.any(starts < 0) | jnp.any(ends <= starts) | jnp.any(fractions <= 0)
            ):
                raise ValueError(
                    "schedule requires nonnegative starts, later ends, and positive fractions"
                )
            if bool(jnp.any(starts[1:] < ends[:-1])):
                raise ValueError("schedule coupons must be ordered and nonoverlapping")
            if not bool(jnp.array_equal(payments, ends)):
                raise ValueError("payment times must equal accrual ends")


@tree_util.register_dataclass
@dataclass(frozen=True)
class FixedLeg:
    schedule: Schedule
    notional: Array
    fixed_rate: Array
    direction: Array

    def __post_init__(self) -> None:
        if not isinstance(self.schedule, Schedule):
            raise TypeError("schedule must be a Schedule")
        object.__setattr__(self, "notional", _positive(self.notional, "notional"))
        object.__setattr__(self, "fixed_rate", _array(self.fixed_rate, "fixed_rate", 0))
        object.__setattr__(self, "direction", _direction(self.direction))

    def __str__(self) -> str:
        coupons = jnp.asarray(
            self.notional
            * self.fixed_rate
            * self.direction
            * self.schedule.accrual_fractions
        )
        return (
            f"FixedLeg(notional={float(self.notional):g}, rate={float(self.fixed_rate):g}, "
            f"direction={int(self.direction):+d})\n"
            + "\n".join(
                f"{row}, coupon={amount:g}"
                for row, amount in zip(
                    _rows(self.schedule).splitlines(), coupons, strict=True
                )
            )
        )


@tree_util.register_dataclass
@dataclass(frozen=True)
class FloatingLeg:
    schedule: Schedule
    fixing_times: Array
    notional: Array
    spread: Array
    direction: Array

    def __post_init__(self) -> None:
        if not isinstance(self.schedule, Schedule):
            raise TypeError("schedule must be a Schedule")
        fixing_times = _array(self.fixing_times, "fixing_times", 1)
        if fixing_times.shape != self.schedule.accrual_starts.shape:
            raise ValueError("fixing times must match schedule length")
        fixing = _host_value(fixing_times)
        starts = _host_value(self.schedule.accrual_starts)
        if (
            fixing is not None
            and starts is not None
            and not bool(jnp.array_equal(fixing, starts))
        ):
            raise ValueError("fixing times must equal accrual starts")
        object.__setattr__(self, "fixing_times", fixing_times)
        object.__setattr__(self, "notional", _positive(self.notional, "notional"))
        object.__setattr__(self, "spread", _array(self.spread, "spread", 0))
        object.__setattr__(self, "direction", _direction(self.direction))

    def __str__(self) -> str:
        return (
            f"FloatingLeg(notional={float(self.notional):g}, spread={float(self.spread):g}, "
            f"direction={int(self.direction):+d})\n"
            + "\n".join(
                f"{row}, fixing={float(fixing):g}"
                for row, fixing in zip(
                    _rows(self.schedule).splitlines(), self.fixing_times, strict=True
                )
            )
        )


@tree_util.register_dataclass
@dataclass(frozen=True)
class Fixings:
    """Coupon-aligned rates excluding spread; unavailable rates are finite placeholders."""

    rates: Array
    available: Array

    def __post_init__(self) -> None:
        rates = jnp.asarray(self.rates)
        available = jnp.asarray(self.available)
        if rates.ndim not in (1, 2) or rates.shape != available.shape:
            raise ValueError("fixings require matching coupon-aligned 1D or 2D arrays")
        if available.dtype != jnp.bool_:
            raise ValueError("fixings availability must be boolean")
        concrete = _host_value(rates)
        if concrete is not None and not bool(jnp.all(jnp.isfinite(concrete))):
            raise ValueError("fixing rates and placeholders must be finite")
        object.__setattr__(self, "rates", rates)
        object.__setattr__(self, "available", available)


@tree_util.register_dataclass
@dataclass(frozen=True)
class InterestRateSwap:
    fixed_leg: FixedLeg
    floating_leg: FloatingLeg

    def __post_init__(self) -> None:
        if not isinstance(self.fixed_leg, FixedLeg) or not isinstance(
            self.floating_leg, FloatingLeg
        ):
            raise TypeError("swap requires fixed and floating legs")
        directions = (
            _host_value(self.fixed_leg.direction),
            _host_value(self.floating_leg.direction),
        )
        if (
            all(direction is not None for direction in directions)
            and directions[0] == directions[1]
        ):
            raise ValueError("swap legs must have opposite directions")

    def __str__(self) -> str:
        return f"InterestRateSwap\n{self.fixed_leg}\n{self.floating_leg}"


@tree_util.register_dataclass
@dataclass(frozen=True)
class ZeroCouponBond:
    notional: Array
    maturity: Array

    def __post_init__(self) -> None:
        object.__setattr__(self, "notional", _positive(self.notional, "notional"))
        maturity = _array(self.maturity, "maturity", 0)
        concrete = _host_value(maturity)
        if concrete is not None and concrete < 0:
            raise ValueError("maturity must be nonnegative")
        object.__setattr__(self, "maturity", maturity)


@tree_util.register_dataclass
@dataclass(frozen=True)
class FixedCouponBond:
    fixed_leg: FixedLeg
    redemption: Array

    def __post_init__(self) -> None:
        if not isinstance(self.fixed_leg, FixedLeg):
            raise TypeError("fixed_leg must be a FixedLeg")
        object.__setattr__(self, "redemption", _array(self.redemption, "redemption", 0))


@tree_util.register_dataclass
@dataclass(frozen=True)
class ZeroCouponBondOption:
    """European option cash-settled at expiry. Strike is per unit face value."""

    expiry: Array
    bond_maturity: Array
    notional: Array
    strike: Array
    kind: Literal["call", "put"] = field(metadata={"static": True})
    direction: Array

    def __post_init__(self) -> None:
        if self.kind not in ("call", "put"):
            raise ValueError("kind must be call or put")
        expiry = _array(self.expiry, "expiry", 0)
        maturity = _positive(self.bond_maturity, "bond_maturity")
        if _host_value(expiry) is not None and expiry < 0:
            raise ValueError("expiry must be nonnegative")
        if (
            _host_value(expiry) is not None
            and _host_value(maturity) is not None
            and maturity <= expiry
        ):
            raise ValueError("bond maturity must follow expiry")
        object.__setattr__(self, "expiry", expiry)
        object.__setattr__(self, "bond_maturity", maturity)
        object.__setattr__(self, "notional", _positive(self.notional, "notional"))
        object.__setattr__(self, "strike", _positive(self.strike, "strike"))
        object.__setattr__(self, "direction", _direction(self.direction))


@tree_util.register_dataclass
@dataclass(frozen=True)
class CapFloor:
    """Strip of simple-rate options with one decimal strike and positive notional."""

    schedule: Schedule
    notional: Array
    strike: Array
    kind: Literal["cap", "floor"] = field(metadata={"static": True})
    direction: Array

    def __post_init__(self) -> None:
        if not isinstance(self.schedule, Schedule):
            raise TypeError("schedule must be a Schedule")
        if self.kind not in ("cap", "floor"):
            raise ValueError("kind must be cap or floor")
        object.__setattr__(self, "notional", _positive(self.notional, "notional"))
        object.__setattr__(self, "strike", _array(self.strike, "strike", 0))
        object.__setattr__(self, "direction", _direction(self.direction))

    @property
    def fixing_times(self) -> Array:
        """Each simple rate sets at the start of its coupon period."""
        return self.schedule.accrual_starts
