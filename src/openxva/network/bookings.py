"""Single-currency inventory and immutable bilateral trade bookings."""

from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Literal, Self

from openxva.credit import CreditData


def _identifier(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty identifier or name")


@dataclass(frozen=True)
class Participant:
    id: str
    name: str
    role: Literal["dealer", "corporate", "ccp"]
    credit: CreditData | None = field(default=None, compare=False, hash=False)

    def __post_init__(self) -> None:
        _identifier(self.id)
        _identifier(self.name)
        if self.credit is not None and not isinstance(self.credit, CreditData):
            raise TypeError("credit must be CreditData or None")
        if self.role not in ("dealer", "corporate", "ccp"):
            raise ValueError("unknown participant role")


def _pair(a: Participant, b: Participant) -> None:
    if not isinstance(a, Participant) or not isinstance(b, Participant) or a.id == b.id:
        raise ValueError("expected two distinct participants")


@dataclass(frozen=True)
class BilateralAgreement:
    id: str
    party_a: Participant
    party_b: Participant

    def __post_init__(self) -> None:
        _identifier(self.id)
        _pair(self.party_a, self.party_b)


@dataclass(frozen=True)
class CCPMarginPolicy:
    confidence: float = 0.99
    margin_period: float = 10 / 252

    def __post_init__(self) -> None:
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must be between zero and one")
        if not isfinite(self.margin_period) or self.margin_period <= 0:
            raise ValueError("margin period must be positive and finite")


@dataclass(frozen=True)
class ClearedAgreement:
    id: str
    member: Participant
    ccp: Participant
    margin_policy: CCPMarginPolicy = CCPMarginPolicy()

    def __post_init__(self) -> None:
        _identifier(self.id)
        _pair(self.member, self.ccp)
        if self.ccp.role != "ccp" or self.member.role == "ccp":
            raise ValueError("clearing requires a member and a CCP")
        if not isinstance(self.margin_policy, CCPMarginPolicy):
            raise TypeError("expected a CCP margin policy")

    @property
    def party_a(self) -> Participant:
        return self.member

    @property
    def party_b(self) -> Participant:
        return self.ccp


@dataclass(frozen=True, eq=False)
class Trade[ProductT]:
    """First party holds the product cash flows; the second holds their opposite."""

    id: str
    product: ProductT
    parties: tuple[Participant, Participant] | None = None
    agreement: BilateralAgreement | ClearedAgreement | None = None

    def __post_init__(self) -> None:
        _identifier(self.id)
        if self.parties is not None:
            if not isinstance(self.parties, tuple) or len(self.parties) != 2:
                raise ValueError("parties must be a pair")
            _pair(*self.parties)
        if self.agreement is not None:
            a = self.agreement
            if self.parties is None or set(self.parties) != {a.party_a, a.party_b}:
                raise ValueError("agreement endpoints must match the trade")

    def between(self, first: Participant, second: Participant) -> Self:
        if self.parties is not None and self.parties != (first, second):
            raise ValueError("trade already has different endpoints")
        return replace(self, parties=(first, second))

    def under(self, agreement: BilateralAgreement | ClearedAgreement) -> Self:
        if self.agreement is not None and self.agreement != agreement:
            raise ValueError("trade already has a different agreement")
        return replace(self, agreement=agreement)

    def sign(self, viewer: Participant | None = None) -> int:
        if viewer is None:
            return 1
        if self.parties is None or viewer not in self.parties:
            raise ValueError("viewer must be an endpoint of this trade")
        return 1 if viewer == self.parties[0] else -1


@dataclass(frozen=True)
class TradeNetwork:
    currency: str
    participants: tuple[Participant, ...]
    agreements: tuple[BilateralAgreement | ClearedAgreement, ...]
    trades: tuple[Trade, ...]

    def __post_init__(self) -> None:
        _identifier(self.currency)
        for name in ("participants", "agreements", "trades"):
            items = tuple(getattr(self, name))
            if len({item.id for item in items}) != len(items):
                raise ValueError(f"duplicate ID in {name}")
            object.__setattr__(self, name, items)
        participants = set(self.participants)
        agreements = set(self.agreements)
        for a in agreements:
            if not {a.party_a, a.party_b} <= participants:
                raise ValueError("unregistered agreement participant")
        for t in self.trades:
            if not set(t.parties or ()) <= participants:
                raise ValueError("unregistered trade participant")
            if t.agreement is not None and t.agreement not in agreements:
                raise ValueError("unregistered agreement")

    def with_trade(self, trade: Trade) -> Self:
        """Return a snapshot with this booking inserted or updated by ID."""
        if any(t.id == trade.id for t in self.trades):
            trades = tuple(trade if t.id == trade.id else t for t in self.trades)
        else:
            trades = (*self.trades, trade)
        return replace(self, trades=trades)
