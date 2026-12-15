"""Reproduce both client-flow fee-policy sweeps and their range chart."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import jax
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

if __package__:
    from .client_flow_competition import repeat_quote, timing_mixture
    from .client_flow_portfolio import BOOKS, value_books
else:
    from client_flow_competition import repeat_quote, timing_mixture
    from client_flow_portfolio import BOOKS, value_books


HAZARDS = (0.01, 0.02, 0.04)
SCREEN_BP = 0.10


@dataclass(frozen=True)
class Case:
    scenario: str
    hazard: float
    book: str
    rebate: float
    cap_bp: float | None
    width_bp: float
    shift: float

    def describe(self) -> str:
        cap = "uncapped" if self.cap_bp is None else f"cap {self.cap_bp:g} bp"
        return (
            f"{self.shift:+.5f} bp ({self.book}, hazard {self.hazard:.0%}, "
            f"rebate {self.rebate:.0%}, {cap}, width {self.width_bp:g} bp)"
        )


def sweep(steps: int) -> list[Case]:
    """Evaluate 36 equally listed fee and competition settings per book and hazard."""
    cases = []
    for hazard in HAZARDS:
        windows = [
            (
                weight,
                value_books(steps_per_year=steps, execution_years=t, hazard=hazard),
            )
            for weight, t in ((0.6, 0.5), (0.4, 1.0))
        ]
        reduced = value_books(steps, hazard, 1.0, prior_unwind=True)
        for book, rebate, cap, width in product(
            BOOKS, (0.0, 0.5, 1.0), (0.5, 1.0, 2.0, None), (0.5, 1.0, 2.0)
        ):
            policy = {
                "inventory": book,
                "rebate": rebate,
                "cap_bp": cap,
                "width_bp": width,
            }
            single = timing_mixture(windows, **policy)
            repeat = repeat_quote(windows[0][1], windows[1][1], reduced, **policy)
            for scenario, result in [
                ("One opportunity", single),
                ("Unwind then RFQ", repeat),
            ]:
                cases.append(
                    Case(scenario, hazard, book, rebate, cap, width, result["shift"])
                )
    return cases


def report(label: str, cases: list[Case]) -> None:
    """Print the screen count and both extreme cases for a subset of the grid."""
    count = sum(abs(case.shift) >= SCREEN_BP for case in cases)
    smallest = min(cases, key=lambda case: case.shift)
    largest = max(cases, key=lambda case: case.shift)
    print(f"{label}: {count}/{len(cases)} with |shift| >= {SCREEN_BP:.2f} bp")
    print(f"  Min {smallest.describe()}   Max {largest.describe()}")


def plot(cases: list[Case], destination: Path) -> None:
    """Plot the min–max scenario range for each inventory and annual intensity."""
    figure, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(11, 4.8))
    figure.subplots_adjust(left=0.10, right=0.99, bottom=0.34, top=0.75, wspace=0.13)
    figure.suptitle(
        "How far does the dealer’s quote move from runoff?", fontsize=17, y=0.97
    )
    limit = max(SCREEN_BP, max(abs(c.shift) for c in cases))
    for axis, hazard in zip(axes, HAZARDS, strict=True):
        axis.set_title(f"{hazard:.0%} annual default intensity", fontsize=11)
        axis.set_xlim(-limit * 1.08, limit * 1.08)
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        axis.tick_params(length=0, colors="#40545f")
        axis.set_yticks(range(len(BOOKS)), [b.capitalize() for b in reversed(BOOKS)])
        axis.set_ylim(-0.5, len(BOOKS) - 0.5)
        axis.spines[:].set_visible(False)
        axis.axvline(0, color="#85949b", linewidth=0.9)
        for edge in (-SCREEN_BP, SCREEN_BP):
            axis.axvline(edge, color="#95a3ab", linestyle="--", linewidth=0.9)
        for i, book in enumerate(reversed(BOOKS)):
            for scenario, offset, color in [
                ("One opportunity", 0.11, "#386da4"),
                ("Unwind then RFQ", -0.11, "#a45121"),
            ]:
                shifts = [
                    c.shift
                    for c in cases
                    if (c.hazard, c.book, c.scenario) == (hazard, book, scenario)
                ]
                axis.plot(
                    [min(shifts), max(shifts)],
                    [i + offset] * 2,
                    color=color,
                    marker="o",
                    markersize=4,
                    linewidth=2.5,
                    label=scenario if i == 0 else None,
                )
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.16),
        ncols=2,
        frameon=False,
    )
    figure.text(
        0.5,
        0.245,
        "Change in today’s break-even quote (swap-rate bp)",
        ha="center",
        fontsize=11,
    )
    figure.text(
        0.5,
        0.09,
        "Each range spans 36 fee and fill settings. Dashed lines mark the illustrative ±0.10 bp threshold.",
        ha="center",
        fontsize=10,
    )
    figure.savefig(destination, dpi=165, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps", type=int, default=16, help="tree steps per year (multiple of four)"
    )
    cases = sweep(parser.parse_args().steps)
    for scenario in ("One opportunity", "Unwind then RFQ"):
        group = [c for c in cases if c.scenario == scenario]
        report(scenario, group)
        for hazard in HAZARDS:
            at_hazard = [c for c in group if c.hazard == hazard]
            report(f"Hazard {hazard:.0%}", at_hazard)
            for book in BOOKS:
                report(f"  {book}", [c for c in at_hazard if c.book == book])
    output = (
        Path(__file__).resolve().parents[1] / "output" / "client-flow-policy-range.png"
    )
    plot(cases, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main()
