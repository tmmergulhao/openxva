"""Plot the marginal CVA quote experiment from the repository root."""

from pathlib import Path

import matplotlib.pyplot as plt
from client_flow_cva import experiment
from matplotlib.ticker import MaxNLocator


def main() -> None:
    """Compare future quote policies and order directions with the runoff quote."""
    figure, axis = plt.subplots(figsize=(8.4, 5.5), layout="constrained")
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#e1e5e8", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#9ba5ab")
    axis.tick_params(colors="#384851", length=3)
    axis.set_title(
        "How future client orders change today’s quote",
        loc="left",
        pad=33,
        fontsize=17,
        fontweight="bold",
        color="#172e3b",
    )
    axis.text(
        0,
        1.035,
        "60% chance of a same-client return at six months  ·  "
        "Both swaps mature in year 5 and pay semiannually",
        transform=axis.transAxes,
        fontsize=9.5,
        color="#445864",
        va="bottom",
    )

    scenarios = (
        (1.0, "100% opposite direction", "#3e6d9c", "--", "s"),
        (0.0, "0% opposite direction", "#af592d", "-.", "^"),
        (0.75, "75% opposite direction", "#007566", "-", "o"),
    )
    for opposite, label, color, linestyle, marker in scenarios:
        rows = experiment(opposite=opposite, steps_per_year=24)
        inventories = [row["inventory"] for row in rows]
        axis.plot(
            inventories,
            [row["floor_shift"] for row in rows],
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=5,
            linewidth=2,
            label=f"Zero floor, {label}",
        )
        if opposite == 0.75:
            axis.plot(
                inventories,
                [row["full_shift"] for row in rows],
                color="#282f35",
                linewidth=1.6,
                linestyle=":",
                label="Full signed pass-through, 75% opposite",
            )

    axis.set_xlabel(
        "Existing signed inventory (multiples of today’s pay-fixed trade)", labelpad=8
    )
    axis.set_ylabel("Change from runoff quote (premium-equivalent bp)", labelpad=7)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncols=2,
        fontsize=9,
        handlelength=2.8,
    )
    destination = Path(__file__).resolve().parents[1] / "output" / "client-flow-cva.png"
    figure.savefig(destination, dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
