from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures"
OUT_PDF = OUT_DIR / "fig_theory_risk_margin.pdf"
OUT_PNG = OUT_DIR / "fig_theory_risk_margin.png"

# Deliberately restrained palette.
C_RETRIEVE = "#3B73AF"
C_REPAIR = "#3C8D5A"
C_RESET = "#C36A2D"
C_TEXT = "#202020"
C_GRID = "#D8D8D8"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def panel_label(ax, label: str) -> None:
    ax.text(
        -0.08,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="top",
    )


def draw_matrix(
    ax,
    x0: float,
    y0: float,
    active_cells: set[tuple[int, int]],
    edgecolor: str,
    fillcolor: str,
) -> None:
    """Draw a clean 4x4 operator sketch."""
    cell = 0.33

    outer = Rectangle(
        (x0, y0),
        4 * cell,
        4 * cell,
        fill=False,
        edgecolor=edgecolor,
        linewidth=1.6,
    )
    ax.add_patch(outer)

    for row in range(4):
        for col in range(4):
            x = x0 + col * cell
            y = y0 + (3 - row) * cell

            is_active = (row, col) in active_cells

            rect = Rectangle(
                (x, y),
                cell,
                cell,
                facecolor=fillcolor if is_active else "white",
                edgecolor=edgecolor if is_active else "#B9B9B9",
                linewidth=1.05 if is_active else 0.55,
            )
            ax.add_patch(rect)


def draw_interventions(ax) -> None:
    panel_label(ax, "A")
    ax.axis("off")
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 6.0)

    ax.text(
        6.0,
        5.55,
        "Anchored relational interventions",
        fontsize=12,
        fontweight="bold",
        ha="center",
        va="center",
    )

    # Retrieve: historical relation pattern.
    retrieve_cells = {
        (0, 0), (0, 1),
        (1, 0), (1, 1),
        (2, 2), (2, 3),
        (3, 2), (3, 3),
    }

    # Repair: same old operator with one localized block correction.
    repair_cells = retrieve_cells | {
        (1, 2), (1, 3),
        (2, 1),
    }

    # Reset: broad changed relation pattern.
    reset_cells = {
        (0, 0), (0, 2), (0, 3),
        (1, 0), (1, 1), (1, 3),
        (2, 0), (2, 2), (2, 3),
        (3, 1), (3, 2), (3, 3),
    }

    y = 2.65
    x_retrieve = 1.0
    x_repair = 5.15
    x_reset = 9.3

    draw_matrix(
        ax,
        x_retrieve,
        y,
        retrieve_cells,
        C_RETRIEVE,
        "#DCEAF7",
    )
    draw_matrix(
        ax,
        x_repair,
        y,
        repair_cells,
        C_REPAIR,
        "#DDEFE2",
    )
    draw_matrix(
        ax,
        x_reset,
        y,
        reset_cells,
        C_RESET,
        "#F7E4D5",
    )

    arrow_1 = FancyArrowPatch(
        (2.75, 3.30),
        (4.70, 3.30),
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.4,
        color=C_TEXT,
    )
    arrow_2 = FancyArrowPatch(
        (6.90, 3.30),
        (8.85, 3.30),
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.4,
        color=C_TEXT,
    )
    ax.add_patch(arrow_1)
    ax.add_patch(arrow_2)

    # Labels.
    ax.text(
        x_retrieve + 0.66,
        2.10,
        "Retrieve",
        fontsize=11,
        fontweight="bold",
        color=C_RETRIEVE,
        ha="center",
    )
    ax.text(
        x_retrieve + 0.66,
        1.67,
        r"$M_R=M_{\mathrm{old}}$",
        fontsize=10,
        ha="center",
    )

    ax.text(
        x_repair + 0.66,
        2.10,
        "Repair",
        fontsize=11,
        fontweight="bold",
        color=C_REPAIR,
        ha="center",
    )
    ax.text(
        x_repair + 0.66,
        1.67,
        r"$M_P=M_R+\alpha\Delta_{\mathrm{local}}$",
        fontsize=10,
        ha="center",
    )

    ax.text(
        x_reset + 0.66,
        2.10,
        "Reset",
        fontsize=11,
        fontweight="bold",
        color=C_RESET,
        ha="center",
    )
    ax.text(
        x_reset + 0.66,
        1.67,
        r"$M_Z=M_{\mathrm{local}}$",
        fontsize=10,
        ha="center",
    )

    # One short semantic sentence per path.
    ax.text(
        x_retrieve + 0.66,
        0.92,
        "Reuse historical\nrelation memory",
        fontsize=8.8,
        ha="center",
        va="center",
    )
    ax.text(
        x_repair + 0.66,
        0.92,
        "Correct a local,\nlow-complexity discrepancy",
        fontsize=8.8,
        ha="center",
        va="center",
    )
    ax.text(
        x_reset + 0.66,
        0.92,
        "Use current relation\nwhen repair is inadequate",
        fontsize=8.8,
        ha="center",
        va="center",
    )

    ax.text(
        6.0,
        4.85,
        "All paths share the same predictor; only the relational intervention changes.",
        fontsize=9.6,
        ha="center",
        va="center",
        color=C_TEXT,
    )


def draw_risk_separation(ax) -> None:
    panel_label(ax, "B")

    x = np.linspace(0.0, 1.0, 500)

    # Conceptual, normalized risk curves. No numerical empirical claims.
    risk_retrieve = 0.10 + 0.95 * x**1.65
    risk_repair = 0.20 + 0.75 * (x - 0.48) ** 2 + 0.06 * x
    risk_reset = 0.67 - 0.50 * x + 0.06 * x**2

    all_risks = np.vstack([risk_retrieve, risk_repair, risk_reset])
    winner = np.argmin(all_risks, axis=0)

    phase_colors = [C_RETRIEVE, C_REPAIR, C_RESET]
    phase_names = ["Retrieve", "Repair", "Reset"]

    for idx, color in enumerate(phase_colors):
        ax.fill_between(
            x,
            0.0,
            1.16,
            where=winner == idx,
            color=color,
            alpha=0.045,
            linewidth=0,
        )

    ax.plot(
        x,
        risk_retrieve,
        color=C_RETRIEVE,
        linewidth=2.5,
        label="Retrieve risk",
    )
    ax.plot(
        x,
        risk_repair,
        color=C_REPAIR,
        linewidth=2.5,
        label="Repair risk",
    )
    ax.plot(
        x,
        risk_reset,
        color=C_RESET,
        linewidth=2.5,
        label="Reset risk",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.16)
    ax.set_xlabel(
        "Structural discrepancy beyond historical memory"
    )
    ax.set_ylabel(
        "Conditional predictive risk"
    )
    ax.set_title(
        "Risk separation determines the preferred intervention",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    ax.grid(
        axis="y",
        color=C_GRID,
        linestyle=":",
        linewidth=0.8,
    )
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper left",
        frameon=False,
        ncol=3,
        bbox_to_anchor=(0.0, 1.01),
        handlelength=2.0,
        columnspacing=1.2,
    )

    # Bottom condition strip; avoids a third crowded panel.
    strip_y = -0.20

    ax.text(
        0.50,
        strip_y,
        r"Reliable action ordering requires  $\Gamma_t > 2\varepsilon_t$",
        transform=ax.transAxes,
        fontsize=10.2,
        fontweight="bold",
        ha="center",
        va="center",
    )

    ax.text(
        0.50,
        strip_y - 0.09,
        r"Small margins explain why meaningful R/P/Z paths may still be hard to select reliably in natural data.",
        transform=ax.transAxes,
        fontsize=8.8,
        ha="center",
        va="center",
        color="#555555",
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(13.3, 4.45))
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.05, 1.18],
        wspace=0.30,
    )

    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])

    draw_interventions(ax_a)
    draw_risk_separation(ax_b)

    fig.subplots_adjust(
        left=0.055,
        right=0.99,
        top=0.90,
        bottom=0.21,
    )

    fig.savefig(
        OUT_PDF,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT_PNG,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("[OK] Saved:")
    print(OUT_PDF)
    print(OUT_PNG)


if __name__ == "__main__":
    main()
